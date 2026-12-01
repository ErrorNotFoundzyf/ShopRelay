"""Hybrid retriever fusing BM25 and dense vectors with RRF."""

from __future__ import annotations

import asyncio
import logging
import time

from app.config.settings import Settings
from app.core.exceptions import RetrievalError
from app.infra.work_limit import WorkLimiter
from app.observability.performance import measured, record, stage
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import RetrievalCache
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.scope import RetrievalScope
from app.retrieval.vector import VectorRetriever
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class HybridRetriever:
    """混合检索器：分别执行 BM25 和向量检索，再用 RRF 合并两份排名。

    BM25 擅长精确关键词、数字和型号，向量检索擅长语义相近但表达不同的问题。
    任意一路报错时仍使用另一路结果；正常无匹配返回空列表，失败且无候选时抛出异常。
    """

    def __init__(
        self,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        *,
        rrf_k: int,
        cache: RetrievalCache | None = None,
        cache_namespace: str = "",
        settings: Settings | None = None,
    ) -> None:
        """保存混合检索所需的两个检索器、融合参数和可选缓存。

        Args:
            bm25: 已经用知识块建立索引的关键词检索器。
            vector: 持有同一批知识的向量库和嵌入模型的向量检索器。
            rrf_k: RRF 公式中的平滑常数，不是要返回的结果数量。
            cache: 可选的短期检索缓存。
            cache_namespace: 隔离语料版本和编码器配置的缓存前缀。
        """
        # 第一条召回路线：根据分词后的关键词计算 BM25 排名。
        self._bm25 = bm25
        # 第二条召回路线：编码 query，并按向量相似度检索知识块。
        self._vector = vector
        # RRF 的常数 k；项目默认值为 60，用于减小名次之间的分数差距。
        self._rrf_k = rrf_k
        # 可能是 Redis 缓存、内存缓存或 None；它只缓存最终融合结果。
        self._cache = cache
        self._cache_namespace = cache_namespace
        config = settings or Settings(_env_file=None)  # type: ignore[call-arg]
        self._parallel = config.retrieval_parallel_enabled
        self._limits = {
            name: WorkLimiter(
                name,
                concurrency=config.retrieval_max_concurrency,
                max_queue=config.resource_max_queue,
                wait_seconds=config.resource_queue_timeout_seconds,
                timeout_seconds=config.resource_work_timeout_seconds,
            )
            for name in ("bm25", "dense")
        }

    @measured("hybrid")
    async def retrieve(
        self, query: str, *, top_k: int, scope: RetrievalScope | None = None
    ) -> list[RetrievedChunk]:
        """检索一条问题，返回 BM25 与向量召回融合后的前 top_k 个文本块。

        Args:
            query: 用户问题或改写后的检索语句。
            top_k: 最终最多返回多少个文本块；两路召回也各自先取 top_k 个候选。
            scope: 召回前应用的型号、使用条件及已试步骤约束。

        Returns:
            按 RRF 分数降序排列的 ``RetrievedChunk`` 列表。

        Raises:
            RetrievalError: 召回失败且两路都无候选时抛出。
        """
        # 1. 先查最终结果缓存。命中后无需再次执行分词、编码、搜索和融合。
        cache_query = query
        if self._cache_namespace or scope is not None:
            cache_query += f"\n[index:{self._cache_namespace};scope:{scope.fingerprint() if scope else 'none'}]"
        if self._cache is not None:
            cached = await self._cache.get(cache_query, top_k)
            if cached is not None:
                record("retrieval_cache_hit", 0)
                return cached
            record("retrieval_cache_miss", 0)
        # perf_counter 使用单调高精度时钟，只用于计算本次检索耗时。
        started = time.perf_counter()

        async def branch(name):
            try:
                with stage(name):
                    if name == "bm25":
                        kwargs = {"top_k": top_k, **({"scope": scope} if scope else {})}
                        result = await self._limits[name].run(
                            lambda: asyncio.to_thread(self._bm25.search, query, **kwargs),
                            blocking=True,
                        )
                    else:
                        result = await self._limits[name].run(
                            lambda: self._vector.search(
                                query, top_k=top_k, **({"scope": scope} if scope else {})
                            ),
                            blocking=True,
                        )
                    return result, None
            except Exception as exc:
                logger.warning(
                    "retrieval_branch_failed",
                    extra={"branch": name, "error_type": type(exc).__name__},
                )
                return [], exc

        # Gather in lexical/dense order, so completion order cannot alter RRF ties.
        if self._parallel:
            (lexical, lexical_error), (dense, dense_error) = await asyncio.gather(
                branch("bm25"), branch("dense")
            )
        else:
            lexical, lexical_error = await branch("bm25")
            dense, dense_error = await branch("dense")

        # 5. 正常无匹配与后端不可用分开处理；单路有候选时继续融合。
        if not lexical and not dense:
            if lexical_error is None and dense_error is None:
                return []
            raise RetrievalError("both lexical and dense retrievers failed") from (
                dense_error or lexical_error
            )

        # 6. BM25 分数与向量分数量纲不同，RRF 只用各自名次进行融合。
        # 同一 chunk_id 若同时被两路召回，会累加两路的名次贡献并自动去重。
        # 列表顺序参与同分时的稳定排序：lexical 在前，因此同分块优先保留关键词侧元数据。
        fused = reciprocal_rank_fusion([lexical, dense], k=self._rrf_k)
        elapsed_ms = (time.perf_counter() - started) * 1000
        # 记录候选数量与耗时，便于观察某一路是否经常为空或延迟异常。
        logger.info(
            "hybrid_retrieval_completed",
            extra={
                "top_k": top_k,
                "lexical": len(lexical),
                "dense": len(dense),
                "fused": len(fused),
                "latency_ms": round(elapsed_ms, 2),
            },
        )
        # 两路各取 top_k 后，去重融合仍可能多于 top_k，因此最终再截断一次。
        trimmed = fused[:top_k]
        # 只缓存最终返回结果。订单类查询会由 RetrievalCache 内部主动跳过。
        if self._cache is not None:
            await self._cache.set(cache_query, top_k, trimmed)
        return trimmed
