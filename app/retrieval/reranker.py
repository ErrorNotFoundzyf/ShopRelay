"""Document reranking over fused retrieval results."""

from __future__ import annotations

from app.observability.performance import measured
from app.providers.base import RerankProvider
from app.retrieval.text import retrieval_text
from app.schemas.retrieval import RetrievedChunk


class DocumentReranker:
    # 这一层不加载模型：只负责“文本 -> 分数 -> 原 RetrievedChunk”的适配。
    def __init__(self, provider: RerankProvider) -> None:
        self._provider = provider

    @measured("rerank")
    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            # 没有候选就无需加载模型。
            return []
        documents = [retrieval_text(chunk) for chunk in chunks]
        # top_n 是精排后保留的条数；min 防止候选不足时越界。
        ranked = await self._provider.rerank(query, documents, top_n=min(top_n, len(chunks)))
        results: list[RetrievedChunk] = []
        # provider 只返回 (原下标, 分数)，这里再映射回原切片。
        for new_rank, (original_index, score) in enumerate(ranked, start=1):
            # 深拷贝避免改写 RRF 融合结果，其他调用方仍可能引用原对象。
            chunk = chunks[original_index].model_copy(deep=True)
            # score/rank 被改写为精排语义，source 便于追踪最终来源。
            chunk.score = score
            chunk.rank = new_rank
            chunk.source = "rerank"
            results.append(chunk)
        return results
