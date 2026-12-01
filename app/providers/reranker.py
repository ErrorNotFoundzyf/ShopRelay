"""Rerank providers: local Cross-Encoder and lexical fallback."""

from __future__ import annotations

import asyncio
import logging
from threading import Lock
from typing import Any

from app.config.settings import Settings
from app.infra.work_limit import WorkLimiter
from app.providers.device import resolve_torch_device

logger = logging.getLogger(__name__)


class LexicalRerankProvider:
    """Token-overlap fallback. CI / missing weights only — not a Cross-Encoder."""

    backend = "lexical"

    # 无模型/测试环境的降级实现：只比较字符集合，不是 Cross-Encoder。

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        # 中文这里不额外分词，直接按字符去重；实现简单但会丢失词序和语义。
        query_tokens = set(query.lower())
        scored: list[tuple[int, float]] = []
        for index, document in enumerate(documents):
            doc_tokens = set(document.lower())
            if not query_tokens:
                score = 0.0
            else:
                # 交集大小 / query 字符数，得到 0~1 的字符覆盖率。
                score = len(query_tokens & doc_tokens) / len(query_tokens)
            scored.append((index, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n]


class CrossEncoderRerankProvider:
    """Local Cross-Encoder rerank (query+doc joint encoding).

    Default checkpoint is BAAI/bge-reranker-base. Tests do not download weights:
    APP_ENV=testing uses lexical unless a model is injected or CROSS_ENCODER_FORCE=true.
    """

    # 与双塔召回不同：这里把 query 和 document 拼成一对送入模型，
    # 模型能看到二者交互，但每条候选都要重新推理，无法预先计算文档分数。
    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        self._settings = settings
        # 测试可注入假模型；未注入时在首次 rerank 时懒加载真实权重。
        self._model = model
        self._fallback = LexicalRerankProvider()
        self._load_lock = Lock()
        self._load_error: str | None = None
        self._limit = WorkLimiter(
            "rerank",
            concurrency=settings.rerank_max_concurrency,
            max_queue=settings.resource_max_queue,
            wait_seconds=settings.resource_queue_timeout_seconds,
            timeout_seconds=settings.resource_work_timeout_seconds,
        )

    @property
    def backend(self) -> str:
        # 对外如实报告当前后端；模型不可用时不能仍声称使用了 cross-encoder。
        return "cross-encoder" if self.available else "lexical"

    @property
    def available(self) -> bool:
        return self._ensure_model() is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _should_load(self) -> bool:
        # 测试环境默认不下载权重；CROSS_ENCODER_FORCE=true 才启用真实模型。
        if not self._settings.cross_encoder_enabled:
            return False
        if self._settings.app_env == "testing" and not self._settings.cross_encoder_force:
            return False
        return True

    def _ensure_model(self) -> Any | None:
        # 懒加载并缓存模型：首次调用代价最高，后续请求直接复用同一实例。
        if self._model is not None:
            return self._model
        if not self._should_load():
            return None
        with self._load_lock:
            # 双重检查：拿到锁后再次确认，避免并发请求重复加载模型。
            if self._model is not None:
                return self._model
            # 加载失败后保持降级，避免每个请求都重新尝试下载或初始化。
            if self._load_error is not None:
                return None
            try:
                # sentence-transformers 是可选依赖；缺失时只告警并走字符重叠降级。
                from sentence_transformers import CrossEncoder
            except ImportError:
                self._load_error = "sentence-transformers missing; pip install -e '.[rerank]'"
                logger.warning("cross_encoder_sdk_missing")
                return None
            device = resolve_torch_device(self._settings.cross_encoder_device)
            try:
                logger.info(
                    "cross_encoder_loading",
                    extra={"model": self._settings.cross_encoder_model, "device": device},
                )
                # 默认检查点 BAAI/bge-reranker-base；max_length 限制 query+doc 的总 token 数。
                self._model = CrossEncoder(
                    self._settings.cross_encoder_model,
                    device=device,
                    max_length=self._settings.cross_encoder_max_length,
                )
            except Exception as exc:  # model download / CUDA / Hub errors
                self._load_error = str(exc)
                logger.warning("cross_encoder_load_failed", extra={"error": str(exc)})
                return None
            return self._model

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        async def infer():
            model = await asyncio.to_thread(self._ensure_model)
            if model is None:
                return await self._fallback.rerank(query, documents, top_n=top_n)
            pairs = [(query, document) for document in documents]
            scores = await asyncio.to_thread(self._predict, model, pairs)
            ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
            return [(index, score) for index, score in ranked[:top_n]]

        return await self._limit.run(infer, blocking=True)

    @staticmethod
    def _predict(model: Any, pairs: list[tuple[str, str]]) -> list[float]:
        # 返回与 pairs 同序的分数；模型可能返回 numpy 标量，这里统一转成 float。
        raw = model.predict(pairs, show_progress_bar=False)
        return [float(score) for score in raw]
