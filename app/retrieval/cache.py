"""Short-TTL cache for static policy retrieval only.

Never cache order/user-specific tool results. Cache key is query + top_k.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


def _looks_like_order_query(query: str) -> bool:
    # 订单状态会变化，不能复用短 TTL 缓存；这里用宽松规则提前拦截。
    compact = query.upper().replace(" ", "")
    return "ORD" in compact or "订单" in query


def cache_key(query: str, top_k: int) -> str:
    # query 和 top_k 都进入键：同一个问题取不同数量结果时不能共享缓存。
    # 截取 32 位 SHA-256 既缩短 Redis key，也避免原文中的特殊字符。
    digest = hashlib.sha256(f"{query}|{top_k}".encode()).hexdigest()[:32]
    return f"ret:{digest}"


class RetrievalCache:
    # 默认实现是 no-op，方便测试或显式关闭缓存时保持同一接口。
    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        return None

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        return None


class MemoryRetrievalCache(RetrievalCache):
    def __init__(self, *, ttl_seconds: int) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, tuple[float, list[RetrievedChunk]]] = {}

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        if _looks_like_order_query(query):
            return None
        item = self._store.get(cache_key(query, top_k))
        if item is None:
            return None
        expires_at, chunks = item
        # 使用单调时钟，避免系统时间回拨导致缓存过期判断失真。
        if time.monotonic() > expires_at:
            self._store.pop(cache_key(query, top_k), None)
            return None
        return chunks

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        if _looks_like_order_query(query):
            return
        self._store[cache_key(query, top_k)] = (time.monotonic() + self._ttl, chunks)


class RedisRetrievalCache(RetrievalCache):
    def __init__(self, redis, *, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        if _looks_like_order_query(query):
            return None
        try:
            raw = await self._redis.get(cache_key(query, top_k))
        except Exception:
            # 缓存是加速层：Redis 故障时按 miss 处理，不能影响正常检索。
            logger.warning("retrieval_cache_redis_get_failed")
            return None
        if not raw:
            return None
        payload = json.loads(raw)
        return [RetrievedChunk.model_validate(item) for item in payload]

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        if _looks_like_order_query(query):
            return
        try:
            await self._redis.set(
                cache_key(query, top_k),
                json.dumps([c.model_dump(mode="json") for c in chunks], ensure_ascii=False),
                ex=self._ttl,
            )
        except Exception:
            # 写缓存失败同样只记录日志，检索结果已经可以正常返回。
            logger.warning("retrieval_cache_redis_set_failed")
