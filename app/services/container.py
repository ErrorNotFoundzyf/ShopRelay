"""Dependency-injection container and runtime composition."""

from __future__ import annotations

import hashlib
import json
import logging

from app.config.settings import Settings
from app.infra.rate_limit import InMemoryRateLimiter, RedisRateLimiter
from app.infra.redis_client import connect_redis
from app.mcp.adapter import merge_mcp_tools
from app.mcp.runtime import LOCAL_CATALOG
from app.memory.episode_index import EpisodeIndex
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.deepseek import DeepSeekProvider
from app.providers.embeddings import HashEmbeddingProvider, build_embedding_provider
from app.providers.fake import OfflineLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.repositories.db import create_engine, create_session_factory, init_schema
from app.retrieval.cache import MemoryRetrievalCache, RedisRetrievalCache
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_knowledge
from app.retrieval.reranker import DocumentReranker
from app.retrieval.vector import VectorRetriever
from app.services.chat_service import ChatService
from app.services.seed import seed_demo_data, seed_headphone_data
from app.tools.factory import build_tool_registry

logger = logging.getLogger(__name__)


class AppContainer:
    def __init__(
        self,
        settings: Settings,
        llm: LLMProvider,
        chat_service: ChatService,
        engine,
        session_factory,
        retriever: HybridRetriever,
        redis=None,
        vector_store=None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.chat_service = chat_service
        self.engine = engine
        self.session_factory = session_factory
        self.retriever = retriever
        self.redis = redis
        self.vector_store = vector_store

    async def aclose(self) -> None:
        closer = getattr(self.llm, "aclose", None)
        if closer:
            await closer()
        if self.redis is not None:
            closer = getattr(self.redis, "aclose", None)
            if closer:
                await closer()
        await self.engine.dispose()


async def build_infrastructure(settings: Settings):
    """Create the database session factory and optional Redis connection."""
    engine = create_engine(settings)
    await init_schema(engine)
    session_factory = create_session_factory(engine)
    redis = await connect_redis(settings)
    return engine, session_factory, redis


async def build_retrieval(settings: Settings, redis, *, embedder: EmbeddingProvider | None = None):
    """串起建库链和查询链，返回应用实际使用的检索器。"""
    # 建库链：ingest_knowledge -> KnowledgeIngestor.load -> parse_path
    # -> 切块/稳定 ID -> BM25 + 向量库；查询链随后复用同一个 embedder。
    # 建库和查询共用同一个编码器，保证知识向量和问题向量可比较。
    embedder = embedder or build_embedding_provider(settings)
    # 缓存与建库无关；它用于避免相同问题在短时间内重复检索。
    cache = (
        RedisRetrievalCache(redis, ttl_seconds=settings.retrieval_cache_ttl_seconds)
        if redis is not None
        else MemoryRetrievalCache(ttl_seconds=settings.retrieval_cache_ttl_seconds)
    )
    # 第一条链（建库）：读取 settings.knowledge_dir，生成 chunks 和向量并写入 store。
    # ingest_knowledge 返回 (BM25 检索器：bm25, 已填充的向量库：store, 文本块列表)。
    # 此处暂时不需要第三项 chunks，所以用下划线接收。
    # A manifest fingerprint plus provider configuration isolates index/cache generations.
    from pathlib import Path

    from app.retrieval.corpus import load_manifest

    manifest = load_manifest(Path(settings.active_knowledge_dir))
    if settings.knowledge_profile == "headphones_v1" and manifest is None:
        raise ValueError("headphones_v1 requires its checked corpus manifest")
    signature = {
        "corpus": manifest.fingerprint if manifest else settings.active_knowledge_dir,
        "embedding_provider": type(embedder).__name__,
        "model": settings.embedding_model,
        "local_model": settings.local_embedding_model,
        "dim": getattr(embedder, "dim", settings.embedding_dim),
        "endpoint": settings.embedding_base_url,
        "ingestion_pipeline": "context-v3",
        "retrieval_context_enabled": settings.retrieval_context_enabled,
        "unstructured_enabled": settings.unstructured_configured,
        "unstructured_strategy": settings.unstructured_strategy,
        "unstructured_ocr_languages": settings.unstructured_ocr_languages,
    }
    generation = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    collection = (
        f"{settings.qdrant_collection}__{generation}" if manifest else settings.qdrant_collection
    )
    bm25, store, chunks = await ingest_knowledge(
        settings.active_knowledge_dir,
        embedder,
        settings=settings,
        qdrant_url=settings.qdrant_url,
        qdrant_collection=collection,
        # 使用提供者实际维度；本地模型可能覆盖 Settings.embedding_dim。
        embedding_dim=getattr(embedder, "dim", settings.embedding_dim),
    )
    # 第二条链（查询）的准备：VectorRetriever(store, embedder) 把已填充的向量库和
    # 同一个编码器保存起来；用户提问后才会调用它的 search()。
    # HybridRetriever 同时持有 BM25 和向量检索器，查询时分别召回后再做 RRF 融合。
    # Legacy corpora have no manifest, so include actual content in the cache namespace.
    if manifest is None:
        generation = hashlib.sha256(
            json.dumps(
                {"provider": signature, "chunks": [c.model_dump(mode="json") for c in chunks]},
                sort_keys=True,
            ).encode()
        ).hexdigest()[:20]
    retriever = HybridRetriever(
        bm25,
        VectorRetriever(store, embedder),
        rrf_k=settings.rrf_k,
        cache=cache,
        cache_namespace=generation,
        settings=settings,
    )
    # 组合精排链：DocumentReranker 负责文档映射，Provider 负责模型打分。
    # Provider 在此只构造对象，真实权重在第一次 rerank 时懒加载。
    reranker = DocumentReranker(CrossEncoderRerankProvider(settings))
    return retriever, reranker, store


async def build_container(settings: Settings, seed: bool = False) -> AppContainer:
    """Compose runtime services from independently testable infrastructure builders."""
    # 启动时没有 API key 才退回 OfflineLLMProvider；运行期真实模型调用失败会返回 503，
    # 不会热切换到 Fake 伪装成功。
    llm: LLMProvider = (
        DeepSeekProvider(settings) if settings.llm_configured else OfflineLLMProvider()
    )
    engine, session_factory, redis = await build_infrastructure(settings)
    rate_limiter = (
        RedisRateLimiter(redis, limit=settings.rate_limit_per_minute)
        if redis is not None
        else InMemoryRateLimiter(limit=settings.rate_limit_per_minute)
    )
    embedder = build_embedding_provider(settings)
    retriever, reranker, store = await build_retrieval(settings, redis, embedder=embedder)
    registry = build_tool_registry(
        retriever,
        settings.knowledge_profile,
        query_scope_enabled=settings.retrieval_query_scope_enabled,
    )
    if settings.mcp_enabled:
        # These built-in demo hours/cutoffs belong to legacy, not the new store policy.
        specs = list(LOCAL_CATALOG) if settings.knowledge_profile == "legacy" else []
        if settings.mcp_remote_url:
            specs.append(
                {
                    "name": "mcp_remote_echo",
                    "description": "Remote MCP tool via HTTP (same Function Calling schema)",
                    "transport": "http",
                    "endpoint": settings.mcp_remote_url.rstrip("/") + "/mcp/call",
                }
            )
        merge_mcp_tools(registry, specs)
    chat_service = ChatService(
        settings=settings,
        llm=llm,
        retriever=retriever,
        reranker=reranker,
        session_factory=session_factory,
        rate_limiter=rate_limiter,
        registry=registry,
        episode_index=(
            EpisodeIndex(
                settings.qdrant_url,
                f"{settings.qdrant_collection}__episodes_"
                + hashlib.sha256(
                    json.dumps(
                        [
                            settings.database_url,
                            settings.knowledge_profile,
                            settings.embedding_model,
                            settings.local_embedding_model,
                            settings.embedding_base_url,
                            type(embedder).__name__,
                            embedder.dim,
                        ]
                    ).encode()
                ).hexdigest()[:20],
                embedder,
            )
            if settings.qdrant_url
            and not isinstance(embedder, HashEmbeddingProvider)
            and (not settings.embedding_configured or settings.memory_allow_remote_embedding)
            else None
        ),
    )
    if seed:
        async with session_factory() as session:
            await (
                seed_headphone_data(session)
                if settings.knowledge_profile == "headphones_v1"
                else seed_demo_data(session)
            )
            await session.commit()
    return AppContainer(
        settings=settings,
        llm=llm,
        chat_service=chat_service,
        engine=engine,
        session_factory=session_factory,
        retriever=retriever,
        redis=redis,
        vector_store=store,
    )
