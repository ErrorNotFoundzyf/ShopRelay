"""Knowledge-base ingestion into BM25 and the vector store."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from app.config.settings import Settings, get_settings
from app.core.enums import DocumentCategory
from app.providers.base import EmbeddingProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.chunking import document_id_from_path
from app.retrieval.cleaning import dedupe_chunks
from app.retrieval.corpus import load_manifest
from app.retrieval.text import context_header, retrieval_text
from app.retrieval.unstructured_parser import list_knowledge_files, parse_path
from app.retrieval.vector import (
    InMemoryVectorStore,
    QdrantVectorStore,
    VectorRecord,
    build_records,
)
from app.schemas.retrieval import RetrievedChunk

# Prefix rules are ordered longest-intent first. Unknown stems fall back to FAQ.
_CATEGORY_PREFIXES: tuple[tuple[str, DocumentCategory], ...] = (
    ("return_", DocumentCategory.RETURN_POLICY),
    ("exchange_", DocumentCategory.RETURN_POLICY),
    ("missing_", DocumentCategory.RETURN_POLICY),
    ("refund_", DocumentCategory.RETURN_POLICY),
    ("shipping", DocumentCategory.SHIPPING),
    ("logistics", DocumentCategory.SHIPPING),
    ("pickup", DocumentCategory.SHIPPING),
    ("warranty", DocumentCategory.WARRANTY),
    ("repair", DocumentCategory.WARRANTY),
    ("coupon", DocumentCategory.COUPON),
    ("promo", DocumentCategory.COUPON),
    ("gift_card", DocumentCategory.COUPON),
    ("installment", DocumentCategory.PAYMENT),
    ("size_", DocumentCategory.PRODUCT),
    ("product_", DocumentCategory.PRODUCT),
    ("install", DocumentCategory.PRODUCT),
    ("payment", DocumentCategory.PAYMENT),
    ("invoice", DocumentCategory.PAYMENT),
    ("account", DocumentCategory.ACCOUNT),
    ("privacy", DocumentCategory.ACCOUNT),
    ("membership", DocumentCategory.ACCOUNT),
    ("points_", DocumentCategory.ACCOUNT),
    ("complaint", DocumentCategory.AFTERSALE),
    ("handoff", DocumentCategory.AFTERSALE),
    ("aftersale", DocumentCategory.AFTERSALE),
    ("live_", DocumentCategory.COUPON),
    ("cross_border", DocumentCategory.SHIPPING),
    ("restock", DocumentCategory.PRODUCT),
    ("packaging", DocumentCategory.PRODUCT),
    ("price_protect", DocumentCategory.AFTERSALE),
    ("faq", DocumentCategory.FAQ),
)


def category_for_stem(stem: str) -> DocumentCategory:
    """根据不含扩展名的文件名，推断这份知识文档属于哪个业务类别。"""
    lowered = stem.lower()
    for prefix, category in _CATEGORY_PREFIXES:
        if lowered == prefix.rstrip("_") or lowered.startswith(prefix):
            return category
    return DocumentCategory.FAQ


class KnowledgeIngestor:
    """把知识文件解析成文本块，并为每块准备对应的向量记录。"""

    def __init__(
        self,
        knowledge_dir: str,
        embedder: EmbeddingProvider,
        settings: Settings | None = None,
    ) -> None:
        """保存完成知识预处理所需的三个依赖。

        Args:
            knowledge_dir: 知识文件目录，例如 ``"knowledge"``。
            embedder: 文本向量编码器，由 ``build_embedding_provider`` 创建。
            settings: 本次运行的配置；省略时通过 ``get_settings()`` 读取。
        """
        # 知识文件所在目录；例如默认的 knowledge/。
        self._knowledge_dir = Path(knowledge_dir)
        # 文本编码器：把每个 chunk.content 转成向量。
        self._embedder = embedder
        # 解析文件等步骤所需的配置；未传入时读取默认配置。
        self._settings = settings or get_settings()

    # 读取政策文件
    async def load(self) -> tuple[list[RetrievedChunk], list[VectorRecord]]:
        """读取、切分、去重并编码知识文件，但不负责写入向量库。

        Returns:
            二元组 ``(chunks, records)``。
            ``chunks`` 保存可阅读的文本和来源；
            ``records`` 在每个 chunk 旁附上对应向量，供向量库存储。
        """
        # 建库主链：
        # app.main.lifespan -> container.build_retrieval -> ingest_knowledge
        # -> KnowledgeIngestor.load -> parse_path -> 切块与稳定 ID
        # -> dedupe_chunks -> embed -> build_records -> 向量库 upsert。
        manifest = load_manifest(self._knowledge_dir)
        entries = (
            manifest.checked_files(self._knowledge_dir)
            if manifest
            else [(path, None, None) for path in list_knowledge_files(self._knowledge_dir)]
        )
        chunks: list[RetrievedChunk] = []
        for path, document, source in entries:
            # path 是一份知识文件；category、document_id 和 title 是该文件的来源信息。
            category = (
                document.category or DocumentCategory.PRODUCT
                if document
                else category_for_stem(path.stem)
            )
            document_id = document.id if document else document_id_from_path(path)
            title = document.title if document else path.stem
            # parse_path 将文件正文切成多个 RetrievedChunk；放到线程中避免阻塞事件循环。
            file_chunks = await asyncio.to_thread(
                parse_path,
                path,
                document_id=document_id,
                title=title,
                category=category,
                settings=self._settings,
                policy_version=manifest.version if manifest else "v1",
            )
            if manifest and document and source:
                for chunk in file_chunks:
                    chunk.metadata.update(manifest.metadata(document, source))
                    if self._settings.retrieval_context_enabled:
                        chunk.metadata["retrieval_context"] = context_header(chunk)
            chunks.extend(file_chunks)
        # 同一正文可能来自多个文件或重叠窗口；先去重，避免为重复正文重复生成向量。
        chunks = dedupe_chunks(chunks)
        if not chunks:
            return [], []
        # chunk.content 是每块的正文；embed 按输入顺序返回一块对应一个向量。
        embeddings = await self._embedder.embed([retrieval_text(chunk) for chunk in chunks])
        # build_records 依赖位置一一对应；长度不一致会报错，防止正文和向量错配。
        records = build_records(chunks, embeddings)
        return chunks, records


async def ingest_to_memory(
    knowledge_dir: str,
    embedder: EmbeddingProvider,
    settings: Settings | None = None,
) -> tuple[BM25Retriever, InMemoryVectorStore, list[RetrievedChunk]]:
    """建立仅使用内存的 BM25 索引和向量索引，主要用于测试和轻量运行。"""

    # 测试和评测入口：复用 KnowledgeIngestor.load()，但不连接远端 Qdrant。
    # 实例化不是立刻读取文件，只是把目录、编码器和配置交给 ingestor 保存。
    ingestor = KnowledgeIngestor(knowledge_dir, embedder, settings=settings)
    # 真正的文件读取和向量生成发生在 load()；得到文本块及其向量记录。
    chunks, records = await ingestor.load()
    # 同一批文本块建 BM25 关键词索引；向量记录写入内存库。
    # BM25 索引只存在于当前进程，启动时重建；该函数不连接 Qdrant。
    bm25 = BM25Retriever(chunks)
    store = InMemoryVectorStore()
    store.upsert(records)
    return bm25, store, chunks


async def ingest_knowledge(
    knowledge_dir: str,
    embedder: EmbeddingProvider,
    *,
    settings: Settings | None = None,
    qdrant_url: str = "",
    qdrant_collection: str = "cs_knowledge",
    embedding_dim: int = 512,
) -> tuple[BM25Retriever, InMemoryVectorStore | QdrantVectorStore, list[RetrievedChunk]]:
    """读取知识文件，同时建立 BM25 和向量索引。

    Args:
        knowledge_dir: 要扫描的知识目录，通常来自 ``settings.knowledge_dir``。
        embedder: 已创建的文本编码器，负责将 ``chunk.content`` 转成向量。
        settings: 解析知识文件所用的配置；为 ``None`` 时读取默认配置。
        qdrant_url: Qdrant 地址；空字符串表示直接使用内存向量库。
        qdrant_collection: Qdrant 中保存这些知识向量的集合名称。
        embedding_dim: 向量维度，用于创建 Qdrant collection。

    Returns:
        ``(bm25, store, chunks)``：关键词检索器、已写入记录的向量库、全部文本块。
    """
    logger = logging.getLogger(__name__)
    # 正式建库入口：解析、切块、编码都走同一条 load() 链，再分别填充 BM25 与向量库。
    # resolved 一定是 Settings 对象：优先使用调用方传入的 settings，否则读取默认配置。
    resolved = settings or get_settings()
    # 创建知识预处理器。这里仅把三个参数保存到对象中，还没有读取文件。
    # 等价关系：
    #   self._knowledge_dir = Path(knowledge_dir)
    #   self._embedder = embedder
    #   self._settings = resolved
    ingestor = KnowledgeIngestor(knowledge_dir, embedder, settings=resolved)
    # 调用 load() 后才开始：文件 -> chunks -> embeddings -> VectorRecord。
    chunks, records = await ingestor.load()
    # BM25 直接使用 chunks 中的文字建立关键词索引，不使用 embeddings。
    # 它与向量库并行服务查询，但索引本身不持久化，每次启动都会从 chunks 重建。
    bm25 = BM25Retriever(chunks)
    if qdrant_url:
        # 配置了 Qdrant 时，先尝试把记录写到远端向量库。
        store = QdrantVectorStore(qdrant_url, qdrant_collection, embedding_dim)
        try:
            # Qdrant 的 point id 由 QdrantVectorStore.upsert -> stable_point_id 生成；
            # 相同 chunk_id 重复入库会覆盖原点，而不是新增重复点。
            # 确保远端集合存在，再写入 VectorRecord 中的向量和文本元数据。
            await asyncio.to_thread(store.ensure_collection)
            await asyncio.to_thread(store.upsert, records)
            # 此处返回的 store 已经装入知识记录，之后可直接用于查询。
            return bm25, store, chunks
        except Exception:
            # Qdrant 不可用时降级到内存库，保证服务仍能启动并保留向量召回能力。
            logger.warning("qdrant_ingest_failed_using_memory")
    # 未配置 Qdrant 或写入失败时，使用进程内向量库。
    memory = InMemoryVectorStore()
    memory.upsert(records)
    # 返回的三个对象分别供关键词检索、向量检索和其他需要原始文本块的模块使用。
    return bm25, memory, chunks
