"""Vector stores and dense retrieval over embedded chunks."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from dataclasses import dataclass

from app.core.enums import DocumentCategory
from app.core.exceptions import RetrievalError
from app.observability.performance import measured
from app.providers.base import EmbeddingProvider
from app.retrieval.scope import RetrievalScope, tags
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


def cosine(a: list[float], b: list[float]) -> float:
    """计算点积；输入已归一化时，结果才等于余弦相似度。"""
    # 本函数不除以模长，也不自动归一化。BGE/hash 路径会输出单位向量；
    # OpenAI-compatible 路径未归一化，因此内存库下只能算点积，不能保证是真余弦。
    return sum(x * y for x, y in zip(a, b, strict=False))


def stable_point_id(chunk_id: str) -> str:
    """Qdrant point IDs must be UUID/int. Derive from chunk_id so re-ingest is stable."""
    # MD5 这里只用于把字符串稳定地映射成 128 位值，不承担安全哈希职责。
    # 同一 chunk_id 总会得到同一 UUID，因此 Qdrant upsert 会覆盖原 point。
    return str(uuid.UUID(hashlib.md5(chunk_id.encode(), usedforsecurity=False).hexdigest()))


@dataclass
class VectorRecord:
    """一条索引记录：保留可返回的文本块及用于相似度计算的向量。"""

    # chunk 提供正文和引用元数据；embedding 只参与相似度计算。
    chunk: RetrievedChunk
    embedding: list[float]


class InMemoryVectorStore:
    """保存在当前 Python 进程中的向量库，用于测试或 Qdrant 不可用时。"""

    # 没有 ANN 索引；search() 每次都遍历全部记录，适合本项目的小规模知识库。

    def __init__(self) -> None:
        # 建库链的 upsert() 向这里写入 VectorRecord；查询链的 search() 再读取。
        self._records: list[VectorRecord] = []

    def upsert(self, records: list[VectorRecord]) -> None:
        """新增记录；若 chunk_id 已存在，则用新内容覆盖旧记录。"""
        # 内存库直接用业务 chunk_id 判重，和 Qdrant 的派生 point id 目标一致：
        # 重复入库同一块时更新旧记录，而不是不断追加重复向量。
        # 以 chunk_id 为键：已有记录被替换，新记录追加到库中。
        existing = {record.chunk.chunk_id: index for index, record in enumerate(self._records)}
        for record in records:
            if record.chunk.chunk_id in existing:
                self._records[existing[record.chunk.chunk_id]] = record
            else:
                self._records.append(record)

    def search(
        self, query_vector: list[float], *, top_k: int, scope: RetrievalScope | None = None
    ) -> list[RetrievedChunk]:
        """比较问题向量和全部知识向量，返回得分最高的文本块。"""
        # 暴力扫描所有 (chunk, vector)，复杂度为 O(N)；39 篇文档规模下足够简单可控。
        # 建库时保存的每条记录都与本次问题向量比较，得到 (分数, 记录)。
        scored: list[tuple[float, VectorRecord]] = [
            (cosine(query_vector, record.embedding), record)
            for record in self._records
            if scope is None or scope.accepts(record.chunk)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedChunk] = []
        for rank, (score, record) in enumerate(scored[:top_k], start=1):
            # 返回文本块及来源，而不是向量；复制后填分数，不修改库中的原记录。
            chunk = record.chunk.model_copy(deep=True)
            chunk.score = float(score)
            chunk.rank = rank
            chunk.source = "vector"
            results.append(chunk)
        return results

    def ping(self) -> bool:
        return True


class QdrantVectorStore:
    """远端 Qdrant 实现：由 Qdrant 建立索引并执行相似度搜索。"""

    def __init__(self, url: str, collection: str, dim: int) -> None:
        self._url = url
        self._collection = collection
        self._dim = dim
        self._client = None

    def _ensure_client(self):
        # QdrantClient 是同步客户端；第一次使用时才创建连接对象。
        # 5 秒超时同时限制网络等待；所有同步调用都必须经 asyncio.to_thread 执行。
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self._url, timeout=5.0)
        return self._client

    def ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        client = self._ensure_client()
        names = [item.name for item in client.get_collections().collections]
        # 只检查集合是否存在，不校验已有集合的维度和距离参数是否匹配。
        if self._collection not in names:
            client.create_collection(
                collection_name=self._collection,
                # 距离度量必须与内存库的“归一化点积”语义一致，因此使用 COSINE。
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    def upsert(self, records: list[VectorRecord]) -> None:
        from qdrant_client.models import PointStruct

        client = self._ensure_client()
        # 集合需先存在；已存在时 ensure_collection 不会重复创建。
        self.ensure_collection()
        points = [
            PointStruct(
                # Qdrant 只接受 UUID 或整数，这里把 chunk_id 确定性映射为 UUID。
                id=stable_point_id(record.chunk.chunk_id),
                vector=record.embedding,
                # payload 同时保存业务 chunk_id，便于检索结果还原引用字段。
                # Preserve provenance and applicability across the remote round trip.
                payload={
                    "chunk_id": record.chunk.chunk_id,
                    "document_id": record.chunk.document_id,
                    "title": record.chunk.title,
                    "content": record.chunk.content,
                    "section": record.chunk.section,
                    "chunk_index": record.chunk.chunk_index,
                    "policy_version": record.chunk.policy_version,
                    "source": record.chunk.metadata.get("source", "knowledge"),
                    "category": record.chunk.category.value,
                    "metadata": dict(record.chunk.metadata),
                    "applicability": {
                        field: tags(record.chunk.metadata.get(field, "*"))
                        for field in ("device_os", "connection_type", "symptom")
                    },
                },
            )
            for record in records
        ]
        if points:
            client.upsert(collection_name=self._collection, points=points)

    def ping(self) -> bool:
        # 只探测能否读取集合列表；网络或权限异常时返回 False，由上层降级处理。
        try:
            self._ensure_client().get_collections()
            return True
        except Exception:
            return False

    def search(
        self, query_vector: list[float], *, top_k: int, scope: RetrievalScope | None = None
    ) -> list[RetrievedChunk]:
        # 查询链：VectorRetriever.search -> store.search -> 用 payload 重建 RetrievedChunk。
        try:
            client = self._ensure_client()
            # Qdrant 按集合的 COSINE 配置返回相似度最高的 top_k 个 point。
            filters = {"query_filter": scope.qdrant_filter()} if scope is not None else {}
            hits = client.search(
                collection_name=self._collection,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
                **filters,
            )
        except Exception as exc:
            # 超时、连接失败和 Qdrant 业务错误都统一转成 RetrievalError；
            # HybridRetriever 捕获后仍可返回 BM25 结果。
            raise RetrievalError("qdrant search failed") from exc
        results: list[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            raw_metadata = payload.get("metadata") or {}
            metadata = (
                {str(k): str(v) for k, v in raw_metadata.items()}
                if isinstance(raw_metadata, dict)
                else {}
            )
            metadata.setdefault("source", str(payload.get("source", "qdrant")))
            try:
                category = DocumentCategory(payload.get("category", "faq"))
            except ValueError:
                category = DocumentCategory.FAQ
            results.append(
                RetrievedChunk(
                    # 兼容旧 payload；新数据完整保留 category 与来源 metadata。
                    # 优先返回 payload 中的业务 chunk_id；旧数据缺失时退回 point id。
                    chunk_id=str(payload.get("chunk_id", hit.id)),
                    document_id=str(payload.get("document_id", "")),
                    title=str(payload.get("title", "")),
                    content=str(payload.get("content", "")),
                    score=float(hit.score),
                    rank=rank,
                    source="vector",
                    section=payload.get("section"),
                    chunk_index=int(payload.get("chunk_index") or 0),
                    policy_version=str(payload.get("policy_version") or "v1"),
                    metadata=metadata,
                    category=category,
                )
            )
        return [chunk for chunk in results if scope is None or scope.accepts(chunk)]


class VectorRetriever:
    """将用户问题编码，再用问题向量查询已建立的知识索引。"""

    def __init__(
        self, store: InMemoryVectorStore | QdrantVectorStore, embedder: EmbeddingProvider
    ) -> None:
        # store 已由 ingest_knowledge 写入知识记录；search() 将在这里查询它。
        self.store = store
        # 必须复用建库时的编码器，让问题向量与知识向量处于同一向量空间。
        self.embedder = embedder

    @measured("vector_search")
    async def search(
        self, query: str, *, top_k: int, scope: RetrievalScope | None = None
    ) -> list[RetrievedChunk]:
        """编码一条用户问题，并从已建立的向量索引中返回前 top_k 个文本块。"""
        # 查询侧与建库侧必须复用同一个 embedder，模型或配置变化都会破坏向量空间一致性。
        # embed 接收文本列表；单个问题也用 [query]，结果向量取 vectors[0]。
        vectors = await self.embedder.embed([query])
        if not vectors:
            return []
        # Qdrant client is sync; do not block the event loop.
        # 查询沿用建库时的 store 和 embedder；top_k 控制返回的文本块数量。
        # 同步的 QdrantClient.search 放到线程池，避免阻塞 FastAPI 事件循环。
        if scope is not None:
            return await asyncio.to_thread(self.store.search, vectors[0], top_k=top_k, scope=scope)
        return await asyncio.to_thread(self.store.search, vectors[0], top_k=top_k)

    async def ping(self) -> bool:
        return await asyncio.to_thread(self.store.ping)


def build_records(
    chunks: list[RetrievedChunk],
    embeddings: list[list[float]],
) -> list[VectorRecord]:
    """按列表顺序把每个文本块与其向量配成一条索引记录。

    例如 ``chunks[0]`` 必须对应 ``embeddings[0]``；长度不同表示编码结果不完整，
    因此直接报错，避免把某段正文绑到另一段正文的向量上。
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunk / embedding length mismatch")
    return [
        VectorRecord(chunk=chunk, embedding=embedding)
        for chunk, embedding in zip(chunks, embeddings, strict=False)
    ]
