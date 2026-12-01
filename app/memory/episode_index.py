"""Find private episode candidates using an isolated, rebuildable Qdrant index."""

import asyncio
import hashlib
import logging
import uuid

from qdrant_client import QdrantClient, models

from app.providers.base import EmbeddingProvider
from app.schemas.memory import MemoryEpisode

logger = logging.getLogger(__name__)


class EpisodeIndex:
    """Index committed SQL projections and return only matching candidate identifiers."""

    def __init__(
        self, url: str, collection: str, embedder: EmbeddingProvider, *, threshold: float = 0.35
    ) -> None:
        self._url = url
        self._collection = collection
        self._embedder = embedder
        self._threshold = threshold
        self._client: QdrantClient | None = None
        self._ready = False
        self._lock = asyncio.Lock()

    def _connect(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self._url, timeout=3)
        if not self._ready:
            try:
                if not self._client.collection_exists(self._collection):
                    self._client.create_collection(
                        collection_name=self._collection,
                        vectors_config=models.VectorParams(
                            size=self._embedder.dim, distance=models.Distance.COSINE
                        ),
                    )
            except Exception:
                if not self._client.collection_exists(self._collection):
                    raise
            self._ready = True
        return self._client

    @staticmethod
    def _point_id(user_id: str, event: MemoryEpisode) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"adaptive-rag:{user_id}:{event.episode_id}"))

    async def recall(
        self, user_id: str, query: str, events: list[MemoryEpisode]
    ) -> list[str] | None:
        """Return ranked IDs or None if the optional semantic index is unavailable.

        This runs on demand on a bounded set of already committed business records,
        including changes made outside chat. No raw event text is stored in Qdrant.
        """
        if not events:
            return []
        points = {self._point_id(user_id, event): event for event in events}
        fingerprints = {
            point_id: hashlib.sha256(event.text.encode()).hexdigest()
            for point_id, event in points.items()
        }
        try:
            async with asyncio.timeout(10):
                async with self._lock:
                    client = await asyncio.to_thread(self._connect)
                existing = await asyncio.to_thread(
                    client.retrieve,
                    self._collection,
                    ids=list(points),
                    with_payload=True,
                )
                current = {
                    str(point.id): (point.payload or {}).get("fingerprint") for point in existing
                }
                missing = [
                    point_id
                    for point_id, digest in fingerprints.items()
                    if current.get(point_id) != digest
                ]
                query_vector, *vectors = await self._embedder.embed(
                    [query, *(points[point_id].text for point_id in missing)]
                )
                if missing:
                    await asyncio.to_thread(
                        client.upsert,
                        self._collection,
                        points=[
                            models.PointStruct(
                                id=point_id,
                                vector=vector,
                                payload={"user_id": user_id, "fingerprint": fingerprints[point_id]},
                            )
                            for point_id, vector in zip(missing, vectors, strict=True)
                        ],
                    )
                hits = await asyncio.to_thread(
                    client.search,
                    self._collection,
                    query_vector=query_vector,
                    query_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="user_id", match=models.MatchValue(value=user_id)
                            ),
                            models.HasIdCondition(has_id=list(points)),
                        ]
                    ),
                    score_threshold=self._threshold,
                    with_payload=False,
                    limit=8,
                )
                return [points[str(hit.id)].episode_id for hit in hits if str(hit.id) in points]
        except Exception:
            logger.warning("episode_index_unavailable")
            return None
