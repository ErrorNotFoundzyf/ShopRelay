"""The versioned factual corpus is isolated, applicable and traceable."""

import json
import shutil
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.providers.embeddings import HashEmbeddingProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.corpus import CorpusManifest, load_manifest
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import KnowledgeIngestor, ingest_to_memory
from app.retrieval.scope import RetrievalScope
from app.retrieval.vector import (
    InMemoryVectorStore,
    QdrantVectorStore,
    VectorRecord,
    VectorRetriever,
)
from app.schemas.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[2] / "corpora" / "headphones_v1"


async def test_headphone_runtime_missing_manifest_fails_without_scanning(monkeypatch):
    from app.services.container import build_retrieval

    monkeypatch.setattr("app.retrieval.corpus.load_manifest", lambda root: None)
    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        local_embedding_enabled=False,
        embedding_api_key="",
    )
    with pytest.raises(ValueError, match="requires its checked corpus manifest"):
        await build_retrieval(settings, None)


async def test_actual_corpus_in_full_graph_avoids_reported_steps_and_stops_when_exhausted():
    from app.schemas.chat import ChatRequest
    from app.services.container import build_container

    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        database_url="sqlite+aiosqlite:///:memory:",
        deepseek_api_key="",
        embedding_api_key="",
        redis_url="",
        qdrant_url="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
    )
    container = await build_container(settings)
    try:

        async def turn(message):
            return await container.chat_service.chat(
                ChatRequest(message=message, session_id="actual-corpus", user_id="alice"),
                trace_id="actual-corpus",
            )

        initial = await turn("WH-CH720N 蓝牙连接 Windows 11 没声音")
        assert not initial.refused and initial.citations
        assert initial.task.device_os == "Windows 11"
        assert all(
            c.source_url.startswith("https://helpguide.sony.net/") for c in initial.citations
        )
        assert all(c.corpus_version == "2026-11-02.commerce-v1" for c in initial.citations)
        tried = await turn("重新配对已经试过了")
        assert not tried.refused and tried.citations
        assert all(c.document_id != "wh_ch720n_no_audio_repair" for c in tried.citations)
        exhausted = await turn("已经选择输出设备，已经调高音量，还是不行")
        assert exhausted.refused and not exhausted.citations
        assert "资料不足" in exhausted.answer
        assert {s.code for s in exhausted.task.attempted_steps} == {
            "re_pair",
            "select_audio_output",
            "adjust_volume",
        }
    finally:
        await container.aclose()


def checked_chunk(name="valid", **meta):
    return RetrievedChunk(
        chunk_id=name,
        document_id=name,
        title=name,
        content="蓝牙无声 音频输出",
        score=1,
        category=DocumentCategory.PRODUCT,
        metadata={
            "product_model": "WH-CH720N",
            "review_status": "verified",
            "document_type": "troubleshooting_step",
            "device_os": "Windows 11",
            "connection_type": "bluetooth",
            "symptom": "no_audio",
            "step_code": "select_audio_output",
            "source_url": "https://helpguide.sony.net/",
            "corpus_version": "v1",
            **meta,
        },
    )


def test_manifest_sources_and_files_are_checked():
    manifest = load_manifest(ROOT)
    assert len(manifest.checked_files(ROOT)) == 13
    assert len(manifest.sources) == 8
    assert next(s for s in manifest.sources if s.id == "S02").title == "没有声音"
    assert all(str(s.url).startswith("https://helpguide.sony.net/") for s in manifest.sources)


@pytest.mark.parametrize("change", ["hash", "outside", "source", "duplicate_id", "duplicate_file"])
def test_invalid_manifest_fails_before_ingestion(tmp_path, change):
    copied = tmp_path / "corpus"
    shutil.copytree(ROOT, copied)
    data = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    if change == "hash":
        (copied / data["documents"][0]["file"]).write_text("tampered", encoding="utf-8")
    elif change == "outside":
        data["documents"][0]["file"] = "../outside.md"
    elif change == "source":
        data["documents"][0]["source_id"] = "unknown"
    elif change == "duplicate_id":
        data["documents"][1]["id"] = data["documents"][0]["id"]
    else:
        data["documents"][1]["file"] = data["documents"][0]["file"]
    with pytest.raises(ValueError):
        CorpusManifest.model_validate(data).checked_files(copied)


async def test_manifest_excludes_unlisted_documents_and_ids_survive_copy(tmp_path):
    copied = tmp_path / "corpus"
    shutil.copytree(ROOT, copied)
    (copied / "unlisted.md").write_text("# 旧政策\n不得入库", encoding="utf-8")
    settings = Settings(_env_file=None, app_env="testing")
    embedder = HashEmbeddingProvider(dim=16)
    chunks, _ = await KnowledgeIngestor(str(ROOT), embedder, settings).load()
    copied_chunks, _ = await KnowledgeIngestor(str(copied), embedder, settings).load()
    assert len(chunks) == 13
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in copied_chunks]
    assert all(
        "旧政策" not in c.content and c.metadata["corpus_id"] == "headphones_v1"
        for c in copied_chunks
    )
    assert all(c.metadata["source_url"].startswith("https://") for c in chunks)


def test_scope_precedes_top_k_for_both_local_backends():
    wrong = checked_chunk("wrong", product_model="WH-1000XM5")
    wrong.content = "蓝牙无声 音频输出 " * 20
    valid = checked_chunk()
    bm25 = BM25Retriever([wrong, valid])
    scope = RetrievalScope("WH-CH720N", "Windows 11", "bluetooth", "no_audio")
    assert [c.chunk_id for c in bm25.search("蓝牙无声", top_k=1, scope=scope)] == ["valid"]
    store = InMemoryVectorStore()
    store.upsert([VectorRecord(wrong, [1, 0]), VectorRecord(valid, [0.1, 0.9])])
    assert store.search([1, 0], top_k=1)[0].chunk_id == "wrong"
    assert store.search([1, 0], top_k=1, scope=scope)[0].chunk_id == "valid"


def test_qdrant_local_preserves_metadata_and_server_filters():
    client = QdrantClient(location=":memory:")
    store = QdrantVectorStore("unused", "corpus_test", 2)
    store._client = client
    valid = checked_chunk()
    other = checked_chunk("other", device_os="macOS")
    tried = checked_chunk("tried", step_code="re_pair")
    store.upsert(
        [VectorRecord(valid, [0.5, 0.5]), VectorRecord(other, [1, 0]), VectorRecord(tried, [1, 0])]
    )
    scope = RetrievalScope("WH-CH720N", "Windows 11", "bluetooth", "no_audio", ("re_pair",))
    hits = store.search([1.0, 0.0], top_k=1, scope=scope)
    assert len(hits) == 1 and hits[0].chunk_id == "valid"
    assert all(hits[0].metadata[k] == v for k, v in valid.metadata.items())
    assert hits[0].category == DocumentCategory.PRODUCT
    client.close()


async def test_scoped_cache_does_not_reuse_tried_step_or_old_corpus():
    chunks = [checked_chunk(), checked_chunk("volume", step_code="adjust_volume")]
    store = InMemoryVectorStore()
    store.upsert([VectorRecord(c, [1, 0]) for c in chunks])
    cache = MemoryRetrievalCache(ttl_seconds=60)
    embedder = HashEmbeddingProvider(dim=2)
    retriever = HybridRetriever(
        BM25Retriever(chunks),
        VectorRetriever(store, embedder),
        rrf_k=60,
        cache=cache,
        cache_namespace="corpus-v1",
    )
    first = await retriever.retrieve("无声", top_k=1, scope=RetrievalScope("WH-CH720N"))
    assert first[0].chunk_id == "valid"
    second = await retriever.retrieve(
        "无声", top_k=1, scope=RetrievalScope("WH-CH720N", excluded_steps=("select_audio_output",))
    )
    assert second[0].chunk_id == "volume"
    updated = checked_chunk("updated")
    next_store = InMemoryVectorStore()
    next_store.upsert([VectorRecord(updated, [1, 0])])
    next_retriever = HybridRetriever(
        BM25Retriever([updated]),
        VectorRetriever(next_store, embedder),
        rrf_k=60,
        cache=cache,
        cache_namespace="corpus-v2",
    )
    assert (await next_retriever.retrieve("无声", top_k=1, scope=RetrievalScope("WH-CH720N")))[
        0
    ].chunk_id == "updated"


async def test_real_corpus_never_returns_wrong_os_tried_steps_or_reference_for_task():
    bm25, store, _ = await ingest_to_memory(
        str(ROOT), HashEmbeddingProvider(dim=32), Settings(_env_file=None, app_env="testing")
    )
    retriever = HybridRetriever(
        bm25, VectorRetriever(store, HashEmbeddingProvider(dim=32)), rrf_k=60
    )
    scope = RetrievalScope("WH-CH720N", "Windows 11", "bluetooth", "no_audio", ("re_pair",))
    hits = await retriever.retrieve("重新配对已经试过，电脑仍然没声音", top_k=10, scope=scope)
    assert {c.metadata["step_code"] for c in hits} == {"select_audio_output", "adjust_volume"}
    assert all(c.metadata["document_type"] == "troubleshooting_step" for c in hits)
    exhausted = RetrievalScope(
        "WH-CH720N",
        "Windows 11",
        "bluetooth",
        "no_audio",
        ("re_pair", "select_audio_output", "adjust_volume"),
    )
    assert await retriever.retrieve("还是没声音", top_k=3, scope=exhausted) == []


def test_profile_selection_is_explicit_and_isolated():
    assert Settings(_env_file=None, knowledge_profile="headphones_v1").active_knowledge_dir == str(
        ROOT.parent / "headphones_commerce_v1"
    )
    assert (
        Settings(
            _env_file=None, knowledge_profile="legacy", knowledge_dir="custom-legacy"
        ).active_knowledge_dir
        == "custom-legacy"
    )
