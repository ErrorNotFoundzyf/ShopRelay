"""Exercise approved shop knowledge, provenance and online topic changes."""

import json
import shutil
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.reranker import LexicalRerankProvider
from app.retrieval.corpus import CorpusManifest, load_manifest
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.scope import RetrievalScope
from app.schemas.chat import ChatRequest
from app.services.container import build_container
from eval.retrieval_benchmark import compare, load_inputs

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpora/headphones_commerce_v1"
REGISTRY = ROOT / "eval/dataset/headphones_commerce_v1/benchmark_manifest.json"


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        database_url="sqlite+aiosqlite:///:memory:",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        deepseek_api_key="",
        embedding_api_key="",
        redis_url="",
        qdrant_url="",
    )


def test_new_corpus_has_explicit_issuers_and_old_benchmark_stays_pinned():
    manifest = load_manifest(CORPUS)
    assert len(manifest.checked_files(CORPUS)) == 40
    assert {s.issuer for s in manifest.sources} == {"official", "simulated_store", "project"}
    for source in manifest.sources:
        if source.issuer == "official":
            assert str(source.url).startswith("https://helpguide.sony.net/mdr/2966/")
        else:
            assert source.url is None and source.file and source.sha256
    _, original, pinned = load_inputs()
    assert len(original) == 12 and pinned["corpus_version"] == "2026-11-01.v1"
    _, commerce, _ = load_inputs(REGISTRY)
    assert len(commerce) == 36
    assert sum(bool(c.required_evidence_sets) for c in commerce) == 6


@pytest.mark.parametrize("change", ["tamper_source", "outside", "issuer", "category", "fake_url"])
def test_policy_provenance_errors_abort_before_embedding(tmp_path, change):
    copied = tmp_path / "corpus"
    shutil.copytree(CORPUS, copied)
    data = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    source = next(s for s in data["sources"] if s["id"] == "STORE01")
    document = next(d for d in data["documents"] if d["document_type"] == "store_policy")
    if change == "tamper_source":
        (copied / source["file"]).write_text("unapproved promise", encoding="utf-8")
    elif change == "outside":
        source["file"] = "../outside.md"
    elif change == "issuer":
        document["source_id"] = "S02"
    elif change == "category":
        document.pop("category")
    else:
        source["url"] = "https://example.com/invented-store-policy"
        source.pop("file")
    with pytest.raises(ValueError):
        CorpusManifest.model_validate(data).checked_files(copied)


async def test_categories_sources_and_fault_scope_survive_ingestion(settings):
    _, _, chunks = await ingest_to_memory(str(CORPUS), HashEmbeddingProvider(64), settings)
    categories = {c.category for c in chunks}
    assert {
        DocumentCategory.RETURN_POLICY,
        DocumentCategory.WARRANTY,
        DocumentCategory.SHIPPING,
        DocumentCategory.COUPON,
        DocumentCategory.PAYMENT,
        DocumentCategory.ACCOUNT,
    } <= categories
    shop = [c for c in chunks if c.metadata["issuer"] == "simulated_store"]
    assert shop and all(
        c.metadata.get("source_file") and not c.metadata.get("source_url") for c in shop
    )
    scope = RetrievalScope("WH-CH720N", "Windows 11", "bluetooth", "no_audio")
    accepted = [c for c in chunks if scope.accepts(c)]
    assert {c.metadata["step_code"] for c in accepted} == {
        "select_audio_output",
        "adjust_volume",
        "re_pair",
    }
    assert all(c.metadata["issuer"] == "official" for c in accepted)


async def test_commerce_smoke_scores_completeness_on_annotated_cases_only():
    report = await compare(
        HashEmbeddingProvider(64), LexicalRerankProvider(), registry_path=REGISTRY
    )
    assert report["n"] == 36
    for result in report["variants"].values():
        assert result["ranked_n"] == 34 and result["negative_n"] == 2
        assert result["complete_evidence_n"] == 6
        assert result["empty_accuracy"] == 1
        assert result["scope_violations"] == 0


@pytest.mark.parametrize("force_agent", [False, True])
async def test_coupon_uses_citable_knowledge_not_old_fixed_tool(settings, monkeypatch, force_agent):
    if force_agent:
        from unittest.mock import AsyncMock

        from app.core.enums import QueryComplexity, RetrievalStrategy
        from app.retrieval.adaptive import AdaptiveRouter
        from app.schemas.agent import ComplexityResult

        monkeypatch.setattr(
            AdaptiveRouter,
            "route",
            AsyncMock(
                return_value=ComplexityResult(
                    complexity=QueryComplexity.TOOL_REQUIRED,
                    strategy=RetrievalStrategy.AGENT,
                    confidence=1,
                    rationale="exercise tool evidence integration",
                )
            ),
        )
    container = await build_container(settings)
    try:
        registry = container.chat_service.registry
        assert not {"get_coupon", "get_warranty", "mcp_store_hours", "mcp_warehouse_cutoff"} & set(
            registry.names()
        )
        answer = await container.chat_service.chat(
            ChatRequest(message="DEMO20 优惠券规则是什么", session_id="coupon", user_id="alice"),
            trace_id="commerce-coupon",
        )
        assert not answer.refused
        if force_agent:
            assert answer.strategy == "agent"
        assert answer.citations
        assert any(c.document_id == "wh_ch720n_coupon_demo20" for c in answer.citations)
        assert "NEW10" not in answer.answer and "SHIP0" not in answer.answer
        assert all(c.source_url is None for c in answer.citations)
    finally:
        await container.aclose()


async def test_opened_return_question_retrieves_policy_without_starting_application(settings):
    container = await build_container(settings)
    try:
        answer = await container.chat_service.chat(
            ChatRequest(message="拆封后还能申请退货吗", session_id="opened", user_id="alice"),
            trace_id="commerce-opened",
        )
        assert answer.citations and not answer.pending_action
        # This hash-backed gate checks provenance and absence of an intake side
        # effect; real-model ranking is scored separately by the benchmark.
        assert all(c.source_url is None for c in answer.citations)
        assert all(c.corpus_version == "2026-11-02.commerce-v1" for c in answer.citations)
        assert "请提供本人" not in answer.answer
    finally:
        await container.aclose()


async def test_shop_topic_suspends_fault_scope_and_original_fault_can_resume(settings):
    container = await build_container(settings)
    try:

        async def turn(text):
            return await container.chat_service.chat(
                ChatRequest(message=text, session_id="topic", user_id="alice"),
                trace_id="commerce-topic",
            )

        fault = await turn("WH-CH720N 蓝牙连接 Windows 11 没声音")
        assert fault.task and fault.citations
        policy = await turn("WH-CH720N 退回运费由谁承担")
        assert policy.citations
        assert any(c.document_id == "wh_ch720n_return_shipping" for c in policy.citations)
        assert policy.task.device_os == "Windows 11"
        continued = await turn("刚才说错了，耳机连接的是 Mac")
        assert continued.task.device_os == "macOS"
        assert continued.task.symptom == "no_audio"
    finally:
        await container.aclose()
