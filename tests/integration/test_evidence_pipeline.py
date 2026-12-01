"""Verify scope parity, contextual indexing and the bounded model evidence view."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from qdrant_client import QdrantClient

from app.agents.nodes.faithfulness import faithfulness_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker, FaithfulnessResult
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.fake import FakeLLMProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cleaning import dedupe_chunks
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.scope import RetrievalScope
from app.retrieval.vector import InMemoryVectorStore, QdrantVectorStore, VectorRecord
from app.schemas.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[2] / "corpora/headphones_commerce_v1"


def passage(name, os):
    return RetrievedChunk(
        chunk_id=name,
        document_id=name,
        title=name,
        content="选择蓝牙设置中的耳机。",
        score=1,
        metadata={
            "corpus_id": "test",
            "product_model": "WH-CH720N",
            "device_os": os,
            "connection_type": "bluetooth",
            "symptom": "*",
            "document_type": "product_guide",
            "review_status": "verified",
        },
    )


def test_general_scope_is_applied_before_top_k_in_all_three_stores():
    wrong, right = passage("windows", "Windows 11"), passage("iphone", "iOS")
    scope = RetrievalScope.for_query("iPhone 蓝牙配对")
    assert (
        BM25Retriever([wrong, right]).search("蓝牙设置", top_k=1, scope=scope)[0].chunk_id
        == "iphone"
    )
    records = [VectorRecord(wrong, [1, 0]), VectorRecord(right, [0.3, 0.7])]
    client = QdrantClient(":memory:")
    remote = QdrantVectorStore("unused", "evidence-test", 2)
    remote._client = client
    local = InMemoryVectorStore()
    try:
        for store in [local, remote]:
            store.upsert(records)
            assert store.search([1.0, 0.0], top_k=1, scope=scope)[0].chunk_id == "iphone"
            assert (
                store.search([1.0, 0.0], top_k=1, scope=RetrievalScope.for_query("WH-1000XM5"))
                == []
            )
    finally:
        client.close()


def test_identical_text_cannot_delete_different_applicability_or_source():
    a, b = passage("windows", "Windows 11"), passage("iphone", "iOS")
    assert len(dedupe_chunks([a, b, a.model_copy()])) == 2


async def test_embedding_inputs_include_parent_context_and_raw_passages_stay_unchanged():
    class Recorder(HashEmbeddingProvider):
        texts = []

        async def embed(self, texts):
            self.texts = list(texts)
            return await super().embed(texts)

    embedder = Recorder(64)
    _, _, chunks = await ingest_to_memory(
        str(ROOT),
        embedder,
        Settings(
            _env_file=None,
            app_env="testing",
            unstructured_enabled=False,
            retrieval_context_enabled=True,
        ),
    )
    i = next(i for i, c in enumerate(chunks) if c.chunk_id == "wh_ch720n_pairing_iphone_guide_01")
    assert "iOS" in embedder.texts[i] and "iPhone" in embedder.texts[i]
    assert chunks[i].content in embedder.texts[i]
    assert not chunks[i].content.startswith("文档：")
    _, _, plain = await ingest_to_memory(
        str(ROOT),
        HashEmbeddingProvider(64),
        Settings(
            _env_file=None,
            app_env="testing",
            unstructured_enabled=False,
            retrieval_context_enabled=False,
        ),
    )
    assert [(c.chunk_id, c.content) for c in chunks] == [(c.chunk_id, c.content) for c in plain]


async def test_checker_and_correction_never_use_a_hidden_tail_passage():
    chunks = [passage(f"c{i}", "iOS") for i in range(9)]
    chunks[-1].content = "HIDDEN_TAIL"
    llm = FakeLLMProvider({"": '{"answer":"corrected","citation_chunk_ids":["c0","c8"]}'})
    checker = SimpleNamespace(
        check=AsyncMock(
            side_effect=[
                FaithfulnessResult(supported=False, rationale="unsupported"),
                FaithfulnessResult(supported=True),
            ]
        )
    )
    result = await faithfulness_node(
        {
            "user_query": "q",
            "strategy": RetrievalStrategy.SINGLE,
            "final_answer": "bad answer",
            "retrieved_chunks": chunks,
        },
        checker,
        llm,
    )
    assert [c.chunk_id for c in result["citations"]] == ["c0"]
    assert all(len(call.kwargs["chunks"]) == 6 for call in checker.check.await_args_list)
    assert "HIDDEN_TAIL" not in str(llm.calls)
    judge = FakeLLMProvider({"": '{"supported":true}'})
    await FaithfulnessChecker(judge).check(
        query="q", answer="a", chunks=chunks, tool_results_text=""
    )
    assert "HIDDEN_TAIL" not in str(judge.calls)


async def test_empty_knowledge_tool_result_is_not_treated_as_supported(monkeypatch):
    from app.agents.nodes.planner import Planner
    from app.core.enums import QueryComplexity
    from app.retrieval.adaptive import AdaptiveRouter
    from app.schemas.agent import AgentPlan, ComplexityResult, PlanStep
    from app.schemas.chat import ChatRequest
    from app.services.container import build_container

    query = "WH-1000XM5 的规格参数"
    monkeypatch.setattr(
        AdaptiveRouter,
        "route",
        AsyncMock(
            return_value=ComplexityResult(
                complexity=QueryComplexity.TOOL_REQUIRED,
                strategy=RetrievalStrategy.AGENT,
                confidence=1,
            )
        ),
    )
    monkeypatch.setattr(
        Planner,
        "create_plan",
        AsyncMock(
            return_value=AgentPlan(
                steps=[
                    PlanStep(
                        step_id=1,
                        goal="knowledge",
                        tool_name="search_knowledge",
                        arguments={"query": query},
                    )
                ]
            )
        ),
    )
    settings = Settings(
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
        mcp_enabled=False,
    )
    container = await build_container(settings)
    try:
        response = await container.chat_service.chat(
            ChatRequest(message=query, session_id="empty-evidence", user_id="alice"),
            trace_id="empty-evidence",
        )
        assert response.refused and response.citations == []
        assert response.pending_action is None
    finally:
        await container.aclose()
