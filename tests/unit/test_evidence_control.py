"""Semantic controls tested independently of model quality or remote services."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.generate import generate_node
from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.core.error_codes import ErrorCode
from app.core.exceptions import LLMProviderError
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.evidence import format_evidence, visible_chunks, visible_tool_results
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.retrieval.self_rag import SelfRAGLoop
from app.retrieval.text import context_header, retrieval_text
from app.schemas.agent import ToolResult
from app.schemas.retrieval import EvidenceAssessment, RetrievedChunk


def chunk(name, *, os="*", model="WH-CH720N", kind="product_guide", score=1):
    return RetrievedChunk(
        chunk_id=name,
        document_id=name,
        title=name,
        content="打开设置，选择目标设备。",
        score=score,
        metadata={
            "product_model": model,
            "device_os": os,
            "connection_type": "*",
            "symptom": "*",
            "review_status": "verified",
            "document_type": kind,
            "issuer": "official",
        },
    )


def loop_for(retrieve, *, grade='{"relevant":true,"sufficient":true}', rewrite=None, **settings):
    async def rank(query, chunks, *, top_n):
        return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_n]

    return SelfRAGLoop(
        SimpleNamespace(retrieve=retrieve),
        SimpleNamespace(rerank=rank),
        SimpleNamespace(rewrite=rewrite or AsyncMock(return_value=[])),
        FakeLLMProvider({"": grade}),
        Settings(_env_file=None, app_env="testing", **settings),
    )


def test_general_scope_accepts_references_and_store_rules_but_not_wrong_system():
    scope = RetrievalScope.for_query("iPhone 怎样连接 WH-CH720N")
    assert scope.device_os == "iOS" and scope.product_model == "WH-CH720N"
    assert scope.accepts(chunk("iphone", os="iOS"))
    assert scope.accepts(chunk("policy", kind="store_policy"))
    assert not scope.accepts(chunk("windows", os="Windows 11"))
    assert not scope.accepts(chunk("other", model="WH-1000XM5"))
    assert not RetrievalScope.for_query("WH-1000XM5 参数").accepts(chunk("wrong_model"))
    assert not RetrievalScope.for_query("AirPods 参数").accepts(chunk("wrong_brand"))


def test_cross_device_or_connection_comparison_does_not_force_one_side():
    scope = RetrievalScope.for_query("iPhone 和 Windows 11 在有线与蓝牙使用时有什么区别")
    assert scope.device_os is None and scope.connection_type is None
    assert scope.accepts(chunk("iphone", os="iOS"))
    assert scope.accepts(chunk("windows", os="Windows 11"))


async def test_context_reaches_lexical_and_rerank_without_rewriting_body():
    windows, iphone, android = (
        chunk("Windows 设置", os="Windows 11"),
        chunk("iPhone 设置", os="iOS"),
        chunk("Android 设置", os="Android"),
    )
    original = iphone.content
    for c in (windows, iphone, android):
        c.metadata["retrieval_context"] = context_header(c)
    assert (
        BM25Retriever([windows, iphone, android]).search("iPhone", top_k=1)[0].chunk_id
        == iphone.chunk_id
    )
    provider = SimpleNamespace(rerank=AsyncMock(return_value=[(0, 1)]))
    await DocumentReranker(provider).rerank("q", [iphone], top_n=1)
    inputs = provider.rerank.call_args.args[1]
    assert "iOS" in inputs[0] and "iPhone" in inputs[0]
    assert iphone.content == original and retrieval_text(iphone).endswith(original)


async def test_scope_survives_rewrite_and_global_ranking_favors_later_evidence():
    weak, strong, wrong = (
        chunk("weak", os="iOS"),
        chunk("strong", os="iOS", score=10),
        chunk("wrong", os="Windows 11", score=100),
    )
    calls = []

    async def retrieve(q, *, top_k, scope):
        calls.append(scope)
        return [weak, wrong] if q == "q" else [strong, wrong]

    count = 0

    async def rewrite(q, *, missing_aspect=""):
        nonlocal count
        count += 1
        return [] if count == 1 else ["new query"]

    loop = loop_for(
        retrieve,
        grade='{"relevant":true,"sufficient":false,"missing_aspect":"details"}',
        rewrite=rewrite,
        max_retrieval_hops=2,
        rerank_top_n=1,
    )
    scope = RetrievalScope.for_query("iPhone")
    out = await loop.retrieve_with_evidence("q", top_k=3, scope=scope)
    assert [c.chunk_id for c in out.chunks] == ["strong"]
    assert calls == [scope, scope]
    assert out.trace["retrieval_calls"] == 2
    assert out.assessment.status == "insufficient"


async def test_no_progress_stops_without_regrading_or_repeating_queries():
    retrieve = AsyncMock(return_value=[chunk("same")])
    loop = loop_for(retrieve, grade='{"relevant":true,"sufficient":false}', max_retrieval_hops=5)
    out = await loop.retrieve_with_evidence("q", top_k=2)
    assert retrieve.await_count == out.trace["grade_calls"] == 1
    assert out.trace["stop_reason"] == "no_new_queries"


@pytest.mark.parametrize(
    ("limit", "expected"),
    [("max_retrieval_queries", "query_budget"), ("max_retrieval_candidates", "candidate_budget")],
)
async def test_explicit_budgets_stop_incomplete_retrieval(limit, expected):
    loop = loop_for(
        AsyncMock(return_value=[chunk("a"), chunk("b")]),
        grade='{"relevant":true,"sufficient":false}',
        **{limit: 1},
    )
    out = await loop.retrieve_with_evidence("q", top_k=3)
    assert out.trace["stop_reason"] == expected
    assert out.assessment.status == "insufficient"


@pytest.mark.parametrize(
    ("grade", "status"),
    [
        ('{"relevant":false,"sufficient":true}', "irrelevant"),
        ('{"relevant":true,"sufficient":true,"conflicting":true}', "conflicting"),
        ("not json", "unavailable"),
    ],
)
async def test_relevance_conflicts_and_parse_failure_do_not_pass_as_sufficient(grade, status):
    out = await loop_for(AsyncMock(return_value=[chunk("a")]), grade=grade).retrieve_with_evidence(
        "q", top_k=2
    )
    assert out.assessment.status == status


async def test_grader_outage_is_unavailable_and_offline_is_unassessed():
    loop = loop_for(AsyncMock(return_value=[chunk("a")]))
    loop._llm = SimpleNamespace(generate=AsyncMock(side_effect=LLMProviderError("down")))
    out = await loop.retrieve_with_evidence("q", top_k=2)
    assert out.assessment.status == "unavailable" and out.trace["retrieval_calls"] == 1
    loop._llm = OfflineLLMProvider()
    assert (await loop.retrieve_with_evidence("q", top_k=2)).assessment.status == "unassessed"


@pytest.mark.parametrize("first_status", ["insufficient", "sufficient"])
async def test_single_hop_checks_omitted_rewrite_evidence_only_when_needed(first_status):
    original = "iPhone 怎么使用这项功能？"
    rewrite = "WH-CH720N 功能条件"
    initial = [chunk("a"), chunk("b"), chunk("c")]
    extra = chunk("relevant")
    excluded = chunk("wrong_device", os="Android")
    fetch = AsyncMock(side_effect=[initial, [initial[0], extra, excluded]])
    rank = AsyncMock(side_effect=[initial, [extra]])
    assess = AsyncMock(
        side_effect=[
            EvidenceAssessment(status=first_status),
            EvidenceAssessment(status="sufficient"),
        ]
    )
    loop = loop_for(
        fetch,
        rewrite=AsyncMock(return_value=[rewrite]),
        rerank_top_n=3,
        knowledge_profile="headphones_v1",
    )
    result = await retrieval_node(
        {"user_query": original, "strategy": RetrievalStrategy.SINGLE},
        retriever=loop._retriever,
        reranker=SimpleNamespace(rerank=rank),
        rewriter=loop._rewriter,
        self_rag=SimpleNamespace(assess=assess),
        settings=loop._settings,
    )
    assert fetch.await_count == 2
    assert fetch.await_args_list[0].kwargs["scope"] == fetch.await_args_list[1].kwargs["scope"]
    assert excluded not in rank.await_args_list[0].args[1]
    assert result["evidence_assessment"].status == "sufficient"
    if first_status == "sufficient":
        assert rank.await_count == assess.await_count == 1
        assert result["retrieved_chunks"] == initial
    else:
        assert rank.await_count == assess.await_count == 2
        assert rank.await_args.args == (rewrite, [*initial, extra])
        assert assess.await_args.args == (original, [*initial[:-1], extra])
        assert result["retrieved_chunks"] == [*initial[:-1], extra]
    assert result["retrieval_trace"]["grade_calls"] == assess.await_count
    assert result["retrieval_trace"]["rerank_calls"] == rank.await_count


@pytest.mark.parametrize("fallback", ["unavailable", "insufficient", "rerank_error"])
async def test_single_hop_retains_original_assessment_if_fallback_cannot_help(fallback):
    initial = [chunk("a")]
    extra = chunk("b")
    first = EvidenceAssessment(status="insufficient", rationale="first evidence was incomplete")
    rank = AsyncMock(
        side_effect=[
            initial,
            RuntimeError("local rank failed") if fallback == "rerank_error" else [extra],
        ]
    )
    assess = AsyncMock(
        side_effect=[
            first,
            EvidenceAssessment(status="unavailable" if fallback == "rerank_error" else fallback),
        ]
    )
    loop = loop_for(
        AsyncMock(side_effect=[initial, [extra]]),
        rewrite=AsyncMock(return_value=["focused query"]),
        rerank_top_n=1,
    )
    result = await retrieval_node(
        {"user_query": "original question", "strategy": RetrievalStrategy.SINGLE},
        retriever=loop._retriever,
        reranker=SimpleNamespace(rerank=rank),
        rewriter=loop._rewriter,
        self_rag=SimpleNamespace(assess=assess),
        settings=loop._settings,
    )
    assert result["retrieved_chunks"] == initial
    assert result["evidence_assessment"] == first
    assert rank.await_count == 2
    assert assess.await_count == (1 if fallback == "rerank_error" else 2)


@pytest.mark.parametrize("strategy", [RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI])
@pytest.mark.parametrize("code", [ErrorCode.LLM_TIMEOUT, ErrorCode.LLM_OUTPUT_INVALID])
async def test_grade_failure_code_survives_retrieval_and_still_blocks_generation(
    strategy, code, caplog
):
    caplog.set_level("INFO", logger="app.agents.nodes.retrieval")
    loop = loop_for(AsyncMock(return_value=[chunk("a")]), grade="private malformed output")
    if code == ErrorCode.LLM_TIMEOUT:
        loop._llm = SimpleNamespace(
            generate=AsyncMock(side_effect=LLMProviderError("private timeout", timeout=True))
        )
    state = {"user_query": "q", "strategy": strategy}
    result = await retrieval_node(
        state,
        retriever=loop._retriever,
        reranker=loop._reranker,
        rewriter=loop._rewriter,
        self_rag=loop,
        settings=loop._settings,
    )
    assessment = EvidenceAssessment.model_validate_json(
        result["evidence_assessment"].model_dump_json()
    )
    assert assessment.status == "unavailable" and assessment.error_code == code
    assert result["retrieval_trace"]["grade_calls"] == (
        2 if code == ErrorCode.LLM_OUTPUT_INVALID else 1
    )
    record = next(r for r in caplog.records if r.message == "retrieval_evidence_completed")
    assert record.evidence_error_code == code.value
    assert "private" not in str(vars(record))
    answer_llm = FakeLLMProvider({"": '{"answer":"unsupported promise"}'})
    answer = await generate_node({**state, **result}, answer_llm)
    assert answer["refused"] and answer["citations"] == []
    assert "private" not in answer["final_answer"]
    assert not answer_llm.calls


async def test_shared_loop_has_no_cross_request_candidate_or_trace_state():
    async def retrieve(q, **kwargs):
        await asyncio.sleep(0)
        return [chunk(q)]

    loop = loop_for(retrieve)
    a, b = await asyncio.gather(
        loop.retrieve_with_evidence("a", top_k=2), loop.retrieve_with_evidence("b", top_k=2)
    )
    assert [c.chunk_id for c in a.chunks] == ["a"]
    assert [c.chunk_id for c in b.chunks] == ["b"]
    assert a.trace is not b.trace


@pytest.mark.parametrize("status", ["insufficient", "irrelevant", "conflicting", "unavailable"])
async def test_insufficient_or_unknown_evidence_blocks_free_form_generation(status):
    provider = FakeLLMProvider({"": '{"answer":"unsupported promise"}'})
    result = await generate_node(
        {
            "user_query": "q",
            "strategy": RetrievalStrategy.MULTI,
            "retrieved_chunks": [chunk("a")],
            "evidence_assessment": EvidenceAssessment(status=status),
        },
        provider,
    )
    assert result["refused"] and result["citations"] == []
    assert provider.calls == [] and "unsupported promise" not in result["final_answer"]


async def test_hidden_passage_cannot_enter_through_tool_json_or_be_cited():
    chunks = [chunk(f"c{i}") for i in range(9)]
    chunks[-1].content = "HIDDEN_PASSAGE"
    tools = [
        ToolResult(
            name="search_knowledge",
            success=True,
            output={"chunks": [c.model_dump() for c in chunks]},
        )
    ]
    provider = FakeLLMProvider({"": '{"answer":"answer","citation_chunk_ids":["c0","c8"]}'})
    result = await generate_node(
        {
            "user_query": "q",
            "strategy": RetrievalStrategy.AGENT,
            "retrieved_chunks": chunks,
            "tool_results": tools,
        },
        provider,
    )
    assert [c.chunk_id for c in result["citations"]] == ["c0"]
    assert len(result["evidence_chunks"]) == 6
    assert "HIDDEN_PASSAGE" not in str(provider.calls)
    assert "HIDDEN_PASSAGE" not in format_evidence(chunks)
    assert len(visible_tool_results(tools, chunks)[0].output["chunks"]) == 6
    assert len(visible_chunks([*chunks, *chunks])) == 6


def test_null_knowledge_payload_is_empty_evidence_not_a_prompt_failure():
    tools = [ToolResult(name="search_knowledge", success=True, output={"chunks": None})]
    assert visible_tool_results(tools, [])[0].output["chunks"] == []
