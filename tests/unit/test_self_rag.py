"""Unit tests for the Self-RAG retrieve → grade → hop loop.

The loop is driven with stubs so no real retrieval, rerank or LLM call happens.
"""

from __future__ import annotations

import json

import pytest

from app.config.settings import Settings
from app.core.error_codes import ErrorCode
from app.core.exceptions import LLMProviderError
from app.providers.fake import FakeLLMProvider
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.retrieval import RetrievedChunk

_SUFFICIENT = '{"relevant": true, "sufficient": true, "missing_aspect": "", "rationale": "ok"}'
_NOT_SUFFICIENT = (
    '{"relevant": true, "sufficient": false, "missing_aspect": "赔付", "rationale": "partial"}'
)


def _chunk(chunk_id: str, content: str = "政策正文") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=f"policy_{chunk_id}",
        title="政策",
        content=content,
        score=1.0,
        rank=1,
        source="bm25",
    )


class _StubRetriever:
    def __init__(self, per_query: dict[str, list[RetrievedChunk]]) -> None:
        self._per_query = per_query
        self.calls: list[str] = []

    async def retrieve(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        self.calls.append(query)
        return list(self._per_query.get(query, []))


class _StubReranker:
    async def rerank(self, query, chunks, *, top_n):
        return list(chunks)[:top_n]


class _PassthroughReranker:
    """Ignores top_n so the accumulator grows past it — used to test the final cap."""

    async def rerank(self, query, chunks, *, top_n):
        return list(chunks)


class _StubRewriter:
    def __init__(self) -> None:
        self.calls = 0

    async def rewrite(self, query: str, *, missing_aspect: str = "") -> list[str]:
        self.calls += 1
        return [query]


class _NextQueryRewriter:
    def __init__(self):
        self.calls = 0

    async def rewrite(self, query, *, missing_aspect=""):
        self.calls += 1
        return [] if self.calls == 1 else ["补充运费"]


class _RaisingLLM:
    async def generate(self, messages, **kwargs):
        raise LLMProviderError("grading llm down")


def _loop(*, llm, retriever, hops: int = 3, rerank_top_n: int = 5) -> SelfRAGLoop:
    return SelfRAGLoop(
        retriever=retriever,
        reranker=_StubReranker(),
        rewriter=_StubRewriter(),
        llm=llm,
        settings=Settings(max_retrieval_hops=hops, rerank_top_n=rerank_top_n),
    )


@pytest.mark.asyncio
async def test_loop_stops_when_first_grade_is_sufficient() -> None:
    llm = FakeLLMProvider(canned={"": _SUFFICIENT})
    retriever = _StubRetriever({"退货": [_chunk("c1")]})
    loop = _loop(llm=llm, retriever=retriever)

    chunks = await loop.retrieve("退货", top_k=3)

    assert [c.chunk_id for c in chunks] == ["c1"]
    assert len(retriever.calls) == 1
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_loop_hops_again_and_dedupes_chunks() -> None:
    llm = FakeLLMProvider(canned={"": _NOT_SUFFICIENT})
    retriever = _StubRetriever(
        {"退货": [_chunk("c1"), _chunk("c2")], "补充运费": [_chunk("c2"), _chunk("c3")]}
    )
    loop = _loop(llm=llm, retriever=retriever, hops=2)
    loop._rewriter = _NextQueryRewriter()

    chunks = await loop.retrieve("退货", top_k=3)

    # Same chunks come back on both hops, so the accumulator must dedupe.
    assert [c.chunk_id for c in chunks] == ["c1", "c2", "c3"]
    assert len(retriever.calls) == 2
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_loop_respects_max_hops() -> None:
    llm = FakeLLMProvider(canned={"": _NOT_SUFFICIENT})
    retriever = _StubRetriever({"退货": [_chunk("c1")]})
    loop = _loop(llm=llm, retriever=retriever, hops=1)

    await loop.retrieve("退货", top_k=3)

    assert len(retriever.calls) == 1


@pytest.mark.asyncio
async def test_loop_enforces_final_visible_budget_even_if_reranker_ignores_it() -> None:
    llm = FakeLLMProvider(canned={"": _SUFFICIENT})
    chunks = [_chunk(f"c{i}") for i in range(10)]
    retriever = _StubRetriever({"退货": chunks})
    loop = SelfRAGLoop(
        retriever=retriever,
        reranker=_PassthroughReranker(),
        rewriter=_StubRewriter(),
        llm=llm,
        settings=Settings(max_retrieval_hops=1, rerank_top_n=2),
    )

    got = await loop.retrieve("退货", top_k=10)

    assert len(got) == 2


@pytest.mark.asyncio
async def test_loop_degrades_when_grading_llm_fails() -> None:
    retriever = _StubRetriever({"退货": [_chunk("c1")]})
    loop = _loop(llm=_RaisingLLM(), retriever=retriever, hops=1)

    result = await loop.retrieve_with_evidence("退货", top_k=3)

    assert [c.chunk_id for c in result.chunks] == ["c1"]
    assert result.assessment.status == "unavailable"
    assert result.trace["stop_reason"] == "unavailable"


@pytest.mark.asyncio
async def test_loop_returns_empty_when_nothing_retrieved_and_grading_fails() -> None:
    retriever = _StubRetriever({})  # every query yields nothing
    loop = _loop(llm=_RaisingLLM(), retriever=retriever, hops=1)

    assert await loop.retrieve("退货", top_k=3) == []


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (LLMProviderError("private text", timeout=True), ErrorCode.LLM_TIMEOUT),
        (LLMProviderError("private text", rate_limited=True), ErrorCode.LLM_RATE_LIMITED),
        (LLMProviderError("private text"), ErrorCode.LLM_PROVIDER_UNAVAILABLE),
    ],
)
async def test_grader_preserves_failure_code_without_private_exception_text(error, code):
    class Broken:
        async def generate(self, messages, **kwargs):
            raise error

    loop = _loop(llm=Broken(), retriever=_StubRetriever({"q": [_chunk("c1")]}))
    result = await loop.retrieve_with_evidence("q", top_k=3)
    assert result.assessment.status == "unavailable"
    assert result.assessment.error_code == code
    assert result.assessment.rationale == "grader_unavailable"
    assert "private text" not in result.assessment.model_dump_json()
    assert result.trace["grade_calls"] == 1
    assert result.trace["stop_reason"] == "unavailable"


@pytest.mark.parametrize("raw", ["broken private JSON", '{"relevant":"true"}'])
async def test_grader_parse_and_schema_failure_are_output_errors_not_provider_outages(raw):
    llm = FakeLLMProvider({"": raw})
    loop = _loop(llm=llm, retriever=_StubRetriever({"q": [_chunk("c1")]}))
    result = await loop.retrieve_with_evidence("q", top_k=3)
    assert result.assessment.status == "unavailable"
    assert result.assessment.error_code == ErrorCode.LLM_OUTPUT_INVALID
    assert "private" not in result.assessment.model_dump_json()
    assert len(llm.calls) == result.trace["grade_calls"] == 2


async def test_grader_retries_invalid_scope_once_with_the_same_evidence():
    query = "核验问题"
    invalid = json.dumps(
        {
            "relevant": True,
            "sufficient": True,
            "aspects": [{"question_span": query, "status": "supported", "chunk_ids": ["invented"]}],
        }
    )
    valid = invalid.replace('"invented"', '"c1"')
    llm = FakeLLMProvider({"上一次输出未通过": valid, "": invalid})
    loop = _loop(llm=llm, retriever=_StubRetriever({query: [_chunk("c1")]}))

    result = await loop.retrieve_with_evidence(query, top_k=3)

    assert result.assessment.status == "sufficient"
    assert result.assessment.aspects[0].chunk_ids == ["c1"]
    assert result.trace["grade_calls"] == 2
    assert llm.calls[1][-1]["content"].startswith(llm.calls[0][-1]["content"])
    assert "invented" not in str(llm.calls)


async def test_late_delivery_gap_searches_policy_vocabulary_within_the_query_budget():
    literal = "送达超时赔多少钱"
    query = f"哪些地址包邮？{literal}？"
    policy_query = "配送延迟 送达延误 异常赔偿"
    grade = json.dumps(
        {
            "relevant": True,
            "sufficient": False,
            "aspects": [
                {"question_span": "哪些地址包邮", "status": "supported", "chunk_ids": ["fees"]},
                {"question_span": literal, "status": "missing", "chunk_ids": []},
            ],
        }
    )
    retriever = _StubRetriever({query: [_chunk("fees")], policy_query: [_chunk("claims")]})
    loop = _loop(llm=FakeLLMProvider({"[claims]": _SUFFICIENT, "": grade}), retriever=retriever)

    result = await loop.retrieve_with_evidence(query, top_k=3)

    assert result.assessment.status == "sufficient"
    assert [c.chunk_id for c in result.chunks] == ["fees", "claims"]
    assert retriever.calls == [query, literal, policy_query]
    assert result.trace["retrieval_calls"] == 3


@pytest.mark.parametrize("gap", ["退回运费责任", "开票服务是否支持"])
@pytest.mark.parametrize("already_recalled", [False, True])
async def test_gap_ranking_keeps_prior_evidence_without_growing_budgets(gap, already_recalled):
    query = "多个事项的完整问题"
    covered, redundant, missing = _chunk("covered"), _chunk("redundant"), _chunk("missing")
    initial = [covered, redundant, missing] if already_recalled else [covered, redundant]
    retriever = _StubRetriever({query: initial, "补缺查询": [missing]})
    grade = json.dumps({"relevant": True, "sufficient": False, "missing_aspect": gap})
    llm = FakeLLMProvider({"[missing]": _SUFFICIENT, "": grade})
    ranking_queries, rewrite_gaps = [], []

    class Ranker:
        async def rerank(self, rank_query, chunks, *, top_n):
            ranking_queries.append(rank_query)
            # The broad view always buries the missing fact, even after recall finds it.
            ordered = [missing, covered, redundant] if rank_query == gap else list(chunks)
            return ordered[:top_n]

    class Rewriter:
        async def rewrite(self, original, *, missing_aspect=""):
            rewrite_gaps.append(missing_aspect)
            return ["补缺查询"] if missing_aspect else []

    loop = SelfRAGLoop(
        retriever,
        Ranker(),
        Rewriter(),
        llm,
        Settings(_env_file=None, max_retrieval_hops=2, max_retrieval_queries=2, rerank_top_n=2),
    )
    outcome = await loop.retrieve_with_evidence(query, top_k=3)
    assert {c.chunk_id for c in outcome.chunks} == {"covered", "missing"}
    assert outcome.assessment.status == "sufficient"
    assert ranking_queries == [query, gap]
    assert rewrite_gaps == ["", gap]
    assert outcome.trace["retrieval_calls"] == outcome.trace["grade_calls"] == 2
    assert len(ranking_queries) == 2  # One ranking call per hop, not one per aspect.


async def test_repeated_gap_without_new_candidates_stops_after_one_refocus():
    retriever = _StubRetriever({q: [_chunk("same")] for q in ["问题", "补缺1", "补缺2"]})

    class Rewriter:
        calls = 0

        async def rewrite(self, query, *, missing_aspect=""):
            self.calls += 1
            return [f"补缺{self.calls - 1}"] if missing_aspect else []

    llm = FakeLLMProvider({"": _NOT_SUFFICIENT})
    loop = _loop(llm=llm, retriever=retriever, hops=3)
    loop._rewriter = Rewriter()
    outcome = await loop.retrieve_with_evidence("问题", top_k=3)
    assert outcome.trace["stop_reason"] == "no_new_evidence"
    assert outcome.trace["retrieval_calls"] == 3
    assert outcome.trace["grade_calls"] == len(llm.calls) == 2


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("already_recalled", [False, True])
async def test_separate_followup_rankings_retain_both_topics_and_prior_evidence(
    reverse, already_recalled
):
    query = "多个主题的问题"
    primary = [_chunk(f"primary_{i}") for i in range(4)]
    prior, secondary = _chunk("prior"), _chunk("secondary")
    initial = [prior, *primary, secondary] if already_recalled else [prior, *primary]
    focuses = ["主题甲", "主题乙"]
    if reverse:
        focuses.reverse()
    retriever = _StubRetriever({query: initial, "主题甲": primary, "主题乙": [secondary]})
    ranking_calls = []

    class Rewriter:
        async def rewrite(self, original, *, missing_aspect=""):
            return focuses if missing_aspect else []

    class Ranker:
        async def rerank(self, focus, chunks, *, top_n):
            ranking_calls.append((focus, {c.chunk_id for c in chunks}))
            if focus == "主题乙":
                return [secondary, *primary][:top_n]
            # A broad ranking and the first topic both bury the second topic.
            return ([prior, *primary] if focus == query else [*primary, prior])[:top_n]

    llm = FakeLLMProvider({"[secondary]": _SUFFICIENT, "": _NOT_SUFFICIENT})
    loop = SelfRAGLoop(
        retriever,
        Ranker(),
        Rewriter(),
        llm,
        Settings(_env_file=None, max_retrieval_hops=3, max_retrieval_queries=3, rerank_top_n=5),
    )
    result = await loop.retrieve_with_evidence(query, top_k=6)
    ids = [c.chunk_id for c in result.chunks]
    assert {"prior", "primary_0", "secondary"} <= set(ids)
    assert len(ids) == len(set(ids)) == 5
    assert result.assessment.status == "sufficient"
    assert [focus for focus, _ in ranking_calls] == [query, *focuses]
    assert all("secondary" in pool for _, pool in ranking_calls[1:])
    assert result.trace["retrieval_calls"] == result.trace["rerank_calls"] == 3
    assert result.trace["grade_calls"] == len(llm.calls) == 2
    assert retriever.calls == [query, *focuses]


async def test_failed_second_ranking_view_does_not_publish_partial_evidence():
    prior, new = _chunk("prior"), _chunk("new")
    retriever = _StubRetriever({"问题": [prior], "补缺甲": [new], "补缺乙": [new]})

    class Rewriter:
        async def rewrite(self, query, *, missing_aspect=""):
            return ["补缺甲", "补缺乙"] if missing_aspect else []

    class Ranker:
        async def rerank(self, query, chunks, *, top_n):
            if query == "补缺乙":
                raise RuntimeError("ranking failed")
            return list(reversed(chunks))[:top_n]

    loop = _loop(llm=FakeLLMProvider({"": _NOT_SUFFICIENT}), retriever=retriever)
    loop._rewriter, loop._reranker = Rewriter(), Ranker()
    result = await loop.retrieve_with_evidence("问题", top_k=3)
    assert [c.chunk_id for c in result.chunks] == ["prior"]
    assert result.assessment.status == "unavailable"
    assert result.trace["stop_reason"] == "reranker_unavailable"
    assert result.trace["rerank_calls"] == 3


async def test_structured_gap_is_queried_and_prior_support_is_protected():
    query = "附近是否可以维修，多久能取回"
    gap = "多久能取回"
    known = _chunk("known")
    timing = _chunk("timing")
    distraction = _chunk("distraction")
    retriever = _StubRetriever({query: [known], gap: [timing], "维修网点": [distraction]})
    llm = FakeLLMProvider(
        {
            "[timing]": _SUFFICIENT,
            "": json.dumps(
                {
                    "relevant": True,
                    "sufficient": False,
                    "aspects": [
                        {
                            "question_span": "附近是否可以维修",
                            "status": "supported",
                            "chunk_ids": ["known"],
                        },
                        {"question_span": gap, "status": "missing", "chunk_ids": []},
                    ],
                },
                ensure_ascii=False,
            ),
        }
    )

    class Rewriter:
        async def rewrite(self, query, *, missing_aspect=""):
            return ["维修网点"] if missing_aspect else []

    class Ranker:
        async def rerank(self, focus, chunks, *, top_n):
            if focus == gap:
                return [timing, distraction][:top_n]
            if focus == "维修网点":
                return [distraction, timing][:top_n]
            return list(chunks)[:top_n]

    loop = SelfRAGLoop(
        retriever,
        Ranker(),
        Rewriter(),
        llm,
        Settings(_env_file=None, max_retrieval_hops=2, max_retrieval_queries=3, rerank_top_n=2),
    )
    result = await loop.retrieve_with_evidence(query, top_k=3)
    assert retriever.calls == [query, gap, "维修网点"]
    assert [chunk.chunk_id for chunk in result.chunks] == ["known", "timing"]
    assert result.assessment.status == "sufficient"
