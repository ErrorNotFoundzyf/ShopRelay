import pytest

from app.agents.nodes.faithfulness import self_correct_answer
from app.guardrails.hallucination import FaithfulnessChecker
from app.providers.base import LLMResponse
from app.schemas.common import TokenUsage
from app.schemas.retrieval import RetrievedChunk


class _SequenceLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ping(self) -> bool:
        return True

    async def generate(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            content = '{"answer":"七天无理由不含定制","citation_chunk_ids":[]}'
        else:
            content = '{"supported":true,"hallucinated_spans":[],"rationale":"ok"}'
        return LLMResponse(content=content, usage=TokenUsage(total_tokens=4), model="fake")


@pytest.mark.asyncio
async def test_self_correct_rewrites_unsupported_answer() -> None:
    llm = _SequenceLLM()
    checker = FaithfulnessChecker(llm)
    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="return_policy_0",
        title="退货",
        content="定制商品不适用七天无理由。",
        score=1.0,
        rank=1,
        source="bm25",
    )
    from app.guardrails.hallucination import FaithfulnessResult

    first = FaithfulnessResult(
        supported=False, hallucinated_spans=["随时退"], rationale="unsupported"
    )
    answer, judged, corrected = await self_correct_answer(
        llm=llm,
        checker=checker,
        query="定制杯能七天无理由吗",
        answer="都可以随时退",
        chunks=[chunk],
        tool_results_text="",
        first_result=first,
    )
    assert corrected is True
    assert judged.supported is True
    assert "定制" in answer


async def test_corrected_answer_replaces_stale_citations_with_valid_source_links():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.agents.nodes.faithfulness import faithfulness_node
    from app.core.enums import RetrievalStrategy
    from app.guardrails.hallucination import FaithfulnessResult
    from app.providers.fake import FakeLLMProvider
    from app.schemas.retrieval import Citation

    chunks = [
        RetrievedChunk(
            chunk_id=name,
            document_id=name,
            title=name,
            content="checked evidence",
            score=1,
            metadata={"source_url": "https://helpguide.sony.net/", "corpus_version": "v1"},
        )
        for name in ("old", "new")
    ]
    llm = FakeLLMProvider({"": '{"answer":"corrected","citation_chunk_ids":["new","invented"]}'})
    checker = SimpleNamespace(
        check=AsyncMock(
            side_effect=[
                FaithfulnessResult(supported=False, rationale="unsupported"),
                FaithfulnessResult(supported=True, rationale="checked"),
            ]
        )
    )
    result = await faithfulness_node(
        {
            "user_query": "question",
            "final_answer": "old answer",
            "strategy": RetrievalStrategy.SINGLE,
            "retrieved_chunks": chunks,
            "citations": [Citation.from_chunk(chunks[0])],
        },
        checker,
        llm,
    )
    assert result["final_answer"] == "corrected"
    assert [c.chunk_id for c in result["citations"]] == ["new"]
    assert result["citations"][0].source_url == "https://helpguide.sony.net/"


def test_extractive_fallback_does_not_quote_uncited_second_card():
    from app.agents.nodes.generate import _extractive_fallback

    answer = _extractive_fallback(
        "question", "[a] first\nshort first\n\n[b] second\nsecond text", ""
    )
    assert "short first" in answer
    assert "second" not in answer
