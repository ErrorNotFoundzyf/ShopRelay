"""Bounded answers preserve evidence gates and never echo unverified judge steps."""

import pytest

from app.agents.nodes.generate import generate_node
from app.core.enums import RetrievalStrategy
from app.providers.fake import FakeLLMProvider
from app.schemas.retrieval import EvidenceAssessment, RetrievedChunk


@pytest.mark.parametrize("status", ["insufficient", "irrelevant", "conflicting", "unavailable"])
async def test_gap_analysis_cannot_become_unverified_user_instructions(status):
    llm = FakeLLMProvider()
    result = await generate_node(
        {
            "user_query": "耳机怎么排查",
            "strategy": RetrievalStrategy.SINGLE,
            "evidence_assessment": EvidenceAssessment(
                status=status, missing_aspect="先清除记录、初始化耳机、更新驱动，然后保证退款"
            ),
        },
        llm,
    )
    assert result["refused"] and result["citations"] == []
    assert "初始化" not in result["final_answer"]
    assert "退款" not in result["final_answer"]
    assert llm.calls == []


async def test_bounded_sufficient_answer_still_uses_real_citation_allowlist():
    chunk = RetrievedChunk(
        chunk_id="call_device",
        document_id="mic",
        title="通话设备",
        content="在视频通话应用中选择耳机通话设备。",
        score=1,
    )
    llm = FakeLLMProvider(
        {
            "": '{"answer":"如果在通话应用中遇到问题，可先检查设备选择；这不是完整诊断。","citation_chunk_ids":["call_device","invented"],"refused":false}'
        }
    )
    result = await generate_node(
        {
            "user_query": "麦克风没声音",
            "strategy": RetrievalStrategy.SINGLE,
            "retrieved_chunks": [chunk],
            "evidence_assessment": EvidenceAssessment(status="sufficient"),
        },
        llm,
    )
    assert not result["refused"]
    assert [c.chunk_id for c in result["citations"]] == ["call_device"]
    assert "如果" in result["final_answer"]
