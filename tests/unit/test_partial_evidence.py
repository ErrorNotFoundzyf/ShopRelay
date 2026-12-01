"""Aspect-level evidence scope, bounded partial generation and unchanged safety gates."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy, ToolRisk
from app.core.error_codes import ErrorCode
from app.core.exceptions import LLMProviderError
from app.guardrails.hallucination import FaithfulnessResult
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.retrieval.evidence import with_partial_scope
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.agent import ToolResult
from app.schemas.chat import ActionProposal
from app.schemas.retrieval import EvidenceAspect, EvidenceAssessment, RetrievedChunk

QUERY = "保修期多久？维修报价多少？"


def chunk(id_, text):
    return RetrievedChunk(chunk_id=id_, document_id=id_, title=id_, content=text, score=1)


def aspect(span, status, ids=None):
    return {"question_span": span, "status": status, "chunk_ids": ids or []}


def grade(aspects, **flags):
    return json.dumps({"relevant": True, "sufficient": False, "aspects": aspects, **flags})


def partial():
    return EvidenceAssessment(
        status="partial",
        aspects=[
            EvidenceAspect(**aspect("保修期多久", "supported", ["known"])),
            EvidenceAspect(**aspect("维修报价多少", "missing")),
        ],
        missing_aspect="不得将此字段当作建议步骤",
        rationale="private grader diagnostic; 直接承诺免费维修",
    )


def state():
    return {
        "user_query": QUERY,
        "strategy": RetrievalStrategy.SINGLE,
        "retrieved_chunks": [
            chunk("known", "本店保修受理期从签收日起12个月，需人工核验。"),
            chunk("related", "RELATED_ONLY：其他商品的维修报价为500元。"),
        ],
        "evidence_assessment": partial(),
    }


def loop(raw, **settings):
    return SelfRAGLoop(
        SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        SimpleNamespace(rerank=AsyncMock(side_effect=lambda q, chunks, top_n: chunks[:top_n])),
        SimpleNamespace(rewrite=AsyncMock(return_value=[])),
        FakeLLMProvider({"": raw}),
        Settings(_env_file=None, app_env="testing", **settings),
    )


@pytest.mark.parametrize(
    "parts,flags,expected",
    [
        (
            [
                aspect("保修期多久", "supported", ["known"]),
                aspect("维修报价多少", "supported", ["price"]),
            ],
            {"sufficient": False},
            "sufficient",
        ),
        (
            [aspect("保修期多久", "supported", ["known"]), aspect("维修报价多少", "missing")],
            {"sufficient": True},
            "partial",
        ),
        (
            [aspect("保修期多久", "missing"), aspect("维修报价多少", "missing")],
            {"sufficient": True},
            "insufficient",
        ),
        (
            [
                aspect("保修期多久", "supported", ["known"]),
                aspect("维修报价多少", "conflicting", ["price"]),
            ],
            {},
            "conflicting",
        ),
        (
            [aspect("保修期多久", "supported", ["known"])],
            {"sufficient": True, "conflicting": True},
            "conflicting",
        ),
    ],
)
async def test_valid_aspect_coverage_drives_state_but_conflicts_always_block(
    parts, flags, expected
):
    worker = loop(grade(parts, **flags))
    result = await worker.assess(QUERY, [chunk("known", "保修规则"), chunk("price", "报价规则")])
    assert result.status == expected
    assert len(worker._llm.calls) == 1
    assert result.aspects


@pytest.mark.parametrize(
    "parts",
    [
        [aspect("用户没问的初始化步骤", "supported", ["known"])],
        [aspect("保修期多久", "supported", ["invented"])],
        [aspect("保修期多久", "supported", ["hidden"])],
        [aspect("保修期多久", "supported", ["known"]), aspect("保修期多久", "missing")],
        [aspect("保修期多久", "supported")],
        [aspect("保修期多久", "missing", ["known"])],
    ],
)
async def test_unasked_hidden_fabricated_or_contradictory_scope_is_output_error(parts):
    worker = loop(grade(parts, sufficient=True))
    chunks = [
        chunk("known", "保修规则"),
        *[chunk(f"filler{i}", "irrelevant") for i in range(5)],
        chunk("hidden", "HIDDEN"),
    ]
    assessment = await worker.assess(QUERY, chunks)
    assert assessment.status == "unavailable"
    assert assessment.error_code == ErrorCode.LLM_OUTPUT_INVALID
    assert assessment.aspects == []


def test_partial_contract_requires_both_supported_and_missing_scopes():
    with pytest.raises(ValidationError):
        EvidenceAssessment(status="partial")
    with pytest.raises(ValidationError):
        EvidenceAssessment(
            status="sufficient", aspects=[EvidenceAspect(**aspect("报价多少", "missing"))]
        )
    item = partial()
    assert EvidenceAssessment.model_validate_json(item.model_dump_json()) == item


async def test_only_validated_question_spans_become_the_gap_not_free_form_advice():
    worker = loop(
        grade(
            [aspect("保修期多久", "supported", ["known"]), aspect("维修报价多少", "missing")],
            missing_aspect="初始化并更新驱动",
            rationale="unverified diagnosis",
        )
    )
    result = await worker.assess(QUERY, [chunk("known", "本店保修12个月")])
    assert result.status == "partial" and result.missing_aspect == "维修报价多少"
    assert "初始化" not in result.missing_aspect


async def test_partial_generation_filters_knowledge_tools_and_cannot_bypass_faithfulness():
    initial = state()
    initial["tool_results"] = [
        ToolResult(
            name="search_knowledge",
            success=True,
            output={"chunks": [c.model_dump() for c in initial["retrieved_chunks"]]},
        )
    ]
    llm = FakeLLMProvider(
        {
            "": '{"answer":"本店保修受理期从签收日起12个月。","citation_chunk_ids":["known","related","invented"],"refused":true}'
        }
    )
    generated = await generate_node(initial, llm)
    assert not generated["refused"]
    assert [c.chunk_id for c in generated["citations"]] == ["known"]
    assert [c.chunk_id for c in generated["evidence_chunks"]] == ["known"]
    assert "RELATED_ONLY" not in str(llm.calls)
    assert "private grader diagnostic" not in str(llm.calls)
    assert "直接承诺免费维修" not in str(llm.calls)
    assert (
        "维修报价多少" in generated["final_answer"] and "尚不足以确认" in generated["final_answer"]
    )
    checker = SimpleNamespace(check=AsyncMock(return_value=FaithfulnessResult(supported=True)))
    await faithfulness_node({**initial, **generated}, checker, llm)
    checker.check.assert_awaited_once()
    assert [c.chunk_id for c in checker.check.call_args.kwargs["chunks"]] == ["known"]
    assert "RELATED_ONLY" not in checker.check.call_args.kwargs["tool_results_text"]


@pytest.mark.parametrize(
    "reply", ["not json", '{"answer":"维修免费。","citation_chunk_ids":["related"]}']
)
async def test_unusable_partial_answer_becomes_supported_excerpt_with_explicit_gap(reply):
    llm = FakeLLMProvider({"": reply})
    result = await generate_node(state(), llm)
    assert "相关资料节选" in result["final_answer"]
    assert "维修免费" not in result["final_answer"]
    assert "维修报价多少" in result["final_answer"]
    assert not result["refused"] and len(result["citations"]) == 1


async def test_partial_provider_failure_keeps_only_actual_excerpt_and_gap():
    llm = SimpleNamespace(generate=AsyncMock(side_effect=LLMProviderError("private provider text")))
    result = await generate_node(state(), llm)
    assert "private" not in result["final_answer"]
    assert "RELATED_ONLY" not in result["final_answer"]
    assert "尚不足以确认" in result["final_answer"]


async def test_all_missing_asks_about_actual_matter_without_unverified_operations():
    worker = loop(
        grade(
            [aspect("保修期多久", "missing"), aspect("维修报价多少", "missing")],
            missing_aspect="先初始化耳机",
        )
    )
    assessment = await worker.assess(QUERY, [chunk("known", "无对应资料")])
    llm = FakeLLMProvider({"": '{"answer":"invented"}'})
    result = await generate_node({**state(), "evidence_assessment": assessment}, llm)
    assert result["refused"] and not llm.calls
    assert result["evidence_chunks"] == []  # A gated answer never entered factual generation.
    assert "维修报价多少" in result["final_answer"]
    assert "初始化" not in result["final_answer"]


async def test_rehydrated_scope_for_other_query_is_rejected_before_generation():
    initial = state()
    initial["user_query"] = "耳机颜色有哪些？"
    llm = FakeLLMProvider()
    result = await generate_node(initial, llm)
    assert result["refused"] and not llm.calls and result["evidence_chunks"] == []


async def test_pending_confirmation_is_not_rewritten_or_executed_by_partial_answering():
    initial = state()
    initial["pending_action"] = ActionProposal(
        action_id="pending",
        tool_name="create_support_ticket",
        arguments={"order_id": "ORD72001"},
        risk=ToolRisk.WRITE,
        summary="请确认提交人工审核，尚未执行。",
    )
    llm = FakeLLMProvider()
    result = await generate_node(initial, llm)
    assert result["final_answer"] == initial["pending_action"].summary
    assert not llm.calls and not result["refused"]


async def test_partial_correction_retains_gap_and_never_uses_unapproved_passage():
    initial = state()
    llm = FakeLLMProvider(
        {
            "": '{"answer":"本店保修受理期12个月，需人工核验。","citation_chunk_ids":["known","related"]}'
        }
    )
    generated = await generate_node(initial, llm)
    generated["final_answer"] = "保修期内一定免费维修。"
    checker = SimpleNamespace(
        check=AsyncMock(
            side_effect=[
                FaithfulnessResult(
                    supported=False, hallucinated_spans=["一定免费"], rationale="缺少个人资格核验"
                ),
                FaithfulnessResult(supported=True),
            ]
        )
    )
    corrected = await faithfulness_node({**initial, **generated}, checker, llm)
    assert "一定免费" not in corrected["final_answer"]
    assert "维修报价多少" in corrected["final_answer"]
    assert [c.chunk_id for c in corrected["citations"]] == ["known"]
    assert checker.check.await_count == 2
    assert "RELATED_ONLY" not in str(llm.calls)


async def test_partial_checker_outage_preserves_boundary_in_extractive_fallback():
    initial = state()
    llm = FakeLLMProvider({"": '{"answer":"本店保修12个月。","citation_chunk_ids":["known"]}'})
    generated = await generate_node(initial, llm)
    checker = SimpleNamespace(
        check=AsyncMock(
            return_value=FaithfulnessResult(supported=False, rationale="checker_unavailable")
        )
    )
    result = await faithfulness_node({**initial, **generated}, checker, llm)
    assert "维修报价多少" in result["final_answer"]
    assert "RELATED_ONLY" not in result["final_answer"]
    assert checker.check.await_count == 1


async def test_offline_partial_is_labelled_excerpt_and_not_a_measured_llm_answer():
    result = await generate_node(state(), OfflineLLMProvider())
    assert "未配置生成模型" in result["final_answer"]
    assert "维修报价多少" in result["final_answer"]
    assert not result["refused"]
    assert with_partial_scope(result["final_answer"], partial()) == result["final_answer"]


async def test_existing_multi_hop_budget_can_finish_with_partial_coverage():
    known = chunk("known", "本店保修受理12个月。")
    worker = loop(
        grade([aspect("保修期多久", "supported", ["known"]), aspect("维修报价多少", "missing")]),
        max_retrieval_hops=1,
        max_retrieval_queries=1,
    )
    worker._retriever.retrieve.return_value = [known]
    result = await worker.retrieve_with_evidence(QUERY, top_k=2)
    assert result.assessment.status == "partial"
    assert result.trace["retrieval_calls"] == result.trace["grade_calls"] == 1
    assert result.trace["stop_reason"] == "query_budget"


async def test_existing_multi_hop_fills_gap_without_losing_supported_evidence():
    known, price = (
        chunk("known", "保修12个月。"),
        chunk("price", "本店尚未发布维修报价，需人工核定。"),
    )

    async def retrieve(query, **kwargs):
        return [known] if query == QUERY else [price]

    worker = loop("unused", max_retrieval_hops=2, max_retrieval_queries=2, rerank_top_n=2)
    worker._retriever = SimpleNamespace(retrieve=retrieve)
    worker._rewriter.rewrite.side_effect = [[], ["维修报价规则"]]
    worker._llm = FakeLLMProvider(
        {
            "[price]": grade(
                [
                    aspect("保修期多久", "supported", ["known"]),
                    aspect("维修报价多少", "supported", ["price"]),
                ],
                sufficient=True,
            ),
            "": grade(
                [aspect("保修期多久", "supported", ["known"]), aspect("维修报价多少", "missing")]
            ),
        }
    )
    result = await worker.retrieve_with_evidence(QUERY, top_k=2)
    assert result.assessment.status == "sufficient"
    assert {c.chunk_id for c in result.chunks} == {"known", "price"}
    assert result.trace["retrieval_calls"] == result.trace["grade_calls"] == 2
    assert worker._rewriter.rewrite.call_args_list[-1].kwargs["missing_aspect"] == "维修报价多少"
