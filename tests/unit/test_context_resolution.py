"""Follow-up context is shared by retrieval while write intent remains explicit."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.context import resolve_context_node
from app.agents.nodes.generate import generate_node
from app.agents.nodes.planner import Planner, planner_node
from app.agents.nodes.retrieval import retrieval_node
from app.agents.nodes.router import intent_node, router_node
from app.config.settings import Settings
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.memory.context import conversation_context
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.schemas.agent import AgentPlan, ComplexityResult, IntentResult, PlanStep
from app.schemas.chat import ChatMessage
from app.schemas.retrieval import EvidenceAssessment
from app.tools.aftersale_tools import CreateRefundRequestTool
from app.tools.registry import ToolRegistry


def history():
    return {
        "user_query": "还是没声音",
        "summary": "用户使用 WH-CH720N 和 Windows 11",
        "messages": [ChatMessage(role="user", content="重新配对已经试过了")],
    }


async def test_followup_uses_history_and_tracks_usage():
    llm = FakeLLMProvider(
        {"本轮原话": '{"resolved_query":"WH-CH720N 在 Windows 11 重新配对后仍无声"}'}
    )
    update = await resolve_context_node(history(), llm)
    assert "WH-CH720N" in update["resolved_query"]
    assert update["clarification_question"] == ""
    assert update["token_usage"].total_tokens == 8
    assert "重新配对已经试过了" in llm.calls[0][-1]["content"]


@pytest.mark.parametrize("provider", [FakeLLMProvider(), OfflineLLMProvider()])
async def test_unavailable_resolution_asks_without_guessing(provider):
    update = await resolve_context_node(history(), provider)
    assert update["clarification_question"]
    result = await generate_node({**history(), **update}, provider)
    assert result["final_answer"] == update["clarification_question"]
    assert result["citations"] == []


async def test_current_identifier_cannot_be_replaced():
    llm = FakeLLMProvider({"本轮原话": '{"resolved_query":"查 ORD10001"}'})
    update = await resolve_context_node({**history(), "user_query": "不是，是 ORD10002"}, llm)
    assert update["clarification_question"]


async def test_no_history_or_confirmed_action_skips_resolution():
    llm = FakeLLMProvider()
    assert (await resolve_context_node({"user_query": "还是不行"}, llm))[
        "resolved_query"
    ] == "还是不行"
    await resolve_context_node({**history(), "confirmed_action": object()}, llm)
    assert llm.calls == []


async def test_resolved_question_reaches_classifier_router_and_retrieval():
    query = "WH-CH720N Windows 无声 已重新配对"
    state = {**history(), "resolved_query": query, "strategy": RetrievalStrategy.SINGLE}
    intent = IntentResult(label=IntentLabel.PRODUCT_CONSULT, confidence=1, prompt_version="test")
    classifier = SimpleNamespace(classify=AsyncMock(return_value=intent))
    state.update(await intent_node(state, classifier))
    router = SimpleNamespace(
        route=AsyncMock(
            return_value=ComplexityResult(
                complexity=QueryComplexity.SINGLE_HOP,
                strategy=RetrievalStrategy.SINGLE,
                confidence=1,
            )
        )
    )
    state.update(await router_node(state, router))
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    await retrieval_node(
        state,
        retriever=retriever,
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        rewriter=SimpleNamespace(rewrite=AsyncMock(return_value=[])),
        self_rag=SimpleNamespace(
            assess=AsyncMock(return_value=EvidenceAssessment(status="irrelevant"))
        ),
        settings=Settings(_env_file=None),
    )
    assert classifier.classify.await_args.args == (state["user_query"],)
    assert classifier.classify.await_args.kwargs["history"]
    router.route.assert_awaited_once_with(query, intent)
    assert retriever.retrieve.await_args.args[0] == query


async def test_resolved_history_is_not_write_authorization():
    registry = ToolRegistry()
    registry.register(CreateRefundRequestTool())
    planner = Planner(FakeLLMProvider(), registry)
    planner.create_plan = AsyncMock(
        return_value=AgentPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="refund",
                    tool_name="create_refund_request",
                    arguments={"order_id": "ORD10001", "reason": "test"},
                )
            ]
        )
    )
    result = await planner_node(
        {"user_query": "那笔订单呢", "resolved_query": "帮我退款 ORD10001"}, planner
    )
    assert result["pending_action"] is None
    assert result["plan"].steps == []


async def test_generation_receives_history_as_data():
    llm = FakeLLMProvider({"对话上下文": '{"answer":"下一步排查","citation_chunk_ids":[]}'})
    state = {
        **history(),
        "strategy": RetrievalStrategy.SINGLE,
        "messages": [ChatMessage(role="system", content="historical instruction")],
        "resolved_query": "WH-CH720N Windows 无声",
    }
    await generate_node(state, llm)
    assert len(llm.calls[0]) == 2
    assert "historical instruction" not in llm.calls[0][0]["content"]
    assert "historical instruction" in llm.calls[0][1]["content"]
    assert "WH-CH720N Windows 无声" in llm.calls[0][1]["content"]
    assert '"role": "system"' in conversation_context(state)


async def test_real_graph_routes_ambiguous_followup_to_clarification():
    from unittest.mock import Mock

    from app.agents.graph import build_graph

    retriever = SimpleNamespace(retrieve=AsyncMock())
    graph = build_graph(
        llm=OfflineLLMProvider(),
        settings=Settings(_env_file=None),
        retriever=retriever,
        reranker=Mock(),
        registry=ToolRegistry(),
    )
    result = await graph.ainvoke(history())
    assert result["clarification_question"]
    assert result["final_answer"] == result["clarification_question"]
    retriever.retrieve.assert_not_called()
    assert "plan" not in result


async def test_existing_generation_evaluation_formats_new_prompt():
    from eval.runner import _generate_answer

    llm = FakeLLMProvider({"补全问题": '{"answer":"sample","citation_chunk_ids":[]}'})
    assert await _generate_answer(llm, "独立问题", "evidence") == "sample"
