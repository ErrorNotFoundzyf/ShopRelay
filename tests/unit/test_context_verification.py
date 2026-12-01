"""Bounded reference review recovers observed omissions without forcing an object."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.context import resolve_context_node
from app.core.exceptions import LLMProviderError
from app.providers.base import LLMResponse
from app.providers.fake import FakeLLMProvider
from app.schemas.chat import ChatMessage
from app.schemas.common import TokenUsage


def state(identifier="WH-CH720N"):
    return {
        "user_query": "它现在是什么状态？",
        "messages": [ChatMessage(role="user", content=f"我想先核对{identifier}的情况。")],
    }


def payload(query, *, clarify=False):
    return json.dumps(
        {
            "resolved_query": query,
            "needs_clarification": clarify,
            "clarification_question": "请说明你指的是哪一个对象。" if clarify else "",
        },
        ensure_ascii=False,
    )


def provider(first, review):
    return FakeLLMProvider({"初稿数据：": review, "": first})


async def test_saved_business_failure_is_reviewed_without_repeating_model_question():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/context_reference_failure.json").read_text(
            encoding="utf-8"
        )
    )
    context = {
        **fixture["state"],
        "messages": [ChatMessage(**message) for message in fixture["state"]["messages"]],
    }
    llm = provider(fixture["raw_failed_output"], payload("WH-CH720N：" + context["user_query"]))
    result = await resolve_context_node(context, llm)
    assert result["clarification_question"] == ""
    assert len(llm.calls) == 2
    assert all(
        value in result["resolved_query"]
        for value in [
            *fixture["expected"]["required_identifiers"],
            *fixture["expected"]["required_query_anchors"],
        ]
    )


@pytest.mark.parametrize("identifier", ["WH-CH720N", "WH-1000XM5", "ORD72001"])
async def test_review_recovers_existing_reference_without_fixed_product_or_order(identifier):
    llm = provider(
        payload("它现在是什么状态？", clarify=True), payload(f"{identifier}现在是什么状态？")
    )
    update = await resolve_context_node(
        {**state(identifier), "token_usage": TokenUsage(total_tokens=2)}, llm
    )
    assert update["clarification_question"] == ""
    assert identifier in update["resolved_query"]
    assert update["token_usage"].total_tokens == 18
    assert len(llm.calls) == 2
    assert "初稿数据：" in llm.calls[1][-1]["content"]
    assert all(len(call) == 2 for call in llm.calls)


async def test_correct_single_reference_uses_only_one_call():
    llm = provider(payload("WH-CH720N现在是什么状态？"), "unused")
    update = await resolve_context_node(state(), llm)
    assert update["clarification_question"] == ""
    assert len(llm.calls) == 1


@pytest.mark.parametrize("comparison", [False, True])
async def test_review_distinguishes_ambiguous_singular_from_explicit_comparison(comparison):
    both = "WH-CH720N与WH-1000XM5有什么差别？"
    llm = provider(
        payload(both), payload(both if comparison else "它现在是什么状态？", clarify=not comparison)
    )
    context = {
        "user_query": "刚才两款有什么差别？" if comparison else "它现在是什么状态？",
        "messages": [ChatMessage(role="user", content="我有WH-CH720N和WH-1000XM5。")],
    }
    update = await resolve_context_node(context, llm)
    assert bool(update["clarification_question"]) is not comparison
    assert len(llm.calls) == 2
    if comparison:
        assert all(
            identifier in update["resolved_query"] for identifier in ["WH-CH720N", "WH-1000XM5"]
        )


async def test_unknown_switch_stays_a_clarification_instead_of_inheriting_old_model():
    query = "换另一副耳机，它现在是什么状态？"
    llm = provider(payload(query, clarify=True), payload(query, clarify=True))
    update = await resolve_context_node({**state(), "user_query": query}, llm)
    assert update["clarification_question"]
    assert "WH-CH720N" not in update["resolved_query"]
    assert len(llm.calls) == 2


async def test_new_explicit_identifier_wins_and_chinese_boundaries_are_checked():
    query = "不是刚才那款，我现在问WH-1000XM5的情况。"
    good = provider(payload("WH-1000XM5现在是什么状态？"), "unused")
    update = await resolve_context_node({**state(), "user_query": query}, good)
    assert update["clarification_question"] == ""
    assert "WH-CH720N" not in update["resolved_query"]
    assert len(good.calls) == 1
    bad = provider(payload("WH-CH720N现在是什么状态？"), "unused")
    assert (await resolve_context_node({**state(), "user_query": query}, bad))[
        "clarification_question"
    ]
    assert len(bad.calls) == 1


async def test_independent_topic_is_not_forced_to_use_old_product():
    query = "先不讨论这款产品，账户密码忘了怎么办？"
    answer = payload("账户密码忘了怎么办？")
    llm = provider(answer, answer)
    update = await resolve_context_node({**state(), "user_query": query}, llm)
    assert update["resolved_query"] == "账户密码忘了怎么办？"
    assert update["clarification_question"] == ""
    assert len(llm.calls) == 2


@pytest.mark.parametrize(
    "failure",
    [
        "broken JSON",
        '{"needs_clarification":false}',
        payload("ORD99999现在是什么状态？"),
        LLMProviderError("private failure"),
    ],
)
async def test_review_failure_clarifies_and_never_loops_or_exposes_private_output(failure):
    second = (
        failure
        if isinstance(failure, Exception)
        else LLMResponse(failure, TokenUsage(total_tokens=8))
    )
    llm = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                LLMResponse(
                    payload("它现在是什么状态？", clarify=True), TokenUsage(total_tokens=8)
                ),
                second,
            ]
        )
    )
    update = await resolve_context_node(state(), llm)
    assert update["clarification_question"]
    assert update["resolved_query"] == state()["user_query"]
    assert update["token_usage"].total_tokens == (8 if isinstance(failure, Exception) else 16)
    assert llm.generate.await_count == 2
    assert "private" not in str(update)


async def test_initial_invented_identifier_is_rejected_without_review():
    llm = provider(payload("ORD99999现在是什么状态？"), "unused")
    update = await resolve_context_node(state(), llm)
    assert update["clarification_question"]
    assert update["resolved_query"] == state()["user_query"]
    assert len(llm.calls) == 1


async def test_incomplete_history_skips_both_calls():
    llm = provider("unused", "unused")
    assert (await resolve_context_node({**state(), "memory_backlog": True}, llm))[
        "clarification_question"
    ]
    assert not llm.calls


@pytest.mark.parametrize("ambiguous", [False, True])
async def test_real_graph_reviews_reference_before_retrieval_and_never_creates_a_task(ambiguous):
    from app.agents.graph import build_graph
    from app.config.settings import Settings
    from app.tools.registry import ToolRegistry

    first = (
        payload("WH-CH720N与WH-1000XM5充电时能播放吗？")
        if ambiguous
        else payload("耳机充电时能播放吗？", clarify=True)
    )
    reviewed = (
        payload("它充电时能播放吗？", clarify=True)
        if ambiguous
        else payload("WH-CH720N充电时能播放吗？")
    )
    llm = provider(first, reviewed)
    # Only context calls match these keys; other graph LLM stages use normal fake fallback.
    llm.canned = {"初稿数据：": reviewed, "历史数据：": first}
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    graph = build_graph(
        llm=llm,
        settings=Settings(_env_file=None, app_env="testing"),
        retriever=retriever,
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        registry=ToolRegistry(),
    )
    history_text = "我有WH-CH720N和WH-1000XM5。" if ambiguous else "WH-CH720N的充电温度是多少？"
    result = await graph.ainvoke(
        {
            "user_query": "它充电时能播放吗？",
            "messages": [ChatMessage(role="user", content=history_text)],
        }
    )
    assert result.get("task") is None
    assert result.get("pending_action") is None
    if ambiguous:
        assert result["clarification_question"]
        retriever.retrieve.assert_not_called()
    else:
        assert result["clarification_question"] == ""
        assert "WH-CH720N" in retriever.retrieve.await_args.args[0]
