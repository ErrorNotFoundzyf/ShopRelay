"""Intent and complexity routing nodes."""

from __future__ import annotations

import json
import re
import time

from app.agents.nodes.intent import IntentClassifier, rule_based_intent
from app.agents.state import AgentState
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.memory.context import contextual_query, conversation_context
from app.memory.preference import device_statement, preference_command
from app.retrieval.adaptive import AdaptiveRouter, rule_based_complexity
from app.schemas.agent import ComplexityResult, IntentResult, TurnMeaning
from app.schemas.common import LatencyBreakdown
from app.tasks.support_intake import needs_support_workflow


def _latency(state: AgentState) -> LatencyBreakdown:
    # 复用已有对象并原地补分段，再显式返回该键，避免覆盖其他节点记录过的延迟。
    return state.get("latency") or LatencyBreakdown()


_IDENTIFIER = re.compile(r"ORD\d+|tkt_[0-9a-f]+|SKU-[A-Z0-9-]+|W[HF]-[A-Z0-9-]+", re.I)
_QUALIFIER = re.compile(r"如果|假如|不能|不想|不要|不允许|不可以|别|并非|不再|没有|还没|不准")


def _ground_meaning(meaning: TurnMeaning, original: str) -> None:
    """Keep exact identifiers and explicit qualifications in the read-only rewrite."""
    rewrite = meaning.normalized_query

    def ids(text: str) -> set[str]:
        return {item.upper() for item in _IDENTIFIER.findall(text)}

    if ids(original) != ids(rewrite) or any(q not in rewrite for q in _QUALIFIER.findall(original)):
        meaning.normalized_query = ""
    if meaning.constraint_quote not in original:
        meaning.constraint_quote = ""
    if not ids(meaning.memory_query) <= ids(original):
        meaning.memory_query = ""


async def intent_node(state: AgentState, classifier: IntentClassifier) -> dict:
    # 这里只识别意图，不决定检索深度；结果写入 state 供 router_node 使用。
    started = time.perf_counter()
    # 分类结果包含 label/confidence/rationale/version，原样写入 state。
    query = state["user_query"]
    context = json.loads(conversation_context(state))
    if task := state.get("task"):
        context["task"] = task.model_dump(mode="json")
    if draft := state.get("support_draft"):
        context["draft"] = {"phase": draft.phase, "awaiting": draft.awaiting_field}
    intent = await classifier.classify(query, history=json.dumps(context, ensure_ascii=False))
    # Accept only a full partition of the verbatim request, including its qualifiers.
    parts = intent.subrequests
    joiners = r"(?:[，,。？?；;\s]+(?:顺便|另外|同时|还有|并且|以及)?|顺便|另外|同时|还有|并且|以及)[，,。？?；;\s]*"
    if (
        len(parts) < 2
        or any(not p.strip() for p in parts)
        or not re.fullmatch(joiners.join(re.escape(p) for p in parts) + r"[。？?！!\s]*", query)
    ):
        parts = re.split(r"[，,。；;？?]\s*(?:顺便|另外|同时)(?:再)?", query)
    if len(parts) > 6 or re.search(r"如果|假如|除非|要是", query):
        parts = []
    intent.subrequests = [p.strip() for p in parts if p.strip()] if len(parts) > 1 else []
    _ground_meaning(intent, query)
    for part in intent.subrequests:
        if meaning := intent.clause_meanings.get(part):
            _ground_meaning(meaning, part)

    latency = _latency(state)
    latency.intent_ms = (time.perf_counter() - started) * 1000
    return {"intent": intent, "latency": latency}


def clause_intent(parent: IntentResult, part: str) -> IntentResult:
    """Use the same classification response for each validated original clause."""
    if meaning := parent.clause_meanings.get(part):
        return IntentResult(
            **meaning.model_dump(),
            confidence=parent.confidence,
            prompt_version=parent.prompt_version,
        )
    return rule_based_intent(part)


def fixed_route(state: AgentState, support_enabled: bool) -> ComplexityResult | None:
    """Apply business constraints before using adaptive model routing."""
    intent = state["intent"]
    assert intent
    if intent.label == IntentLabel.OUT_OF_SCOPE:
        return rule_based_complexity(state["user_query"], intent)
    if intent.subrequests:
        for part in intent.subrequests:
            goal = clause_intent(intent, part)
            clause: AgentState = {**state, "user_query": part, "intent": goal}
            choice = fixed_route(clause, support_enabled) or rule_based_complexity(part, goal)
            if (
                choice.strategy == RetrievalStrategy.AGENT
                or goal.memory_needs
                or preference_command(part)
                or device_statement(part)
            ):
                return ComplexityResult(
                    complexity=QueryComplexity.TOOL_REQUIRED,
                    strategy=RetrievalStrategy.AGENT,
                    confidence=1,
                    rationale="compound_business_request",
                )
        return ComplexityResult(
            complexity=QueryComplexity.MULTI_HOP,
            strategy=RetrievalStrategy.MULTI,
            confidence=1,
            rationale="compound_knowledge_request",
        )
    if state.get("confirmed_action"):
        return ComplexityResult(
            complexity=QueryComplexity.TOOL_REQUIRED,
            strategy=RetrievalStrategy.AGENT,
            confidence=1.0,
            rationale="confirmed_action",
        )
    if state.get("clarification_question") or state.get("memory_reply"):
        return ComplexityResult(
            complexity=QueryComplexity.SIMPLE,
            strategy=RetrievalStrategy.DIRECT,
            confidence=1,
            rationale="clarification" if state.get("clarification_question") else "memory_result",
        )
    if support_enabled and needs_support_workflow(state):
        return ComplexityResult(
            complexity=QueryComplexity.TOOL_REQUIRED,
            strategy=RetrievalStrategy.AGENT,
            confidence=1,
            rationale="business_workflow",
        )
    elif (
        state.get("task_context_applies")
        and state.get("task") is not None
        and intent.label != IntentLabel.OUT_OF_SCOPE
    ):
        return ComplexityResult(
            complexity=QueryComplexity.SINGLE_HOP,
            strategy=RetrievalStrategy.SINGLE,
            confidence=1,
            rationale="active_troubleshooting",
        )
    elif intent.label == IntentLabel.RECOMMENDATION or (
        state.get("referenced_product")
        and intent.label
        not in {IntentLabel.OUT_OF_SCOPE, IntentLabel.REFUND, IntentLabel.RETURN_EXCHANGE}
        and any(
            cue in state["user_query"]
            for cue in ("是什么", "叫什么", "有货", "库存", "价格", "多少钱")
        )
        and not any(
            cue in state["user_query"] for cue in ("政策", "退", "保修", "而且", "同时", "并且")
        )
    ):
        return ComplexityResult(
            complexity=QueryComplexity.TOOL_REQUIRED,
            strategy=RetrievalStrategy.AGENT,
            confidence=1,
            rationale="catalog_lookup",
        )
    return None


async def router_node(
    state: AgentState, router: AdaptiveRouter, *, support_enabled: bool = True
) -> dict:
    started = time.perf_counter()
    intent = state["intent"]
    assert intent
    complexity = fixed_route(state, support_enabled) or await router.route(
        contextual_query(state), intent
    )
    latency = _latency(state)
    latency.routing_ms = (time.perf_counter() - started) * 1000
    return {
        # 图只按 strategy 选节点；complexity 是解释性标签，供展示和观测。
        "complexity": complexity,
        "strategy": complexity.strategy,
        "query_complexity": complexity.complexity,
        "latency": latency,
    }
