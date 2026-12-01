"""LangGraph state machine that wires the agent nodes together."""

from __future__ import annotations

from functools import partial
from typing import cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.nodes.context import resolve_context_node
from app.agents.nodes.executor import executor_node
from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node, refuse_node
from app.agents.nodes.guardrail import guardrail_node
from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.layered_memory import layered_memory_node
from app.agents.nodes.memory import memory_node
from app.agents.nodes.planner import Planner, planner_node
from app.agents.nodes.retrieval import retrieval_node
from app.agents.nodes.router import clause_intent, fixed_route, intent_node, router_node
from app.agents.nodes.task import update_task_node
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker
from app.memory.episode_index import EpisodeIndex
from app.providers.base import LLMProvider
from app.retrieval.adaptive import AdaptiveRouter, rule_based_complexity
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.retrieval import RetrievedChunk
from app.tasks.support_intake import needs_support_workflow, support_intake_node
from app.tools.registry import ToolRegistry


# 条件边只读取 strategy；complexity 不单独参与分支，缺省时按 SINGLE 处理。
def _route_after_complexity(state: AgentState) -> str:
    strategy = state.get("strategy") or RetrievalStrategy.SINGLE  # single兜底
    intent = state.get("intent")
    if strategy == RetrievalStrategy.AGENT and intent and intent.subrequests:
        return "fulfill_subrequests"
    mapping = {
        RetrievalStrategy.DIRECT: "generate_answer",
        RetrievalStrategy.REFUSE: "refuse_answer",
        RetrievalStrategy.SINGLE: "retrieve_docs",
        RetrievalStrategy.MULTI: "retrieve_docs",
        RetrievalStrategy.AGENT: "support_intake",
    }
    # SINGLE 和 MULTI 都进入 retrieve_docs，具体深度由节点内的 strategy 分支决定。
    return mapping[strategy]


def build_graph(
    *,
    llm: LLMProvider,
    settings: Settings,
    retriever: HybridRetriever,
    reranker: DocumentReranker,
    registry: ToolRegistry,
    episode_index: EpisodeIndex | None = None,
    layered_memory_enabled: bool = False,
) -> CompiledStateGraph:
    # 分类器在构图时创建；线上走 LLM，离线或异常时走规则，覆盖层由构造参数控制。
    classifier = IntentClassifier(llm)
    # AdaptiveRouter 选择 direct/single/multi/agent/refuse 五种路径之一。
    adaptive = AdaptiveRouter(llm)
    # 同一个改写器同时供单跳检索节点和多跳 Self-RAG 使用。
    rewriter = QueryRewriter(llm)
    # 普通检索节点与 Self-RAG 共用同一个 reranker；Self-RAG 只在 MULTI 时调用。
    self_rag = SelfRAGLoop(retriever, reranker, rewriter, llm, settings)
    planner = Planner(llm, registry)
    checker = FaithfulnessChecker(llm)

    support_enabled = settings.knowledge_profile == "headphones_v1"
    recall = partial(layered_memory_node, settings=settings, index=episode_index)
    resolve = partial(resolve_context_node, llm=llm, settings=settings)
    support = partial(support_intake_node, registry=registry, enabled=support_enabled)
    retrieve = partial(
        retrieval_node,
        retriever=retriever,
        reranker=reranker,
        rewriter=rewriter,
        self_rag=self_rag,
        settings=settings,
    )
    plan = partial(planner_node, planner=planner)
    execute = partial(executor_node, registry=registry, settings=settings, evaluator=self_rag)
    answer = partial(generate_node, llm=llm, settings=settings)
    verify = partial(faithfulness_node, checker=checker, llm=llm)

    async def fulfill_subrequests(state: AgentState) -> dict:
        """Execute independent, verbatim goals and preserve each checked answer."""
        parent = state["intent"]
        assert parent
        answers, citations, tools = [], {}, []
        retrieved: dict[str, RetrievedChunk] = {}
        evidence: dict[str, RetrievedChunk] = {}
        updates: dict = {}
        refused = True
        for part in parent.subrequests:
            label = clause_intent(parent, part)
            child: AgentState = {
                "user_query": part,
                "intent": label,
                "user_id": state["user_id"],
                "session_id": state["session_id"],
                "trace_id": state["trace_id"],
                "messages": state.get("messages", []),
                "summary": state.get("summary", ""),
                "task": updates.get("task", state.get("task")),
                "support_draft": updates.get("support_draft", state.get("support_draft")),
                "support_draft_version": state.get("support_draft_version", 0),
                "memory_summary_failed": state.get("memory_summary_failed", False),
                "recent_products": state.get("recent_products", []),
            }
            if layered_memory_enabled:
                child.update(cast(AgentState, await recall(child)))
            if not needs_support_workflow(child):
                child.update(cast(AgentState, await update_task_node(child)))
                child.update(cast(AgentState, await resolve(child)))
            local = fixed_route(child, support_enabled) or rule_based_complexity(part, label)
            child["complexity"] = local
            child["strategy"] = local.strategy
            if (
                local.strategy == RetrievalStrategy.AGENT
                and support_enabled
                and needs_support_workflow(child)
            ):
                child["strategy"] = RetrievalStrategy.AGENT
                child.update(cast(AgentState, await support(child)))
            if not (
                child.get("support_handled")
                or child.get("memory_reply")
                or child.get("clarification_question")
            ):
                if local.strategy in {RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI}:
                    child.update(cast(AgentState, await retrieve(child)))
                elif local.strategy == RetrievalStrategy.AGENT:
                    child.update(cast(AgentState, await plan(child)))
                    child.update(cast(AgentState, await execute(child)))
                elif local.strategy == RetrievalStrategy.REFUSE:
                    child.update(cast(AgentState, await refuse_node(child)))
            if not child.get("refused"):
                child.update(cast(AgentState, await answer(child)))
                child.update(cast(AgentState, await verify(child)))
            if any(
                child.get(key) and updates.get(key)
                for key in ("device_change", "preference_change")
            ):
                return {
                    "final_answer": "请分两条发送这些画像更新，以便分别记录来源。",
                    "citations": [],
                }
            if child.get("pending_action") and updates.get("pending_action"):
                return {
                    "final_answer": "本轮涉及多项需确认的操作，请指定先办理哪一项。",
                    "citations": [],
                }
            answers.append(child["final_answer"] or "")
            citations.update({c.chunk_id: c for c in child.get("citations", [])})
            retrieved.update({c.chunk_id: c for c in child.get("retrieved_chunks", [])})
            evidence.update({c.chunk_id: c for c in child.get("evidence_chunks", [])})
            tools.extend(child.get("tool_results", []))
            refused = refused and bool(child.get("refused"))
            for key in (
                "pending_action",
                "device_change",
                "preference_change",
                "displayed_products",
            ):
                if value := child.get(key):
                    updates[key] = value
            for key in ("task", "support_draft"):
                if child.get(key + "_changed"):
                    updates[key] = child.get(key)
                    updates[key + "_changed"] = True
        return {
            **updates,
            "final_answer": "\n\n".join(answers),
            "citations": list(citations.values()),
            "retrieved_chunks": list(retrieved.values()),
            "evidence_chunks": list(evidence.values()),
            "tool_results": tools,
            "refused": refused,
        }

    graph = StateGraph(AgentState)
    graph.add_node("apply_guardrail", guardrail_node)
    graph.add_node("classify_intent", partial(intent_node, classifier=classifier))
    if layered_memory_enabled:
        graph.add_node("read_layered_memory", recall)
    graph.add_node("update_task", update_task_node)
    graph.add_node("resolve_context", resolve)
    graph.add_node(
        "route_complexity", partial(router_node, router=adaptive, support_enabled=support_enabled)
    )
    graph.add_node("support_intake", support)
    graph.add_node("retrieve_docs", retrieve)
    graph.add_node("plan_tasks", plan)
    graph.add_node("execute_tools", execute)
    graph.add_node("fulfill_subrequests", fulfill_subrequests)
    graph.add_node("generate_answer", answer)
    graph.add_node("refuse_answer", refuse_node)
    graph.add_node("check_faithfulness", verify)
    graph.add_node("record_turn", memory_node)

    def after_guardrail(state: AgentState) -> str:
        if state.get("refused"):
            return "refuse_answer"
        return "plan_tasks" if state.get("confirmed_action") else "classify_intent"

    graph.add_edge(START, "apply_guardrail")
    graph.add_conditional_edges(
        "apply_guardrail", after_guardrail, ["refuse_answer", "plan_tasks", "classify_intent"]
    )
    graph.add_edge(
        "classify_intent", "read_layered_memory" if layered_memory_enabled else "update_task"
    )
    if layered_memory_enabled:
        graph.add_edge("read_layered_memory", "update_task")
    graph.add_edge("update_task", "resolve_context")
    graph.add_edge("resolve_context", "route_complexity")
    graph.add_conditional_edges(
        "route_complexity",
        _route_after_complexity,
        [
            "generate_answer",
            "refuse_answer",
            "retrieve_docs",
            "support_intake",
            "fulfill_subrequests",
        ],
    )
    graph.add_conditional_edges(
        "support_intake",
        lambda state: "generate_answer" if state.get("support_handled") else "plan_tasks",
        ["generate_answer", "plan_tasks"],
    )
    graph.add_edge("fulfill_subrequests", "record_turn")
    graph.add_edge("retrieve_docs", "generate_answer")
    graph.add_edge("plan_tasks", "execute_tools")
    graph.add_edge("execute_tools", "generate_answer")
    graph.add_edge("generate_answer", "check_faithfulness")
    graph.add_edge("refuse_answer", "record_turn")
    graph.add_edge("check_faithfulness", "record_turn")
    graph.add_edge("record_turn", END)
    return graph.compile()
