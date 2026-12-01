"""Answer generation and refusal nodes."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import cast

from pydantic import BaseModel, Field

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.memory.context import context_variants, contextual_query
from app.memory.request_budget import fitting_messages
from app.memory.summarizer import ConversationSummarizer
from app.observability.performance import measured
from app.prompts.answer import ANSWER_SYSTEM, ANSWER_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.evidence import (
    answer_chunks,
    format_evidence,
    format_tool_results,
    unresolved_scope,
    validate_aspects,
    visible_chunks,
    visible_tool_results,
    with_partial_scope,
)
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.schemas.retrieval import Citation, EvidenceAssessment, RetrievedChunk

logger = logging.getLogger(__name__)


def _answer_views(
    state: AgentState,
    chunks: list[RetrievedChunk],
    assessment: EvidenceAssessment | None,
) -> Iterator[tuple[list[RetrievedChunk], list[dict[str, str]]]]:
    intent = state.get("intent")
    strategy = state.get("strategy") or RetrievalStrategy.DIRECT
    raw_tools = state.get("tool_results") or []
    scope = ""
    if assessment is not None and assessment.aspects:
        scope = "\n\n本轮问题覆盖范围（仅用于限制回答，不是新增事实）：\n" + json.dumps(
            {
                "status": assessment.status,
                "aspects": [aspect.model_dump() for aspect in assessment.aspects],
            },
            ensure_ascii=False,
        )

    def render(history: str, selected: list[RetrievedChunk]) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": ANSWER_SYSTEM},
            {
                "role": "user",
                "content": ANSWER_USER.format(
                    query=state["user_query"],
                    resolved_query=contextual_query(state),
                    conversation=history,
                    intent=intent.label.value if intent else "unknown",
                    strategy=strategy.value,
                    evidence=format_evidence(selected),
                    tool_results=format_tool_results(raw_tools, selected) if raw_tools else "(无)",
                )
                + scope,
            },
        ]

    for history in context_variants(state):
        yield chunks, render(history, chunks)
    if assessment is None:
        return
    needed = {chunk_id for aspect in assessment.aspects for chunk_id in aspect.chunk_ids}
    if not needed:
        return
    selected = [chunk for chunk in chunks if chunk.chunk_id in needed]
    if selected and len(selected) < len(chunks):
        yield selected, render(history, selected)


async def _fit_answer(
    state: AgentState,
    chunks: list[RetrievedChunk],
    assessment: EvidenceAssessment | None,
    llm: LLMProvider,
    settings: Settings,
):
    """Compress complete old exchanges if evidence makes the final payload too large."""
    view = cast(AgentState, dict(state))
    while True:
        try:
            return fitting_messages(
                _answer_views(view, chunks, assessment), settings, max_tokens=700, temperature=0.2
            )
        except LLMProviderError:
            messages = view.get("messages", [])
            cut = min(8, len(messages))
            while cut and messages[cut - 1].role != "assistant":
                cut -= 1
            if not cut:
                raise
            # Check whether even an empty history could leave room for required evidence.
            minimum: AgentState = {**view, "messages": [], "summary": ""}
            fitting_messages(
                _answer_views(minimum, chunks, assessment),
                settings,
                max_tokens=700,
                temperature=0.2,
            )
            view["summary"] = await ConversationSummarizer(llm).summarize(
                messages[:cut], previous_summary=view.get("summary", "")
            )
            view["messages"] = messages[cut:]


class AnswerPayload(BaseModel):
    # 模型输出必须带答案、引用 ID 和拒答标记；引用 ID 随后还要过白名单。
    answer: str
    # 模型可能返回不存在的 ID，不能直接转成 Citation。
    citation_chunk_ids: list[str] = Field(default_factory=list)
    # 模型可以主动拒答；边界拒答还由 refuse_node 和上游护栏负责。
    refused: bool = False


@measured("answer")
async def generate_node(
    state: AgentState, llm: LLMProvider, settings: Settings | None = None
) -> dict:
    started = time.perf_counter()
    if memory_reply := state.get("memory_reply"):
        return {"final_answer": memory_reply, "citations": [], "refused": False}
    if state.get("support_reply"):
        return {"final_answer": state["support_reply"], "citations": [], "refused": False}
    support_results = [
        r
        for r in state.get("tool_results") or []
        if r.success
        and r.name
        in {"create_support_ticket", "add_support_information", "withdraw_support_ticket"}
    ]
    if support_results:
        from app.schemas.support import SupportTicket
        from app.tasks.support_intake import ticket_text

        ticket = SupportTicket.model_validate(support_results[-1].output["ticket"])
        return {
            "final_answer": ticket_text(ticket),
            "citations": [],
            "refused": False,
            "support_handled": True,
        }
    if state.get("clarification_question"):
        return {"final_answer": state["clarification_question"], "citations": [], "refused": False}
    chunks = visible_chunks(state.get("retrieved_chunks") or [])
    # 生成节点只消费 state 中已有结果，不在这里重新检索或精排。
    tools = visible_tool_results(state.get("tool_results") or [], chunks)
    if tools and all(not tool.success for tool in tools):
        # 工具全部失败时直接返回可操作提示，不让模型凭空补数据。
        return {
            "final_answer": "暂时无法查到相关业务数据，请核对订单号或稍后重试。",
            "citations": [],
        }
    pending = state.get("pending_action")
    if (state.get("extra") or {}).get("missing_order_id"):
        # 缺少订单号时先要求补参数，不提前给出政策结论。
        return {"final_answer": "请提供要处理的订单号，确认后我才能继续。", "citations": []}
    # 待确认提案优先于普通答案生成：这一轮只返回“准备做什么”，不执行写操作。
    if pending:
        # summary 由规划器生成，直接作为用户确认文案；不让 LLM 二次改写，
        # 否则模型可能弱化或改变订单号、动作类型和风险说明。
        answer = pending.summary
        latency = state.get("latency") or LatencyBreakdown()
        latency.llm_ms = (time.perf_counter() - started) * 1000
        return {
            # 这是提案而不是执行结果；HTTP 响应中同时会带 pending_action。
            "final_answer": answer,
            # 提案没有检索证据，不能伪造引用。
            "citations": [],
            # 待确认不是拒答，因此 refused=False。
            "refused": False,
            "latency": latency,
        }
    assessment = state.get("evidence_assessment")
    plan = state.get("plan")
    if (
        plan is not None
        and plan.rationale == "catalog_recommendation"
        and any(tool.name == "recommend_products" and tool.success for tool in tools)
    ):
        return {
            "final_answer": _offline_answer(state)[0],
            "citations": [],
            "refused": False,
            "catalog_rendered": True,
        }
    if assessment is not None and assessment.aspects:
        try:
            validate_aspects(contextual_query(state), assessment.aspects, chunks)
        except ValueError:
            return {
                "final_answer": "本轮问题与证据覆盖信息无法核对，暂时不能可靠作答。请重新描述问题或联系人工核实。",
                "citations": [],
                "refused": True,
                "evidence_chunks": [],
            }
    if assessment is not None and (
        assessment.status not in {"sufficient", "partial", "unassessed"}
        or (assessment.status == "unassessed" and not isinstance(llm, OfflineLLMProvider))
    ):
        messages_by_status = {
            "conflicting": "现有资料存在未解决的冲突，暂时不能给出确定结论。请补充适用条件或联系人工核对。",
            "unavailable": "暂时无法完成检索证据核验，请稍后再试或联系人工支持。",
            "irrelevant": "现有资料不足，未找到与所问型号和条件匹配的可靠证据。请核对型号或补充条件。",
        }
        answer = messages_by_status.get(
            assessment.status, "现有资料尚不足以完整回答，请补充条件或联系人工支持。"
        )
        if assessment.status in {"insufficient", "irrelevant"} and unresolved_scope(assessment):
            answer = (
                f"关于{unresolved_scope(assessment)}，本轮资料尚不足以确认。"
                "请核对对应事项的适用资料或联系人工核实。"
            )
        # The judge's speculative gap list is not verified product advice.
        # Keep it for internal retrieval planning, never present it as user steps.
        return {"final_answer": answer, "citations": [], "refused": True, "evidence_chunks": []}
    partial = assessment is not None and assessment.status == "partial"
    if partial:
        chunks = answer_chunks(chunks, assessment)
        tools = visible_tool_results(state.get("tool_results") or [], chunks)
    if state.get("task_context_applies") and not chunks and not tools:
        return {
            "final_answer": "已记录当前排障信息，但现有资料不足以可靠提供该型号的操作步骤。请补充资料或联系人工支持。",
            "citations": [],
            "refused": True,
        }
    # 只取排序后的前 6 条证据；chunk_id 和空行共同标出每条证据边界。
    evidence = format_evidence(chunks)
    # 工具结果转成 JSON，保留字段结构；没有工具时显式写“(无)”。
    tool_text = format_tool_results(tools, chunks) if tools else "(无)"
    if isinstance(llm, OfflineLLMProvider):
        # 离线模式不调用 LLM，答案和引用都来自白名单工具字段或原文。
        answer, citation_ids = _offline_answer(
            {**state, "retrieved_chunks": chunks, "tool_results": tools}
        )
        citations = [
            Citation.from_chunk(chunk) for chunk in chunks if chunk.chunk_id in citation_ids
        ]
        return {
            "final_answer": with_partial_scope(answer, assessment),
            "citations": citations,
            "refused": False,
            "evidence_chunks": chunks,
        }
    views = _answer_views(state, chunks, assessment)
    if settings is not None:
        try:
            chunks, messages, bound = await _fit_answer(state, chunks, assessment, llm, settings)
        except (LLMProviderError, LLMOutputError):
            return {
                "final_answer": "这次问题和相关资料无法在一次请求内完整核对。请拆成更具体的问题，我再逐项确认。",
                "citations": [],
                "refused": True,
                "evidence_chunks": [],
            }
        logger.info("answer_context_budget", extra={"estimated_request_bound": bound})
        evidence = format_evidence(chunks)
        tool_text = format_tool_results(tools, chunks) if tools else "(无)"
    else:
        _, messages = next(views)
    try:
        # 温度 0.2 允许少量自然措辞变化；JSON 格式便于后续校验引用 ID。
        response = await llm.generate(
            messages,
            temperature=0.2,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        payload = parse_model(response.content, AnswerPayload)
        usage = response.usage
    except (LLMProviderError, LLMOutputError):
        # 模型失败时退回抽取式摘要；只把第一条候选作为引用。
        payload = AnswerPayload(
            answer=_extractive_fallback(state["user_query"], evidence, tool_text),
            citation_chunk_ids=[chunks[0].chunk_id] if chunks else [],
        )
        usage = TokenUsage()
    # 后端不会直接使用模型给 ID ，而是先回查实际存在的切片
    # 过滤掉模型编造或不存在的 chunk_id；输出顺序跟随 chunks 而非模型顺序。
    citations = [
        Citation.from_chunk(chunk)
        for chunk in chunks
        if chunk.chunk_id in set(payload.citation_chunk_ids)
    ]
    if partial and not citations:
        # No usable citation: quote supported evidence instead of trusting an uncited claim.
        payload.answer = _extractive_fallback(state["user_query"], evidence, tool_text)
        citations = [Citation.from_chunk(chunks[0])] if chunks else []
    latency = state.get("latency") or LatencyBreakdown()
    latency.llm_ms = (time.perf_counter() - started) * 1000
    # 状态更新会替换 token_usage 键，所以这里显式与上游节点的用量累加。
    prev_usage = state.get("token_usage") or TokenUsage()
    merged = TokenUsage(
        prompt_tokens=prev_usage.prompt_tokens + usage.prompt_tokens,
        completion_tokens=prev_usage.completion_tokens + usage.completion_tokens,
        total_tokens=prev_usage.total_tokens + usage.total_tokens,
    )
    # 生成节点只更新答案、引用、拒答标记、延迟和 token 用量。
    return {
        "final_answer": with_partial_scope(payload.answer, assessment),
        "citations": citations,
        # Partial factual answers must enter faithfulness, even if the model set refused=true.
        "refused": False if partial else payload.refused,
        "latency": latency,
        "token_usage": merged,
        "evidence_chunks": chunks,
    }


async def refuse_node(state: AgentState) -> dict:
    return {
        "final_answer": state.get("final_answer")
        or "这个问题超出电商客服范围，我无法协助。如需购物、订单、物流或售后帮助，请换个问题。",
        "refused": True,
        "citations": [],
    }


def _extractive_fallback(query: str, evidence: str, tool_text: str) -> str:
    if evidence and evidence != "(无检索结果)":
        # 去掉第一条证据的 [chunk_id] 标题行后，截取正文前 240 字作为安全兜底。
        first_evidence = evidence.split("\n\n[", 1)[0]
        snippet = first_evidence.split("\n", 1)[-1][:240].strip()
        return f"暂时无法生成完整答复。相关资料节选：\n\n> {snippet}\n\n请以原文为准。"
    if tool_text and tool_text != "(无)":
        return "已查询到系统数据，但暂时无法可靠地整理答复。请稍后重试或转人工。"
    return "暂时无法基于现有信息给出可靠答复，请补充相关信息或转人工。"


def _offline_answer(state: AgentState) -> tuple[str, set[str]]:
    """Use only retrieved text or whitelisted tool fields when no LLM is configured."""
    # 离线模式只接受白名单字段，避免把任意工具输出或文档内容回显给用户。
    strategy = state.get("strategy")
    if strategy == RetrievalStrategy.DIRECT:
        return "你好，我可以帮你查看商品政策、订单、物流和售后问题。", set()

    for result in reversed(state.get("tool_results") or []):
        if not result.success:
            continue
        data = result.output
        if result.name in {"recommend_products", "search_products"}:
            if data.get("products"):
                return "以下是本轮查到的商品：", set()
            return "没有找到符合本轮条件的商品。", set()
        if result.name == "get_product_detail" and data.get("name") and data.get("sku"):
            answer = f"所指商品是 {data['name']}（{data['sku']}）。"
            if any(word in state["user_query"] for word in ("多少钱", "价格")):
                answer += f"当前价格：{int(data['price_cents']) / 100:.2f} 元。"
            if any(word in state["user_query"] for word in ("有货", "库存")):
                answer += f"当前库存：{data['inventory']}。"
            return answer, set()
        if result.name == "check_inventory" and data.get("sku"):
            return f"商品 {data['sku']} 当前库存：{data['inventory']}。", set()
        if result.name == "cancel_order":
            return f"订单 {data.get('order_id', '')} 已取消。", set()
        if result.name == "create_refund_request":
            return f"订单 {data.get('order_id', '')} 的退款申请已提交，尚不代表款项到账。", set()
        if result.name == "create_return_request":
            return f"订单 {data.get('order_id', '')} 的退货申请已提交，尚不代表退款完成。", set()
        if result.name == "get_order":
            status = {
                "created": "待支付",
                "paid": "已支付",
                "shipped": "已发货",
                "delivered": "已签收",
                "cancelled": "已取消",
                "refunding": "退款中",
                "refunded": "已退款",
            }.get(str(data.get("status")), "未知")
            return f"订单 {data.get('order_id', '')} 当前状态：{status}。", set()
        if result.name == "track_shipment":
            events = data.get("events") or []
            latest = events[-1] if events else None
            label = (
                {"warehouse": "仓库处理中", "in_transit": "运输中", "delivered": "已签收"}.get(
                    str(latest.get("status")), "状态未知"
                )
                if isinstance(latest, dict)
                else "暂无物流轨迹"
            )
            return f"订单 {data.get('order_id', '')} 的物流状态：{label}。", set()
        if result.name == "get_refund_status":
            refunds = data.get("refunds") or []
            if not refunds:
                return "这笔订单暂未查询到退款申请记录。", set()
            first = refunds[0]
            if isinstance(first, dict):
                return (
                    f"查询到退款单 {first.get('refund_id', '')}，当前状态：{first.get('status', '未知')}。",
                    set(),
                )
        if result.name == "search_knowledge":
            found = data.get("chunks") or []
            if found and isinstance(found[0], dict):
                item = found[0]
                title = str(item.get("title") or "相关政策")
                excerpt = str(item.get("content") or "").strip()[:260]
                visible_ids = {c.chunk_id for c in state.get("retrieved_chunks") or []}
                citation_ids = {item["chunk_id"]} if item.get("chunk_id") in visible_ids else set()
                return (
                    f"当前未配置生成模型。找到《{title}》中的资料节选，请核对原文：\n\n> {excerpt}",
                    citation_ids,
                )

    chunks = state.get("retrieved_chunks") or []
    if chunks:
        chunk = chunks[0]
        excerpt = chunk.content.strip()[:260]
        return (
            f"当前未配置生成模型，以下是《{chunk.title}》的资料节选，请核对原文：\n\n> {excerpt}",
            {chunk.chunk_id},
        )
    return (
        "当前无法可靠回答这个问题。请补充相关信息，或联系人工客服。",
        set(),
    )
