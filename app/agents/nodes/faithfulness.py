"""Self-RAG faithfulness check and answer self-correction."""

from __future__ import annotations

from app.agents.nodes.generate import AnswerPayload, _extractive_fallback, _offline_answer
from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.guardrails.hallucination import FaithfulnessChecker, FaithfulnessResult
from app.memory.context import contextual_query
from app.observability.metrics import HALLUCINATION_FLAGS
from app.observability.performance import measured
from app.prompts.faithfulness import SELF_CORRECT_SYSTEM, SELF_CORRECT_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.evidence import (
    format_evidence,
    format_tool_results,
    visible_chunks,
    visible_tool_results,
    with_partial_scope,
)
from app.schemas.retrieval import Citation, RetrievedChunk


@measured("correction")
async def self_correct_answer(
    *,
    llm: LLMProvider,
    checker: FaithfulnessChecker,
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
    tool_results_text: str,
    first_result: FaithfulnessResult,
    citation_ids: set[str] | None = None,
) -> tuple[str, FaithfulnessResult, bool]:
    """LLM rewrite once, then extractive fallback. Returns (answer, judge, corrected)."""
    chunks = visible_chunks(chunks)
    evidence = format_evidence(chunks)
    try:
        response = await llm.generate(
            [
                {"role": "system", "content": SELF_CORRECT_SYSTEM},
                {
                    "role": "user",
                    "content": SELF_CORRECT_USER.format(
                        query=query,
                        answer=answer,
                        critique=first_result.rationale
                        or ",".join(first_result.hallucinated_spans),
                        evidence=evidence,
                        tool_results=tool_results_text or "(无)",
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        payload = parse_model(response.content, AnswerPayload)
        rewritten = payload.answer
        judged = await checker.check(
            query=query,
            answer=rewritten,
            chunks=chunks,
            tool_results_text=tool_results_text,
        )
        if judged.supported:
            if citation_ids is not None:
                citation_ids.clear()
                citation_ids.update(set(payload.citation_chunk_ids) & {c.chunk_id for c in chunks})
            return rewritten, judged, True
    except (LLMProviderError, LLMOutputError):
        pass
    patched = _extractive_fallback(query, evidence, tool_results_text)
    if citation_ids is not None:
        citation_ids.clear()
        if chunks:
            citation_ids.add(chunks[0].chunk_id)
    judged = await checker.check(
        query=query,
        answer=patched,
        chunks=chunks,
        tool_results_text=tool_results_text,
    )
    return patched, judged, True


async def faithfulness_node(
    state: AgentState, checker: FaithfulnessChecker, llm: LLMProvider
) -> dict:
    answer = state.get("final_answer") or ""
    if state.get("support_handled"):
        # These replies render validated server facts or explicit user intake fields.
        return {}
    if state.get("memory_reply") or state.get("catalog_rendered"):
        return {}
    if (
        state.get("refused")
        or state.get("clarification_question")
        or state.get("pending_action")
        or (state.get("extra") or {}).get("missing_order_id")
    ):
        # 拒答没有事实主张；待确认动作不能被改写；缺订单号也不应编造事实。
        # 跳过检查时返回空字典，答案、引用和其他状态保持原样。
        return {}
    chunks = visible_chunks(state.get("evidence_chunks", state.get("retrieved_chunks") or []))
    tools = visible_tool_results(state.get("tool_results") or [], chunks)
    if isinstance(llm, OfflineLLMProvider) or state.get("strategy") == RetrievalStrategy.DIRECT:
        # 离线模式答案由确定性模板产生；DIRECT 没有检索证据，二者都不做忠实度裁判。
        return {}
    if state.get("strategy") in {RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI} and not chunks:
        # 应该检索却没有证据时直接拒答，避免让生成模型凭参数知识补事实。
        return {
            "final_answer": "现有资料不足，暂时无法可靠回答。请补充具体商品或政策信息。",
            "citations": [],
            "refused": True,
        }
    tool_text = format_tool_results(tools, chunks)
    # 裁判同时看工具结果，因为订单状态、物流等事实可能来自 Tool 而不是文档切片。
    result = await checker.check(
        query=contextual_query(state),
        answer=answer,
        chunks=chunks,
        tool_results_text=tool_text,
    )
    extra = {"faithfulness": result.model_dump(), "self_corrected": False}
    if result.supported:
        # 仅记录判定结果，不修改原答案和引用。
        return {"extra": extra}
    # 统计的是“首轮裁判拒绝了当前答案”的次数，不是最终幻觉率：
    # 若随后自纠错通过，这个计数仍保留，因此不能直接拿它当最终答案的幻觉率。
    HALLUCINATION_FLAGS.inc()
    if result.rationale == "checker_unavailable":
        # 裁判不可用时退回抽取式答案：宁可少说，也不保留无法验证的生成内容。
        fallback_answer, citation_ids = _offline_answer(
            {**state, "retrieved_chunks": chunks, "tool_results": tools}
        )
        citations = [
            Citation.from_chunk(chunk) for chunk in chunks if chunk.chunk_id in citation_ids
        ]
        return {
            "final_answer": with_partial_scope(fallback_answer, state.get("evidence_assessment")),
            "citations": citations,
            "extra": extra,
        }
    # A rewritten answer must not retain the original answer's stale citations.
    corrected_citation_ids: set[str] = set()
    patched, judged, corrected = await self_correct_answer(
        llm=llm,
        checker=checker,
        query=contextual_query(state),
        answer=answer,
        chunks=chunks,
        tool_results_text=tool_text,
        first_result=result,
        citation_ids=corrected_citation_ids,
    )
    extra = {"faithfulness": judged.model_dump(), "self_corrected": corrected}
    if not judged.supported:
        # 自纠错只尝试一次；二次仍无证据支撑就拒答，不再把原答案返回给用户。
        return {
            "final_answer": "现有证据不足，暂时无法给出可靠答复。请补充信息或转人工。",
            "citations": [],
            "refused": True,
            "extra": extra,
        }
    return {
        "final_answer": with_partial_scope(patched, state.get("evidence_assessment")),
        "extra": extra,
        "citations": [
            Citation.from_chunk(c) for c in chunks if c.chunk_id in corrected_citation_ids
        ],
    }
