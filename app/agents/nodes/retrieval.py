"""Document retrieval node."""

from __future__ import annotations

import logging
import time

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.core.exceptions import LLMProviderError, RetrievalError
from app.memory.context import contextual_query
from app.retrieval.evidence import visible_chunks
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.parallel import retrieve_queries
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.common import LatencyBreakdown
from app.schemas.retrieval import EvidenceAssessment, RetrievedChunk

logger = logging.getLogger(__name__)


async def retrieval_node(
    state: AgentState,
    *,
    retriever: HybridRetriever,
    reranker: DocumentReranker,
    rewriter: QueryRewriter,
    self_rag: SelfRAGLoop,
    settings: Settings,
) -> dict:
    started = time.perf_counter()
    query = contextual_query(state)
    task = state.get("task")
    scope = (
        RetrievalScope.for_task(task)
        if task is not None and state.get("task_context_applies")
        else RetrievalScope.for_query(query)
        if settings.knowledge_profile == "headphones_v1" and settings.retrieval_query_scope_enabled
        else None
    )
    strategy = state.get("strategy")
    # 只有 SINGLE/MULTI 会进入此节点；MULTI 用复杂 top_k，SINGLE 用简单 top_k。
    top_k = (
        settings.retrieval_top_k_complex
        if strategy == RetrievalStrategy.MULTI
        else settings.retrieval_top_k_simple
    )
    # 这里按策略分叉：MULTI 进入 Self-RAG，当前 else 分支对应 SINGLE 单跳检索。
    if strategy == RetrievalStrategy.MULTI:
        # 多跳分支的改写、召回、去重和精排都在 SelfRAGLoop 内部完成。
        outcome = await self_rag.retrieve_with_evidence(query, top_k=top_k, scope=scope)
        chunks, assessment, trace = outcome.chunks, outcome.assessment, outcome.trace
        rewritten = [query]
    else:
        # 单跳路径先让 LLM 生成 0~3 条候选改写，原查询始终由调用方保留。
        suggestions = await rewriter.rewrite(query)
        # 去重后只保留“原查询 + 第一条改写”，因此实际最多检索 2 条 query。
        rewritten = list(dict.fromkeys([query, *suggestions]))[:2]
        # 多个改写 query 各自召回，按 chunk_id 去重，避免同一片段重复精排。
        by_id: dict[str, RetrievedChunk] = {}
        rewritten = rewritten[: settings.max_retrieval_queries]
        trace = {
            "retrieval_calls": 0,
            "grade_calls": 0,
            "rerank_calls": 0,
            "scope": scope.fingerprint() if scope else None,
        }
        try:
            trace["retrieval_calls"] += len(rewritten)
            groups = await retrieve_queries(
                retriever,
                rewritten,
                top_k=top_k,
                scope=scope,
                concurrency=settings.retrieval_query_concurrency
                if settings.retrieval_parallel_enabled
                else 1,
            )
            for found in groups:
                for candidate in found[:top_k]:
                    if scope is not None and not scope.accepts(candidate):
                        continue
                    if len(by_id) >= settings.max_retrieval_candidates:
                        break
                    by_id.setdefault(candidate.chunk_id, candidate)
            trace["rerank_calls"] = int(bool(by_id))
            chunks = visible_chunks(
                await reranker.rerank(query, list(by_id.values()), top_n=settings.rerank_top_n)
            )
            assessment = await self_rag.assess(query, chunks)
            trace["grade_calls"] = assessment.grade_attempts
            if assessment.status == "insufficient" and len(groups) == 2 and chunks:
                # Original wording can bury a passage found by a more targeted rewrite.
                already_considered = {chunk.chunk_id for chunk in [*groups[0], *chunks]}
                omitted = {
                    chunk.chunk_id
                    for chunk in groups[1]
                    if chunk.chunk_id in by_id and chunk.chunk_id not in already_considered
                }
                if omitted:
                    try:
                        trace["rerank_calls"] += 1
                        alternative = await reranker.rerank(
                            rewritten[1], list(by_id.values()), top_n=1
                        )
                        if alternative and alternative[0].chunk_id in omitted:
                            revised = [*chunks[:-1], alternative[0]]
                            checked = await self_rag.assess(query, revised)
                            trace["grade_calls"] += checked.grade_attempts
                            if checked.status in {"sufficient", "partial", "conflicting"}:
                                chunks, assessment = revised, checked
                    except (RetrievalError, LLMProviderError, RuntimeError, ValueError):
                        # An optional second pass cannot erase the first evidence assessment.
                        pass
            trace["stop_reason"] = assessment.status
        except (RetrievalError, LLMProviderError, RuntimeError, ValueError):
            chunks = []
            assessment = EvidenceAssessment(
                status="unavailable", rationale="retrieval_pipeline_unavailable"
            )
            trace["stop_reason"] = "retrieval_pipeline_unavailable"
        trace["candidate_count"] = len(by_id)
    latency = state.get("latency") or LatencyBreakdown()
    latency.retrieval_ms = (time.perf_counter() - started) * 1000
    # 只返回本轮检索产物和延迟；其余状态字段保持不变。
    logger.info(
        "retrieval_evidence_completed",
        extra={
            "retrieval_trace": trace,
            "evidence_status": assessment.status,
            "evidence_error_code": assessment.error_code.value if assessment.error_code else None,
        },
    )
    return {
        "retrieved_chunks": chunks,
        "rewritten_queries": rewritten,
        "latency": latency,
        "evidence_assessment": assessment,
        "retrieval_trace": trace,
    }
