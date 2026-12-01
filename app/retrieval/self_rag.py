"""Self-RAG style retrieve → grade → optionally hop again.

Reflection is implemented as structured LLM JSON, not special tokens,
so it stays schema-validated and testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import zip_longest
from typing import Literal

from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.core.exceptions import LLMOutputError, LLMProviderError, RetrievalError
from app.observability.performance import measured
from app.prompts.self_rag import GRADE_SYSTEM, GRADE_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.evidence import format_evidence, validate_aspects, visible_chunks
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.parallel import retrieve_queries
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.schemas.retrieval import EvidenceAspect, EvidenceAssessment, RetrievedChunk

_LATE_DELIVERY = re.compile(r"晚到|迟到|(?:配送|送达|到货|物流)(?:延迟|延误|超时)")


def _policy_vocabulary(span: str) -> str:
    # Store policies often describe late-delivery compensation as an exception policy.
    if "赔" in span and _LATE_DELIVERY.search(span):
        return "配送延迟 送达延误 异常赔偿"
    return ""


class GradeResult(BaseModel):
    # Relevance, sufficiency and conflict drive different controlled outcomes.
    relevant: bool = Field(strict=True)
    # sufficient 才控制是否提前结束多跳。
    sufficient: bool = Field(strict=True)
    conflicting: bool = Field(default=False, strict=True)
    aspects: list[EvidenceAspect] = Field(default_factory=list, max_length=6)
    # 不足时，下一跳改写需要补齐的维度。
    missing_aspect: str = ""
    # 判定理由，当前只用于解释和排查，不参与控制流。
    rationale: str = ""


@dataclass(frozen=True)
class RetrievalOutcome:
    """Request-local output; never stored on the shared loop instance.

    Attributes:
        chunks: Globally ranked and bounded passages.
        assessment: Sufficiency verdict, distinct from relevance/availability.
        trace: Query counts, hop increments and the stopping reason.
    """

    chunks: list[RetrievedChunk]
    assessment: EvidenceAssessment
    trace: dict


class SelfRAGLoop:
    # 负责“检索 → 评分 → 再改写再检索”的循环，不负责生成最终答案。
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: DocumentReranker,
        rewriter: QueryRewriter,
        llm: LLMProvider,
        settings: Settings,
    ) -> None:
        # 复用普通检索链的检索器、精排器和改写器，额外注入一个 LLM 作为裁判。
        self._retriever = retriever
        self._reranker = reranker
        self._rewriter = rewriter
        self._llm = llm
        self._settings = settings

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int,
        scope: RetrievalScope | None = None,
    ) -> list[RetrievedChunk]:
        """Compatibility list API; graph callers use the explicit outcome instead."""
        return (await self.retrieve_with_evidence(query, top_k=top_k, scope=scope)).chunks

    async def retrieve_with_evidence(
        self, query: str, *, top_k: int, scope: RetrievalScope | None = None
    ) -> RetrievalOutcome:
        """Bound queries/candidates, preserve scope and grade globally ranked evidence.

        Args:
            query: Original standalone question, retained across rewrites.
            top_k: Per-query hybrid candidate budget.
            scope: Hard constraints applied before every query's candidate window.

        Returns:
            Request-local passages, assessment and stopping diagnostics.

        Raises:
            ValueError: If top_k is outside the supported range.
        """
        if not 1 <= top_k <= 128:
            raise ValueError("top_k must be in 1..128")
        pool: dict[str, RetrievedChunk] = {}
        seen_queries: set[str] = set()
        ranked_focuses: set[tuple[str, ...]] = set()
        chunks: list[RetrievedChunk] = []
        assessment = EvidenceAssessment(status="insufficient")
        trace: dict = {
            "hops": [],
            "retrieval_calls": 0,
            "grade_calls": 0,
            "rerank_calls": 0,
            "scope": scope.fingerprint() if scope else None,
        }
        missing, stop = "", "hop_budget"
        for hop in range(self._settings.max_retrieval_hops):
            rewritten = await self._rewriter.rewrite(query, missing_aspect=missing)
            literal_gaps = [
                aspect.question_span for aspect in assessment.aspects if aspect.status == "missing"
            ]
            source_queries = (
                [*literal_gaps, *map(_policy_vocabulary, literal_gaps), *rewritten, query]
                if literal_gaps
                else [query, *rewritten]
            )
            queries = [
                q for q in dict.fromkeys(source_queries) if q.strip() and q not in seen_queries
            ][:2]
            if not queries:
                stop = "no_new_queries"
                break
            before = len(pool)
            queries = queries[: self._settings.max_retrieval_queries - trace["retrieval_calls"]]
            seen_queries.update(queries)
            trace["retrieval_calls"] += len(queries)
            try:
                groups = await retrieve_queries(
                    self._retriever,
                    queries,
                    top_k=top_k,
                    scope=scope,
                    concurrency=self._settings.retrieval_query_concurrency
                    if self._settings.retrieval_parallel_enabled
                    else 1,
                )
            except (RetrievalError, LLMProviderError):
                assessment = EvidenceAssessment(
                    status="unavailable", rationale="retriever_unavailable"
                )
                return RetrievalOutcome(
                    chunks, assessment, {**trace, "stop_reason": "retriever_unavailable"}
                )
            for found in groups:
                for candidate in found[:top_k]:
                    if scope is not None and not scope.accepts(candidate):
                        continue
                    if len(pool) >= self._settings.max_retrieval_candidates:
                        break
                    pool.setdefault(candidate.chunk_id, candidate)
            added = len(pool) - before
            if not pool:
                assessment = EvidenceAssessment(
                    status="irrelevant", rationale="no_matching_evidence"
                )
                stop = "empty"
                break
            # A combined gap can repeat the dominant topic and bury another one.
            # Reuse the at-most-two executed rewrites as separate ranking views.
            ranking_queries = (
                queries if missing and (literal_gaps or len(queries) > 1) else [missing or query]
            )
            ranking_focus = tuple(ranking_queries)
            if hop and not added and ranking_focus in ranked_focuses:
                stop = "no_new_evidence"
                break
            try:
                ranked_groups = []
                for ranking_query in ranking_queries:
                    trace["rerank_calls"] += 1
                    ranked_groups.append(
                        await self._reranker.rerank(
                            ranking_query, list(pool.values()), top_n=self._settings.rerank_top_n
                        )
                    )
                ranked_focuses.add(ranking_focus)
            except (LLMProviderError, RuntimeError, ValueError):
                assessment = EvidenceAssessment(
                    status="unavailable", rationale="reranker_unavailable"
                )
                stop = "reranker_unavailable"
                break
            if missing and assessment.status in {"insufficient", "partial"}:
                # Round-robin the ranking views and prior evidence before dedup/cap.
                # Scores from different queries are not directly comparable.
                combined = [
                    chunk
                    for pair in zip_longest(
                        *(group[: self._settings.rerank_top_n] for group in ranked_groups), chunks
                    )
                    for chunk in pair
                    if chunk is not None
                ]
                supported_ids = {
                    chunk_id
                    for aspect in assessment.aspects
                    if aspect.status == "supported"
                    for chunk_id in aspect.chunk_ids
                }
                preserved = [chunk for chunk in chunks if chunk.chunk_id in supported_ids]
                chunks = visible_chunks([*preserved, *combined])[: self._settings.rerank_top_n]
            else:
                chunks = visible_chunks(ranked_groups[0][: self._settings.rerank_top_n])
            assessment = await self.assess(query, chunks)
            trace["grade_calls"] += assessment.grade_attempts
            trace["hops"].append(
                {
                    "hop": hop + 1,
                    "new_chunks": added,
                    "candidate_count": len(pool),
                    "visible_count": len(chunks),
                    "status": assessment.status,
                }
            )
            if assessment.status in {"sufficient", "conflicting", "unavailable", "unassessed"}:
                stop = assessment.status
                break
            if len(pool) >= self._settings.max_retrieval_candidates:
                stop = "candidate_budget"
                break
            if trace["retrieval_calls"] >= self._settings.max_retrieval_queries:
                stop = "query_budget"
                break
            missing = assessment.missing_aspect or "缺少问题所需的适用条件或证据"
        return RetrievalOutcome(chunks, assessment, {**trace, "stop_reason": stop})

    async def assess(self, query: str, chunks: list[RetrievedChunk]) -> EvidenceAssessment:
        """Do not equate an offline/failed judge or mere relevance with sufficiency."""
        if not chunks:
            return EvidenceAssessment(
                status="irrelevant", rationale="no_matching_evidence", grade_attempts=0
            )
        if isinstance(self._llm, OfflineLLMProvider):
            return EvidenceAssessment(
                status="unassessed", rationale="offline_extractive_only", grade_attempts=0
            )
        chunks = visible_chunks(chunks)
        attempts = 1
        try:
            try:
                grade = await self._grade(query, chunks)
            except LLMOutputError:
                # Retry one invalid structured output against the same evidence and validators.
                attempts += 1
                grade = await self._grade(query, chunks, repair=True)
        except (LLMProviderError, LLMOutputError) as exc:
            return EvidenceAssessment(
                status="unavailable",
                rationale="grader_unavailable",
                error_code=exc.error_code,
                grade_attempts=attempts,
            )
        status: Literal["conflicting", "irrelevant", "sufficient", "partial", "insufficient"]
        if grade.conflicting or any(a.status == "conflicting" for a in grade.aspects):
            status = "conflicting"
        elif grade.aspects and all(a.status == "supported" for a in grade.aspects):
            status = "sufficient"
        elif any(a.status == "supported" for a in grade.aspects):
            status = "partial"
        elif not grade.relevant:
            status = "irrelevant"
        elif grade.sufficient and not grade.aspects:
            # Keep compatibility with legacy graders; structured coverage takes precedence.
            status = "sufficient"
        else:
            status = "insufficient"
        missing = "；".join(a.question_span for a in grade.aspects if a.status == "missing")
        return EvidenceAssessment(
            status=status,
            aspects=grade.aspects,
            missing_aspect=missing if grade.aspects else grade.missing_aspect,
            rationale=grade.rationale,
            grade_attempts=attempts,
        )

    @measured("evidence_grade")
    async def _grade(
        self, query: str, chunks: list[RetrievedChunk], *, repair: bool = False
    ) -> GradeResult:
        # Judge exactly the bounded evidence that generation can consume.
        evidence = format_evidence(chunks)
        prompt = GRADE_USER.format(query=query, evidence=evidence)
        if repair:
            prompt += (
                "\n上一次输出未通过格式或出处校验。请重新输出完整 JSON。"
                "逐字复制问题内连续原文作为 question_span，只引用上述证据里的实际 chunk_id，"
                "逐项检查字段类型与取值。证据不足的事项继续标为 missing。"
            )
        response = await self._llm.generate(
            [
                {"role": "system", "content": GRADE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        grade = parse_model(response.content, GradeResult)
        try:
            validate_aspects(query, grade.aspects, chunks)
        except ValueError as exc:
            raise LLMOutputError("Evidence aspects failed scope validation") from exc
        return grade
