"""One bounded evidence view for generation, grading, correction and citations."""

import json
import unicodedata

from app.retrieval.text import context_header
from app.schemas.agent import ToolResult
from app.schemas.retrieval import EvidenceAspect, EvidenceAssessment, RetrievedChunk

EVIDENCE_LIMIT = 6


def validate_aspects(
    query: str, aspects: list[EvidenceAspect], chunks: list[RetrievedChunk]
) -> None:
    """Bind each aspect to a literal question span and this call's visible evidence.

    This verifies scope/identity, not semantic entailment; faithfulness checks remain required.
    """

    def normalize(text: str) -> str:
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())

    question = normalize(query)
    allowed = {chunk.chunk_id for chunk in visible_chunks(chunks)}
    seen = set()
    for aspect in aspects:
        span = normalize(aspect.question_span)
        if not span or span not in question or span in seen:
            raise ValueError("aspect does not uniquely identify an asked matter")
        if not set(aspect.chunk_ids) <= allowed:
            raise ValueError("aspect references evidence outside visible context")
        seen.add(span)


def answer_chunks(
    chunks: list[RetrievedChunk], assessment: EvidenceAssessment | None
) -> list[RetrievedChunk]:
    """For partial answers, provide only passages assigned to supported matters."""
    visible = visible_chunks(chunks)
    if assessment is None or assessment.status != "partial":
        return visible
    allowed = {
        chunk_id
        for aspect in assessment.aspects
        if aspect.status == "supported"
        for chunk_id in aspect.chunk_ids
    }
    return [chunk for chunk in visible if chunk.chunk_id in allowed]


def unresolved_scope(assessment: EvidenceAssessment) -> str:
    """Describe only validated unresolved question spans, never speculative grader advice."""
    spans = [a.question_span for a in assessment.aspects if a.status == "missing"]
    return "；".join(f"“{span}”" for span in spans)


def with_partial_scope(answer: str, assessment: EvidenceAssessment | None) -> str:
    """Keep partial completion explicit, including after answer correction/fallback."""
    if assessment is None or assessment.status != "partial":
        return answer
    note = f"关于{unresolved_scope(assessment)}，本轮资料尚不足以确认，不能据此作出确定结论。"
    return answer if note in answer else f"{answer}\n\n{note}"


def visible_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate by chunk ID and retain the shared prompt budget.

    Args:
        chunks: Ranked candidates in priority order.

    Returns:
        At most six first-seen passages, preserving ranking and original text.
    """
    unique: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        unique.setdefault(chunk.chunk_id, chunk)
    return list(unique.values())[:EVIDENCE_LIMIT]


def format_evidence(chunks: list[RetrievedChunk]) -> str:
    """Keep provenance/applicability beside original passages as untrusted data.

    Args:
        chunks: Candidates to constrain to the shared evidence view.

    Returns:
        A bounded prompt block with chunk IDs and original bodies.
    """
    return (
        "\n\n".join(
            f"[{c.chunk_id}] {context_header(c).replace(chr(10), '；')}\n{c.content}"
            for c in visible_chunks(chunks)
        )
        or "(无检索结果)"
    )


def visible_tool_results(tools: list[ToolResult], chunks: list[RetrievedChunk]) -> list[ToolResult]:
    """Prevent hidden knowledge passages reentering the prompt through tool JSON.

    Args:
        tools: Validated tool results; business records retain their original fields.
        chunks: Allowed evidence passages for this model call.

    Returns:
        Copied knowledge results limited to visible IDs; inputs are not mutated.
    """
    allowed = {c.chunk_id for c in visible_chunks(chunks)}
    return [
        tool.model_copy(
            update={
                "output": {
                    **tool.output,
                    "chunks": [
                        item
                        for item in tool.output.get("chunks") or []
                        if isinstance(item, dict) and item.get("chunk_id") in allowed
                    ],
                }
            }
        )
        if tool.name == "search_knowledge"
        else tool
        for tool in tools
    ]


def format_tool_results(tools: list[ToolResult], chunks: list[RetrievedChunk]) -> str:
    """Serialize the same tool/evidence view for all model stages.

    Args:
        tools: Validated tool output envelopes.
        chunks: Allowed evidence passages.

    Returns:
        JSON text with knowledge passages restricted to the visible set.
    """
    payloads = []
    for tool in visible_tool_results(tools, chunks):
        payload = tool.model_dump()
        if tool.name == "search_knowledge":
            payload["output"] = {"chunk_ids": [item["chunk_id"] for item in tool.output["chunks"]]}
        payloads.append(payload)
    return json.dumps(payloads, ensure_ascii=False)
