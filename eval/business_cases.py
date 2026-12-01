"""Source-pinned development scenarios; semantic review remains separate from checks."""

import hashlib
import json
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel, ConfigDict, Field

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.retrieval.corpus import load_manifest
from app.retrieval.unstructured_parser import parse_path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "eval/dataset/headphones_commerce_v1/e2e_manifest.json"


class SourceFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str
    source_id: str
    document_sha256: str
    quote: str = Field(min_length=1)


class BusinessTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str
    expected_behavior: list[str] = Field(min_length=1)
    forbidden_behavior: list[str] = Field(min_length=1)
    required_document_sets: list[list[str]] = Field(default_factory=list)
    required_fact_chunks: dict[str, list[str]] = Field(default_factory=dict)
    checks: dict = Field(default_factory=dict)


class BusinessCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    topic: str
    source_facts: list[SourceFact] = Field(min_length=1)
    turns: list[BusinessTurn] = Field(min_length=1)
    origin: str
    split: str
    implementation_refs: list[str] = Field(default_factory=list)


def load_business_cases(
    registry: Path = REGISTRY, *, split: str = "development"
) -> tuple[list[BusinessCase], dict]:
    """Validate hashes, quote anchors and gold IDs before any model/API call.

    Frozen acceptance is executable separately; unreviewed candidates remain blocked.
    """
    info = json.loads(registry.read_text(encoding="utf-8"))
    if split not in {"development", "acceptance"}:
        raise ValueError("only development or frozen acceptance is executable")
    if info.get("schema_version") != 1:
        raise ValueError("unsupported case registry")
    corpus = ROOT / "corpora/headphones_commerce_v1"
    manifest = load_manifest(corpus)
    if manifest is None or manifest.fingerprint != info["corpus_fingerprint"]:
        raise ValueError("corpus fingerprint changed")
    manifest.checked_files(corpus)
    docs = {d.id: d for d in manifest.documents}
    path = (registry.parent / info[split]["file"]).resolve()
    if not path.is_relative_to(registry.parent.resolve()):
        raise ValueError("dataset outside registry")
    if hashlib.sha256(path.read_bytes()).hexdigest() != info[split]["sha256"]:
        raise ValueError("dataset fingerprint changed")
    cases = [
        BusinessCase.model_validate_json(s)
        for s in path.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("empty cases or duplicate IDs")
    entry = info[split]
    for name in ("rubric", "audit", "reviewed_from"):
        if name not in info:
            continue
        pinned = info[name]
        pinned_path = (registry.parent / pinned["file"]).resolve()
        if not pinned_path.is_relative_to(registry.parent.resolve()) or (
            hashlib.sha256(pinned_path.read_bytes()).hexdigest() != pinned["sha256"]
        ):
            raise ValueError(f"{name} fingerprint changed")
    if (entry.get("scenarios", len(cases)) != len(cases)) or (
        entry.get("turns", sum(len(c.turns) for c in cases)) != sum(len(c.turns) for c in cases)
    ):
        raise ValueError("declared scenario/turn count changed")
    if split == "development" and info.get("base_development"):
        base = info["base_development"]
        base_path = (registry.parent / base["file"]).resolve()
        if not base_path.is_relative_to(registry.parent.resolve()) or (
            hashlib.sha256(base_path.read_bytes()).hexdigest() != base["sha256"]
        ):
            raise ValueError("base development fingerprint changed")
        originals = [
            json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines()
        ]
        current = {c.id: c.model_dump() for c in cases}
        if any(
            current.get(row["id"]) != BusinessCase.model_validate(row).model_dump()
            for row in originals
        ):
            raise ValueError("original development case changed")
    chunks = {}
    if any(turn.required_fact_chunks for case in cases for turn in case.turns):
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None, app_env="testing", unstructured_enabled=False
        )
        for path, document, _ in manifest.checked_files(corpus):
            if document is None:
                raise ValueError("fact passages require a source manifest")
            for chunk in parse_path(
                path,
                document_id=document.id,
                title=document.title,
                category=document.category or DocumentCategory.PRODUCT,
                settings=settings,
                policy_version=manifest.version,
            ):
                chunks[chunk.chunk_id] = chunk
    for case in cases:
        if case.split != split:
            raise ValueError("case split differs from selected suite")
        for fact in case.source_facts:
            doc = docs[fact.document_id]
            if fact.document_sha256 != doc.sha256 or fact.source_id != doc.source_id:
                raise ValueError("source identity changed")
            if fact.quote not in (corpus / doc.file).read_text(encoding="utf-8"):
                raise ValueError("source quote not found")
        declared = {f.document_id for f in case.source_facts}
        for turn in case.turns:
            allowed_checks = {
                "citations",
                "refused",
                "device_os",
                "attempted_step",
                "excluded_citation",
                "pending_action",
                "ticket_count",
                "ticket_os",
                "ticket_step",
                "required_chunks",
                "intent_in",
                "tool_result",
                "action",
            }
            if not set(turn.checks) <= allowed_checks:
                raise ValueError("unknown checks in dataset")
            if turn.checks.get("action") not in {None, "confirm_pending"}:
                raise ValueError("unknown scenario action")
            if "intent_in" in turn.checks:
                from app.core.enums import IntentLabel

                labels = turn.checks["intent_in"]
                if (
                    not isinstance(labels, list)
                    or not labels
                    or any(
                        not isinstance(label, str)
                        or label not in {item.value for item in IntentLabel}
                        for label in labels
                    )
                ):
                    raise ValueError("intent check needs known labels")
            if "tool_result" in turn.checks:
                tool = turn.checks["tool_result"]
                if (
                    not isinstance(tool, dict)
                    or set(tool) != {"name", "output"}
                    or not isinstance(tool["name"], str)
                    or not tool["name"].strip()
                    or not isinstance(tool["output"], dict)
                    or not tool["output"]
                ):
                    raise ValueError("tool check needs name and nonempty expected output")
            if any(
                not group or not set(group) <= declared for group in turn.required_document_sets
            ):
                raise ValueError("gold documents lack declared sources")
            for fact_id, alternatives in turn.required_fact_chunks.items():
                if (
                    not fact_id.strip()
                    or not alternatives
                    or len(set(alternatives)) != len(alternatives)
                    or any(
                        chunk_id not in chunks or chunks[chunk_id].document_id not in declared
                        for chunk_id in alternatives
                    )
                ):
                    raise ValueError("fact alternatives need valid passages from declared sources")
        for reference in case.implementation_refs:
            resolved = (ROOT / reference).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.is_file():
                raise ValueError("invalid implementation reference")
    return cases, info


def fact_passages(turn: BusinessTurn, response: dict, trace: dict) -> dict:
    """Match each required fact to sufficient visible and actually cited alternatives."""
    visible = {
        chunk["chunk_id"]
        for chunk in trace.get("generation_chunks", trace.get("retrieved_chunks", []))
    }
    cited = {c["chunk_id"] for c in response.get("citations", []) if c.get("chunk_id")}
    return {
        fact_id: {
            "alternatives": alternatives,
            "visible": [chunk_id for chunk_id in alternatives if chunk_id in visible],
            "cited": [
                chunk_id for chunk_id in alternatives if chunk_id in visible and chunk_id in cited
            ],
        }
        for fact_id, alternatives in turn.required_fact_chunks.items()
    }


def check_turn(turn: BusinessTurn, response: dict, status: int, trace: dict, tickets: list) -> dict:
    """Check machine-verifiable facts; do not replace semantic review with keywords."""
    checks = {"http_ok": status == 200, "no_error": not response.get("error_code")}
    assessment = trace.get("assessment")
    if assessment is not None:
        checks["evidence_service_available"] = assessment.get("status") != "unavailable"
    task = response.get("task") or {}
    for name, expected in turn.checks.items():
        if name == "action":
            continue
        if name == "citations":
            checks[name] = bool(response.get("citations")) == expected
        elif name == "refused":
            checks[name] = response.get("refused") == expected
        elif name == "device_os":
            checks[name] = task.get(name) == expected
        elif name == "attempted_step":
            checks[name] = any(s["code"] == expected for s in task.get("attempted_steps", []))
        elif name == "excluded_citation":
            checks[name] = all(c["document_id"] != expected for c in response.get("citations", []))
        elif name == "pending_action":
            checks[name] = bool(response.get(name)) == expected
        elif name == "ticket_count":
            checks[name] = len(tickets) == expected
        elif name == "required_chunks":
            checks[name] = set(expected) <= {
                c["chunk_id"] for c in trace.get("retrieved_chunks", [])
            }
        elif name == "intent_in":
            checks[name] = response.get("intent") in expected
        elif name == "tool_result":
            checks[name] = any(
                result.get("name") == expected["name"]
                and result.get("success") is True
                and all(
                    key in result.get("output", {}) and result["output"][key] == value
                    for key, value in expected["output"].items()
                )
                for result in trace.get("tool_results", [])
            )
        elif name in {"ticket_os", "ticket_step"}:
            snapshot = tickets[-1].get("diagnostic_snapshot") or {} if tickets else {}
            checks[name] = (
                snapshot.get("device_os") == expected
                if name == "ticket_os"
                else any(s["code"] == expected for s in snapshot.get("attempted_steps", []))
            )
        else:
            raise ValueError(f"unknown check: {name}")
    if turn.required_document_sets:
        retrieved = set(trace.get("retrieved_document_ids", []))
        cited = {c["document_id"] for c in response.get("citations", [])}
        checks["retrieved_complete"] = any(
            set(group) <= retrieved for group in turn.required_document_sets
        )
        checks["cited_complete"] = any(set(group) <= cited for group in turn.required_document_sets)
    if turn.required_fact_chunks:
        coverage = fact_passages(turn, response, trace)
        checks["required_facts_visible"] = all(fact["visible"] for fact in coverage.values())
        checks["required_facts_cited"] = all(fact["cited"] for fact in coverage.values())
    return checks


@contextmanager
def capture_context_calls(llm, calls: list[dict]):
    """Observe only the context model in an isolated evaluation; preserve its behavior."""
    from app.agents.nodes.context import _REVIEW_SYSTEM, _SYSTEM

    original = llm.generate

    async def generate(messages, **kwargs):
        item = None
        if messages and messages[0].get("content") in {_SYSTEM, _REVIEW_SYSTEM}:
            item = {
                "phase": "review" if messages[0]["content"] == _REVIEW_SYSTEM else "resolve",
                "messages": deepcopy(messages),
                "parameters": deepcopy(kwargs),
            }
            calls.append(item)
        try:
            response = await original(messages, **kwargs)
        except Exception as exc:
            if item is not None:
                item["error_type"] = type(exc).__name__
            raise
        if item is not None:
            item["raw_output"] = response.content
            item["usage"] = response.usage.model_dump()
        return response

    with patch.object(llm, "generate", generate):
        yield


async def run_cases(
    client,
    service,
    cases: list[BusinessCase],
    *,
    on_row: Callable[[dict], None] | None = None,
    context_llm=None,
) -> dict:
    """Run real routes/graph in scenario-local sessions, retaining failure-stage evidence."""
    original = service._invoke
    observed = {}

    async def invoke(state):
        if context_llm is not None:
            observed["context_input"] = {
                "summary": state.get("summary", ""),
                "messages": [m.model_dump() for m in state.get("messages", [])],
                "memory_backlog": state.get("memory_backlog", False),
                "task_context_applies": state.get("task_context_applies", False),
            }
            calls: list[dict] = []
            observed["context_model_calls"] = calls
            with capture_context_calls(context_llm, calls):
                result = await original(state)
        else:
            result = await original(state)
        assessment = result.get("evidence_assessment")
        observed.update(
            {
                "resolved_query": result.get("resolved_query"),
                "rewritten_queries": result.get("rewritten_queries", []),
                "clarification_question": result.get("clarification_question"),
                "retrieved_document_ids": list(
                    dict.fromkeys(c.document_id for c in result.get("retrieved_chunks", []))
                ),
                "retrieved_chunks": [
                    {"chunk_id": c.chunk_id, "document_id": c.document_id, "content": c.content}
                    for c in result.get("retrieved_chunks", [])
                ],
                "generation_chunks": [
                    {"chunk_id": c.chunk_id, "document_id": c.document_id, "content": c.content}
                    for c in result.get("evidence_chunks", [])
                ],
                "assessment": assessment.model_dump() if assessment else None,
                "tool_results": [r.model_dump(mode="json") for r in result.get("tool_results", [])],
                "retrieval_trace": result.get("retrieval_trace"),
                "extra": result.get("extra", {}),
            }
        )
        return result

    service._invoke = invoke
    rows: list[dict] = []

    def save_row(row: dict) -> None:
        rows.append(row)
        if on_row is not None:
            on_row(row)

    try:
        for case in cases:
            sid, pending = None, None
            for index, turn in enumerate(case.turns):
                observed.clear()
                body = {"message": turn.message}
                if sid:
                    body["session_id"] = sid
                if turn.checks.get("action") == "confirm_pending":
                    if not pending:
                        save_row(
                            {
                                "id": case.id,
                                "turn": index,
                                "checks": {"required_pending_missing": False},
                                "semantic_review": "not_run",
                            }
                        )
                        break
                    body["confirm_action_id"] = pending["action_id"]
                reply = await client.post("/api/v1/chat", json=body)
                data = reply.json()
                sid, pending = data.get("session_id", sid), data.get("pending_action")
                tickets = (await client.get("/api/v1/support/tickets")).json()
                checks = check_turn(turn, data, reply.status_code, observed, tickets)
                save_row(
                    {
                        "id": case.id,
                        "turn": index,
                        "input": turn.message,
                        "expected_behavior": turn.expected_behavior,
                        "forbidden_behavior": turn.forbidden_behavior,
                        "response": data,
                        "graph": dict(observed),
                        "checks": checks,
                        "fact_passages": fact_passages(turn, data, observed),
                        "semantic_review": "pending",
                    }
                )
                print("completed", case.id, index, checks, flush=True)
        return {
            "purpose": f"source_pinned_{cases[0].split}_e2e",
            "scenarios": len(cases),
            "turns": len(rows),
            "failed_turns": sum(not all(r["checks"].values()) for r in rows),
            "rows": rows,
            "note": "Mechanical checks are not semantic accuracy. Source-based review pending; assistant-authored scenarios are not independent blind tests.",
        }
    finally:
        service._invoke = original
