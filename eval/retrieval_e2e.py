"""Bridge source-pinned retrieval failures to the existing real HTTP/graph runner."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.retrieval import RetrievedChunk
from eval.business_acceptance import isolated_settings, reserve_attempt, write_freeze
from eval.business_cases import BusinessCase, BusinessTurn, SourceFact
from eval.business_demo import run
from eval.retrieval_benchmark import (
    ROOT,
    EvidenceCase,
    digest,
    fact_coverage,
    load_inputs,
    local_models,
    real_ready,
)

REGISTRY = ROOT / "eval/dataset/headphones_commerce_v1/retrieval60_v2_manifest.json"
DEFAULT_CASES = ["hc60_56", "hc60_57"]


def business_case(case: EvidenceCase) -> BusinessCase:
    """Keep the exact retrieval question and all annotated fact alternatives."""
    if case.expect_empty or not case.required_facts:
        raise ValueError("regression requires a positive fact-annotated case")
    return BusinessCase(
        id=case.id,
        topic=case.topic,
        source_facts=[
            SourceFact(**anchor.model_dump(exclude={"chunk_id"}))
            for fact in case.required_facts
            for anchor in fact.evidence
        ],
        turns=[
            BusinessTurn(
                message=case.query,
                expected_behavior=[fact.description for fact in case.required_facts],
                forbidden_behavior=[
                    "不保证申请获批或未经核验的免费退换、运费报销。",
                    "不把店铺约定说成Sony官方政策，不声称已执行业务操作。",
                ],
                required_document_sets=case.required_evidence_sets,
                checks={"citations": True, "refused": False, "pending_action": False},
            )
        ],
        origin="exposed_retrieval_failure_development_regression",
        split="development",
    )


def check_facts(report: dict, cases: list[EvidenceCase], assessments: list[dict]) -> None:
    """Score actual final and cited passages, separately from answer semantics."""
    by_id = {case.id: case for case in cases}
    for row in report["rows"]:
        case = by_id[row["id"]]
        chunks = [
            RetrievedChunk(**chunk, title="", score=0)
            for chunk in row["graph"].get("retrieved_chunks", [])
        ]
        cited_ids = {c["chunk_id"] for c in row["response"].get("citations", [])}
        row["final_fact_coverage"] = fact_coverage(case, chunks)
        row["cited_fact_coverage"] = fact_coverage(
            case, [chunk for chunk in chunks if chunk.chunk_id in cited_ids]
        )
        row["checks"]["final_facts_complete"] = row["final_fact_coverage"]["complete"]
        row["checks"]["cited_facts_complete"] = row["cited_fact_coverage"]["complete"]
        query = row["graph"].get("resolved_query") or case.query
        row["assessments"] = [a for a in assessments if a["query"] == query]
    report["failed_turns"] = sum(not all(row["checks"].values()) for row in report["rows"])
    # Retain unmatched observations too; do not guess which turn they belong to.
    report["all_assessments"] = assessments


def input_identity(registry: Path, cases: list[EvidenceCase], settings) -> dict:
    """Pin data, source files, executable code and non-secret retrieval controls."""
    registry = registry.resolve()
    corpus, _, provenance = load_inputs(registry)
    paths = [*ROOT.glob("app/**/*.py"), *ROOT.glob("eval/**/*.py")]
    paths += [registry, *corpus.rglob("*.md"), corpus / "manifest.json"]
    entry = json.loads(registry.read_text(encoding="utf-8"))["splits"]["development"]
    paths.append(registry.parent / entry["file"])
    return {
        "case_ids": [case.id for case in cases],
        "provenance": provenance,
        "files_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))},
        "controls": {
            key: getattr(settings, key)
            for key in type(settings).model_fields
            if key.startswith(("retrieval_", "rerank_", "max_retrieval_"))
            or key in {"deepseek_model", "knowledge_profile", "token_budget"}
        },
    }


async def execute(embedder, reranker, identity, cases, settings) -> dict:
    """Observe the existing assessor without changing its inputs or return value."""
    observations = []
    original = SelfRAGLoop.assess

    async def observed(loop, query, chunks):
        assessment = await original(loop, query, chunks)
        observations.append(
            {
                "query": query,
                "chunk_ids": [chunk.chunk_id for chunk in chunks],
                "assessment": assessment.model_dump(),
            }
        )
        return assessment

    real_ready(embedder, reranker)
    with patch.object(SelfRAGLoop, "assess", observed):
        report = await run(
            embedder, reranker, identity, [business_case(case) for case in cases], settings
        )
    real_ready(embedder, reranker)
    check_facts(report, cases, observations)
    report["purpose"] = "retrieval_failures_real_http_development_regression"
    return report


def main() -> None:
    """Run only the selected exposed development cases, preserving every attempt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--case", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    _, all_cases, _ = load_inputs(args.registry)
    if len(set(args.case)) != len(args.case) or not set(args.case) <= {c.id for c in all_cases}:
        parser.error("unknown or duplicate case IDs")
    cases = [case for case in all_cases if case.id in args.case]
    for case in cases:
        business_case(case)
    if args.validate_only:
        print(json.dumps({"case_ids": [c.id for c in cases], "model_calls": 0}))
        return
    if not args.output or not args.embedding_path or not args.reranker_path:
        parser.error("real execution requires output and both local model paths")
    settings = isolated_settings()
    if not settings.llm_configured:
        parser.error("real generation must be configured")
    before = input_identity(args.registry, cases, settings)
    record = args.output.with_suffix(".inputs.json")
    if args.output.exists():
        parser.error("output exists; use a new attempt path")
    write_freeze(record, before)
    reserve_attempt(record, before, args.output)
    embedder, reranker, identity = local_models(args.embedding_path, args.reranker_path)
    report = asyncio.run(execute(embedder, reranker, identity, cases, settings))
    report["input_record"] = str(record)
    report["inputs_unchanged"] = before == input_identity(args.registry, cases, settings)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"failed_turns": report["failed_turns"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
