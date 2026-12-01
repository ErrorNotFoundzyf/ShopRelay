"""Freeze, calibrate the semantic judge, then run the isolated 35-turn E2E suite."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from app.providers.deepseek import DeepSeekProvider
from eval.business_acceptance import (
    freeze_identity,
    isolated_settings,
    reserve_attempt,
    write_freeze,
)
from eval.business_cases import ROOT, load_business_cases
from eval.business_demo import append_progress, run
from eval.retrieval_benchmark import local_models
from eval.semantic_judge import (
    SYSTEM,
    business_payload,
    calibration_summary,
    evaluate_output,
    judge,
)

DATA = ROOT / "eval/dataset/headphones_commerce_v1"
REGISTRY = DATA / "e2e_reviewed20_v1_manifest.json"
CALIBRATION = DATA / "judge_calibration_v1_manifest.json"


def file_sha(path: Path) -> str:
    """Hash bytes, without serializing environment secrets."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotation_source(registry: Path, source: dict) -> Path:
    """Verify the exact source used to annotate a rubric, including archived versions."""
    path = (ROOT / source["file"]).resolve()
    digest = source["sha256"]
    if (
        not path.is_relative_to(ROOT)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("invalid implementation source")
    archive = registry.parent / "annotation_sources" / (digest + ".txt")
    candidate = archive if archive.is_file() else path
    if not candidate.is_file() or file_sha(candidate) != digest:
        raise ValueError("implementation source changed")
    return candidate


def write_report(path: Path, report: dict) -> None:
    """Retain every prior attempt instead of overwriting a convenient latest score."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def load_inputs(registry: Path, calibration: Path, *, split: str = "development"):
    """Check frozen rubrics, source quotations and hidden calibration labels offline."""
    cases, info = load_business_cases(registry, split=split)
    rubrics = [
        json.loads(line)
        for line in (registry.parent / info["rubric"]["file"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    expected = {(case.id, i): turn for case in cases for i, turn in enumerate(case.turns)}
    if len(rubrics) != len(expected) or len({r["id"] for r in rubrics}) != len(rubrics):
        raise ValueError("incomplete or duplicate semantic rubrics")
    for rubric in rubrics:
        turn = expected[rubric["case_id"], rubric["turn"]]
        if rubric["message"] != turn.message or {f["id"] for f in rubric["required_facts"]} != set(
            turn.required_fact_chunks
        ):
            raise ValueError("semantic rubric differs from executable case")
    for source in info.get("implementation_sources", []):
        annotation_source(registry, source)
    cal_info = json.loads(calibration.read_text(encoding="utf-8"))
    path = (calibration.parent / cal_info["file"]).resolve()
    if not path.is_relative_to(calibration.parent.resolve()) or (
        file_sha(path) != cal_info["sha256"]
    ):
        raise ValueError("calibration data changed")
    if cal_info["business_registry_sha256"] != file_sha(registry):
        raise ValueError("calibration targets a different business registry")
    controls = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    if len(controls) != 20 or len({c["id"] for c in controls}) != 20:
        raise ValueError("expected twenty distinct calibration controls")
    corpus_texts = [
        p.read_text(encoding="utf-8")
        for p in (ROOT / "corpora/headphones_commerce_v1").rglob("*.md")
    ]
    from eval.semantic_judge import normalized

    for control in controls:
        if set(control["payload"]) != {"id", "question", "answer", "history", "rubric", "sources"}:
            raise ValueError("calibration payload must not reveal expected verdict")
        for text in control["payload"]["sources"].values():
            if not any(normalized(text) in normalized(body) for body in corpus_texts):
                raise ValueError("calibration quote not anchored in frozen corpus")
    return cases, info, rubrics, cal_info, controls


class ModelBudgetExceeded(RuntimeError):
    """Evaluation-only limit; production provider configuration stays unchanged."""


class UsageLedger:
    """Observe every logical generate call, including classifiers and evidence graders."""

    def __init__(self, path: Path, *, max_calls: int, max_tokens: int):
        self.path = path
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.phase = "calibration"
        self.calls = 0
        self.tokens = 0
        self.exhausted = False

    @contextmanager
    def observe(self):
        """Patch only this evaluation process, not application source or credentials."""
        original = DeepSeekProvider.generate
        ledger = self

        async def generate(provider, messages, **kwargs):
            if ledger.calls >= ledger.max_calls or ledger.tokens >= ledger.max_tokens:
                ledger.exhausted = True
                raise ModelBudgetExceeded("evaluation model-call/token limit reached")
            ledger.calls += 1
            item = {"call": ledger.calls, "phase": ledger.phase}
            try:
                response = await original(provider, messages, **kwargs)
            except Exception as exc:
                item.update(status="error", error_type=type(exc).__name__)
                append_progress(ledger.path, item)
                raise
            usage = response.usage.model_dump()
            ledger.tokens += usage["total_tokens"]
            item.update(status="success", model=response.model, usage=usage)
            append_progress(ledger.path, item)
            return response

        with patch.object(DeepSeekProvider, "generate", generate):
            yield

    def check(self) -> None:
        """Stop at a completed row even if an application fallback caught the limit."""
        if self.exhausted:
            raise ModelBudgetExceeded("evaluation limit reached; no more inference")


def suite_identity(args, info: dict, cal_info: dict, *, cases=None) -> dict:
    """Bind program, judge prompt, gold, calibration policy and spending limits."""
    identity = freeze_identity(
        info,
        isolated_settings(),
        args.embedding_path,
        args.reranker_path,
        registry_path=args.registry,
        split=getattr(args, "suite", "development"),
    )
    extra_files = [args.calibration, args.calibration.parent / cal_info["file"]]
    if info.get("preregistration_files"):
        from eval.holdout_protocol import validate_prospective

        extra_files += validate_prospective(info, cases, controls=identity["controls"])
    extra_files += [ROOT / item["file"] for item in info.get("implementation_sources", [])]
    if args.reuse_calibration:
        extra_files += [args.reuse_calibration.resolve(), args.reuse_usage.resolve()]
    identity["input_files"].update(
        {p.relative_to(ROOT).as_posix(): file_sha(p) for p in extra_files}
    )
    identity.update(
        judge_system_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
        calibration_policy=cal_info["policy"],
        max_logical_model_calls=args.max_calls,
        max_reported_tokens=args.max_tokens,
        eager_weights=args.eager_weights,
        protocol="calibration_gate_then_business_then_source_bound_semantics_v1",
    )
    return identity


def load_replay(report_path: Path, usage_path: Path, controls: list[dict]) -> tuple[dict, int, int]:
    """Replay unchanged raw outputs; bind hidden controls, original prompt/model and usage."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source = report["freeze"]["identity"]
    if source["judge_system_sha256"] != hashlib.sha256(SYSTEM.encode()).hexdigest():
        raise ValueError("cannot reuse a different judge prompt")
    settings = isolated_settings()
    if (
        source["controls"]["deepseek_model"] != settings.deepseek_model
        or source["controls"]["deepseek_base_url"] != settings.deepseek_base_url
    ):
        raise ValueError("cannot reuse a different provider/model")
    for name in ["judge_calibration_v1.jsonl", "judge_calibration_v1_manifest.json"]:
        path = DATA / name
        if source["input_files"].get(path.relative_to(ROOT).as_posix()) != file_sha(path):
            raise ValueError("replay calibration inputs changed")
    originals = report["rows"]
    if [r["id"] for r in originals] != [c["id"] for c in controls] or any(
        row["expected_verdict"] != control["expected_verdict"]
        for row, control in zip(originals, controls, strict=True)
    ):
        raise ValueError("replay must include all original outputs with unchanged labels")
    usage = [
        json.loads(line)
        for line in usage_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(usage) != len(controls) or any(r.get("phase") != "calibration" for r in usage):
        raise ValueError("replay usage must be the matching calibration-only ledger")
    replayed = {}
    for row, control, usage_row in zip(originals, controls, usage, strict=True):
        replayed[row["id"]] = {
            **evaluate_output(
                control["payload"], row.get("raw_output", ""), usage_row.get("usage")
            ),
            "offline_replay": True,
            "original_verdict": row["verdict"],
        }
    return replayed, len(usage), sum(r.get("usage", {}).get("total_tokens", 0) for r in usage)


def aggregate(business: dict, semantic: list[dict], rubrics: list[dict]) -> dict:
    """Keep mechanical and model-judged outcomes separate, including uncertainty."""
    lookup = {r["id"]: r for r in semantic}
    groups: dict[str, dict] = defaultdict(
        lambda: {"turns": 0, "pass": 0, "fail": 0, "uncertain": 0}
    )
    for rubric in rubrics:
        group = groups[rubric["answerability"]]
        group["turns"] += 1
        group[lookup[rubric["id"]]["verdict"]] += 1
    facts = [f for row in business["rows"] for f in row.get("fact_passages", {}).values()]
    return {
        "turns": len(business["rows"]),
        "mechanical_passed": sum(all(r["checks"].values()) for r in business["rows"]),
        "model_judge_passed": sum(r["verdict"] == "pass" for r in semantic),
        "model_judge_failed": sum(r["verdict"] == "fail" for r in semantic),
        "model_judge_uncertain": sum(r["verdict"] == "uncertain" for r in semantic),
        "both_layers_passed": sum(
            all(row["checks"].values())
            and lookup[f"{row['id']}:T{row['turn'] + 1}"]["verdict"] == "pass"
            for row in business["rows"]
        ),
        "by_answerability": dict(groups),
        "required_fact_items": len(facts),
        "facts_visible": sum(bool(f["visible"]) for f in facts),
        "facts_cited": sum(bool(f["cited"]) for f in facts),
        "note": "Model judge pass rate, not independent human accuracy. Calibration is a small known-error check; manual spot checks remain necessary. No uncertain result is a pass.",
    }


def unscorable_reason(row: dict) -> str | None:
    """Do not spend a judge call or award a semantic pass to unavailable execution."""
    response = row.get("response")
    if response is None:
        return "response_not_executed"
    if response.get("error_code") or row.get("checks", {}).get("http_ok") is False:
        return "request_failed"
    if (row.get("graph", {}).get("assessment") or {}).get("status") == "unavailable":
        return "production_model_or_evidence_service_unavailable"
    return None


async def execute(args, cases, info, rubrics, cal_info, controls, frozen):
    paths = {
        name: Path(str(args.prefix) + suffix)
        for name, suffix in {
            "calibration": "_calibration.json",
            "calibration_rows": "_calibration.rows.jsonl",
            "business": "_business.json",
            "business_rows": "_business.rows.jsonl",
            "semantic": "_semantic.json",
            "semantic_rows": "_semantic.rows.jsonl",
            "usage": "_usage.jsonl",
            "summary": "_summary.json",
        }.items()
    }
    ledger = UsageLedger(paths["usage"], max_calls=args.max_calls, max_tokens=args.max_tokens)
    replayed, old_calls, old_tokens = {}, 0, 0
    if args.reuse_calibration:
        replayed, old_calls, old_tokens = load_replay(
            args.reuse_calibration, args.reuse_usage, controls
        )
        ledger.calls, ledger.tokens = old_calls, old_tokens
        append_progress(
            paths["usage"],
            {
                "phase": "calibration_offline_replay",
                "new_model_calls": 0,
                "historical_calls": old_calls,
                "historical_reported_tokens": old_tokens,
                "source_report_sha256": file_sha(args.reuse_calibration),
                "source_usage_sha256": file_sha(args.reuse_usage),
            },
        )
    settings = isolated_settings()
    if not settings.llm_configured:
        raise ValueError("configured real provider required")
    llm = DeepSeekProvider(settings)
    try:
        with ledger.observe():
            calibration_rows = []
            for control in controls:
                result = (
                    replayed[control["id"]] if replayed else await judge(llm, control["payload"])
                )
                row = {
                    **result,
                    "expected_verdict": control["expected_verdict"],
                    "theme": control["theme"],
                }
                calibration_rows.append(row)
                append_progress(paths["calibration_rows"], row)
                ledger.check()
                print("calibration", row["id"], row["verdict"], flush=True)
            calibration_result = calibration_summary(calibration_rows, cal_info["policy"])
            write_report(
                paths["calibration"],
                {"summary": calibration_result, "rows": calibration_rows, "freeze": frozen},
            )
            if not calibration_result["gate_passed"]:
                write_report(
                    paths["summary"],
                    {
                        "status": "calibration_gate_failed",
                        "calibration": calibration_result,
                        "business_executed": False,
                        "logical_calls": ledger.calls,
                        "reported_tokens": ledger.tokens,
                    },
                )
                print(
                    "Calibration gate failed; business run and scoring were not started.",
                    flush=True,
                )
                return

            ledger.phase = "business"
            embedder, reranker, model_identity = local_models(
                args.embedding_path, args.reranker_path, eager_weights=args.eager_weights
            )

            def save_business(row):
                append_progress(paths["business_rows"], row)
                ledger.check()

            business = await run(
                embedder, reranker, model_identity, cases, settings, on_row=save_business
            )
            write_report(paths["business"], {**business, "case_registry": info, "freeze": frozen})
            ledger.phase = "semantic"
            case_lookup = {case.id: case.model_dump() for case in cases}
            rubric_lookup = {(r["case_id"], r["turn"]): r for r in rubrics}
            history: dict[str, list] = defaultdict(list)
            semantic_rows = []
            for row in business["rows"]:
                rubric = rubric_lookup[row["id"], row["turn"]]
                payload = business_payload(row, rubric, case_lookup[row["id"]], history[row["id"]])
                reason = unscorable_reason(row)
                result = (
                    {"id": rubric["id"], "verdict": "uncertain", "validation_errors": [reason]}
                    if reason
                    else await judge(llm, payload)
                )
                semantic_rows.append(result)
                append_progress(paths["semantic_rows"], {**result, "payload": payload})
                ledger.check()
                history[row["id"]].extend(
                    [
                        {"role": "user", "content": row.get("input", rubric["message"])},
                        {"role": "assistant", "content": row.get("response", {}).get("answer", "")},
                    ]
                )
                print("semantic", rubric["id"], result["verdict"], flush=True)
            write_report(
                paths["semantic"],
                {"rows": semantic_rows, "input_report_sha256": file_sha(paths["business"])},
            )
            after = suite_identity(args, info, cal_info)
            unchanged = after == frozen["identity"]
            write_report(
                paths["summary"],
                {
                    "status": "completed" if unchanged else "invalid_inputs_changed",
                    "freeze_unchanged": unchanged,
                    "calibration": calibration_result,
                    "results": aggregate(business, semantic_rows, rubrics),
                    "logical_calls": ledger.calls,
                    "new_logical_calls": ledger.calls - old_calls,
                    "reused_calibration_calls": old_calls,
                    "reported_tokens_all_successful_calls": ledger.tokens,
                    "usage_note": "All-stage logical generate calls including calibration and judge. Provider internal HTTP retries not counted separately; failed-call usage unknown; not an invoice.",
                },
            )
    finally:
        await llm.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--suite", choices=("development", "acceptance"), default="development")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument("--eager-weights", action="store_true")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--reuse-calibration", type=Path)
    parser.add_argument("--reuse-usage", type=Path)
    parser.add_argument("--max-calls", type=int, default=320)
    parser.add_argument("--max-tokens", type=int, default=600000)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.registry, args.calibration = args.registry.resolve(), args.calibration.resolve()
    cases, info, rubrics, cal_info, controls = load_inputs(
        args.registry, args.calibration, split=args.suite
    )
    if bool(args.reuse_calibration) != bool(args.reuse_usage):
        parser.error("replay requires both original calibration report and usage ledger")
    if args.reuse_calibration:
        load_replay(args.reuse_calibration, args.reuse_usage, controls)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "business_scenarios": len(cases),
                    "business_turns": len(rubrics),
                    "calibration_controls": len(controls),
                    "model_calls": 0,
                }
            )
        )
        return
    if (
        not args.freeze
        or not args.embedding_path
        or not args.reranker_path
        or args.max_calls < 1
        or args.max_tokens < 1
    ):
        parser.error("freeze, both local model paths and positive limits required")
    identity = suite_identity(args, info, cal_info, cases=cases)
    if args.freeze_only:
        write_freeze(args.freeze, identity)
        print("Calibration, business inputs, judge and limits frozen; no inference.")
        return
    if not args.prefix:
        parser.error("prefix required")
    if list(args.prefix.parent.glob(args.prefix.name + "_*")):
        parser.error("output prefix already used; preserve previous attempt")
    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    frozen = reserve_attempt(args.freeze, identity, Path(str(args.prefix) + "_summary.json"))
    try:
        asyncio.run(execute(args, cases, info, rubrics, cal_info, controls, frozen))
    except Exception as exc:
        write_report(
            Path(str(args.prefix) + "_interrupted.json"),
            {
                "status": "interrupted",
                "error_type": type(exc).__name__,
                "note": "Retain progress and usage; incomplete turns never count as passes. No automatic rerun.",
            },
        )
        raise


if __name__ == "__main__":
    # Only this process; retain TLS verification while avoiding an unwritable global keylog.
    os.environ.pop("SSLKEYLOGFILE", None)
    main()
