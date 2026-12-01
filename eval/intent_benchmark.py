"""Source-pinned headphone intent baseline; model/overlay share one completion per row."""

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from app.agents.nodes.intent import IntentClassifier, rule_based_intent
from app.agents.nodes.intent_overlay import apply_intent_overlay
from app.config.settings import Settings
from app.core.enums import IntentLabel
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.providers.base import LLMProvider
from app.providers.deepseek import DeepSeekProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.corpus import load_manifest
from app.schemas.agent import IntentResult
from eval.runner import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "eval/dataset/headphones_commerce_v1/intent_manifest.json"


def digest(path: Path) -> str:
    """Return a byte fingerprint for this working-tree snapshot."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_intent_dataset(registry: Path = REGISTRY) -> tuple[list[dict], dict]:
    """Validate complete labels, provenance and legacy references before predictions."""
    info = json.loads(registry.read_text(encoding="utf-8"))
    if info.get("schema_version") != 1 or not info.get("complete"):
        raise ValueError("complete version-1 dataset required")

    def checked(ref, *, verify_hash=True):
        path = (registry.parent / ref["file"]).resolve()
        if (
            not path.is_relative_to(ROOT)
            or not path.is_file()
            or (verify_hash and digest(path) != ref["sha256"])
        ):
            raise ValueError("input path or fingerprint changed")
        return path

    path = checked(info["development"])
    for ref in [info["draft"], info["annotation_guide"], info["label_contract"]]:
        checked(ref)
    for ref in info["implementation_context_not_prediction_gold"]:
        # These hashes document the authoring context, not immutable gold data.
        # Current runtime code is independently pinned in each report's input_identity.
        checked(ref, verify_hash=False)
    legacy = {
        name: {r["id"] for r in load_jsonl(checked(ref))}
        for name, ref in info["legacy_sources"].items()
    }
    corpus = ROOT / "corpora/headphones_commerce_v1"
    manifest = load_manifest(corpus)
    if manifest is None or manifest.fingerprint != info["corpus_fingerprint"]:
        raise ValueError("corpus fingerprint changed")
    manifest.checked_files(corpus)
    docs = {d.id: d for d in manifest.documents}
    rows = load_jsonl(path)

    def normal(text):
        return re.sub(r"[\W_]+", "", text.casefold())

    if (
        len(rows) != info["current_size"]
        or len(rows) != info["target_size"]
        or len({r["id"] for r in rows}) != len(rows)
        or len({normal(r["query"]) for r in rows}) != len(rows)
    ):
        raise ValueError("incomplete or duplicate examples")
    if {r["intent"] for r in rows} != {label.value for label in IntentLabel}:
        raise ValueError("intent coverage differs from runtime label contract")
    initial = load_jsonl(checked(info["draft"]))
    actual = {r["id"]: (r["query"], r["intent"]) for r in rows}
    if any(actual.get(r["id"]) != (r["query"], r["intent"]) for r in initial):
        raise ValueError("initial reviewed queries or labels changed")
    if sum(bool(r["legacy_references"]) for r in rows) != info["legacy_adapted_rows"]:
        raise ValueError("legacy adaptation count changed")
    for target in info["planned_distribution"]:
        for kind in ("ordinary", "boundary"):
            if (
                sum(r["intent"] == target["intent"] and r["sample_kind"] == kind for r in rows)
                != target[kind]
            ):
                raise ValueError("label/kind distribution changed")
    for row in rows:
        if (
            not row["query"].strip()
            or row["split"] != "development"
            or not row["annotation_rationale"]
            or not row["expected_behavior"]
            or not row["forbidden_behavior"]
            or not set(row["annotation_rule_ids"]) <= info["annotation_rules"].keys()
            or not set(row["contrast_intents"]) <= {label.value for label in IntentLabel}
            or row["intent"] in row["contrast_intents"]
        ):
            raise ValueError("invalid annotation")
        for reference in row["legacy_references"]:
            if reference["sample_id"] not in legacy[reference["dataset"]]:
                raise ValueError("unknown legacy sample reference")
        for reference in row["implementation_refs"]:
            resolved = (ROOT / reference).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.is_file():
                raise ValueError("invalid implementation reference")
        for fact in row["source_facts"]:
            doc = docs[fact["document_id"]]
            if fact["document_sha256"] != doc.sha256 or fact["source_id"] != doc.source_id:
                raise ValueError("source identity changed")
            if not fact["quote"].strip() or fact["quote"] not in (corpus / doc.file).read_text(
                encoding="utf-8"
            ):
                raise ValueError("source quote not found")
    return rows, info


def summarize(rows: list[dict], field: str) -> dict:
    """Include failures in denominators and expose precision/recall/F1 by label."""
    pairs = [(r["gold"], r[field]) for r in rows]
    per_label = {}
    for label in IntentLabel:
        gold, predicted = label.value, sum(pred == label.value for _, pred in pairs)
        support = sum(actual == gold for actual, _ in pairs)
        correct = sum(actual == gold and pred == gold for actual, pred in pairs)
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else 0.0
        per_label[gold] = {
            "support": support,
            "predicted": predicted,
            "correct": correct,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    correct = sum(gold == pred for gold, pred in pairs)
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0,
        "macro_f1": sum(r["f1"] for r in per_label.values()) / len(per_label),
        "per_label": per_label,
        "confusion": dict(Counter(f"{gold} -> {pred}" for gold, pred in pairs if gold != pred)),
    }


async def classify_one(example: dict, llm: LLMProvider) -> dict:
    """Use the actual classifier, but keep its fallback out of pure-model scores."""
    observed = {}

    async def generate(*args, **kwargs):
        try:
            response = await llm.generate(*args, **kwargs)
        except LLMProviderError:
            observed["provider_error"] = True
            raise
        observed["response"] = response
        return response

    classifier = IntentClassifier(
        cast(LLMProvider, SimpleNamespace(generate=generate)), apply_overlay=False
    )
    result = await classifier.classify(example["query"])
    error = "provider_error" if observed.get("provider_error") else None
    if error is None:
        try:
            # classify() intentionally catches parse failures. Inspect the same completion
            # to distinguish successful model output from that operational fallback.
            parse_model(observed["response"].content, IntentResult)
        except LLMOutputError:
            error = "parse_error"
    runtime_label, overlay_note = apply_intent_overlay(
        example["query"], result.label, fallback_mode=bool(error)
    )
    return {
        "id": example["id"],
        "query": example["query"],
        "gold": example["intent"],
        "rules_pred": rule_based_intent(example["query"]).label.value,
        "llm_pred": "ERROR" if error else result.label.value,
        "llm_overlay_pred": "ERROR" if error else runtime_label.value,
        "runtime_pred": runtime_label.value,
        "error": error,
        "fallback_used": bool(error),
        "overlay_note": overlay_note,
        "model": observed["response"].model if "response" in observed else None,
        "rationale": result.rationale,
    }


def input_identity(registry: Path, info: dict) -> dict:
    """Pin current code and labelled input, including uncommitted changes."""
    files = sorted(ROOT.glob("app/**/*.py")) + [Path(__file__), ROOT / "uv.lock"]
    code = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    return {
        "registry_sha256": digest(registry),
        "dataset_sha256": digest(registry.parent / info["development"]["file"]),
        "corpus_fingerprint": info["corpus_fingerprint"],
        "code_sha256": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        "code_files": code,
    }


async def run(registry: Path, output: Path, *, use_llm: bool) -> dict:
    """Record one baseline without tuning labels or runtime prompts on predictions."""
    examples, info = load_intent_dataset(registry)
    settings = Settings()
    if use_llm and not settings.llm_configured:
        raise ValueError("real LLM required; no fake fallback")
    if output.exists():
        raise ValueError("output already exists")
    before = input_identity(registry, info)
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen = {
        "created_at": datetime.now(UTC).isoformat(),
        "identity": before,
        "model_requested": settings.deepseek_model if use_llm else None,
        "temperature": 0,
        "max_tokens": 256,
        "llm_timeout_seconds": settings.llm_timeout_seconds,
        "llm_max_retries": settings.llm_max_retries,
    }
    with output.with_suffix(".inputs.json").open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2)
    if use_llm:
        provider = DeepSeekProvider(settings)
        semaphore = asyncio.Semaphore(min(4, settings.llm_max_concurrency))

        async def one(example):
            async with semaphore:
                result = await classify_one(example, provider)
                print("completed", example["id"], result["error"] or "ok", flush=True)
                return result

        try:
            rows = await asyncio.gather(*(one(example) for example in examples))
        finally:
            await provider.aclose()
    else:
        rows = [
            {
                "id": r["id"],
                "query": r["query"],
                "gold": r["intent"],
                "rules_pred": rule_based_intent(r["query"]).label.value,
            }
            for r in examples
        ]
    fields = (
        ["rules_pred", "llm_pred", "llm_overlay_pred", "runtime_pred"]
        if use_llm
        else ["rules_pred"]
    )
    report = {
        "purpose": "headphone_intent_development_baseline_not_holdout",
        "inputs": frozen,
        "inputs_unchanged": before == input_identity(registry, info),
        "n": len(rows),
        "classifier_calls": len(rows) if use_llm else 0,
        "errors": dict(Counter(r["error"] for r in rows if r.get("error"))),
        "fallback_count": sum(r.get("fallback_used", False) for r in rows),
        "metrics": {field: summarize(rows, field) for field in fields},
        "rows": rows,
        "note": "Self-authored development data with legacy topic references; no independent test. Same completion reused for model/overlay comparison. ERROR counts wrong in both; effective runtime fallback is separate. No routing, retrieval, answer or action evaluation; upstream transport retries may exceed classifier call count.",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def replay_predictions(examples: list[dict], saved: list[dict]) -> list[dict]:
    """Reapply only the current overlay to matching saved model labels, without a model."""
    by_id = {row["id"]: row for row in saved}
    if len(by_id) != len(saved) or set(by_id) != {e["id"] for e in examples}:
        raise ValueError("saved prediction IDs differ from dataset")
    rows = []
    for example in examples:
        old = by_id[example["id"]]
        if (old["query"], old["gold"]) != (example["query"], example["intent"]):
            raise ValueError("saved query or gold changed")
        failed = old["llm_pred"] == "ERROR"
        if failed != bool(old.get("error")):
            raise ValueError("saved failure status inconsistent")
        rules = rule_based_intent(example["query"]).label
        label, note = apply_intent_overlay(
            example["query"],
            rules if failed else IntentLabel(old["llm_pred"]),
            fallback_mode=failed,
        )
        rows.append(
            {
                **old,
                "before_overlay_pred": old["llm_overlay_pred"],
                "rules_pred": rules.value,
                "runtime_pred": label.value,
                "llm_overlay_pred": "ERROR" if failed else label.value,
                "overlay_note": note,
            }
        )
    return rows


async def replay_baseline(registry: Path, source: Path, output: Path) -> dict:
    """Isolate overlay effects and check legacy offline classification; no network calls."""
    examples, info = load_intent_dataset(registry)
    original = json.loads(source.read_text(encoding="utf-8"))
    before = input_identity(registry, info)
    if original["inputs"]["identity"]["dataset_sha256"] != before["dataset_sha256"]:
        raise ValueError("baseline uses a different dataset")
    if output.exists():
        raise ValueError("output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen = {
        "created_at": datetime.now(UTC).isoformat(),
        "identity": before,
        "source_report_sha256": digest(source),
        "prediction_origin": "saved_model_labels",
    }
    with output.with_suffix(".inputs.json").open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2)
    rows = replay_predictions(examples, original["rows"])
    legacy_path = registry.parent / info["legacy_sources"]["intent_100"]["file"]
    offline = OfflineLLMProvider()
    classifier = IntentClassifier(offline)
    legacy = []
    for example in load_jsonl(legacy_path):
        result = await classifier.classify(example["query"])
        legacy.append({"id": example["id"], "gold": example["intent"], "pred": result.label.value})
    report = {
        "purpose": "paired_saved_intent_overlay_development_replay_not_fresh_llm",
        "inputs": frozen,
        "inputs_unchanged": before == input_identity(registry, info)
        and digest(source) == frozen["source_report_sha256"],
        "model_calls": 0,
        "saved_model_rows": len(rows),
        "metrics": {
            field: summarize(rows, field)
            for field in ["rules_pred", "llm_pred", "llm_overlay_pred", "runtime_pred"]
        },
        "fixed": sum(
            r["before_overlay_pred"] != r["gold"] and r["llm_overlay_pred"] == r["gold"]
            for r in rows
        ),
        "regressed": sum(
            r["before_overlay_pred"] == r["gold"] and r["llm_overlay_pred"] != r["gold"]
            for r in rows
        ),
        "rows": rows,
        "legacy_offline": {
            "source_sha256": digest(legacy_path),
            "model_calls": len(offline.calls),
            "metrics": summarize(legacy, "pred"),
            "rows": legacy,
        },
        "note": "Same saved labels isolate the postprocessing change. Not a fresh model run or independent test. Legacy100 measures the real offline/fallback classifier, not LLM accuracy. Original baseline and dataset remain unchanged.",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REGISTRY)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--replay", type=Path, help="Saved baseline; no LLM calls")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.replay and args.llm:
        parser.error("replay reuses saved labels and cannot request a fresh LLM run")
    if args.validate_only:
        rows, info = load_intent_dataset(args.manifest)
        print(json.dumps({"n": len(rows), "legacy_adapted_rows": info["legacy_adapted_rows"]}))
        return
    if args.output is None:
        parser.error("output required")
    report = asyncio.run(
        replay_baseline(args.manifest, args.replay, args.output)
        if args.replay
        else run(args.manifest, args.output, use_llm=args.llm)
    )
    print(
        json.dumps(
            {k: {"n": v["n"], "correct": v["correct"]} for k, v in report["metrics"].items()}
        )
    )


if __name__ == "__main__":
    main()
