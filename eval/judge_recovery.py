"""Conservative offline schema/provenance recovery; never re-ask or change judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.semantic_judge import evaluate_output, normalized


def recover_output(
    payload: dict, raw: str, documents: list[dict], usage: dict | None = None
) -> dict:
    """Resolve explicit metadata aliases using only frozen, actually supplied source text.

    Semantic pass/fail findings are preserved. Composite or invented quotes are not repaired.
    A missing grounding category can be inferred only from explicit pass plus valid actual
    evidence; an explicit unknown is never replaced. Original output remains available.
    """
    edits = []
    try:
        body = json.loads(raw)
    except (ValueError, TypeError):
        return evaluate_output(payload, raw, usage)
    if not isinstance(body, dict) or not isinstance(body.get("checks"), list):
        return evaluate_output(payload, raw, usage)
    sources = payload["sources"]
    aliases: dict[str, set[str]] = {}
    for key in sources:
        if not key.startswith(("gold:", "seen:")):
            continue
        chunk_id = key.split(":", 1)[1]
        for document in documents:
            if chunk_id.startswith(document["id"] + "_"):
                for alias in [document["id"], document["source_id"]]:
                    aliases.setdefault(alias, set()).add(key)
    for finding in body["checks"]:
        if not isinstance(finding, dict):
            continue
        id_ = finding.get("id")
        if (
            id_ == "grounding"
            and finding.get("status") == "no_external_claims"
            and ("grounding_kind" not in body or body["grounding_kind"] == "no_external_claims")
        ):
            finding["status"] = "pass"
            body["grounding_kind"] = "no_external_claims"
            edits.append({"kind": "move_no_external_claims_to_category", "check": id_})
        evidence_list = finding.get("evidence", [])
        if not isinstance(evidence_list, list):
            continue
        for evidence in evidence_list:
            if not isinstance(evidence, dict) or not isinstance(evidence.get("quote"), str):
                continue
            source_id = evidence.get("source_id")
            quote = normalized(evidence["quote"])
            if not isinstance(source_id, str) or len(quote) < 8:
                continue
            if source_id not in sources and source_id in aliases:
                matches = [key for key in aliases[source_id] if quote in normalized(sources[key])]
                matches.sort(key=lambda key: (key.startswith("gold:"), key))
                if matches:
                    evidence["source_id"] = matches[0]
                    edits.append(
                        {
                            "kind": "verified_provenance_alias",
                            "from": source_id,
                            "to": matches[0],
                            "check": id_,
                        }
                    )
            source_id = evidence.get("source_id")
            if id_ == "grounding" and isinstance(source_id, str) and source_id.startswith("gold:"):
                actual = "seen:" + source_id.split(":", 1)[1]
                if actual in sources and quote in normalized(sources[actual]):
                    evidence["source_id"] = actual
                    edits.append(
                        {
                            "kind": "oracle_quote_also_actually_visible",
                            "from": source_id,
                            "to": actual,
                            "check": id_,
                        }
                    )
    grounding = next(
        (
            item
            for item in body["checks"]
            if isinstance(item, dict) and item.get("id") == "grounding"
        ),
        None,
    )
    if grounding and "grounding_kind" not in body and grounding.get("status") == "pass":
        citations = grounding.get("evidence", [])
        if (
            isinstance(citations, list)
            and citations
            and all(
                isinstance(e, dict)
                and isinstance(e.get("source_id"), str)
                and not e["source_id"].startswith("gold:")
                and e["source_id"] in sources
                and isinstance(e.get("quote"), str)
                and len(normalized(e["quote"])) >= 8
                and normalized(e["quote"]) in normalized(sources[e["source_id"]])
                for e in citations
            )
        ):
            body["grounding_kind"] = "evidence"
            edits.append({"kind": "derive_category_from_explicit_actual_evidence"})
    canonical = json.dumps(body, ensure_ascii=False)
    result = evaluate_output(payload, canonical, usage)
    return {
        **result,
        "raw_output": raw,
        "raw_output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "canonical_output_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "normalizations": edits,
        "model_calls": 0,
    }


def main():
    """Recover a complete retained run offline, while leaving every raw artifact intact."""
    from eval.calibrated_e2e import (
        CALIBRATION,
        REGISTRY,
        aggregate,
        file_sha,
        load_inputs,
        unscorable_reason,
        write_report,
    )
    from eval.semantic_judge import calibration_summary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--calibration-report", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path)
    args = parser.parse_args()
    prefix = str(args.prefix)
    output = str(args.output_prefix or Path(prefix + "_offline_recovery_v1"))
    output_paths = [Path(output + "_semantic.json"), Path(output + "_summary.json")]
    if any(p.exists() for p in output_paths):
        parser.error("offline output already exists; never overwrite a prior result")
    business_path, raw_path = Path(prefix + "_business.json"), Path(prefix + "_semantic.rows.jsonl")
    business = json.loads(business_path.read_text(encoding="utf-8"))
    original = json.loads(Path(prefix + "_summary.json").read_text(encoding="utf-8"))
    from eval.business_cases import ROOT

    if original["status"] != "completed" or not original["freeze_unchanged"]:
        raise ValueError("only complete frozen runs can be recovered")
    if json.loads(Path(prefix + "_semantic.json").read_text(encoding="utf-8"))[
        "input_report_sha256"
    ] != file_sha(business_path):
        raise ValueError("semantic output belongs to a different business run")
    inputs = business["freeze"]["identity"]["input_files"]
    for file, expected in inputs.items():
        if file_sha(ROOT / file) != expected:
            raise ValueError("frozen input changed")
    calibration_path = args.calibration_report.resolve()
    if not calibration_path.is_relative_to(ROOT) or inputs.get(
        calibration_path.relative_to(ROOT).as_posix()
    ) != file_sha(calibration_path):
        raise ValueError("calibration report not bound by business freeze")
    manifest = json.loads(
        (ROOT / "corpora/headphones_commerce_v1/manifest.json").read_text(encoding="utf-8")
    )
    _, _, rubrics, cal_info, controls = load_inputs(REGISTRY, CALIBRATION)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    cal_rows = []
    for row, control in zip(calibration["rows"], controls, strict=True):
        if row["id"] != control["id"]:
            raise ValueError("calibration output order changed")
        cal_rows.append(
            {
                **recover_output(control["payload"], row["raw_output"], manifest["documents"]),
                "expected_verdict": control["expected_verdict"],
            }
        )
    cal_summary = calibration_summary(cal_rows, cal_info["policy"])
    if not cal_summary["gate_passed"]:
        raise ValueError("offline compatibility fails original calibration policy")
    raw_rows = [json.loads(s) for s in raw_path.read_text(encoding="utf-8").splitlines()]
    results = []
    for row, business_row in zip(raw_rows, business["rows"], strict=True):
        if row["id"] != f'{business_row["id"]}:T{business_row["turn"] + 1}':
            raise ValueError("semantic output does not match the frozen business row")
        if reason := unscorable_reason(business_row):
            if (
                "raw_output" in row
                or row["verdict"] != "uncertain"
                or row["validation_errors"] != [reason]
            ):
                raise ValueError("unscorable row has an unexpected semantic result")
            results.append(
                {
                    "id": row["id"],
                    "verdict": "uncertain",
                    "validation_errors": [reason],
                    "original_verdict": "uncertain",
                    "original_validation_errors": [reason],
                }
            )
            continue
        result = recover_output(
            row["payload"], row["raw_output"], manifest["documents"], row.get("usage")
        )
        if row["verdict"] == "fail" and result["verdict"] == "pass":
            raise ValueError("offline recovery cannot promote an explicit failure")
        if result.get("decision"):
            statuses = {c["id"]: c["status"] for c in result["decision"]["checks"]}
            for check in json.loads(row["raw_output"])["checks"]:
                if (
                    check["status"] in {"pass", "fail", "uncertain"}
                    and statuses[check["id"]] != check["status"]
                ):
                    raise ValueError("offline recovery changed a semantic finding")
        results.append(
            {
                **result,
                "original_verdict": row["verdict"],
                "original_validation_errors": row["validation_errors"],
            }
        )
    summary = {
        "protocol": "deterministic_schema_and_frozen_provenance_compatibility_v1",
        "original_results": original["results"],
        "recovered_results": aggregate(business, results, rubrics),
        "calibration_same_raw_outputs": cal_summary,
        "new_model_calls": 0,
        "raw_model_responses_unchanged": True,
        "semantic_findings_unchanged": True,
        "input_business_sha256": file_sha(business_path),
        "input_semantic_rows_sha256": file_sha(raw_path),
        "processor_sha256": file_sha(Path(__file__)),
        "remaining_uncertain": [
            {"id": r["id"], "errors": r["validation_errors"]}
            for r in results
            if r["verdict"] == "uncertain"
        ],
        "note": "Preserve both reports. Exact provenance binding cannot establish semantic entailment or independent human accuracy.",
    }
    write_report(output_paths[0], {"rows": results})
    write_report(output_paths[1], summary)
    print(json.dumps(summary["recovered_results"], ensure_ascii=False))


if __name__ == "__main__":
    main()
