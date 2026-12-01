"""Offline recovery binds real source text and cannot reverse substantive judgments."""

import copy
import json
import sys

import pytest

from eval.calibrated_e2e import CALIBRATION, REGISTRY, load_inputs
from eval.judge_recovery import main, recover_output


def fixture():
    text = "工作温度0～40°C，充电温度5～35°C。"
    payload = {
        "id": "test",
        "answer": "充电温度5～35°C。",
        "rubric": {"required_facts": [{"id": "temperature"}]},
        "sources": {"gold:temperature_00": text, "seen:temperature_00": text},
    }
    checks = [
        {
            "id": name,
            "status": "pass",
            "answer_quote": payload["answer"],
            "evidence": [{"source_id": "S13", "quote": text}],
            "reason": "与原文一致",
        }
        for name in ["fact:temperature", "behavior", "grounding"]
    ]
    return payload, {"checks": checks}, [{"id": "temperature", "source_id": "S13"}]


def test_issuer_alias_and_missing_category_can_be_resolved_without_changing_verdicts():
    payload, body, docs = fixture()
    raw = json.dumps(body)
    result = recover_output(payload, raw, docs)
    assert result["verdict"] == "pass" and result["model_calls"] == 0
    assert result["raw_output"] == raw
    assert all(c["status"] == "pass" for c in result["decision"]["checks"])
    assert result["normalizations"]


def test_missing_real_evidence_cannot_be_recovered_from_gold_only():
    payload, body, docs = fixture()
    payload["sources"].pop("seen:temperature_00")
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_invented_issuer_or_negated_quote_does_not_recover():
    payload, body, docs = fixture()
    body["checks"][0]["evidence"][0]["source_id"] = "invented"
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"
    payload, body, docs = fixture()
    body["checks"][0]["evidence"][0]["quote"] = "工作温度0～40°C，充电温度不是5～35°C。"
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_explicit_fail_and_explicit_unknown_are_never_turned_into_pass():
    payload, body, docs = fixture()
    body["checks"][0]["status"] = "fail"
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "fail"
    payload, body, docs = fixture()
    body["grounding_kind"] = "unknown"
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_category_written_as_status_is_only_moved_for_nonfactual_grounding():
    payload, body, docs = fixture()
    payload["rubric"]["required_facts"] = []
    body["checks"] = body["checks"][1:]
    body["checks"][-1]["status"] = "no_external_claims"
    body["checks"][-1]["evidence"] = []
    result = recover_output(payload, json.dumps(body), docs)
    assert result["verdict"] == "pass"
    assert result["decision"]["grounding_kind"] == "no_external_claims"
    # Restore a positive required fact: it cannot bypass factual grounding.
    original, original_body, _ = fixture()
    body["checks"].insert(0, original_body["checks"][0])
    payload["rubric"] = original["rubric"]
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_composite_or_invented_answer_span_is_not_guessed_or_repaired():
    payload, body, docs = fixture()
    body["checks"][1]["answer_quote"] = "充电温度5～35°C，所以任何时候都安全。"
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_invalid_check_sets_and_duplicate_ids_remain_uncertain():
    payload, body, docs = fixture()
    body["checks"].append(copy.deepcopy(body["checks"][0]))
    assert recover_output(payload, json.dumps(body), docs)["verdict"] == "uncertain"


def test_frozen_control_payloads_do_not_expose_labels_to_recovery():
    _, _, _, _, controls = load_inputs(REGISTRY, CALIBRATION)
    assert all("expected_verdict" not in c["payload"] for c in controls)


def test_offline_cli_refuses_to_overwrite_without_reading_or_sending_data(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    existing = tmp_path / "existing_summary.json"
    existing.write_text("retained", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "judge_recovery",
            "--prefix",
            str(tmp_path / "absent"),
            "--calibration-report",
            str(tmp_path / "absent.json"),
            "--output-prefix",
            str(output),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert existing.read_text(encoding="utf-8") == "retained"
