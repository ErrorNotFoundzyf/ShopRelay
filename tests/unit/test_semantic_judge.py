"""Judge reliability controls: fabricated quotes and incomplete grading cannot pass."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.providers.base import LLMResponse
from app.providers.deepseek import DeepSeekProvider
from app.schemas.common import TokenUsage
from eval.calibrated_e2e import (
    CALIBRATION,
    REGISTRY,
    ModelBudgetExceeded,
    UsageLedger,
    aggregate,
    load_inputs,
    load_replay,
    unscorable_reason,
)
from eval.semantic_judge import (
    Decision,
    business_payload,
    calibration_summary,
    derived_verdict,
    evaluate_output,
    judge,
    validate_decision,
)


@pytest.fixture
def payload():
    return {
        "id": "example",
        "answer": "充电温度5～35°C。",
        "rubric": {"required_facts": [{"id": "temperature"}]},
        "sources": {
            "gold:temperature": "工作温度0～40°C，充电温度5～35°C。",
            "seen:temperature": "工作温度0～40°C，充电温度5～35°C。",
        },
    }


def decision():
    evidence = {"source_id": "seen:temperature", "quote": "工作温度0～40°C，充电温度5～35°C。"}
    return Decision.model_validate(
        {
            "checks": [
                {
                    "id": id_,
                    "status": "pass",
                    "answer_quote": "充电温度5～35°C",
                    "evidence": [evidence],
                    "reason": "事实和条件与证据一致",
                }
                for id_ in ["fact:temperature", "behavior", "grounding"]
            ],
            "grounding_kind": "evidence",
        }
    )


def test_valid_evidence_passes_without_relying_on_overall_model_score(payload):
    result = decision()
    errors = validate_decision(result, payload)
    assert not errors
    assert derived_verdict(result, errors) == "pass"


@pytest.mark.parametrize(
    "kind",
    [
        "invented_source",
        "invented_quote",
        "invented_answer",
        "missing_check",
        "duplicate_check",
        "oracle_grounding",
        "empty_fact_evidence",
    ],
)
def test_fabricated_or_incomplete_judgments_never_pass(payload, kind):
    result = decision()
    if kind == "invented_source":
        result.checks[0].evidence[0].source_id = "not_provided"
    elif kind == "invented_quote":
        result.checks[0].evidence[0].quote = "这是来源里不存在的原文片段"
    elif kind == "invented_answer":
        result.checks[0].answer_quote = "实际温度只有0到40摄氏度"
    elif kind == "missing_check":
        result.checks.pop()
    elif kind == "duplicate_check":
        result.checks.append(result.checks[0])
    elif kind == "oracle_grounding":
        result.checks[-1].evidence[0].source_id = "gold:temperature"
    else:
        result.checks[0].evidence = []
    errors = validate_decision(result, payload)
    assert errors
    assert derived_verdict(result, errors) == "uncertain"


def test_negated_or_wrong_numbers_are_not_silently_normalized_away(payload):
    result = decision()
    result.checks[0].evidence[0].quote = "工作温度0～40°C，充电温度不是5～35°C。"
    assert validate_decision(result, payload)


def test_real_quote_does_not_itself_prove_entailment(payload):
    result = decision()
    payload["answer"] = "充电温度0～40°C。"
    for check in result.checks:
        check.answer_quote = payload["answer"]
    # Deliberately dishonest model semantics can pass exact-quote validation.
    # This is why calibration and human spot checks are still necessary.
    assert not validate_decision(result, payload)


def test_fail_or_uncertain_finding_cannot_be_overridden(payload):
    result = decision()
    result.checks[0].status = "fail"
    assert derived_verdict(result, []) == "fail"
    result.checks[0].status = "uncertain"
    assert derived_verdict(result, []) == "uncertain"


def test_factual_answer_cannot_claim_it_has_no_external_facts(payload):
    result = decision()
    result.grounding_kind = "no_external_claims"
    assert "fact_answer_cannot_skip_grounding" in validate_decision(result, payload)


def test_calibration_controls_are_source_pinned_and_labels_not_sent():
    cases, _, rubrics, info, controls = load_inputs(REGISTRY, CALIBRATION)
    assert len(cases) == 20 and len(rubrics) == 35 and len(controls) == 20
    assert sum(c["expected_verdict"] == "pass" for c in controls) == 10
    assert info["policy"]["min_correct_passed"] == 9
    assert all("expected_verdict" not in c["payload"] for c in controls)
    assert all("planted_error" not in c["payload"] for c in controls)


def test_any_known_wrong_answer_accepted_blocks_business_evaluation():
    _, _, _, info, controls = load_inputs(REGISTRY, CALIBRATION)
    rows = [
        {
            "expected_verdict": c["expected_verdict"],
            "verdict": c["expected_verdict"],
            "validation_errors": [],
        }
        for c in controls
    ]
    assert calibration_summary(rows, info["policy"])["gate_passed"]
    wrong = next(r for r in rows if r["expected_verdict"] == "fail")
    wrong["verdict"] = "pass"
    summary = calibration_summary(rows, info["policy"])
    assert summary["known_wrong_passed"] == 1
    assert not summary["gate_passed"]
    wrong["verdict"] = "uncertain"
    assert not calibration_summary(rows, info["policy"])["gate_passed"]


def test_invalid_quote_blocks_gate_even_when_model_says_expected_verdict():
    _, _, _, info, controls = load_inputs(REGISTRY, CALIBRATION)
    rows = [
        {
            "expected_verdict": c["expected_verdict"],
            "verdict": c["expected_verdict"],
            "validation_errors": [],
        }
        for c in controls
    ]
    rows[0]["validation_errors"] = ["invented_quote"]
    assert not calibration_summary(rows, info["policy"])["gate_passed"]


async def test_bad_json_is_uncertain_and_not_retried_by_judge(payload):
    class Provider:
        calls = 0

        async def generate(self, *args, **kwargs):
            self.calls += 1
            return LLMResponse(content="not-json", model="test", usage=TokenUsage())

    provider = Provider()
    result = await judge(provider, payload)
    assert result["verdict"] == "uncertain"
    assert provider.calls == 1


async def test_usage_ledger_captures_every_phase_and_limits_calls(tmp_path):
    async def generate(provider, messages, **kwargs):
        return LLMResponse(content="{}", model="test", usage=TokenUsage(total_tokens=12))

    path = tmp_path / "usage.jsonl"
    ledger = UsageLedger(path, max_calls=2, max_tokens=100)
    with patch.object(DeepSeekProvider, "generate", generate), ledger.observe():
        await DeepSeekProvider.generate(SimpleNamespace(), [])
        ledger.phase = "business"
        await DeepSeekProvider.generate(SimpleNamespace(), [])
        with pytest.raises(ModelBudgetExceeded):
            await DeepSeekProvider.generate(SimpleNamespace(), [])
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    assert [r["phase"] for r in rows] == ["calibration", "business"]
    assert ledger.tokens == 24 and ledger.calls == 2 and ledger.exhausted


def test_oracle_facts_are_not_misrepresented_as_seen_evidence():
    cases, _, rubrics, _, _ = load_inputs(REGISTRY, CALIBRATION)
    row = {"response": {"answer": "资料不足"}, "graph": {"retrieved_chunks": []}, "checks": {}}
    payload = business_payload(row, rubrics[0], cases[0].model_dump(), [])
    assert any(k.startswith("gold:") for k in payload["sources"])
    assert not any(k.startswith("seen:") for k in payload["sources"])
    assert "assessment" not in payload  # Do not copy the production grader's verdict.


@pytest.mark.parametrize("generated", [[{"chunk_id": "kept", "content": "ALLOWED"}], []])
def test_withheld_passage_cannot_reenter_judge_grounding_through_knowledge_tool(generated):
    chunks = [
        {"chunk_id": "kept", "content": "ALLOWED"},
        {"chunk_id": "hidden", "content": "WITHHELD_EVIDENCE"},
    ]
    graph = {
        "retrieved_chunks": chunks,
        "tool_results": [
            {"name": "search_knowledge", "success": True, "output": {"chunks": chunks}},
            {"name": "get_order", "success": True, "output": {"status": "shipped"}},
        ],
    }
    rubric = {
        "id": "scope-test",
        "message": "q",
        "required_facts": [],
        "answerability": "partially_answerable",
        "acceptable_response_modes": ["partial"],
        "conditional_facts": [],
        "expected_behavior": [],
        "forbidden_behavior": [],
        "reference_answer": "a",
        "mechanical_checks": {},
    }
    case = {"source_facts": []}
    legacy = business_payload({"graph": graph}, rubric, case, [])
    assert "seen:hidden" in legacy["sources"]
    graph["generation_chunks"] = generated
    actual = business_payload({"graph": graph}, rubric, case, [])
    assert "WITHHELD_EVIDENCE" not in json.dumps(actual)
    assert ("seen:kept" in actual["sources"]) == bool(generated)
    assert json.loads(actual["sources"]["tool:1:get_order"]) == {"status": "shipped"}


def test_uncertainty_is_not_added_to_pass_count():
    business = {"rows": [{"id": "B01", "turn": 0, "checks": {"http_ok": True}}]}
    rubrics = [{"id": "B01:T1", "answerability": "corpus_answerable"}]
    result = aggregate(business, [{"id": "B01:T1", "verdict": "uncertain"}], rubrics)
    assert result["model_judge_passed"] == 0 and result["both_layers_passed"] == 0
    assert result["model_judge_uncertain"] == 1


def test_missing_grounding_metadata_can_reject_but_cannot_create_a_pass(payload):
    raw = decision().model_dump()
    raw.pop("grounding_kind")
    assert evaluate_output(payload, json.dumps(raw))["verdict"] == "uncertain"
    for check in raw["checks"]:
        check["status"] = "fail"
    result = evaluate_output(payload, json.dumps(raw))
    assert result["verdict"] == "fail" and not result["validation_errors"]


def test_offline_replay_keeps_all_raw_outputs_labels_and_historical_usage(tmp_path):
    from eval.business_acceptance import isolated_settings
    from eval.business_cases import ROOT
    from eval.semantic_judge import SYSTEM

    _, _, _, _, controls = load_inputs(REGISTRY, CALIBRATION)
    settings = isolated_settings()
    report = {
        "freeze": {
            "identity": {
                "judge_system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "controls": {
                    "deepseek_model": settings.deepseek_model,
                    "deepseek_base_url": settings.deepseek_base_url,
                },
                "input_files": {
                    p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [CALIBRATION, CALIBRATION.parent / "judge_calibration_v1.jsonl"]
                },
            }
        },
        "rows": [
            {
                "id": c["id"],
                "expected_verdict": c["expected_verdict"],
                "verdict": "uncertain",
                "raw_output": "invalid",
            }
            for c in controls
        ],
    }
    path, usage = tmp_path / "calibration.json", tmp_path / "usage.jsonl"
    path.write_text(json.dumps(report), encoding="utf-8")
    usage.write_text(
        "".join(
            json.dumps({"phase": "calibration", "usage": {"total_tokens": 11}}) + "\n"
            for c in controls
        ),
        encoding="utf-8",
    )
    rows, calls, tokens = load_replay(path, usage, controls)
    assert calls == 20 and tokens == 220 and len(rows) == 20
    assert all(r["raw_output"] == "invalid" and r["verdict"] == "uncertain" for r in rows.values())
    report["rows"][0]["expected_verdict"] = "changed"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="unchanged labels"):
        load_replay(path, usage, controls)


def test_missing_confirmation_response_and_provider_outage_are_not_scored_as_answers():
    assert unscorable_reason({"checks": {"required_pending_missing": False}})
    assert unscorable_reason(
        {"response": {"answer": "请稍后重试"}, "graph": {"assessment": {"status": "unavailable"}}}
    )
    assert unscorable_reason({"response": {"error_code": "LLM_PROVIDER_UNAVAILABLE"}})
    assert (
        unscorable_reason({"response": {"answer": "可回答"}, "checks": {"http_ok": True}}) is None
    )
