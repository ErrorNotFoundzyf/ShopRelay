"""Check annotation revision boundaries and passage-level HTTP regression scoring."""

import copy
import json

from eval.business_acceptance import isolated_settings
from eval.retrieval_benchmark import load_inputs
from eval.retrieval_e2e import REGISTRY, ROOT, business_case, check_facts, input_identity


def test_v2_only_removes_unasked_cable_fact_and_preserves_questions():
    _, revised, _ = load_inputs(REGISTRY)
    _, original, _ = load_inputs(REGISTRY.parent / "retrieval60_manifest.json")
    assert len(revised) == len(original) == 60
    assert sum(len(c.required_facts) for c in revised) == 91
    assert sum(len(c.required_facts) for c in original) == 92
    for old, new in zip(original, revised, strict=True):
        expected = old.model_dump()
        if old.id == "hc60_60":
            expected["required_facts"] = [
                fact for fact in expected["required_facts"] if fact["id"] != "hc60_60:f1"
            ]
        assert new.model_dump() == expected
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert registry["revision"]["parent_sha256"]


def test_relative_and_absolute_registry_pin_the_same_inputs(monkeypatch):
    monkeypatch.chdir(ROOT)
    _, cases, _ = load_inputs(REGISTRY)
    settings = isolated_settings()
    assert input_identity(REGISTRY, cases, settings) == input_identity(
        REGISTRY.relative_to(ROOT), cases, settings
    )


def test_bridge_keeps_exact_query_and_all_fact_alternatives():
    _, cases, _ = load_inputs(REGISTRY)
    case = next(c for c in cases if c.id == "hc60_56")
    bridged = business_case(case)
    assert bridged.turns[0].message == case.query
    assert bridged.turns[0].expected_behavior == [f.description for f in case.required_facts]
    assert bridged.turns[0].required_document_sets == case.required_evidence_sets
    assert len(bridged.source_facts) == sum(len(f.evidence) for f in case.required_facts)
    assert not bridged.turns[0].checks.get("required_chunks")


def test_missing_window_passage_fails_despite_document_level_success():
    _, cases, _ = load_inputs(REGISTRY)
    case = next(c for c in cases if c.id == "hc60_57")
    report = {
        "rows": [
            {
                "id": case.id,
                "graph": {
                    "retrieved_chunks": [
                        {
                            "chunk_id": "wh_ch720n_return_general_01",
                            "document_id": "wh_ch720n_return_general",
                            "content": "application is not approval",
                        }
                    ]
                },
                "response": {"citations": [{"chunk_id": "wh_ch720n_return_general_01"}]},
                "checks": {"retrieved_complete": True},
            }
        ]
    }
    check_facts(report, [case], [])
    assert report["failed_turns"] == 1
    assert "hc60_57:f1" in report["rows"][0]["final_fact_coverage"]["missing"]
    complete = copy.deepcopy(report)
    complete["rows"][0]["graph"]["retrieved_chunks"] = [
        {
            "chunk_id": fact.evidence[0].chunk_id,
            "document_id": fact.evidence[0].document_id,
            "content": fact.evidence[0].quote,
        }
        for fact in case.required_facts
    ]
    # An unsupported citation must not satisfy a fact absent from the visible passages.
    complete["rows"][0]["response"]["citations"] = [
        {"chunk_id": "invented"},
        *[{"chunk_id": c["chunk_id"]} for c in complete["rows"][0]["graph"]["retrieved_chunks"]],
    ]
    check_facts(complete, [case], [])
    assert complete["failed_turns"] == 0
