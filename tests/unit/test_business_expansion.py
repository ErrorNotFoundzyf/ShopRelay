"""Expanded business data must retain old cases and require actual fact passages."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from eval import business_demo
from eval.business_acceptance import freeze_identity, isolated_settings
from eval.business_cases import (
    REGISTRY,
    ROOT,
    check_turn,
    fact_passages,
    load_business_cases,
    run_cases,
)

EXPANDED = REGISTRY.parent / "e2e_development16_manifest.json"


def local_copy(tmp_path, *, mutate, keep_base=False):
    info = json.loads(EXPANDED.read_text(encoding="utf-8"))
    original = EXPANDED.parent / info["development"]["file"]
    rows = [json.loads(line) for line in original.read_text(encoding="utf-8").splitlines()]
    if not keep_base:
        info.pop("base_development")
        rows = [rows[11]]  # B12: two explicit facts, one with sufficient alternatives.
    else:
        base = info["base_development"]
        (tmp_path / base["file"]).write_bytes((REGISTRY.parent / base["file"]).read_bytes())
    mutate(rows)
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    info["development"].update(
        file=dataset.name,
        sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        scenarios=len(rows),
        turns=sum(len(row["turns"]) for row in rows),
    )
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(info), encoding="utf-8")
    return path


def test_expansion_is_16_scenarios_29_turns_and_old_nine_are_intact():
    cases, info = load_business_cases(EXPANDED)
    old, _ = load_business_cases()
    assert len(cases) == 16 and sum(len(c.turns) for c in cases) == 29
    assert [c.model_dump() for c in cases[:9]] == [c.model_dump() for c in old]
    assert sum(len(t.required_fact_chunks) for c in cases[9:] for t in c.turns) == 24
    legacy = {
        json.loads(line)["id"]
        for line in (ROOT / info["legacy_e2e_source"]["file"])
        .read_text(encoding="utf-8")
        .splitlines()
    }
    assert all(set(ids) <= legacy for ids in info["legacy_e2e_references"].values())


def test_document_hit_and_invented_citation_do_not_cover_missing_fact():
    cases, _ = load_business_cases(EXPANDED)
    turn = next(c for c in cases if c.id == "B12").turns[0]
    trace = {
        "retrieved_document_ids": ["wh_ch720n_store_warranty"],
        "retrieved_chunks": [{"chunk_id": "wh_ch720n_store_warranty_00"}],
    }
    response = {
        "citations": [
            {"document_id": "wh_ch720n_store_warranty", "chunk_id": "wh_ch720n_store_warranty_02"}
        ],
        "refused": False,
    }
    result = check_turn(turn, response, 200, trace, [])
    assert result["retrieved_complete"] and result["cited_complete"]
    assert not result["required_facts_visible"] and not result["required_facts_cited"]
    assert not fact_passages(turn, response, trace)["manufacturer_distinction"]["cited"]


def test_sufficient_alternative_is_accepted_without_requiring_all_sources():
    cases, _ = load_business_cases(EXPANDED)
    turn = next(c for c in cases if c.id == "B12").turns[1]
    trace = {
        "retrieved_chunks": [
            {"chunk_id": "wh_ch720n_care_01"},
            {"chunk_id": "wh_ch720n_store_warranty_01"},
        ]
    }
    response = {"citations": list(trace["retrieved_chunks"])}
    coverage = fact_passages(turn, response, trace)
    assert all(fact["visible"] and fact["cited"] for fact in coverage.values())
    assert coverage["human_damage_review"]["visible"] == ["wh_ch720n_store_warranty_01"]


@pytest.mark.parametrize("chunk_id", ["invented", "wh_ch720n_package_00"])
def test_unknown_or_undeclared_passage_is_rejected_before_models(tmp_path, chunk_id):
    def mutate(rows):
        rows[0]["turns"][0]["required_fact_chunks"]["manufacturer_distinction"] = [chunk_id]

    with pytest.raises(ValueError, match="fact alternatives"):
        load_business_cases(local_copy(tmp_path, mutate=mutate))


def test_repinning_expansion_cannot_silently_change_old_input(tmp_path):
    def mutate(rows):
        rows[0]["turns"][0]["message"] = "replaced original question"

    with pytest.raises(ValueError, match="original development case"):
        load_business_cases(local_copy(tmp_path, mutate=mutate, keep_base=True))


def test_development_freeze_pins_the_actual_selected_registry_and_dataset():
    _, info = load_business_cases(EXPANDED)
    identity = freeze_identity(
        info,
        isolated_settings(),
        "local-bge",
        "local-reranker",
        registry_path=EXPANDED,
        split="development",
    )
    assert identity["cases"]["file"] == "e2e_development_16.jsonl"
    assert EXPANDED.relative_to(ROOT).as_posix() in identity["input_files"]
    assert "eval/dataset/headphones_commerce_v1/e2e_development_16.jsonl" in identity["input_files"]


def test_business_output_is_not_overwritten_or_models_loaded(tmp_path, monkeypatch):
    output = tmp_path / "existing.json"
    output.write_text("original", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "business_demo",
            "--suite",
            "development",
            "--registry",
            str(EXPANDED),
            "--embedding-path",
            "unused",
            "--reranker-path",
            "unused",
            "--output",
            str(output),
        ],
    )

    def unexpected(*args):
        pytest.fail("must reject existing output before loading models")

    monkeypatch.setattr(business_demo, "local_models", unexpected)
    with pytest.raises(SystemExit):
        business_demo.main()
    assert output.read_text(encoding="utf-8") == "original"


def test_progress_rows_append_full_unicode_responses_without_replacing_prior_rows(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.touch()
    first = {"id": "B10", "turn": 0, "response": {"answer": "券不是个人已领权益"}}
    second = {"id": "B10", "turn": 1, "checks": {"required_facts_visible": False}}
    business_demo.append_progress(path, first)
    assert json.loads(path.read_text(encoding="utf-8")) == first
    business_demo.append_progress(path, second)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        first,
        second,
    ]


async def test_next_turn_failure_keeps_prior_full_row_and_restores_observer(tmp_path):
    cases, _ = load_business_cases(EXPANDED)
    case = next(c for c in cases if c.id == "B10")
    progress = tmp_path / "progress.jsonl"
    progress.touch()

    async def original(state):
        return state

    service = SimpleNamespace(_invoke=original)

    class Client:
        calls = 0

        async def post(self, path, *, json):
            self.calls += 1
            if self.calls == 2:
                persisted = progress.read_text(encoding="utf-8").splitlines()
                assert len(persisted) == 1
                raise RuntimeError("second request interrupted")
            return SimpleNamespace(status_code=200, json=lambda: {"answer": "saved answer"})

        async def get(self, path):
            return SimpleNamespace(json=lambda: [])

    with pytest.raises(RuntimeError, match="second request interrupted"):
        await run_cases(
            Client(),
            service,
            [case],
            on_row=lambda row: business_demo.append_progress(progress, row),
        )
    persisted = json.loads(progress.read_text(encoding="utf-8"))
    assert persisted["response"]["answer"] == "saved answer"
    assert persisted["input"] == case.turns[0].message
    assert "graph" in persisted and "checks" in persisted
    assert service._invoke is original


def test_existing_progress_is_rejected_before_model_loading(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    progress = output.with_suffix(".rows.jsonl")
    progress.write_text("prior attempt", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["business_demo", "--output", str(output)])
    with pytest.raises(SystemExit):
        business_demo.main()
    assert progress.read_text(encoding="utf-8") == "prior attempt"
    assert not output.exists()
