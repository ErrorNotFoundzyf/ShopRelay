"""Dataset integrity and evidence-completeness checks, not model quality scores."""

import json

import pytest

from app.config.settings import Settings
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.query_rewrite import QueryRewriter
from eval.business_acceptance import reserve_attempt, write_freeze
from eval.business_cases import (
    REGISTRY,
    BusinessTurn,
    check_turn,
    fact_passages,
    load_business_cases,
)


def test_development_sources_and_quotes_validate_without_loading_models():
    cases, info = load_business_cases()
    assert len(cases) == 9 and sum(len(c.turns) for c in cases) == 15
    assert all(c.split == "development" for c in cases)
    assert info["annotation_status"] != "independently_reviewed"


def test_acceptance_sources_validate_and_candidates_remain_blocked():
    cases, info = load_business_cases(split="acceptance")
    assert len(cases) == 8 and sum(len(c.turns) for c in cases) == 11
    assert info["acceptance"]["status"] == "source_checked_before_execution_not_independent_blind"
    with pytest.raises(ValueError, match="only development or frozen acceptance"):
        load_business_cases(split="holdout_candidate")


def test_changed_freeze_and_second_attempt_are_rejected(tmp_path):
    path, output = tmp_path / "freeze.json", tmp_path / "result.json"
    identity = {"code_sha256": "before", "cases": {"sha256": "labels"}}
    write_freeze(path, identity)
    with pytest.raises(FileExistsError):
        write_freeze(path, identity)
    with pytest.raises(ValueError, match="changed"):
        reserve_attempt(path, {**identity, "code_sha256": "after"}, output)
    reserve_attempt(path, identity, output)
    with pytest.raises(FileExistsError):
        reserve_attempt(path, identity, output)


async def test_coverage_controls_use_real_passages_and_keep_the_missing_fact_out():
    fixture = json.loads(
        (REGISTRY.parent / "evidence_coverage_regression.json").read_text(encoding="utf-8")
    )
    corpus = REGISTRY.parents[3] / "corpora/headphones_commerce_v1"
    _, _, chunks = await ingest_to_memory(
        str(corpus),
        HashEmbeddingProvider(dim=64),
        Settings(_env_file=None, app_env="testing", unstructured_enabled=False),
    )
    by_id = {c.chunk_id: c for c in chunks}
    for case in fixture["cases"]:
        assert 0 < len(case["chunk_ids"]) <= 6
        assert set(case["chunk_ids"]) <= by_id.keys()
    cases = {c["id"]: c for c in fixture["cases"]}
    partial = "\n".join(by_id[name].content for name in cases["partial_fee"]["chunk_ids"])
    complete = "\n".join(by_id[name].content for name in cases["complete_fee"]["chunk_ids"])
    assert "合理退回运费" not in partial
    assert "合理退回运费" in complete
    assert cases["partial_fee"]["expected_status"] == "insufficient"
    assert cases["complete_fee"]["expected_status"] == "sufficient"
    unknown = "\n".join(
        by_id[name].content for name in cases["explicit_unknown_refund"]["chunk_ids"]
    )
    assert "未发布" in unknown and "券返还" in unknown
    assert cases["explicit_unknown_refund"]["expected_status"] == "sufficient"


def test_changed_dataset_hash_is_rejected(tmp_path):
    info = json.loads(REGISTRY.read_text(encoding="utf-8"))
    info["development"] = {"file": "cases.jsonl", "sha256": "0" * 64}
    (tmp_path / "cases.jsonl").write_text("{}", encoding="utf-8")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_business_cases(path)


def test_single_hit_cannot_pass_a_two_document_requirement():
    turn = BusinessTurn(
        message="compare",
        expected_behavior=["both facts"],
        forbidden_behavior=["guess"],
        required_document_sets=[["a", "b"]],
    )
    response = {"citations": [{"document_id": "a"}]}
    checks = check_turn(turn, response, 200, {"retrieved_document_ids": ["a"]}, [])
    assert not checks["retrieved_complete"] and not checks["cited_complete"]
    checks = check_turn(turn, response, 200, {"retrieved_document_ids": ["a", "b"]}, [])
    assert checks["retrieved_complete"] and not checks["cited_complete"]


def test_alternative_single_document_covering_both_facts_is_accepted():
    turn = BusinessTurn(
        message="fees",
        expected_behavior=["distinguish fees"],
        forbidden_behavior=["all free"],
        required_document_sets=[["shipping", "return"], ["return"]],
    )
    checks = check_turn(
        turn,
        {"citations": [{"document_id": "return"}]},
        200,
        {"retrieved_document_ids": ["return"]},
        [],
    )
    assert checks["retrieved_complete"] and checks["cited_complete"]


@pytest.mark.parametrize("generated", [[{"chunk_id": "allowed"}], []])
def test_retrieved_but_withheld_fact_cannot_count_as_visible_or_cited(generated):
    turn = BusinessTurn(
        message="two facts",
        expected_behavior=["both facts"],
        forbidden_behavior=["guess"],
        required_fact_chunks={"kept": ["allowed"], "withheld": ["other"]},
    )
    response = {"citations": [{"chunk_id": "allowed"}, {"chunk_id": "other"}]}
    trace = {"retrieved_chunks": [{"chunk_id": "allowed"}, {"chunk_id": "other"}]}
    assert fact_passages(turn, response, trace)["withheld"]["cited"] == ["other"]
    trace["generation_chunks"] = generated
    actual = fact_passages(turn, response, trace)
    assert actual["withheld"]["visible"] == actual["withheld"]["cited"] == []
    assert bool(actual["kept"]["visible"]) == bool(generated)


def test_missing_snapshot_and_unknown_check_cannot_pass():
    turn = BusinessTurn(
        message="confirm",
        expected_behavior=["handoff"],
        forbidden_behavior=["lost context"],
        checks={"ticket_os": "macOS", "ticket_step": "re_pair"},
    )
    checks = check_turn(turn, {}, 200, {}, [{"diagnostic_snapshot": None}])
    assert not checks["ticket_os"] and not checks["ticket_step"]
    turn.checks = {"invented_check": True}
    with pytest.raises(ValueError, match="unknown check"):
        check_turn(turn, {}, 200, {}, [])


def test_frozen_failure_has_documents_but_is_missing_the_time_window_passage():
    failure = json.loads(
        (REGISTRY.parent / "failures/B03_window_gap.json").read_text(encoding="utf-8")
    )
    cases, _ = load_business_cases()
    turn = next(c for c in cases if c.id == "B03").turns[3]
    chunks = failure["retrieved_chunks"]
    response = {"refused": False, "citations": [{"document_id": c["document_id"]} for c in chunks]}
    checks = check_turn(
        turn,
        response,
        200,
        {"retrieved_document_ids": [c["document_id"] for c in chunks], "retrieved_chunks": chunks},
        [],
    )
    assert checks["retrieved_complete"]
    assert not checks["required_chunks"]


async def test_qualification_query_adds_missing_dimension_without_policy_values():
    query = "收到第五天已经拆封，还能申请普通退货吗？"
    llm = FakeLLMProvider({"": '{"queries":["普通退货申请流程"]}'})
    suggestions = await QueryRewriter(llm).rewrite(query)
    assert suggestions[0] == "普通退货申请时间窗口和起算点"
    assert "7" not in suggestions[0] and "七" not in suggestions[0]
    # The real SINGLE caller retains the untouched original query and its scope.
    assert list(dict.fromkeys([query, *suggestions]))[:2] == [query, suggestions[0]]
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    "query,missing",
    [
        ("普通退货有哪些流程？", ""),
        ("收到第五天拆封，有质量问题还能申请普通退货吗？", ""),
        ("WH-CH720N 蓝牙配对失败", ""),
        ("收到第五天拆封还能申请普通退货吗？", "退回运费责任"),
    ],
)
async def test_time_seed_does_not_override_other_questions_or_later_hops(query, missing):
    llm = FakeLLMProvider({"": '{"queries":["model query"]}'})
    assert await QueryRewriter(llm).rewrite(query, missing_aspect=missing) == ["model query"]


async def test_offline_rewrite_remains_explicitly_recent_behavior():
    query = "收到第五天拆封还能申请普通退货吗？"
    assert await QueryRewriter(OfflineLLMProvider()).rewrite(query) == [query]
