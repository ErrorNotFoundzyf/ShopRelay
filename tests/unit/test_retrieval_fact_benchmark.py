"""Passage-fact metrics cannot be replaced by document hits or artificial multi-doc gold."""

import json
import sys

import pytest

from app.providers.embeddings import HashEmbeddingProvider
from app.providers.reranker import LexicalRerankProvider
from app.retrieval.bm25 import BM25Retriever
from app.schemas.retrieval import RetrievedChunk
from eval import retrieval_benchmark as benchmark

REGISTRY = benchmark.ROOT / "eval/dataset/headphones_commerce_v1/retrieval60_manifest.json"


def one_case_registry(tmp_path, *, change=None):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    row = next(
        json.loads(s)
        for s in (REGISTRY.parent / "retrieval_development_60.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if json.loads(s)["id"] == "hc_warranty"
    )
    if change:
        change(row)
    path = tmp_path / "case.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    registry.pop("base_dataset")
    registry["splits"]["development"].update(
        file=path.name, sha256=benchmark.digest(path), expected_count=1
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(registry), encoding="utf-8")
    return manifest


def test_source_checked60_preserves_original_inputs_and_covers40_documents():
    _, cases, _ = benchmark.load_inputs(REGISTRY)
    assert len(cases) == 60 and sum(c.expect_empty for c in cases) == 2
    assert sum(len(c.required_facts) for c in cases) == 92
    assert len({a.document_id for c in cases for f in c.required_facts for a in f.evidence}) == 40
    _, original, _ = benchmark.load_inputs(REGISTRY.parent / "benchmark_manifest.json")
    by_id = {c.id: c for c in cases}
    assert len(original) == 36
    for old in original:
        assert (old.query, old.scope, old.expect_empty) == (
            by_id[old.id].query,
            by_id[old.id].scope,
            by_id[old.id].expect_empty,
        )


def test_document_hit_does_not_cover_another_passage_fact():
    _, cases, _ = benchmark.load_inputs(REGISTRY)
    case = next(c for c in cases if c.id == "hc_warranty")
    anchor = case.required_facts[0].evidence[0]
    hit = RetrievedChunk(
        chunk_id=anchor.chunk_id,
        document_id=anchor.document_id,
        title="warranty",
        content=anchor.quote,
        score=1,
    )
    result = benchmark.fact_coverage(case, [hit])
    assert result["required"] == 2 and len(result["covered"]) == 1
    assert not result["complete"]


def test_one_passage_can_support_all_facts_without_forcing_two_documents():
    _, cases, _ = benchmark.load_inputs(REGISTRY)
    case = next(c for c in cases if c.id == "hc_cross_coupon")
    anchor = next(
        a for a in case.required_facts[0].evidence if a.chunk_id == "wh_ch720n_refund_boundaries_01"
    )
    hit = RetrievedChunk(
        chunk_id=anchor.chunk_id,
        document_id=anchor.document_id,
        title="refund",
        content=anchor.quote,
        score=1,
    )
    assert benchmark.fact_coverage(case, [hit])["complete"]
    assert [anchor.document_id] in case.required_evidence_sets


def test_invented_quote_is_rejected_before_models(tmp_path):
    def change(row):
        row["required_facts"][0]["evidence"][0]["quote"] = "invented source claim"

    with pytest.raises(ValueError, match="fact passage"):
        benchmark.load_inputs(one_case_registry(tmp_path, change=change))


async def test_document_score_can_pass_while_final_passage_fact_is_missing(tmp_path, monkeypatch):
    registry = one_case_registry(tmp_path)

    def ranked(self, query, *, top_k, scope=None):
        by_id = {c.chunk_id: c for c in self._chunks}
        return [by_id["wh_ch720n_store_warranty_00"], by_id["wh_ch720n_store_warranty_02"]][:top_k]

    monkeypatch.setattr(BM25Retriever, "search", ranked)
    report = await benchmark.compare(
        HashEmbeddingProvider(64),
        LexicalRerankProvider(),
        registry_path=registry,
        candidate_k=2,
        final_k=1,
        passage_k=1,
    )
    row = report["variants"]["bm25"]["cases"][0]
    assert row["p_at_1"] == row["recall"] == 1
    assert row["candidate_fact_coverage"]["complete"]
    assert not row["selected_fact_coverage"]["complete"]
    assert set(row["missing_fact_stages"].values()) == {"final_budget"}
    assert len(row["selected_chunk_ids"]) == 1


async def test_fact_labels_require_explicit_passage_budget_before_inference():
    with pytest.raises(ValueError, match="explicit passage_k"):
        await benchmark.compare(
            HashEmbeddingProvider(64), LexicalRerankProvider(), registry_path=REGISTRY
        )


def test_named_report_is_not_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    path.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--mode", "semantic", "--output", str(path)])
    with pytest.raises(SystemExit):
        benchmark.main()
    assert path.read_text(encoding="utf-8") == "original"
