"""Regression gates for pinned data, honest backends and evidence-completeness scores."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config.settings import Settings
from app.providers.embeddings import BgeM3EmbeddingProvider, HashEmbeddingProvider
from app.providers.reranker import CrossEncoderRerankProvider, LexicalRerankProvider
from eval import retrieval_benchmark as benchmark


def registry_for(tmp_path: Path, cases: list[dict]) -> Path:
    """Pin independent test fixtures against the actual checked-in corpus."""
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text("\n".join(json.dumps(c) for c in cases), encoding="utf-8")
    registry = json.loads(benchmark.REGISTRY.read_text(encoding="utf-8"))
    registry["splits"]["development"].update(file=dataset.name, sha256=benchmark.digest(dataset))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    return path


def test_checked_in_development_data_is_pinned_and_holdout_is_unavailable():
    _, cases, provenance = benchmark.load_inputs()
    assert len(cases) == 12
    assert sum(c.expect_empty for c in cases) == 2
    assert provenance["annotation_status"] == "existing_development_labels_not_independent_review"
    with pytest.raises(ValueError, match="not prepared"):
        benchmark.load_inputs(split="holdout")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"corpus_fingerprint": "changed"}, "corpus changed"),
        ({"corpus_dir": "../outside"}, "outside project"),
        ({"schema_version": 2}, "unsupported"),
    ],
)
def test_manifest_drift_requires_explicit_review(tmp_path, change, error):
    path = registry_for(
        tmp_path, [{"id": "x", "query": "?", "relevant_doc_ids": [], "expect_empty": True}]
    )
    registry = json.loads(path.read_text())
    registry.update(change)
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        benchmark.load_inputs(path)


def test_dataset_edit_and_path_escape_are_rejected(tmp_path):
    path = registry_for(
        tmp_path, [{"id": "x", "query": "?", "relevant_doc_ids": [], "expect_empty": True}]
    )
    (tmp_path / "cases.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint changed"):
        benchmark.load_inputs(path)
    registry = json.loads(path.read_text())
    registry["splits"]["development"]["file"] = "../outside.jsonl"
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="stay in registry"):
        benchmark.load_inputs(path)


@pytest.mark.parametrize(
    ("cases", "error"),
    [
        ([], "empty dataset"),
        ([{"id": "a", "query": "q", "relevant_doc_ids": ["unknown"]}], "unknown corpus"),
        ([{"id": "a", "query": "q", "relevant_doc_ids": []}], "positive cases"),
        ([{"id": "a", "query": " ", "relevant_doc_ids": [], "expect_empty": True}], "blank"),
        ([{"id": "a", "query": "q", "relevant_doc_ids": ["a", "a"]}], "duplicate gold"),
        (
            [
                {
                    "id": "a",
                    "query": "q",
                    "relevant_doc_ids": ["a"],
                    "required_evidence_sets": [["b"]],
                }
            ],
            "subsets of gold",
        ),
    ],
)
def test_bad_labels_never_reach_models(tmp_path, cases, error):
    with pytest.raises((ValueError, ValidationError), match=error):
        benchmark.load_inputs(registry_for(tmp_path, cases))


@pytest.mark.parametrize("duplicate", ["id", "query"])
def test_repeated_cases_are_not_counted_twice(tmp_path, duplicate):
    first = {"id": "a", "query": "Original", "relevant_doc_ids": [], "expect_empty": True}
    second = {**first, "id": "b", "query": "Other"}
    second[duplicate] = first[duplicate] if duplicate == "id" else " ORIGINAL "
    with pytest.raises(ValueError, match="duplicate"):
        benchmark.load_inputs(registry_for(tmp_path, [first, second]))


@pytest.mark.parametrize(
    ("status", "held_id", "held_query", "error"),
    [
        ("unreviewed", "held", "different", "independently_reviewed"),
        ("independently_reviewed", "dev", "different", "overlaps development"),
        ("independently_reviewed", "held", " ORIGINAL ", "overlaps development"),
        ("independently_reviewed", "held", "different", None),
    ],
)
def test_future_holdout_requires_review_and_no_exact_development_overlap(
    tmp_path, status, held_id, held_query, error
):
    original = {"id": "dev", "query": "Original", "relevant_doc_ids": [], "expect_empty": True}
    path = registry_for(tmp_path, [original])
    held = tmp_path / "holdout.jsonl"
    held.write_text(json.dumps({**original, "id": held_id, "query": held_query}), encoding="utf-8")
    registry = json.loads(path.read_text())
    registry["splits"]["holdout"] = {
        "file": held.name,
        "sha256": benchmark.digest(held),
        "annotation_status": status,
    }
    path.write_text(json.dumps(registry), encoding="utf-8")
    if error:
        with pytest.raises(ValueError, match=error):
            benchmark.load_inputs(path, "holdout")
    else:
        _, cases, provenance = benchmark.load_inputs(path, "holdout")
        assert cases[0].id == "held" and provenance["split"] == "holdout"


async def test_smoke_comparison_has_separate_denominators_and_no_invented_completeness():
    report = await benchmark.compare(HashEmbeddingProvider(64), LexicalRerankProvider())
    assert report["purpose"] == "development_smoke_hash"
    assert report["embedding_backend"] == "hash"
    assert report["chunk_count"] > 0 and report["chunk_fingerprint"]
    assert set(report["variants"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    for result in report["variants"].values():
        assert result["ranked_n"] == 10 and result["negative_n"] == 2
        assert result["complete_evidence_n"] == 0
        assert result["complete_evidence_rate"] is None
        assert result["empty_accuracy"] == 1
        assert result["scope_violations"] == 0
        assert all(row["candidate_chunks"] <= 8 for row in result["cases"])
        assert all(len(row["retrieved_doc_ids"]) <= 3 for row in result["cases"])


async def test_partial_recall_is_not_complete_cross_chapter_evidence(tmp_path):
    gold = ["wh_ch720n_reset_info", "wh_ch720n_initialize_info"]
    case = {
        "id": "both",
        "query": "重置和初始化区别",
        "relevant_doc_ids": gold,
        "required_evidence_sets": [gold],
    }
    report = await benchmark.compare(
        HashEmbeddingProvider(64),
        LexicalRerankProvider(),
        registry_path=registry_for(tmp_path, [case]),
        final_k=1,
    )
    for result in report["variants"].values():
        assert result["complete_evidence_n"] == 1
        assert result["complete_evidence_rate"] == 0
        assert result["recall_at_k"] <= 0.5


def test_semantic_gate_rejects_hash_and_lexical_fallback():
    settings = Settings(
        _env_file=None, app_env="testing", local_embedding_force=False, cross_encoder_force=False
    )
    with pytest.raises(ValueError, match="embedding unavailable"):
        benchmark.real_ready(HashEmbeddingProvider(64), LexicalRerankProvider())
    embedded = BgeM3EmbeddingProvider(settings, model=object())
    with pytest.raises(ValueError, match="lexical fallback"):
        benchmark.real_ready(embedded, CrossEncoderRerankProvider(settings))


async def test_hybrid_model_error_aborts_instead_of_returning_bm25(monkeypatch):
    calls = 0
    original = benchmark.VectorRetriever.search

    async def fail_during_hybrid(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        # The first 12 calls are the dense-only variant, then hybrid starts.
        if calls > 12:
            raise RuntimeError("inference failed")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(benchmark.VectorRetriever, "search", fail_during_hybrid)
    with pytest.raises(RuntimeError, match="inference failed"):
        await benchmark.compare(HashEmbeddingProvider(64), LexicalRerankProvider())


async def test_invalid_budgets_abort_before_indexing():
    with pytest.raises(ValueError, match="final_k"):
        await benchmark.compare(HashEmbeddingProvider(64), LexicalRerankProvider(), final_k=9)


def test_local_models_require_explicit_existing_paths():
    with pytest.raises(ValueError, match="existing"):
        benchmark.local_models(None, None)


def test_local_loading_disables_downloads_and_remote_code(tmp_path, monkeypatch):
    calls = []

    class Model:
        device = "cpu"
        model = SimpleNamespace(device="cpu")

        def __init__(self, path, **kwargs):
            calls.append(kwargs)

    # This checks the loader contract without loading or imitating real weights.
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=Model, CrossEncoder=Model),
    )
    # The dev environment can exercise the loader without installing the rerank extra.
    installed_versions = {
        "sentence-transformers": "3.4.1",
        "torch": "2.6.0",
        "transformers": "4.49.0",
    }
    monkeypatch.setattr(benchmark, "version", installed_versions.__getitem__)
    embedded, reranker, identity = benchmark.local_models(str(tmp_path), str(tmp_path))
    assert embedded.available and reranker.backend == "cross-encoder"
    assert len(calls) == 2
    assert all(c["local_files_only"] is True and c["trust_remote_code"] is False for c in calls)
    assert calls[1]["max_length"] == identity["reranker_max_length"] == 512
    assert identity["packages"] == installed_versions


def test_failed_cli_produces_no_report(tmp_path, monkeypatch):
    # Validation passes; the requested backend then fails before writing artifacts.
    validated = benchmark.load_inputs()
    monkeypatch.setattr(benchmark, "load_inputs", lambda *args, **kwargs: validated)
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--mode", "semantic", "--write-report"])
    with pytest.raises(ValueError, match="existing"):
        benchmark.main()
    assert not (tmp_path / "eval/reports").exists()


def test_ndcg_penalizes_wrong_order_and_missing_evidence():
    assert benchmark.ndcg({"a", "b"}, ["a", "b"], 3) == 1
    assert 0 < benchmark.ndcg({"a", "b"}, ["wrong", "a"], 3) < 1
    assert benchmark.ndcg(set(), [], 3) == 0
