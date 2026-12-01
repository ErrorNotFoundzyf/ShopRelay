"""Offline development retrieval comparisons, never presented as real-model quality.

Run: python -m eval.headphones [--write-report]
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.reranker import LexicalRerankProvider
from app.retrieval.corpus import load_manifest
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.retrieval.vector import VectorRetriever
from eval.metrics import mrr, precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpora" / "headphones_v1"
DATASET = ROOT / "eval" / "dataset" / "headphones_v1" / "retrieval.jsonl"


async def run_comparison() -> dict:
    """Fix corpus/data/backend versions and report each sample, including empty results."""
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        unstructured_enabled=False,
        retrieval_context_enabled=False,
        local_embedding_force=False,
        cross_encoder_force=False,
        knowledge_profile="headphones_v1",
    )
    embedder = HashEmbeddingProvider(dim=64)
    bm25, store, _ = await ingest_to_memory(str(CORPUS), embedder, settings)
    vector = VectorRetriever(store, embedder)
    hybrid = HybridRetriever(bm25, vector, rrf_k=60)
    reranker = DocumentReranker(LexicalRerankProvider())
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = load_manifest(CORPUS)
    assert manifest is not None
    result: dict[str, Any] = {
        "purpose": "development_retrieval_smoke",
        "corpus_id": manifest.corpus_id,
        "corpus_version": manifest.version,
        "corpus_fingerprint": manifest.fingerprint,
        "dataset": "headphones_v1/retrieval.jsonl",
        "n": len(rows),
        "embedding_backend": "hash-64-test-only",
        "rerank_backend": "lexical-character-overlap",
        "note": "Scopes are supplied by fixtures; this does not measure query understanding, generation or production semantic embeddings. Small development set, not independent holdout.",
        "variants": {},
    }
    for variant in ("bm25", "dense_hash", "hybrid_hash", "hybrid_hash_lexical_rerank"):
        cases, scores, empties, violations = [], [], [], 0
        for row in rows:
            scope = RetrievalScope(**row["scope"]) if row.get("scope") else None
            if variant == "bm25":
                hits = bm25.search(row["query"], top_k=3, scope=scope)
            elif variant == "dense_hash":
                hits = await vector.search(row["query"], top_k=3, scope=scope)
            else:
                hits = await hybrid.retrieve(
                    row["query"], top_k=8 if variant.endswith("rerank") else 3, scope=scope
                )
                if variant.endswith("rerank"):
                    hits = await reranker.rerank(row["query"], hits, top_n=3)
            documents = list(dict.fromkeys(c.document_id for c in hits))
            if scope:
                violations += sum(not scope.accepts(c) for c in hits)
            if row.get("expect_empty"):
                empties.append(not hits)
            else:
                relevant = set(row["relevant_doc_ids"])
                scores.append(
                    (
                        precision_at_k(relevant, documents, 1),
                        recall_at_k(relevant, documents, 3),
                        mrr(relevant, documents),
                    )
                )
            cases.append(
                {
                    "id": row["id"],
                    "retrieved_doc_ids": documents,
                    "relevant_doc_ids": row["relevant_doc_ids"],
                    "expect_empty": row.get("expect_empty", False),
                }
            )
        result["variants"][variant] = {
            "ranked_n": len(scores),
            "expected_empty_n": len(empties),
            "p_at_1": round(sum(s[0] for s in scores) / len(scores), 4),
            "recall_at_3": round(sum(s[1] for s in scores) / len(scores), 4),
            "mrr": round(sum(s[2] for s in scores) / len(scores), 4),
            "empty_result_accuracy": round(sum(empties) / len(empties), 4),
            "scope_violations": violations,
            "cases": cases,
        }
    return result


def main() -> None:
    """Print results, optionally preserving a local timestamped development report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(run_comparison())
    text = json.dumps(report, ensure_ascii=True, indent=2)
    print(text)
    if args.write_report:
        directory = ROOT / "eval" / "reports"
        directory.mkdir(parents=True, exist_ok=True)
        path = (
            directory
            / f"headphones_development_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
        )
        path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
