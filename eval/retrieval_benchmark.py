"""Versioned retrieval benchmark with explicit smoke/real-model execution.

No LLM calls, runtime database writes, implicit downloads or silent semantic fallback.
"""

import argparse
import asyncio
import hashlib
import json
import math
import platform
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import BaseModel, Field, model_validator

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.providers.base import EmbeddingProvider, RerankProvider
from app.providers.embeddings import BgeM3EmbeddingProvider, HashEmbeddingProvider
from app.providers.reranker import CrossEncoderRerankProvider, LexicalRerankProvider
from app.retrieval.chunking import MAX_CHUNK_CHARS, OVERLAP_CHARS
from app.retrieval.corpus import load_manifest
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.retrieval.unstructured_parser import parse_path
from app.retrieval.vector import VectorRetriever
from app.schemas.retrieval import RetrievedChunk
from eval.metrics import mrr, percentile, precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "eval/dataset/headphones_v1/benchmark_manifest.json"


def digest(path: Path) -> str:
    """Hash normalized UTF-8 content, independent of Windows newline conversion."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


class PassageEvidence(BaseModel):
    chunk_id: str
    document_id: str
    source_id: str
    document_sha256: str
    quote: str = Field(min_length=1)


class RequiredFact(BaseModel):
    id: str
    description: str = Field(min_length=1)
    evidence: list[PassageEvidence] = Field(min_length=1)


class EvidenceCase(BaseModel):
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    relevant_doc_ids: list[str]
    scope: RetrievalScope | None = None
    expect_empty: bool = False
    required_evidence_sets: list[list[str]] = Field(default_factory=list)
    required_facts: list[RequiredFact] = Field(default_factory=list)
    topic: str = ""
    origin: str = ""

    @model_validator(mode="after")
    def valid_gold(self) -> "EvidenceCase":
        if not self.id.strip() or not self.query.strip():
            raise ValueError("case ID and query cannot be blank")
        if self.expect_empty == bool(self.relevant_doc_ids):
            raise ValueError("positive cases need gold documents; negative cases must have none")
        if len(set(self.relevant_doc_ids)) != len(self.relevant_doc_ids):
            raise ValueError("duplicate gold document")
        for evidence in self.required_evidence_sets:
            if not evidence or not set(evidence) <= set(self.relevant_doc_ids):
                raise ValueError("evidence alternatives must be nonempty subsets of gold")
        if len({f.id for f in self.required_facts}) != len(self.required_facts):
            raise ValueError("duplicate fact IDs")
        if self.expect_empty and self.required_facts:
            raise ValueError("empty-result case cannot require facts")
        if any(
            a.document_id not in self.relevant_doc_ids
            for fact in self.required_facts
            for a in fact.evidence
        ):
            raise ValueError("fact source outside gold documents")
        return self


def load_inputs(
    registry_path: Path = REGISTRY, split: str = "development"
) -> tuple[Path, list[EvidenceCase], dict]:
    """Validate a pinned split and all gold IDs before constructing any model."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1:
        raise ValueError("unsupported benchmark manifest schema")
    entry = registry["splits"].get(split)
    if entry is None:
        raise ValueError(f"{split} is not prepared; do not relabel development examples as holdout")
    if split == "holdout" and entry["annotation_status"] != "independently_reviewed":
        raise ValueError("holdout annotations must be independently_reviewed")
    dataset = (registry_path.parent / entry["file"]).resolve()
    if not dataset.is_relative_to(registry_path.parent.resolve()):
        raise ValueError("dataset must stay in registry directory")
    if digest(dataset) != entry["sha256"]:
        raise ValueError("dataset fingerprint changed; review and repin annotations")
    corpus = (ROOT / registry["corpus_dir"]).resolve()
    if not corpus.is_relative_to(ROOT):
        raise ValueError("corpus outside project")
    manifest = load_manifest(corpus)
    if manifest is None or manifest.fingerprint != registry["corpus_fingerprint"]:
        raise ValueError("corpus changed; revalidate gold labels")
    manifest.checked_files(corpus)
    cases = [
        EvidenceCase.model_validate_json(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("empty dataset or duplicate case IDs")
    if len({c.query.strip().casefold() for c in cases}) != len(cases):
        raise ValueError("duplicate query")
    available = {doc.id for doc in manifest.documents}
    if any(not set(case.relevant_doc_ids) <= available for case in cases):
        raise ValueError("gold references unknown corpus documents")
    if entry.get("expected_count") is not None and len(cases) != entry["expected_count"]:
        raise ValueError("dataset count changed")
    if entry.get("fact_annotations_required") and any(
        not case.required_facts and not case.expect_empty for case in cases
    ):
        raise ValueError("positive case lacks required facts")
    if any(case.required_facts for case in cases):
        parsed = {}
        docs = {d.id: d for d in manifest.documents}
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None, app_env="testing", unstructured_enabled=False
        )
        for path, document, source in manifest.checked_files(corpus):
            if document is None or source is None:
                raise ValueError("fact annotations require source metadata")
            for chunk in parse_path(
                path,
                document_id=document.id,
                title=document.title,
                category=document.category or DocumentCategory.PRODUCT,
                settings=settings,
                policy_version=manifest.version,
            ):
                chunk.metadata.update(manifest.metadata(document, source))
                parsed[chunk.chunk_id] = chunk
        for case in cases:
            for fact in case.required_facts:
                for anchor in fact.evidence:
                    doc = docs[anchor.document_id]
                    evidence_chunk = parsed.get(anchor.chunk_id)
                    if (
                        evidence_chunk is None
                        or evidence_chunk.document_id != doc.id
                        or anchor.source_id != doc.source_id
                        or anchor.document_sha256 != doc.sha256
                        or anchor.quote not in evidence_chunk.content
                        or (case.scope is not None and not case.scope.accepts(evidence_chunk))
                    ):
                        raise ValueError("fact passage/source/applicability changed")
    if registry.get("base_dataset"):
        base = registry["base_dataset"]
        base_path = (registry_path.parent / base["file"]).resolve()
        if (
            not base_path.is_relative_to(registry_path.parent.resolve())
            or digest(base_path) != base["sha256"]
        ):
            raise ValueError("original dataset changed")
        by_id = {c.id: c for c in cases}
        for line in base_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = EvidenceCase.model_validate_json(line)
            current = by_id.get(old.id)
            if current is None or (current.query, current.scope, current.expect_empty) != (
                old.query,
                old.scope,
                old.expect_empty,
            ):
                raise ValueError("original query/scope/empty contract changed")
    if split == "holdout":
        other = registry["splits"]["development"]
        other_path = (registry_path.parent / other["file"]).resolve()
        if not other_path.is_relative_to(registry_path.parent.resolve()):
            raise ValueError("development dataset outside registry directory")
        if digest(other_path) != other["sha256"]:
            raise ValueError("development fingerprint changed")
        development = [
            EvidenceCase.model_validate_json(line)
            for line in other_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if {c.id for c in cases} & {c.id for c in development} or {
            c.query.strip().casefold() for c in cases
        } & {c.query.strip().casefold() for c in development}:
            raise ValueError(
                "holdout overlaps development; paraphrase leakage needs manual review too"
            )
    return (
        corpus,
        cases,
        {
            "split": split,
            "annotation_status": entry["annotation_status"],
            "dataset_sha256": digest(dataset),
            "corpus_fingerprint": manifest.fingerprint,
            "corpus_version": manifest.version,
        },
    )


def ndcg(gold: set[str], ranked: list[str], k: int) -> float:
    """Binary-relevance nDCG, computed after document-level deduplication."""
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return (
        sum(int(doc in gold) / math.log2(i + 2) for i, doc in enumerate(ranked[:k])) / ideal
        if ideal
        else 0.0
    )


def fact_coverage(case: EvidenceCase, hits: list[RetrievedChunk]) -> dict:
    """Count a fact when at least one explicitly sufficient passage is present."""
    ids = {c.chunk_id for c in hits}
    covered = [f.id for f in case.required_facts if any(a.chunk_id in ids for a in f.evidence)]
    return {
        "required": len(case.required_facts),
        "covered": covered,
        "missing": [f.id for f in case.required_facts if f.id not in covered],
        "complete": len(covered) == len(case.required_facts) if case.required_facts else None,
    }


def real_ready(embedder: Any, reranker: Any) -> None:
    """Fail closed before publishing real-model numbers if a provider has fallen back."""
    if not isinstance(embedder, BgeM3EmbeddingProvider) or not embedder.available:
        raise ValueError("real local embedding unavailable; no semantic report produced")
    if not isinstance(reranker, CrossEncoderRerankProvider) or reranker.backend != "cross-encoder":
        raise ValueError(
            "real cross-encoder unavailable; lexical fallback is not a real-model result"
        )


async def compare(
    embedder: EmbeddingProvider,
    rerank_provider: RerankProvider,
    *,
    registry_path: Path = REGISTRY,
    split: str = "development",
    candidate_k: int = 8,
    final_k: int = 3,
    semantic: bool = False,
    model_identity: dict | None = None,
    contextualize: bool = True,
    infer_scope: bool = False,
    passage_k: int | None = None,
) -> dict:
    """Compare fixed candidates, scopes and final budgets; never run query understanding."""
    if not 1 <= final_k <= candidate_k <= 100:
        raise ValueError("require 1 <= final_k <= candidate_k <= 100")
    if passage_k is not None and not 1 <= passage_k <= candidate_k:
        raise ValueError("passage_k must be in 1..candidate_k")
    corpus, cases, provenance = load_inputs(registry_path, split)
    if any(c.required_facts for c in cases) and passage_k is None:
        raise ValueError("fact-labelled dataset requires an explicit passage_k")
    code_paths = [
        *sorted((ROOT / "app/retrieval").glob("*.py")),
        ROOT / "app/providers/embeddings.py",
        ROOT / "app/providers/reranker.py",
        ROOT / "eval/metrics.py",
        Path(__file__),
    ]
    code_hashes = {str(p.relative_to(ROOT)): digest(p) for p in code_paths}
    if semantic:
        real_ready(embedder, rerank_provider)
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        unstructured_enabled=False,
        retrieval_context_enabled=contextualize,
    )
    started = time.perf_counter()
    bm25, store, chunks = await ingest_to_memory(str(corpus), embedder, settings)
    index_ms = (time.perf_counter() - started) * 1000
    vector = VectorRetriever(store, embedder)
    reranker = DocumentReranker(rerank_provider)
    report: dict[str, Any] = {
        "purpose": "retrieval_only_real_models" if semantic else "development_smoke_hash",
        **provenance,
        "n": len(cases),
        "chunk_count": len(chunks),
        "chunk_fingerprint": hashlib.sha256(
            json.dumps(
                [(c.chunk_id, c.content, c.metadata) for c in chunks],
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "chunking": {
            "parser": "markdown",
            "max_chars": MAX_CHUNK_CHARS,
            "overlap_chars": OVERLAP_CHARS,
        },
        "candidate_k": candidate_k,
        "final_k": final_k,
        "passage_k": passage_k,
        "registry_sha256": digest(registry_path),
        "benchmark_code_sha256": digest(Path(__file__)),
        "code_files_sha256": code_hashes,
        "rrf_k": 60,
        "contextualized": contextualize,
        "query_scope_inference": infer_scope,
        "index_ms": round(index_ms, 3),
        "embedding_backend": getattr(embedder, "backend", type(embedder).__name__),
        "rerank_backend": getattr(rerank_provider, "backend", type(rerank_provider).__name__),
        "model_identity": model_identity or {},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("rank-bm25", "jieba", "pydantic")},
        "limitations": [
            "development is not independent holdout"
            if split == "development"
            else "holdout labels require independent review",
            "fixture scopes retained; explicit facts inferred for unscoped queries"
            if infer_scope
            else "scope supplied by annotation: not end-to-end NLP",
            "negative empty cases test filter constraints, not general out-of-domain recognition",
            "single sequential pass, not concurrency or production latency",
            "no answer-generation quality measurement",
            "document metrics do not prove fact coverage; annotated facts are scored separately",
            "hybrid uses candidate_k per branch, then candidate_k after fusion; not equal compute",
        ],
        "variants": {},
    }
    for variant in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        rows: list[dict[str, Any]] = []
        for case in cases:
            scope = case.scope or (RetrievalScope.for_query(case.query) if infer_scope else None)
            started = time.perf_counter()
            before_rerank = None
            if variant == "bm25":
                hits = bm25.search(case.query, top_k=candidate_k, scope=scope)
            elif variant == "dense":
                hits = await vector.search(case.query, top_k=candidate_k, scope=scope)
            else:
                # Use the runtime fusion algorithm, but abort on either branch failure.
                # The runtime HybridRetriever deliberately tolerates a failed branch.
                lexical = bm25.search(case.query, top_k=candidate_k, scope=scope)
                dense = await vector.search(case.query, top_k=candidate_k, scope=scope)
                hits = reciprocal_rank_fusion([lexical, dense], k=60)[:candidate_k]
                if variant == "hybrid_rerank":
                    before_rerank = hits
                    hits = await reranker.rerank(case.query, hits, top_n=candidate_k)
            if semantic:
                real_ready(embedder, rerank_provider)
            selected = hits[:passage_k] if passage_k is not None else hits
            ranked = list(dict.fromkeys(chunk.document_id for chunk in selected))[:final_k]
            candidate_facts = fact_coverage(
                case, before_rerank if before_rerank is not None else hits
            )
            selected_facts = fact_coverage(case, selected)
            gold = set(case.relevant_doc_ids)
            rows.append(
                {
                    "id": case.id,
                    "topic": case.topic,
                    "origin": case.origin,
                    "scope_source": "fixture" if case.scope else "query" if infer_scope else "none",
                    "retrieved_doc_ids": ranked,
                    "relevant_doc_ids": case.relevant_doc_ids,
                    "required_evidence_sets": case.required_evidence_sets,
                    "retrieved_chunk_ids": [c.chunk_id for c in hits],
                    "selected_chunk_ids": [c.chunk_id for c in selected],
                    "candidate_fact_coverage": candidate_facts,
                    "selected_fact_coverage": selected_facts,
                    "candidate_before_rerank_ids": [c.chunk_id for c in before_rerank]
                    if before_rerank is not None
                    else None,
                    "missing_fact_stages": {
                        fid: "recall"
                        if fid in candidate_facts["missing"]
                        else "rerank_or_final_budget"
                        if variant == "hybrid_rerank"
                        else "final_budget"
                        for fid in selected_facts["missing"]
                    },
                    "candidate_chunks": len(hits),
                    "expect_empty": case.expect_empty,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "p_at_1": precision_at_k(gold, ranked, 1),
                    "recall": recall_at_k(gold, ranked, final_k),
                    "candidate_recall": recall_at_k(
                        gold, list(dict.fromkeys(c.document_id for c in hits)), candidate_k
                    ),
                    "mrr": mrr(gold, ranked),
                    "ndcg": ndcg(gold, ranked, final_k),
                    "complete_evidence": any(
                        set(group) <= set(ranked) for group in case.required_evidence_sets
                    )
                    if case.required_evidence_sets
                    else None,
                    "scope_violations": sum(not scope.accepts(hit) for hit in hits) if scope else 0,
                }
            )
        positives = [r for r in rows if not r["expect_empty"]]
        negatives = [r for r in rows if r["expect_empty"]]
        complete = [r["complete_evidence"] for r in rows if r["complete_evidence"] is not None]
        annotated = [r for r in positives if r["selected_fact_coverage"]["required"]]
        fact_total = sum(r["selected_fact_coverage"]["required"] for r in annotated)

        def average(key: str, selected: list[dict[str, Any]] = positives) -> float | None:
            return round(sum(r[key] for r in selected) / len(selected), 4) if selected else None

        report["variants"][variant] = {
            "ranked_n": len(positives),
            "negative_n": len(negatives),
            "p_at_1": average("p_at_1"),
            "recall_at_k": average("recall"),
            "candidate_recall": average("candidate_recall"),
            "mrr_at_k": average("mrr"),
            "ndcg_at_k": average("ndcg"),
            "complete_evidence_n": len(complete),
            "complete_evidence_rate": sum(complete) / len(complete) if complete else None,
            "fact_case_n": len(annotated),
            "required_fact_n": fact_total,
            "complete_fact_n": sum(r["selected_fact_coverage"]["complete"] for r in annotated),
            "complete_fact_rate": sum(r["selected_fact_coverage"]["complete"] for r in annotated)
            / len(annotated)
            if annotated
            else None,
            "fact_recall": sum(len(r["selected_fact_coverage"]["covered"]) for r in annotated)
            / fact_total
            if fact_total
            else None,
            "candidate_complete_fact_n": sum(
                r["candidate_fact_coverage"]["complete"] for r in annotated
            ),
            "empty_accuracy": sum(not r["retrieved_doc_ids"] for r in negatives) / len(negatives)
            if negatives
            else None,
            "scope_violations": sum(r["scope_violations"] for r in rows),
            "latency_ms": {
                f"p{p}": percentile([r["latency_ms"] for r in rows], p) for p in (50, 95)
            },
            "cases": rows,
        }
    dataset_path = (
        registry_path.parent
        / json.loads(registry_path.read_text(encoding="utf-8"))["splits"][split]["file"]
    )
    report["inputs_unchanged"] = (
        digest(dataset_path) == provenance["dataset_sha256"]
        and digest(registry_path) == report["registry_sha256"]
        and all(digest(ROOT / path) == value for path, value in code_hashes.items())
    )
    return report


@contextmanager
def eager_torch_weights():
    """Read existing torch checkpoints without mmap, preserving weights-only loading."""
    import torch

    original = torch.load

    @wraps(original)
    def load(*args, **kwargs):
        kwargs["mmap"] = False
        return original(*args, **kwargs)

    with patch.object(torch, "load", load):
        yield


def local_models(
    embedding_path: str | None,
    reranker_path: str | None,
    *,
    eager_weights: bool = False,
) -> tuple[Any, Any, dict]:
    """Load only existing local weights, with remote code and downloads disabled."""
    paths = [Path(value).resolve() if value else None for value in (embedding_path, reranker_path)]
    if any(path is None or not path.is_dir() for path in paths):
        raise ValueError("semantic mode requires existing --embedding-path and --reranker-path")
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if eager_weights:
        if any(path is None or not (path / "pytorch_model.bin").is_file() for path in paths):
            raise ValueError(
                "eager weights require existing local pytorch_model.bin for both models"
            )
        with eager_torch_weights():
            embedding_model = SentenceTransformer(
                str(paths[0]),
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": False},
            )
            rerank_model = CrossEncoder(
                str(paths[1]),
                max_length=512,
                local_files_only=True,
                trust_remote_code=False,
                automodel_args={"use_safetensors": False},
            )
    else:
        embedding_model = SentenceTransformer(
            str(paths[0]), local_files_only=True, trust_remote_code=False
        )
        rerank_model = CrossEncoder(
            str(paths[1]), max_length=512, local_files_only=True, trust_remote_code=False
        )
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        local_embedding_model=str(paths[0]),
        cross_encoder_model=str(paths[1]),
    )
    identity = {
        "artifacts": [
            {
                "directory": path.name,
                "config_sha256": digest(path / "config.json")
                if (path / "config.json").is_file()
                else None,
            }
            for path in paths
            if path
        ],
        "packages": {
            name: version(name) for name in ("sentence-transformers", "torch", "transformers")
        },
        "embedding_device": str(embedding_model.device),
        "reranker_device": str(rerank_model.model.device),
        "reranker_max_length": 512,
        "embedding_weight_loading": "pytorch_bin_no_mmap" if eager_weights else "default",
        "reranker_weight_loading": "pytorch_bin_no_mmap" if eager_weights else "default",
        "note": "config hashes identify configuration, not full weight-file integrity",
    }
    return (
        BgeM3EmbeddingProvider(settings, model=embedding_model),
        CrossEncoderRerankProvider(settings, model=rerank_model),
        identity,
    )


def main() -> None:
    """Validate first; save no report on provider, annotation or inference failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "semantic"), required=True)
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument("--candidate-k", type=int, default=8)
    parser.add_argument("--final-k", type=int, default=3)
    parser.add_argument(
        "--passage-k", type=int, help="Final visible passages; required for fact labels"
    )
    parser.add_argument("--output", type=Path, help="Exclusive named report output")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--context-mode", choices=("plain", "contextual"), default="contextual")
    parser.add_argument("--query-scope", action="store_true")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run a 2x2 context/scope comparison on identical labels/models/budgets",
    )
    args = parser.parse_args()
    if not 1 <= args.final_k <= args.candidate_k <= 100:
        parser.error("require 1 <= final_k <= candidate_k <= 100")
    if args.passage_k is not None and not 1 <= args.passage_k <= args.candidate_k:
        parser.error("passage-k must be in 1..candidate-k")
    if args.output and args.output.exists():
        parser.error("output already exists")
    _, cases, provenance = load_inputs(args.registry, split=args.split)
    if args.validate_only:
        print(json.dumps({**provenance, "n": len(cases), "validated": True}))
        return
    if any(c.required_facts for c in cases) and args.passage_k is None:
        parser.error("fact-labelled dataset requires --passage-k")
    if args.mode == "semantic":
        embedder, reranker, identity = local_models(args.embedding_path, args.reranker_path)
    else:
        embedder, reranker, identity = HashEmbeddingProvider(dim=64), LexicalRerankProvider(), {}

    async def run(context: bool, scope: bool) -> dict:
        return await compare(
            embedder,
            reranker,
            registry_path=args.registry,
            split=args.split,
            semantic=args.mode == "semantic",
            candidate_k=args.candidate_k,
            final_k=args.final_k,
            model_identity=identity,
            contextualize=context,
            infer_scope=scope,
            passage_k=args.passage_k,
        )

    async def ablation() -> dict:
        runs = {}
        for name, context, scope in (
            ("baseline", False, False),
            ("context_only", True, False),
            ("scope_only", False, True),
            ("context_and_scope", True, True),
        ):
            runs[name] = await run(context, scope)
        return {"purpose": "retrieval_context_scope_ablation", "runs": runs}

    report = asyncio.run(
        ablation() if args.ablation else run(args.context_mode == "contextual", args.query_scope)
    )
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
        print(json.dumps({"output": str(args.output), "n": report.get("n")}))
        return
    if args.write_report:
        directory = ROOT / "eval/reports"
        directory.mkdir(exist_ok=True)
        path = (
            directory
            / f"retrieval_{args.mode}_{'ablation_' if args.ablation else ''}{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        )
        path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
