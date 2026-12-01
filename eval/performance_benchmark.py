"""Fixed retrieval workload: latency and evidence quality, separate from full chat.

No model downloads or user database access. Explicit smoke mode is not semantic performance.
"""

import argparse
import asyncio
import json
import math
import platform
import time
from pathlib import Path

from app.config.settings import Settings
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.reranker import LexicalRerankProvider
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.reranker import DocumentReranker
from app.retrieval.scope import RetrievalScope
from app.retrieval.vector import VectorRetriever
from eval.retrieval_benchmark import load_inputs, local_models, real_ready

REGISTRY = Path(__file__).parent / "dataset/headphones_commerce_v1/benchmark_manifest.json"


def percentiles(values: list[float]) -> dict:
    """Nearest-rank empirical percentiles; always report the sample count."""
    ordered = sorted(values)
    return (
        {
            "n": len(values),
            **{
                f"p{p}_ms": round(ordered[max(0, math.ceil(len(values) * p / 100) - 1)], 3)
                for p in (50, 95, 99)
            },
        }
        if values
        else {"n": 0}
    )


async def benchmark(
    embedder,
    provider,
    *,
    identity: dict,
    semantic: bool,
    limit: int,
    concurrency: list[int],
    cache_modes: list[str],
    parallel: bool = False,
) -> dict:
    """Warm model loading separately, then measure a fixed bounded batch of requests."""
    corpus, cases, provenance = load_inputs(REGISTRY)
    if semantic:
        real_ready(embedder, provider)
    cases = cases[:limit]
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        unstructured_enabled=False,
        retrieval_context_enabled=True,
        retrieval_parallel_enabled=parallel,
    )
    started = time.perf_counter()
    bm25, store, chunks = await ingest_to_memory(str(corpus), embedder, settings)
    index_ms = (time.perf_counter() - started) * 1000
    reranker = DocumentReranker(provider)
    vector = VectorRetriever(store, embedder)
    # Explicit warmup, outside every measured workload. Caches are created later.
    await reranker.rerank(cases[0].query, await vector.search(cases[0].query, top_k=8), top_n=3)
    runs = []
    for mode in cache_modes:
        for workers in concurrency:
            cache = MemoryRetrievalCache(ttl_seconds=3600) if mode == "warm" else None
            retriever = HybridRetriever(bm25, vector, rrf_k=60, cache=cache, settings=settings)
            if cache:
                for case in cases:
                    scope = RetrievalScope.for_query(case.query)
                    await retriever.retrieve(case.query, top_k=8, scope=scope)
            next_index = 0
            rows: list[dict] = []
            lag: list[float] = []
            finished = asyncio.Event()

            async def heartbeat(finished=finished, lag=lag):
                while not finished.is_set():
                    tick = time.perf_counter()
                    await asyncio.sleep(0.01)
                    lag.append(max(0.0, (time.perf_counter() - tick - 0.01) * 1000))

            async def worker(retriever=retriever, rows=rows):
                nonlocal next_index
                while next_index < len(cases):
                    case = cases[next_index]
                    next_index += 1
                    begun = time.perf_counter()
                    try:
                        scope = RetrievalScope.for_query(case.query)
                        candidates = await retriever.retrieve(case.query, top_k=8, scope=scope)
                        retrieved = time.perf_counter()
                        hits = await reranker.rerank(case.query, candidates, top_n=3)
                        docs = list(dict.fromkeys(c.document_id for c in hits))
                        rows.append(
                            {
                                "id": case.id,
                                "doc_ids": docs,
                                "error": False,
                                "retrieval_ms": (retrieved - begun) * 1000,
                                "rerank_ms": (time.perf_counter() - retrieved) * 1000,
                                "total_ms": (time.perf_counter() - begun) * 1000,
                                "negative": case.expect_empty,
                                "correct": not docs
                                if case.expect_empty
                                else bool(docs and docs[0] in case.relevant_doc_ids),
                                "scope_violations": sum(not scope.accepts(c) for c in hits),
                            }
                        )
                    except Exception as exc:
                        rows.append(
                            {
                                "id": case.id,
                                "error": True,
                                "error_type": type(exc).__name__,
                                "total_ms": (time.perf_counter() - begun) * 1000,
                            }
                        )

            monitor = asyncio.create_task(heartbeat())
            begun = time.perf_counter()
            try:
                await asyncio.gather(*(worker() for _ in range(workers)))
            finally:
                finished.set()
                await monitor
            elapsed = time.perf_counter() - begun
            good = [row for row in rows if not row["error"]]
            runs.append(
                {
                    "cache": mode,
                    "concurrency": workers,
                    "requests": len(rows),
                    "errors": len(rows) - len(good),
                    "elapsed_seconds": round(elapsed, 3),
                    "successful_requests_per_second": round(len(good) / elapsed, 3),
                    "total": percentiles([r["total_ms"] for r in rows]),
                    "retrieval": percentiles([r["retrieval_ms"] for r in good]),
                    "rerank": percentiles([r["rerank_ms"] for r in good]),
                    "event_loop_lag": percentiles(lag),
                    "positive_p1_numerator": sum(r["correct"] for r in good if not r["negative"]),
                    "positive_denominator": sum(not c.expect_empty for c in cases),
                    "negative_correct": sum(r["correct"] for r in good if r["negative"]),
                    "negative_denominator": sum(c.expect_empty for c in cases),
                    "scope_violations": sum(r["scope_violations"] for r in good),
                    "cases": sorted(rows, key=lambda row: row["id"]),
                }
            )
    return {
        "purpose": "local_semantic_retrieval_performance" if semantic else "hash_smoke_only",
        **provenance,
        "model_identity": identity,
        "python": platform.python_version(),
        "chunk_count": len(chunks),
        "index_ms": round(index_ms, 3),
        "parallel_enabled": parallel,
        "runs": runs,
        "note": "Warm models, closed-loop workers, one query per case, candidate=8/final=3; inferred scope. Not full chat, query rewrite, external Qdrant, production capacity or a cold-start latency benchmark. Small-n p99 is usually max; errors remain in denominators. Warm cache still reranks.",
    }


def main() -> None:
    """Require an explicit backend and save per-case evidence alongside timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "semantic"], required=True)
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument("--limit", type=int, default=36)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    parser.add_argument(
        "--cache", choices=["disabled", "warm"], nargs="+", default=["disabled", "warm"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parallel", action="store_true", help="Opt into bounded branch parallelism"
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 36 or any(not 1 <= c <= 16 for c in args.concurrency):
        parser.error("limit=1..36, concurrency=1..16")
    if args.mode == "semantic":
        embedder, provider, identity = local_models(args.embedding_path, args.reranker_path)
    else:
        embedder, provider, identity = HashEmbeddingProvider(dim=64), LexicalRerankProvider(), {}
    report = asyncio.run(
        benchmark(
            embedder,
            provider,
            identity=identity,
            semantic=args.mode == "semantic",
            limit=args.limit,
            concurrency=args.concurrency,
            cache_modes=args.cache,
            parallel=args.parallel,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                **{k: v for k, v in report.items() if k != "runs"},
                "runs": [{k: v for k, v in r.items() if k != "cases"} for r in report["runs"]],
            }
        )
    )


if __name__ == "__main__":
    main()
