"""Profile synthetic full graph requests against real models in an isolated database."""

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config.settings import Settings
from app.infra.rate_limit import InMemoryRateLimiter
from app.observability.performance import MODEL_TOKENS
from app.providers.deepseek import DeepSeekProvider
from app.repositories.models import Base
from app.repositories.session_repository import SessionRepository
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.reranker import DocumentReranker
from app.retrieval.vector import VectorRetriever
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from eval.memory_benchmark import DISTRACTORS, load_cases
from eval.performance_benchmark import REGISTRY
from eval.retrieval_benchmark import load_inputs, local_models


async def profile(embedder, rerank_provider, identity: dict) -> dict:
    """Measure two real read-only graph turns with summary backlog and no user DB."""
    settings = Settings(knowledge_profile="headphones_v1", unstructured_enabled=False)
    if not settings.llm_configured:
        raise ValueError("real generation model required, no fake fallback")
    corpus, _, provenance = load_inputs(REGISTRY)
    bm25, store, _ = await ingest_to_memory(str(corpus), embedder, settings)
    retriever = HybridRetriever(bm25, VectorRetriever(store, embedder), rrf_k=60, settings=settings)
    reranker = DocumentReranker(rerank_provider)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    llm = DeepSeekProvider(settings)
    traces = []

    class Handler(logging.Handler):
        def emit(self, record):
            if record.msg == "request_performance":
                traces.append({"trace_id": record.trace_id, "stages": record.stages})

    logger = logging.getLogger("app.observability.performance")
    handler, old_level = Handler(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as db:
            repo = SessionRepository(db)
            await repo.get_or_create("synthetic-profile", "synthetic-user")
            for message in load_cases()[0].opening + DISTRACTORS:
                await repo.append_message("synthetic-profile", message.role, message.content)
            await db.commit()
        service = ChatService(
            settings=settings,
            llm=llm,
            retriever=retriever,
            reranker=reranker,
            session_factory=factory,
            rate_limiter=InMemoryRateLimiter(limit=1000),
        )
        results = []
        for index, query in enumerate(
            [
                "WH-CH720N 在 Mac 通过蓝牙没声音，应该先检查什么？",
                "WH-CH720N 重置和初始化有什么区别？",
            ]
        ):
            started = time.perf_counter()
            response = await service.chat(
                ChatRequest(
                    message=query, user_id="synthetic-user", session_id="synthetic-profile"
                ),
                trace_id=f"synthetic-{index}",
            )
            results.append(
                {
                    "query": query,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "strategy": response.strategy.value,
                    "answer": response.answer,
                    "citations": [c.model_dump(mode="json") for c in response.citations],
                }
            )
        tokens = [
            sample._asdict()
            for family in MODEL_TOKENS.collect()
            for sample in family.samples
            if sample.name.endswith("_total")
        ]
        return {
            "purpose": "two_synthetic_full_graph_stage_profiles",
            **provenance,
            "model_identity": identity,
            "generation_model": settings.deepseek_model,
            "traces": traces,
            "tokens": tokens,
            "requests": results,
            "note": "Post-change stage baseline, not a before/after speedup or load test. Initialized with 12 synthetic messages to exercise summarization. No user DB, order seed or business writes. Local loading/indexing outside request timers; first rerank can include lazy work.",
        }
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        await llm.aclose()
        await engine.dispose()


def main() -> None:
    """Explicit real-model profiling, with no silent model substitution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-path", required=True)
    parser.add_argument("--reranker-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    embedder, reranker, identity = local_models(args.embedding_path, args.reranker_path)
    report = asyncio.run(profile(embedder, reranker, identity))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"traces": report["traces"], "tokens": report["tokens"]}))


if __name__ == "__main__":
    main()
