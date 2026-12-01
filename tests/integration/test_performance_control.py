"""Deterministic overlap, ordering, provider admission and request metric isolation."""

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.observability.performance import MODEL_TOKENS, capture_performance, stage
from app.providers.deepseek import DeepSeekProvider
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.parallel import retrieve_queries
from app.schemas.retrieval import RetrievedChunk
from eval.performance_benchmark import percentiles


def chunk(name):
    return RetrievedChunk(chunk_id=name, document_id=name, title=name, content=name, score=1)


async def test_two_recall_branches_overlap_but_keep_lexical_tie_order():
    lexical_started, release = threading.Event(), threading.Event()

    def lexical(*args, **kwargs):
        lexical_started.set()
        assert release.wait(timeout=2)
        return [chunk("lexical")]

    async def dense(*args, **kwargs):
        assert await asyncio.to_thread(lexical_started.wait, 1)
        release.set()
        return [chunk("dense")]

    retriever = HybridRetriever(
        SimpleNamespace(search=lexical),
        SimpleNamespace(search=dense),
        rrf_k=60,
        settings=Settings(_env_file=None, retrieval_parallel_enabled=True),
    )
    try:
        found = await asyncio.wait_for(retriever.retrieve("q", top_k=2), 3)
        assert [c.chunk_id for c in found] == ["lexical", "dense"]
    finally:
        release.set()


async def test_bounded_queries_merge_by_input_order_and_keep_scope():
    active, peak = 0, 0
    together, release = asyncio.Event(), asyncio.Event()
    scope = object()

    async def search(query, **kwargs):
        nonlocal active, peak
        assert kwargs["scope"] is scope
        active += 1
        peak = max(peak, active)
        if active == 2:
            together.set()
        try:
            if query == "first":
                await release.wait()
            else:
                await together.wait()
                release.set()
            return [chunk(query)]
        finally:
            active -= 1

    groups = await asyncio.wait_for(
        retrieve_queries(
            SimpleNamespace(retrieve=search),
            ["first", "second", "third"],
            top_k=3,
            scope=scope,
            concurrency=2,
        ),
        2,
    )
    assert peak == 2
    assert [group[0].chunk_id for group in groups] == ["first", "second", "third"]


async def test_failed_query_cancels_siblings_before_returning():
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def search(query, **kwargs):
        if query == "fail":
            await started.wait()
            raise LLMProviderError("failed")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    with pytest.raises(LLMProviderError):
        await retrieve_queries(
            SimpleNamespace(retrieve=search), ["fail", "wait"], top_k=2, scope=None, concurrency=2
        )
    assert cleaned.is_set()


async def test_real_provider_boundary_limits_calls_and_attributes_tokens_to_stage():
    entered, release = asyncio.Event(), asyncio.Event()

    async def handle(request):
        entered.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    settings = Settings(
        _env_file=None, deepseek_api_key="test", llm_max_concurrency=1, resource_max_queue=0
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://test"
    ) as client:
        llm = DeepSeekProvider(settings, client=client)
        before = MODEL_TOKENS.labels("rewrite", "prompt_tokens")._value.get()

        async def first():
            with capture_performance() as trace, stage("rewrite"):
                result = await llm.generate([{"role": "user", "content": "private text"}])
            return result, trace.summary()

        task = asyncio.create_task(first())
        await entered.wait()
        try:
            with pytest.raises(LLMProviderError, match="capacity exhausted"):
                await llm.generate([{"role": "user", "content": "second"}])
        finally:
            release.set()
            result, stats = await task
        assert result.content == "ok" and stats["llm_work"]["calls"] == 1
        assert "private text" not in json.dumps(stats)
        assert MODEL_TOKENS.labels("rewrite", "prompt_tokens")._value.get() == before + 3


async def test_request_metrics_do_not_mix_concurrent_contexts():
    async def run(name):
        with capture_performance() as trace:
            with stage(name):
                await asyncio.sleep(0)
        return trace.summary()

    left, right = await asyncio.gather(run("intent"), run("answer"))
    assert set(left) == {"intent"} and set(right) == {"answer"}


def test_small_n_percentiles_are_nearest_rank_and_keep_denominator():
    assert percentiles([30, 10, 20]) == {"n": 3, "p50_ms": 20, "p95_ms": 30, "p99_ms": 30}
    assert percentiles([]) == {"n": 0}


@pytest.mark.parametrize("kind", ["embedding", "rerank"])
async def test_local_provider_holds_model_capacity_after_request_cancel(kind):
    started, ended = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    class Model:
        def get_sentence_embedding_dimension(self):
            return 2

        def compute(self):
            loop.call_soon_threadsafe(started.set)
            try:
                release.wait(timeout=2)
            finally:
                loop.call_soon_threadsafe(ended.set)

        def encode(self, texts, **kwargs):
            self.compute()
            return [[1.0, 0.0] for _ in texts]

        def predict(self, pairs, **kwargs):
            self.compute()
            return [1.0 for _ in pairs]

    settings = Settings(_env_file=None, resource_max_queue=0)
    provider = (
        BgeM3EmbeddingProvider(settings, model=Model())
        if kind == "embedding"
        else CrossEncoderRerankProvider(settings, model=Model())
    )

    async def invoke():
        return (
            await provider.embed(["q"])
            if kind == "embedding"
            else await provider.rerank("q", ["doc"], top_n=1)
        )

    caller = asyncio.create_task(invoke())
    await asyncio.wait_for(started.wait(), 1)
    try:
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        with pytest.raises(LLMProviderError, match="capacity exhausted"):
            await invoke()
    finally:
        release.set()
        await asyncio.wait_for(ended.wait(), 2)
        await asyncio.gather(*list(provider._limit._running), return_exceptions=True)
    assert await invoke()
