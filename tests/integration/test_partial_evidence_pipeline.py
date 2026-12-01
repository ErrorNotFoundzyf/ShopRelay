"""Run the real graph with corpus passages and controlled model outputs, without API calls."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agents.graph import build_graph
from app.config.settings import Settings
from app.core.enums import QueryComplexity, RetrievalStrategy
from app.core.request_scope import request_session
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.fake import FakeLLMProvider
from app.retrieval.adaptive import AdaptiveRouter
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.query_rewrite import QueryRewriter
from app.schemas.agent import ComplexityResult
from app.tools.registry import ToolRegistry
from eval.business_cases import ROOT


@pytest.mark.parametrize("complete", [False, True])
async def test_real_graph_carries_coverage_to_generation_checking_and_memory(monkeypatch, complete):
    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        unstructured_enabled=False,
    )
    _, _, corpus = await ingest_to_memory(
        str(ROOT / "corpora/headphones_commerce_v1"), HashEmbeddingProvider(64), settings
    )
    by_id = {chunk.chunk_id: chunk for chunk in corpus}
    known, related = by_id["wh_ch720n_store_warranty_00"], by_id["wh_ch720n_store_warranty_01"]
    question = "本店保修受理期多久？" + ("是否保证免费维修？" if complete else "维修报价多少？")
    second_span = "是否保证免费维修" if complete else "维修报价多少"
    grade = {
        "relevant": True,
        "sufficient": complete,
        "aspects": [
            {
                "question_span": "保修受理期多久",
                "status": "supported",
                "chunk_ids": [known.chunk_id],
            },
            {
                "question_span": second_span,
                "status": "supported" if complete else "missing",
                "chunk_ids": [related.chunk_id] if complete else [],
            },
        ],
    }
    answer = "本店保修受理期从签收日起12个月。"
    if complete:
        answer += "受理不等于保证免费维修，需人工核验责任和损坏原因。"
    llm = FakeLLMProvider(
        {
            "输出一个 JSON 对象": json.dumps(grade, ensure_ascii=False),
            '"hallucinated_spans"': '{"supported":true}',
            "用户问题：": json.dumps(
                {
                    "answer": answer,
                    # Deliberately include the withheld hit; the backend must remove it in partial mode.
                    "citation_chunk_ids": [known.chunk_id, related.chunk_id],
                },
                ensure_ascii=False,
            ),
        }
    )
    monkeypatch.setattr(
        AdaptiveRouter,
        "route",
        AsyncMock(
            return_value=ComplexityResult(
                complexity=QueryComplexity.SIMPLE,
                strategy=RetrievalStrategy.SINGLE,
                confidence=1,
            )
        ),
    )
    rewrite = AsyncMock(return_value=[])
    monkeypatch.setattr(QueryRewriter, "rewrite", rewrite)
    retrieve = AsyncMock(return_value=[known, related])
    rerank = AsyncMock(side_effect=lambda q, chunks, top_n: chunks[:top_n])
    graph = build_graph(
        llm=llm,
        settings=settings,
        registry=ToolRegistry(),
        retriever=SimpleNamespace(retrieve=retrieve),
        reranker=SimpleNamespace(rerank=rerank),
    )
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with request_session(async_sessionmaker(engine)):
            result = await graph.ainvoke(
                {
                    "user_query": question,
                    "messages": [],
                    "user_id": "u_demo",
                    "session_id": "partial-integration",
                    "trace_id": "partial-integration",
                }
            )
    finally:
        await engine.dispose()
    assert result["evidence_assessment"].status == ("sufficient" if complete else "partial")
    assert not result["refused"] and result["strategy"] == RetrievalStrategy.SINGLE
    expected_ids = [known.chunk_id, related.chunk_id] if complete else [known.chunk_id]
    assert [chunk.chunk_id for chunk in result["evidence_chunks"]] == expected_ids
    assert [citation.chunk_id for citation in result["citations"]] == expected_ids
    assert ("本轮资料尚不足以确认" in result["final_answer"]) == (not complete)
    assert result["messages"][-1].content == result["final_answer"]
    assert result["retrieval_trace"]["retrieval_calls"] == 1
    assert result["retrieval_trace"]["grade_calls"] == 1
    rewrite.assert_awaited_once()
    retrieve.assert_awaited_once()
    rerank.assert_awaited_once()
    generation_calls = [
        call for call in llm.calls if call[0]["content"].startswith("你是电商平台客服助手")
    ]
    check_calls = [call for call in llm.calls if call[0]["content"].startswith("你检测客服回答")]
    assert len(generation_calls) == len(check_calls) == 1
    if not complete:
        assert related.chunk_id not in generation_calls[0][-1]["content"]
        assert related.chunk_id not in check_calls[0][-1]["content"]
