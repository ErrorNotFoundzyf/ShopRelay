"""Exercise memory through the real chat graph and its SQL transaction."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.layered_memory import layered_memory_node
from app.agents.nodes.router import intent_node
from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.core.request_scope import request_session
from app.infra.rate_limit import InMemoryRateLimiter
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.repositories.models import Base, ProductRow, SessionRow
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest
from app.schemas.retrieval import RetrievedChunk
from app.schemas.support import StaffDecision, TicketInformation
from app.services.chat_service import ChatService
from app.services.seed import seed_headphone_data
from app.services.support_service import SupportService


@pytest.fixture
def corpus():
    return []


@pytest.fixture
async def runtime(tmp_path, corpus):
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'memory.db').as_posix()}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory.begin() as db:
        await seed_headphone_data(db)
        for sku, name, style in (
            ("SKU-A", "轻量蓝牙耳机", "入耳式"),
            ("SKU-B", "通勤蓝牙耳机", "头戴式"),
        ):
            db.add(
                ProductRow(
                    sku=sku,
                    name=name,
                    category="耳机",
                    inventory=5,
                    price_cents=15000,
                    description=style,
                )
            )
    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        chat_api_tokens={"u_demo": "a" * 32, "u_other": "b" * 32},
    )
    index = SimpleNamespace(recall=AsyncMock())

    async def recall(user_id, query, candidates):
        return [candidate.episode_id for candidate in candidates if "重置" in candidate.text]

    index.recall.side_effect = recall
    chat = ChatService(
        settings=settings,
        llm=OfflineLLMProvider(),
        session_factory=factory,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=corpus)),
        reranker=SimpleNamespace(
            rerank=AsyncMock(side_effect=lambda query, chunks, top_n: chunks[:top_n])
        ),
        rate_limiter=InMemoryRateLimiter(limit=100),
        episode_index=index,
    )
    yield chat, factory, index
    await engine.dispose()


async def turn(chat, message, session_id, user_id="u_demo", **fields):
    return await chat.chat(
        ChatRequest(message=message, session_id=session_id, user_id=user_id, **fields),
        trace_id="layered-memory-test",
    )


async def test_profile_changes_actual_recommendation_and_display_order(runtime):
    chat, _, _ = runtime
    first = await turn(chat, "推荐通勤耳机", "before")
    assert "1. 轻量蓝牙耳机（SKU-A）" in first.answer, first.answer
    candidate = await turn(chat, "我平时更喜欢头戴式", "profile")
    assert "已保存" in candidate.answer
    assert "1. 通勤蓝牙耳机（SKU-B）" in (await turn(chat, "推荐通勤耳机", "saved")).answer
    assert "已保存" in (await turn(chat, "记住我平时喜欢头戴式", "profile")).answer
    recommendation = await turn(chat, "推荐通勤耳机", "after")
    assert "1. 通勤蓝牙耳机（SKU-B）" in recommendation.answer, recommendation.answer
    assert "2. 轻量蓝牙耳机（SKU-A）" in recommendation.answer
    second = await turn(chat, "刚才第二款是什么？", "after")
    assert "轻量蓝牙耳机（SKU-A）" in second.answer and "SKU-B" not in second.answer
    repeated = await turn(chat, "上次推荐过哪两款？", "history")
    assert repeated.answer.index("SKU-B") < repeated.answer.index("SKU-A")
    explicit = await turn(chat, "这次推荐入耳式耳机", "explicit")
    assert "SKU-A" in explicit.answer and "SKU-B" not in explicit.answer
    assert "已删除" in (await turn(chat, "忘掉我的佩戴偏好", "profile")).answer
    assert "1. 轻量蓝牙耳机（SKU-A）" in (await turn(chat, "推荐通勤耳机", "deleted")).answer
    assert (
        "1. 轻量蓝牙耳机（SKU-A）"
        in (await turn(chat, "推荐通勤耳机", "other-user", user_id="u_other")).answer
    )


async def test_owned_history_and_corrected_snapshot(runtime):
    chat, _, index = runtime
    await turn(chat, "WH-CH720N Windows 11 蓝牙断连", "old-task")
    await turn(chat, "重置耳机已经试过了，还是断连", "old-task")
    query = "上次 WH-CH720N 断连，我试过哪些办法？"
    exact = await turn(chat, query, "new-task")
    assert "用户确认已重置耳机" in exact.answer, exact.answer
    index.recall.assert_not_awaited()
    semantic = await turn(chat, "我以前提过那个连接老掉的问题，做过什么？", "semantic")
    assert "已重置耳机" in semantic.answer, semantic.answer
    assert index.recall.await_args.args[0] == "u_demo"
    other = await turn(chat, query, "not-owner", user_id="u_other")
    assert "没有找到" in other.answer and "已经试过了" not in other.answer
    await turn(chat, "我没有重置耳机", "old-task")
    corrected = await turn(chat, query, "after-correction")
    assert "已重置耳机" not in corrected.answer


async def test_support_changes_made_outside_chat_are_recalled(runtime):
    chat, factory, _ = runtime
    draft = await turn(chat, "我要申请售后，ORD72001 耳机没声音，希望维修", "support")
    assert draft.pending_action
    await turn(chat, "确认执行", "support", confirm_action_id=draft.pending_action.action_id)
    staff = SupportService(factory)
    (ticket,) = await staff.list("u_demo")
    awaiting = await staff.decide(
        ticket.ticket_id,
        StaffDecision(
            expected_version=ticket.version, decision="request_information", reason="请补充录音"
        ),
        "staff",
        "review",
    )
    await staff.information(
        ticket.ticket_id,
        "u_demo",
        TicketInformation(expected_version=awaiting.version, content="补充了独立的断连视频"),
        "external-api",
    )
    result = await turn(chat, "上次 ORD72001 售后我补充了什么？", "another-support")
    assert "补充了独立的断连视频" in result.answer, result.answer
    assert "请补充录音" not in result.answer
    other = await turn(chat, "上次 ORD72001 售后我补充了什么？", "other-support", user_id="u_other")
    assert "独立的断连视频" not in other.answer


async def test_failed_summary_keeps_checkpoint_and_allows_independent_read(runtime):
    chat, factory, _ = runtime
    async with factory.begin() as db:
        await SessionRepository(db).get_or_create("degraded", "u_demo")
    chat._memory.load = AsyncMock(side_effect=LLMProviderError("summary unavailable"))
    response = await turn(chat, "推荐通勤耳机", "degraded")
    assert "SKU-A" in response.answer, response.answer
    async with factory() as db:
        assert (await db.get(SessionRow, "degraded")).summary == ""


@pytest.mark.parametrize(
    ("query", "strategy", "executor"),
    [
        ("你好", "direct", "generate_answer"),
        ("耳机蓝牙断连", "direct", "generate_answer"),
        ("我平时更喜欢头戴式", "direct", "generate_answer"),
        ("保修范围包括什么？", "single", "retrieve_docs"),
        ("如果耳机进水同时配件也损坏，要分别查哪些保修条款？", "multi", "retrieve_docs"),
        ("查一下我的工单进度", "agent", "support_intake"),
        ("下一任总统应该选谁", "refuse", "refuse_answer"),
    ],
)
async def test_each_strategy_runs_through_the_same_router(runtime, query, strategy, executor):
    chat, _, _ = runtime
    request = ChatRequest(user_id="u_demo", session_id=strategy, message=query)
    events = [event async for event in chat.stream(request, trace_id=strategy)]
    nodes = [event["node"] for event in events if event["event"] == "node"]
    result = next(event["data"] for event in events if event["event"] == "answer")
    assert result["strategy"] == strategy
    if strategy == "direct":
        assert not {"retrieve_docs", "support_intake", "plan_tasks", "execute_tools"} & set(nodes)
    assert nodes.count("classify_intent") == nodes.count("route_complexity") == 1
    assert (
        nodes.index("classify_intent")
        < nodes.index("read_layered_memory")
        < nodes.index("route_complexity")
        < nodes.index(executor)
    )


async def test_compound_reads_tickets_and_answers_policy_with_evidence(
    runtime, corpus, monkeypatch
):
    corpus.append(
        RetrievedChunk(
            chunk_id="fee_1",
            document_id="return_fee",
            title="退货运费",
            content="质量问题退货运费由店铺承担。",
            score=1,
            metadata={
                "product_model": "WH-CH720N",
                "review_status": "verified",
                "document_type": "store_policy",
            },
        )
    )
    chat, _, _ = runtime
    request = ChatRequest(
        user_id="u_demo", session_id="mixed", message="查一下我的工单进度，顺便告诉我退货运费谁承担"
    )
    invoke = chat._invoke
    observed = {}

    async def capture(state):
        result = await invoke(state)
        observed.update(result)
        return result

    monkeypatch.setattr(chat, "_invoke", capture)
    result = await chat.chat(request, trace_id="mixed")
    assert result.strategy == "agent" and "没有故障售后申请" in result.answer
    assert "店铺承担" in result.answer and result.citations[0].chunk_id == "fee_1"
    assert [chunk.chunk_id for chunk in observed["retrieved_chunks"]] == ["fee_1"]
    assert [chunk.chunk_id for chunk in observed["evidence_chunks"]] == ["fee_1"]


async def test_profile_resolves_device_and_asks_when_ambiguous(runtime):
    chat, _, _ = runtime
    assert "已记录" in (await turn(chat, "我在用 WH-CH720N", "device-source")).answer
    problem = await turn(chat, "我的耳机蓝牙又掉线了", "device-followup")
    assert problem.task.product_model == "WH-CH720N"
    await turn(chat, "我在用 WH-1000XM5", "second-device")
    assert "哪一副" in (await turn(chat, "我的耳机怎么配对？", "ambiguous")).answer
    foreign = await turn(chat, "我的耳机蓝牙又掉线了", "foreign-device", "u_other")
    assert foreign.task is None or foreign.task.product_model is None
    assert "WH-1000XM5" not in foreign.answer


async def test_device_report_with_question_preserves_business_request(runtime):
    chat, _, _ = runtime
    response = await turn(chat, "我在用 WH-CH720N 蓝牙又掉线了", "combined-device")
    assert response.task and response.task.product_model == "WH-CH720N"
    assert "已记录你报告的耳机信息" not in response.answer
    followup = await turn(chat, "我那副耳机叫什么型号？", "device-question")
    assert "WH-CH720N" in followup.answer


async def test_purchase_can_be_recalled_without_asserting_it_is_in_use(runtime):
    chat, _, _ = runtime
    source = await turn(chat, "我买了一副 WH-1000XM5", "purchase-source", "u_buyer")
    # Cross-session reads and writes require an authenticated identity.
    assert "已记录" not in source.answer
    await turn(chat, "我买了一副 WH-1000XM5", "purchase", "u_other")
    response = await turn(chat, "我的耳机怎么配对？", "confirm-purchase", "u_other")
    assert "已购" in response.answer and "WH-1000XM5" in response.answer
    assert response.task is None or response.task.product_model is None


async def test_classifier_memory_query_reaches_owner_scoped_index(runtime):
    chat, factory, index = runtime
    await turn(chat, "WH-CH720N Windows 11 蓝牙断连", "replay-old")
    await turn(chat, "重置耳机已经试过了，还是断连", "replay-old")
    raw = "那次老掉的毛病，我试过什么？"
    search = "耳机蓝牙断连时用户已经尝试的步骤"
    llm = FakeLLMProvider(
        {
            raw: json.dumps(
                {
                    "label": "product_consult",
                    "confidence": 0.9,
                    "prompt_version": "test",
                    "normalized_query": "上次蓝牙断连时我试过哪些排查步骤？",
                    "memory_needs": ["troubleshooting"],
                    "memory_query": search,
                },
                ensure_ascii=False,
            )
        }
    )
    state = {"user_query": raw, "user_id": "u_demo", "session_id": "replay-new"}
    state.update(await intent_node(state, IntentClassifier(llm)))
    async with request_session(factory):
        found = await layered_memory_node(state, settings=chat._settings, index=index)
    assert len(llm.calls) == 1
    assert index.recall.await_args.args[:2] == ("u_demo", search)
    assert "重置" in found["memory_reply"]


async def test_old_product_reference_continues_into_policy_retrieval(runtime, corpus):
    chat, _, _ = runtime
    await turn(chat, "推荐通勤耳机", "old-display")
    corpus.append(
        RetrievedChunk(
            chunk_id="warranty_1",
            document_id="warranty",
            title="保修条款",
            content="通勤蓝牙耳机保修一年。",
            score=1,
            metadata={
                "product_model": "WH-CH720N",
                "review_status": "verified",
                "document_type": "store_policy",
            },
        )
    )
    request = ChatRequest(
        user_id="u_demo", session_id="new-policy", message="上次推荐的第二款保修多久？"
    )
    events = [event async for event in chat.stream(request, trace_id="product-policy")]
    assert any(event.get("node") == "retrieve_docs" for event in events)
    response = next(event["data"] for event in events if event["event"] == "answer")
    assert "保修一年" in response["answer"]
