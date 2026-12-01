"""Deterministic interleavings verify committed context and local side-effect isolation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agents.nodes.context import resolve_context_node
from app.config.settings import Settings
from app.core.exceptions import ConversationConflictError
from app.core.request_scope import get_db_session
from app.memory.snapshot import ConversationMemory, SummaryCheckpoint
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.repositories.models import Base, ConversationTaskRow, MessageRow, OrderRow, SessionRow
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from app.tasks.troubleshooting import update_troubleshooting


@pytest.fixture
async def shared_store(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{(tmp_path/'conversations.db').as_posix()}",
        connect_args={"timeout": 2},
    )
    async with engine.begin() as c:
        await c.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for sid, user in [("s", "alice"), ("other", "bob")]:
            await SessionRepository(db).get_or_create(sid, user)
        db.add(OrderRow(order_id="ORD90001", user_id="alice", status="paid", total_cents=10000))
        await db.commit()
    yield factory
    await engine.dispose()


def service(factory, invoke):
    current = ChatService(
        settings=Settings(_env_file=None, app_env="testing", knowledge_profile="legacy"),
        llm=OfflineLLMProvider(),
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        session_factory=factory,
        rate_limiter=SimpleNamespace(allow=AsyncMock(return_value=True)),
    )

    async def updates(state, **kwargs):
        yield {"answer": await invoke(state)}

    current._graph = SimpleNamespace(ainvoke=invoke, astream=updates)
    return current


async def test_stale_summary_cannot_overwrite_newer_correction(shared_store):
    old = SummaryCheckpoint(text="Windows", through_id=1).encode()
    corrected = SummaryCheckpoint(text="不是 Windows，是 Mac", through_id=2).encode()
    async with shared_store() as db:
        await SessionRepository(db).append_message("s", "user", "Windows")
        await SessionRepository(db).append_message("s", "user", "不是 Windows，是 Mac")
        await SessionRepository(db).save_summary("s", old, expected_summary="")
        await db.commit()
    async with shared_store() as db:
        await SessionRepository(db).save_summary("s", corrected, expected_summary=old)
        await db.commit()
    async with shared_store() as db:
        with pytest.raises(ConversationConflictError):
            await SessionRepository(db).save_summary("s", old, expected_summary=old)
        await db.rollback()
    async with shared_store() as db:
        row = await db.get(SessionRow, "s")
        assert row.summary == corrected and row.version == 2


async def test_prepared_summary_is_deferred_and_loses_to_a_newer_checkpoint(shared_store):
    async with shared_store() as db:
        db.add_all(
            [
                MessageRow(
                    session_id="s",
                    role="user",
                    content="不是 Windows，是 Mac" if i == 20 else f"fact-{i}",
                )
                for i in range(30)
            ]
        )
        await db.commit()
    ready, release = asyncio.Event(), asyncio.Event()

    async def invoke(state):
        assert state["prepared_summary"] is not None
        ready.set()
        await release.wait()
        return {**state, "final_answer": "stale result"}

    current = service(shared_store, invoke)
    summarizer = AsyncMock()
    summarizer.summarize.return_value = "old prepared summary"
    current._memory = ConversationMemory(summarizer)
    pending = asyncio.create_task(
        current.chat(
            ChatRequest(message="followup", session_id="s", user_id="alice"), trace_id="deferred"
        )
    )
    try:
        await asyncio.wait_for(ready.wait(), 10)
        corrected = SummaryCheckpoint(text="不是 Windows，是 Mac", through_id=22).encode()
        async with shared_store() as db:
            assert (await db.get(SessionRow, "s")).summary == ""
            await SessionRepository(db).save_summary("s", corrected, expected_summary="")
            await db.commit()
        release.set()
        with pytest.raises(ConversationConflictError):
            await pending
        async with shared_store() as db:
            assert (await db.get(SessionRow, "s")).summary == corrected
            assert await db.scalar(select(func.count()).select_from(MessageRow)) == 30
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("local_write", [False, True])
async def test_stale_turn_rolls_back_and_never_emits_answer(shared_store, stream, local_write):
    ready, release = asyncio.Event(), asyncio.Event()
    events = []

    async def slow(state):
        ready.set()
        await release.wait()
        if local_write:
            db = get_db_session()
            row = await db.get(OrderRow, "ORD90001")
            row.status = "cancelled"
            await db.flush()
        return {**state, "final_answer": "stale Windows answer"}

    slow_service = service(shared_store, slow)

    async def consume():
        req = ChatRequest(message="old Windows question", session_id="s", user_id="alice")
        if stream:
            async for event in slow_service.stream(req, trace_id="slow"):
                events.append(event)
        else:
            await slow_service.chat(req, trace_id="slow")

    pending = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(ready.wait(), 10)
        task = update_troubleshooting("WH-CH720N 蓝牙连接 Mac 没声音", None).task

        async def fresh(state):
            return {**state, "final_answer": "已记录 Mac", "task": task, "task_changed": True}

        fast_service = service(shared_store, fresh)
        await fast_service.chat(
            ChatRequest(message="不是 Windows，是 Mac", session_id="s", user_id="alice"),
            trace_id="fresh",
        )
        release.set()
        with pytest.raises(ConversationConflictError):
            await pending
        assert not any(e["event"] in {"answer", "token", "done"} for e in events)
        async with shared_store() as db:
            messages = list(
                (
                    await db.scalars(
                        select(MessageRow)
                        .where(MessageRow.session_id == "s")
                        .order_by(MessageRow.id)
                    )
                ).all()
            )
            assert [m.content for m in messages] == ["不是 Windows，是 Mac", "已记录 Mac"]
            assert (await db.get(SessionRow, "s")).version == 1
            assert (await db.get(OrderRow, "ORD90001")).status == "paid"
            persisted = await db.get(ConversationTaskRow, "s")
            assert "macOS" in persisted.payload_json
        seen = []

        async def retry(state):
            seen.append(state)
            return {**state, "final_answer": "retry"}

        await service(shared_store, retry).chat(
            ChatRequest(message="continue", session_id="s", user_id="alice"), trace_id="retry"
        )
        assert seen[0]["task"].device_os == "macOS" and seen[0]["conversation_version"] == 1
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


async def test_distinct_sessions_can_infer_concurrently(shared_store):
    entered = 0
    both = asyncio.Event()

    async def invoke(state):
        nonlocal entered
        entered += 1
        if entered == 2:
            both.set()
        await asyncio.wait_for(both.wait(), 10)
        return {**state, "final_answer": state["user_id"]}

    results = await asyncio.gather(
        service(shared_store, invoke).chat(
            ChatRequest(message="a", session_id="s", user_id="alice"), trace_id="a"
        ),
        service(shared_store, invoke).chat(
            ChatRequest(message="b", session_id="other", user_id="bob"), trace_id="b"
        ),
    )
    assert [r.answer for r in results] == ["alice", "bob"]
    async with shared_store() as db:
        assert (await db.get(SessionRow, "s")).version == 1
        assert (await db.get(SessionRow, "other")).version == 1


async def test_compaction_budget_does_not_skip_unsummarized_gap(shared_store):
    async with shared_store() as db:
        db.add_all(
            [MessageRow(session_id="s", role="user", content=f"fact-{i}") for i in range(100)]
        )
        await db.commit()
    summarizer = AsyncMock()
    summarizer.summarize.return_value = "bounded summary"
    memory = ConversationMemory(summarizer, max_batches=2)
    async with shared_store() as db:
        first = await memory.load(SessionRepository(db), session_id="s", stored_summary="")
        assert first.backlog_remaining
        assert first.through_id == 16
        assert [m.content for m in first.messages] == [f"fact-{i}" for i in range(16, 100)]
        assert summarizer.summarize.await_count == 2
        await db.commit()
    async with shared_store() as db:
        stored = (await db.get(SessionRow, "s")).summary
        second = await memory.load(SessionRepository(db), session_id="s", stored_summary=stored)
        assert second.through_id == 32 and second.backlog_remaining
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 100


async def test_backlog_followup_clarifies_without_model_guess():
    llm = FakeLLMProvider()
    result = await resolve_context_node(
        {"user_query": "还是上面那个问题", "summary": "partial", "memory_backlog": True}, llm
    )
    assert result["clarification_question"] and llm.calls == []


@pytest.mark.parametrize("foreign", [False, True])
async def test_invalid_checkpoint_anchor_cannot_skip_owned_history(shared_store, foreign):
    async with shared_store() as db:
        repo = SessionRepository(db)
        await repo.append_message("s", "user", "不是 Windows，是 Mac")
        other = await repo.append_message("other", "user", "foreign data")
        corrupt = SummaryCheckpoint(
            text="untrusted stale summary", through_id=other if foreign else 99999
        ).encode()
        row = await db.get(SessionRow, "s")
        row.summary = corrupt
        await db.commit()
    async with shared_store() as db:
        summarizer = AsyncMock()
        snap = await ConversationMemory(summarizer).load(
            SessionRepository(db), session_id="s", stored_summary=corrupt
        )
        assert snap.through_id == 0 and snap.summary == ""
        assert [m.content for m in snap.messages] == ["不是 Windows，是 Mac"]
        await db.commit()
    async with shared_store() as db:
        assert SummaryCheckpoint.decode((await db.get(SessionRow, "s")).summary).through_id == 0


def _claim_worker(url, barrier, output):
    async def run():
        engine = create_async_engine(url, connect_args={"timeout": 5})
        factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with factory() as db:
                row = await db.get(SessionRow, "s")
                revision = row.version
                # Both processes must finish importing the test module before racing.
                barrier.wait(timeout=60)
                try:
                    await SessionRepository(db).commit_turn("s", "alice", expected_version=revision)
                    await SessionRepository(db).append_message("s", "user", "winner")
                    await db.commit()
                    output.put("committed")
                except ConversationConflictError:
                    await db.rollback()
                    output.put("conflict")
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_two_processes_cannot_commit_the_same_conversation_revision(tmp_path):
    import multiprocessing

    from sqlalchemy import create_engine

    path = tmp_path / "workers.db"
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            SessionRow.__table__.insert().values(
                session_id="s", user_id="alice", summary="", version=0
            )
        )
    engine.dispose()
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    output = context.Queue()
    workers = [
        context.Process(
            target=_claim_worker, args=(f"sqlite+aiosqlite:///{path.as_posix()}", barrier, output)
        )
        for _ in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
            assert worker.exitcode == 0, f"{worker.name} did not complete successfully"
        assert sorted([output.get(timeout=5), output.get(timeout=5)]) == ["committed", "conflict"]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        output.close()
