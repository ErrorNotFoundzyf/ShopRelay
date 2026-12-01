"""Rolling memory must cover old messages and survive transaction retries."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.exceptions import LLMProviderError
from app.memory.snapshot import ConversationMemory, SummaryCheckpoint
from app.memory.summarizer import ConversationSummarizer
from app.providers.fake import FakeLLMProvider
from app.repositories.models import Base, MessageRow, SessionRow
from app.repositories.session_repository import SessionRepository


@pytest.fixture
async def history_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        repo = SessionRepository(db)
        await repo.get_or_create("s", "alice")
        for i in range(30):
            await repo.append_message("s", "user" if i % 2 == 0 else "assistant", f"fact-{i}")
        await db.commit()
    yield factory
    await engine.dispose()


async def test_summary_covers_all_old_messages_once_and_restores(history_db):
    summarizer = AsyncMock()
    summarizer.summarize.side_effect = lambda messages, previous_summary: (
        previous_summary + "|" + ",".join(m.content for m in messages)
    )
    memory = ConversationMemory(summarizer)
    async with history_db() as db:
        repo = SessionRepository(db)
        snapshot = await memory.load(repo, session_id="s", stored_summary="")
        assert [m.content for m in snapshot.messages] == [f"fact-{i}" for i in range(16, 30)]
        for i in range(16):
            assert f"fact-{i}" in snapshot.summary
        seen = [m.content for call in summarizer.summarize.call_args_list for m in call.args[0]]
        assert seen == [f"fact-{i}" for i in range(16)]
        await db.commit()
    summarizer.reset_mock()
    async with history_db() as db:
        row = await db.get(SessionRow, "s")
        restored = await memory.load(
            SessionRepository(db), session_id="s", stored_summary=row.summary
        )
        assert restored == snapshot
        summarizer.summarize.assert_not_called()
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 30


async def test_failed_summary_does_not_save_partial_checkpoint(history_db):
    summarizer = AsyncMock()
    summarizer.summarize.side_effect = ["first batch", LLMProviderError("unavailable")]
    async with history_db() as db:
        with pytest.raises(LLMProviderError):
            await ConversationMemory(summarizer).load(
                SessionRepository(db), session_id="s", stored_summary=""
            )
        await db.rollback()
    async with history_db() as db:
        assert (await db.get(SessionRow, "s")).summary == ""
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 30


async def test_checkpoint_rollback_leaves_history_available(history_db):
    summarizer = AsyncMock()
    summarizer.summarize.return_value = "summary"
    async with history_db() as db:
        await ConversationMemory(summarizer).load(
            SessionRepository(db), session_id="s", stored_summary=""
        )
        await db.rollback()
    async with history_db() as db:
        assert (await db.get(SessionRow, "s")).summary == ""


async def test_offline_memory_does_not_discard_online_backlog(history_db):
    summarizer = AsyncMock()
    async with history_db() as db:
        snapshot = await ConversationMemory(summarizer, offline=True).load(
            SessionRepository(db), session_id="s", stored_summary="legacy fact"
        )
        assert not snapshot.recent_only
        assert snapshot.summary == "legacy fact"
        assert snapshot.through_id == 0
        assert len(snapshot.messages) == 30
        summarizer.summarize.assert_not_called()


def test_checkpoint_handles_legacy_and_corruption():
    assert SummaryCheckpoint.decode("legacy fact").text == "legacy fact"
    assert SummaryCheckpoint.decode("memory:v1:not-json").through_id == 0
    checkpoint = SummaryCheckpoint(text="old fact", through_id=12)
    assert SummaryCheckpoint.decode(checkpoint.encode()) == checkpoint


async def test_summarizer_does_not_slice_off_early_fact():
    from app.schemas.chat import ChatMessage

    llm = FakeLLMProvider({"新增历史": '{"summary":"new and old facts"}'})
    messages = [ChatMessage(role="user", content=f"fact-{i}") for i in range(20)]
    await ConversationSummarizer(llm).summarize(messages, previous_summary="prior fact")
    prompt = llm.calls[0][-1]["content"]
    assert "fact-0" in prompt and "fact-19" in prompt and "prior fact" in prompt


async def test_invalid_summary_fails_instead_of_advancing():
    from app.core.exceptions import LLMOutputError

    with pytest.raises(LLMOutputError):
        await ConversationSummarizer(FakeLLMProvider()).summarize([])


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_commits_checkpoint_without_overwriting_it(history_db, stream):
    from app.schemas.chat import ChatRequest
    from app.services.chat_service import ChatService

    summarizer = AsyncMock()
    summarizer.summarize.side_effect = lambda messages, previous_summary: (
        previous_summary + "|" + ",".join(m.content for m in messages)
    )
    seen = []

    async def invoke(state):
        seen.append(state)
        return {**state, "final_answer": "answer"}

    async def updates(state, **kwargs):
        yield {"generate_answer": await invoke(state)}

    service = ChatService.__new__(ChatService)
    from app.config.settings import Settings

    service._settings = Settings(_env_file=None, app_env="testing", knowledge_profile="legacy")
    service._memory = ConversationMemory(summarizer)
    service._session_factory = history_db
    service._rate_limiter = SimpleNamespace(allow=AsyncMock(return_value=True))
    service._graph = SimpleNamespace(ainvoke=invoke, astream=updates)
    request = ChatRequest(message="current", user_id="alice", session_id="s")
    if stream:
        events = [item async for item in service.stream(request, trace_id="t")]
        assert any(item["event"] == "answer" for item in events)
    else:
        assert (await service.chat(request, trace_id="t")).answer == "answer"
    assert "fact-0" in seen[0]["summary"]
    assert seen[0]["messages"][0].content == "fact-16"
    async with history_db() as db:
        checkpoint = SummaryCheckpoint.decode((await db.get(SessionRow, "s")).summary)
        assert checkpoint.through_id > 0
        assert "fact-0" in checkpoint.text
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 32


async def test_16_8_checkpoints_across_live_turns_and_constraint_corrections(history_db):
    from app.tasks.troubleshooting import task_question, update_troubleshooting

    summarizer = AsyncMock()
    summarizer.summarize.return_value = "会话摘要"
    loader = ConversationMemory(summarizer)
    async with history_db() as db:
        repo = SessionRepository(db)
        row = await repo.get_or_create("timeline", "alice")
        current = None
        for turn in range(13):
            snapshot = await loader.load(repo, session_id="timeline", stored_summary=row.summary)
            assert len(snapshot.messages) == turn * 2 - 8 * summarizer.summarize.await_count
            assert summarizer.summarize.await_count == (0 if turn < 8 else 1 if turn < 12 else 2)
            question = (
                "WH-CH720N 公司电脑 Windows 11 蓝牙断连，不能更新驱动"
                if not turn
                else "发票规则呢？"
            )
            current = update_troubleshooting(question, current).task
            await repo.append_message("timeline", "user", question)
            await repo.append_message("timeline", "assistant", "收到")
        assert "不能更新驱动" in task_question(current, "接着排查")
        current = update_troubleshooting("IT 允许更新驱动了", current).task
        assert [item.quote for item in current.applicable_constraints()] == ["IT 允许更新驱动了"]
