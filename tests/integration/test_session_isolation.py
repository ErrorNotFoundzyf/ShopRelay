"""Reject cross-user sessions before history, graph execution or persistence."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.exceptions import InvalidRequestError
from app.repositories.models import Base, MessageRow, SessionRow
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService


@pytest.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        repo = SessionRepository(db)
        await repo.get_or_create("private", "alice")
        await repo.append_message("private", "user", "private message")
        await db.commit()
    yield factory
    await engine.dispose()


async def test_owner_can_resume_session(sessions):
    async with sessions() as db:
        row = await SessionRepository(db).get_or_create("private", "alice")
        assert row.user_id == "alice"


async def test_other_owner_is_rejected(sessions):
    async with sessions() as db:
        with pytest.raises(InvalidRequestError):
            await SessionRepository(db).get_or_create("private", "bob")


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_denies_foreign_session_before_graph(sessions, stream):
    service = ChatService.__new__(ChatService)
    service._session_factory = sessions
    service._rate_limiter = SimpleNamespace(allow=AsyncMock(return_value=True))
    service._graph = SimpleNamespace(ainvoke=AsyncMock(), astream=AsyncMock())
    request = ChatRequest(message="hello", user_id="bob", session_id="private")
    with pytest.raises(InvalidRequestError):
        if stream:
            await anext(service.stream(request, trace_id="t"))
        else:
            await service.chat(request, trace_id="t")
    service._graph.ainvoke.assert_not_called()
    service._graph.astream.assert_not_called()
    async with sessions() as db:
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 1
        assert (await db.get(SessionRow, "private")).user_id == "alice"
