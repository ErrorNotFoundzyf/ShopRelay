"""Conversation session and message persistence."""

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConversationConflictError, InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import MessageRow, SessionRow
from app.schemas.chat import ChatMessage


class SessionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_or_create(self, session_id: str, user_id: str) -> SessionRow:
        row = await self._session.get(SessionRow, session_id)
        if row is not None and row.user_id != user_id:
            raise InvalidRequestError("会话不存在或不可访问，请新建会话。")
        if row is None:
            try:
                async with self._session.begin_nested():
                    row = SessionRow(session_id=session_id, user_id=user_id)
                    self._session.add(row)
                    await self._session.flush()
            except IntegrityError:
                row = await self._session.get(SessionRow, session_id, populate_existing=True)
                if row is None or row.user_id != user_id:
                    raise InvalidRequestError("会话不存在或不可访问，请新建会话。") from None
        return row

    async def recent_messages(self, session_id: str, *, limit: int = 20) -> list[ChatMessage]:
        # 先按 id 倒序取最近 limit 条，再反转成时间正序，保证模型按对话顺序阅读。
        result = await self._session.execute(
            select(MessageRow)
            .where(MessageRow.session_id == session_id)
            .order_by(MessageRow.id.desc())
            .limit(limit)
        )
        rows = list(reversed(result.scalars().all()))
        # 这里只返回原始消息，不读取 SessionRow.summary；摘要恢复不在本方法内。
        return [ChatMessage(role=row.role, content=row.content) for row in rows]  # type: ignore[arg-type]

    async def append_message(self, session_id: str, role: str, content: str) -> int:
        message = MessageRow(session_id=session_id, role=role, content=content)
        self._session.add(message)
        await self._session.flush()
        row = await self._session.get(SessionRow, session_id)
        if row is not None:
            row.updated_at = utcnow()
        return message.id

    async def messages_after(
        self, session_id: str, *, after_id: int, limit: int | None
    ) -> list[tuple[int, ChatMessage]]:
        """Read a bounded chronological batch after the persisted summary watermark.

        The caller must first verify session ownership with get_or_create.
        """
        result = await self._session.execute(
            select(MessageRow)
            .where(MessageRow.session_id == session_id, MessageRow.id > after_id)
            .order_by(MessageRow.id)
            .limit(limit)
        )
        return [
            (row.id, ChatMessage(role=row.role, content=row.content))  # type: ignore[arg-type]
            for row in result.scalars()
        ]

    async def save_summary(self, session_id: str, summary: str, *, expected_summary: str) -> None:
        """Save a standalone checkpoint only if its exact predecessor is still current.

        Args:
            session_id: Previously ownership-checked conversation.
            summary: New encoded checkpoint, including its message watermark.
            expected_summary: Exact stored value from which the checkpoint was built.

        Raises:
            ConversationConflictError: If another writer changed the checkpoint.
        """
        version = await self._session.scalar(
            update(SessionRow)
            .where(SessionRow.session_id == session_id, SessionRow.summary == expected_summary)
            .values(summary=summary, version=SessionRow.version + 1, updated_at=utcnow())
            .returning(SessionRow.version)
        )
        if version is None:
            raise ConversationConflictError()

    async def summary_anchor_exists(self, session_id: str, through_id: int) -> bool:
        """Check that a nonzero checkpoint refers to this conversation's raw history.

        Args:
            session_id: Ownership-checked conversation.
            through_id: Last raw message covered by a checkpoint.

        Returns:
            Whether the anchor exists in the retained raw history.
        """
        return (
            await self._session.scalar(
                select(MessageRow.id).where(
                    MessageRow.session_id == session_id, MessageRow.id == through_id
                )
            )
            is not None
        )

    async def commit_turn(
        self, session_id: str, user_id: str, *, expected_version: int, summary: str | None = None
    ) -> None:
        """Claim a conversation revision inside the turn's local database transaction.

        Args:
            session_id: Conversation to update.
            user_id: Authenticated owner.
            expected_version: Revision read before inference.
            summary: Prepared checkpoint, or None to preserve the stored checkpoint.

        Raises:
            ConversationConflictError: If the snapshot is stale; caller must roll back.
        """
        statement = (
            update(SessionRow)
            .where(
                SessionRow.session_id == session_id,
                SessionRow.user_id == user_id,
                SessionRow.version == expected_version,
            )
            .values(version=SessionRow.version + 1, updated_at=utcnow())
        )
        if summary is not None:
            statement = statement.values(summary=summary)
        if await self._session.scalar(statement.returning(SessionRow.version)) is None:
            raise ConversationConflictError()
