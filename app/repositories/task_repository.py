"""Persist optional conversation tasks with ownership checks and optimistic updates."""

from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError, DatabaseError, InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import ConversationTaskRow, MessageRow, SessionRow, TaskEventRow
from app.schemas.task import TroubleshootingTask


@dataclass
class TaskSnapshot:
    task: TroubleshootingTask | None = None
    version: int = 0


def _conflict() -> AppError:
    return AppError(
        "会话任务已被其他请求更新，请重新发送。",
        error_code=ErrorCode.TASK_STATE_CONFLICT,
        http_status=409,
    )


class TaskRepository:
    """All reads and writes are scoped to the verified session owner."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _assert_owner(self, session_id: str, user_id: str) -> None:
        row = await self._session.get(SessionRow, session_id)
        if row is None or row.user_id != user_id:
            raise InvalidRequestError("会话不存在或不可访问，请新建会话。")

    async def load(self, session_id: str, user_id: str) -> TaskSnapshot:
        """Restore task data without creating a task for a greeting or FAQ."""
        await self._assert_owner(session_id, user_id)
        row = await self._session.get(ConversationTaskRow, session_id)
        if row is None:
            return TaskSnapshot()
        if row.user_id != user_id:
            raise InvalidRequestError("会话不存在或不可访问，请新建会话。")
        try:
            task = TroubleshootingTask.model_validate_json(row.payload_json)
        except ValidationError as exc:
            raise DatabaseError("invalid stored task state") from exc
        return TaskSnapshot(task, row.version)

    async def save(
        self,
        session_id: str,
        user_id: str,
        task: TroubleshootingTask,
        *,
        expected_version: int,
        source_message_id: int,
    ) -> int:
        """Save the task and fill its source IDs after the database accepts the update."""
        await self._assert_owner(session_id, user_id)
        source = await self._session.scalar(
            select(MessageRow).where(
                MessageRow.id == source_message_id,
                MessageRow.session_id == session_id,
                MessageRow.role == "user",
            )
        )
        if source is None:
            raise InvalidRequestError("task source must be a user message in this session")
        version = expected_version + 1
        sourced = task.model_copy(deep=True)
        evidence = [
            *sourced.evidence.values(),
            *sourced.constraints,
            *(step.evidence for step in sourced.attempted_steps),
        ]
        for item in evidence:
            if item.source_message_id is None and item.quote in source.content:
                item.source_message_id = source_message_id
        payload = sourced.model_dump_json()
        if expected_version == 0:
            self._session.add(
                ConversationTaskRow(
                    session_id=session_id, user_id=user_id, version=version, payload_json=payload
                )
            )
        else:
            saved = await self._session.scalar(
                update(ConversationTaskRow)
                .where(
                    ConversationTaskRow.session_id == session_id,
                    ConversationTaskRow.user_id == user_id,
                    ConversationTaskRow.version == expected_version,
                )
                .values(version=version, payload_json=payload, updated_at=utcnow())
                .returning(ConversationTaskRow.version)
            )
            if saved is None:
                raise _conflict()
        self._session.add(
            TaskEventRow(
                session_id=session_id,
                user_id=user_id,
                task_id=task.task_id,
                version=version,
                source_message_id=source_message_id,
                payload_json=payload,
            )
        )
        try:
            await self._session.flush()
        except IntegrityError as exc:
            raise _conflict() from exc
        task.evidence = sourced.evidence
        task.constraints = sourced.constraints
        task.attempted_steps = sourced.attempted_steps
        return version
