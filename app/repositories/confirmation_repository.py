"""Transactional confirmation claims, cancellation, ownership and result replay."""

import json
from dataclasses import dataclass
from datetime import UTC, timedelta
from typing import cast

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError, DatabaseError, InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import AuditLogRow, MessageRow, PendingActionRow, SessionRow
from app.schemas.chat import ActionProposal, ChatResponse


def conflict() -> AppError:
    return AppError(
        "操作状态已变化或正在处理，请刷新后重试。",
        error_code=ErrorCode.ACTION_CONFIRMATION_CONFLICT,
        http_status=409,
        retryable=True,
    )


@dataclass(frozen=True)
class ConfirmationResolution:
    action: ActionProposal
    response: ChatResponse | None = None


class ConfirmationRepository:
    """Never commit: claims and outcomes share the caller's business transaction.

    An executing claim is deliberately uncommitted. A crash rolls it back to
    pending; a second transaction waits or returns a retryable conflict.
    """

    def __init__(self, session: AsyncSession):
        self._session = session

    async def latest_support_submission_status(self, session_id: str, user_id: str) -> str | None:
        """Read the latest owned support submission status without claiming an action."""
        rows = await self._session.scalars(
            select(PendingActionRow)
            .join(SessionRow, SessionRow.session_id == PendingActionRow.session_id)
            .where(
                PendingActionRow.session_id == session_id,
                PendingActionRow.user_id == user_id,
                SessionRow.user_id == user_id,
            )
            .order_by(PendingActionRow.source_message_id.desc(), PendingActionRow.action_id)
        )
        for row in rows:
            if self._resolution(row).action.tool_name != "create_support_ticket":
                continue
            expiry = (
                row.expires_at.replace(tzinfo=UTC)
                if row.expires_at.tzinfo is None
                else row.expires_at
            )
            return "expired" if row.status == "pending" and expiry <= utcnow() else row.status
        return None

    async def _owned(self, action_id: str, session_id: str, user_id: str) -> PendingActionRow:
        row = await self._session.scalar(
            select(PendingActionRow)
            .join(SessionRow, SessionRow.session_id == PendingActionRow.session_id)
            .where(
                PendingActionRow.action_id == action_id,
                PendingActionRow.session_id == session_id,
                PendingActionRow.user_id == user_id,
                SessionRow.user_id == user_id,
            )
            .execution_options(populate_existing=True)
        )
        if row is None:
            raise InvalidRequestError("待确认操作不存在、不可访问或已过期，请重新发起。")
        return row

    def _audit(self, row: PendingActionRow, action: str, trace_id: str) -> None:
        self._session.add(
            AuditLogRow(
                trace_id=trace_id,
                action=action,
                payload=json.dumps(
                    {
                        "action_id": row.action_id,
                        "session_id": row.session_id,
                        "user_id": row.user_id,
                    },
                    ensure_ascii=False,
                ),
            )
        )

    async def create(
        self,
        proposal: ActionProposal,
        session_id: str,
        user_id: str,
        source_message_id: int,
        trace_id: str,
    ) -> ActionProposal:
        """Save an immutable, fifteen-minute proposal linked to its user message."""
        source = await self._session.get(MessageRow, source_message_id)
        owner = await self._session.get(SessionRow, session_id)
        if (
            owner is None
            or owner.user_id != user_id
            or source is None
            or source.session_id != session_id
            or source.role != "user"
        ):
            raise InvalidRequestError("invalid confirmation provenance")
        proposal = proposal.model_copy(update={"expires_at": utcnow() + timedelta(minutes=15)})
        row = PendingActionRow(
            action_id=proposal.action_id,
            session_id=session_id,
            user_id=user_id,
            source_message_id=source_message_id,
            status="pending",
            proposal_json=proposal.model_dump_json(),
            expires_at=proposal.expires_at,
        )
        self._session.add(row)
        self._audit(row, "confirmation_created", trace_id)
        await self._session.flush()
        return proposal

    @staticmethod
    def _resolution(row: PendingActionRow) -> ConfirmationResolution:
        try:
            proposal = ActionProposal.model_validate_json(row.proposal_json)
            if proposal.action_id != row.action_id:
                raise ValueError("confirmation identity mismatch")
            response = None
            if row.status == "completed":
                response = ChatResponse.model_validate_json(row.response_json or "")
                if (
                    response.session_id != row.session_id
                    or response.pending_action
                    or response.refused
                ):
                    raise ValueError("invalid stored confirmation result")
            return ConfirmationResolution(proposal, response)
        except (ValidationError, ValueError) as exc:
            raise DatabaseError("stored confirmation is invalid") from exc

    async def claim(self, action_id: str, session_id: str, user_id: str) -> ConfirmationResolution:
        """Atomically claim a pending action or return its committed first response."""
        row = await self._owned(action_id, session_id, user_id)
        if row.status == "completed":
            return self._resolution(row)
        expiry = (
            row.expires_at.replace(tzinfo=UTC) if row.expires_at.tzinfo is None else row.expires_at
        )
        if row.status != "pending" or expiry <= utcnow():
            raise InvalidRequestError("待确认操作不存在、不可访问或已过期，请重新发起。")
        resolution = self._resolution(row)
        changed = await self._transition(row, "pending", "executing", check_expiry=True)
        if not changed:
            row = await self._owned(action_id, session_id, user_id)
            if row.status == "completed":
                return self._resolution(row)
            raise conflict()
        return resolution

    async def _transition(
        self,
        row: PendingActionRow,
        before: str,
        after: str,
        *,
        check_expiry: bool = False,
        response: ChatResponse | None = None,
    ) -> bool:
        statement = update(PendingActionRow).where(
            PendingActionRow.action_id == row.action_id,
            PendingActionRow.user_id == row.user_id,
            PendingActionRow.session_id == row.session_id,
            PendingActionRow.status == before,
        )
        if check_expiry:
            statement = statement.where(PendingActionRow.expires_at > utcnow())
        values: dict = {"status": after}
        if after in {"completed", "cancelled"}:
            values["resolved_at"] = utcnow()
        if response is not None:
            values["response_json"] = response.model_dump_json()
        try:
            result = await self._session.execute(
                statement.values(**values).execution_options(synchronize_session=False)
            )
        except OperationalError as exc:
            if any(word in str(exc.orig).lower() for word in ("locked", "busy", "deadlock")):
                raise conflict() from exc
            raise DatabaseError("confirmation database unavailable") from exc
        return cast(CursorResult, result).rowcount == 1

    async def finish(
        self,
        action_id: str,
        session_id: str,
        user_id: str,
        response: ChatResponse | None,
        trace_id: str,
    ) -> None:
        """Complete with a replayable result, or release a failed/blocked attempt."""
        row = await self._owned(action_id, session_id, user_id)
        after = "completed" if response is not None else "pending"
        if not await self._transition(row, "executing", after, response=response):
            raise conflict()
        self._audit(
            row, "confirmation_completed" if response else "confirmation_released", trace_id
        )

    async def cancel(self, action_id: str, session_id: str, user_id: str, trace_id: str) -> bool:
        """Cancel once; repeating cancellation succeeds without another transition."""
        row = await self._owned(action_id, session_id, user_id)
        if row.status == "cancelled":
            return False
        if row.status != "pending":
            raise conflict()
        # Expired pending proposals may still be dismissed; cancellation never authorizes a write.
        if not await self._transition(row, "pending", "cancelled"):
            raise conflict()
        self._audit(row, "confirmation_cancelled", trace_id)
        return True
