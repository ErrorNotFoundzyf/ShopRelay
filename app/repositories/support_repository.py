"""Owned support drafts, confirmed ticket creation and versioned human decisions."""

from dataclasses import dataclass
from typing import Literal, cast

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError, DatabaseError, InvalidRequestError
from app.core.ids import new_id
from app.core.time import utcnow
from app.repositories.models import (
    MessageRow,
    OrderRow,
    PendingActionRow,
    SessionRow,
    SupportDraftRow,
    SupportOutcomeRow,
    SupportTicketEventRow,
    SupportTicketRow,
)
from app.repositories.order_repository import OrderRepository
from app.schemas.chat import ActionProposal
from app.schemas.support import (
    HEADPHONE_SKU,
    CloseTicket,
    CreateSupportInput,
    DesiredResolution,
    StaffDecision,
    StartProcessing,
    SupportDraft,
    SupportOutcome,
    SupportTicket,
    TicketEvent,
    TicketStatus,
)
from app.schemas.task import TroubleshootingTask


def support_conflict() -> AppError:
    """Reject stale commands without silently overwriting another actor's work."""
    return AppError(
        "申请内容或状态已变化，请重新查询后操作。",
        error_code=ErrorCode.SUPPORT_STATE_CONFLICT,
        http_status=409,
    )


@dataclass(frozen=True)
class DraftSnapshot:
    draft: SupportDraft | None = None
    version: int = 0


class SupportRepository:
    """All mutations remain in the caller's transaction; no method commits."""

    def __init__(self, session: AsyncSession) -> None:
        self.db = session

    async def draft(self, session_id: str, user_id: str) -> DraftSnapshot:
        owner = await self.db.get(SessionRow, session_id)
        if owner is None or owner.user_id != user_id:
            raise InvalidRequestError("会话不存在或不可访问。")
        row = await self.db.scalar(
            select(SupportDraftRow)
            .where(
                SupportDraftRow.session_id == session_id,
                SupportDraftRow.user_id == user_id,
            )
            .execution_options(populate_existing=True)
        )
        if row is None:
            return DraftSnapshot()
        try:
            return DraftSnapshot(SupportDraft.model_validate_json(row.payload_json), row.version)
        except ValidationError as exc:
            raise DatabaseError("invalid saved support draft") from exc

    async def save_draft(
        self,
        session_id: str,
        user_id: str,
        draft: SupportDraft,
        expected_version: int,
        source_message_id: int,
    ) -> None:
        await self.draft(session_id, user_id)
        source = await self.db.get(MessageRow, source_message_id)
        if source is None or source.session_id != session_id or source.role != "user":
            raise InvalidRequestError("invalid support draft provenance")
        if expected_version == 0:
            self.db.add(
                SupportDraftRow(
                    session_id=session_id,
                    user_id=user_id,
                    version=1,
                    payload_json=draft.model_dump_json(),
                    source_message_id=source_message_id,
                )
            )
        else:
            saved = await self.db.scalar(
                update(SupportDraftRow)
                .where(
                    SupportDraftRow.session_id == session_id,
                    SupportDraftRow.user_id == user_id,
                    SupportDraftRow.version == expected_version,
                )
                .values(
                    version=expected_version + 1,
                    payload_json=draft.model_dump_json(),
                    source_message_id=source_message_id,
                    updated_at=utcnow(),
                )
                .returning(SupportDraftRow.version)
            )
            if saved is None:
                raise support_conflict()
        try:
            await self.db.flush()
        except IntegrityError as exc:
            raise support_conflict() from exc

    async def headphone_orders(self, user_id: str) -> list[dict]:
        """Read only the caller's supported-model orders; never infer eligibility."""
        from app.repositories.models import OrderItemRow, OrderRow

        rows = await self.db.execute(
            select(OrderRow.order_id, OrderRow.status)
            .where(
                OrderRow.user_id == user_id,
                select(OrderItemRow.id)
                .where(
                    OrderItemRow.order_id == OrderRow.order_id, OrderItemRow.sku == HEADPHONE_SKU
                )
                .exists(),
            )
            .order_by(OrderRow.created_at.desc(), OrderRow.order_id)
            .limit(20)
        )
        return [
            {"order_id": row.order_id, "status": row.status, "product_model": "WH-CH720N"}
            for row in rows
        ]

    async def check_order(self, order_id: str, user_id: str) -> None:
        order = await OrderRepository(self.db).get_visible_order(order_id, user_id)
        if not any(item.sku == HEADPHONE_SKU for item in order.items):
            raise InvalidRequestError("当前申请范围仅支持本人 WH-CH720N 商品订单。")

    async def _row(self, ticket_id: str, user_id: str | None) -> SupportTicketRow:
        statement = select(SupportTicketRow).where(SupportTicketRow.ticket_id == ticket_id)
        if user_id is not None:
            statement = statement.where(SupportTicketRow.user_id == user_id)
        row = await self.db.scalar(statement.execution_options(populate_existing=True))
        if row is None:
            raise InvalidRequestError("申请不存在或不可访问。")
        return row

    async def get(self, ticket_id: str, user_id: str | None) -> SupportTicket:
        """None is reserved for an already authenticated staff caller."""
        row = await self._row(ticket_id, user_id)
        outcome = await self.db.get(SupportOutcomeRow, ticket_id)
        events = list(
            await self.db.scalars(
                select(SupportTicketEventRow)
                .where(SupportTicketEventRow.ticket_id == ticket_id)
                .order_by(SupportTicketEventRow.version)
            )
        )
        try:
            return SupportTicket(
                ticket_id=row.ticket_id,
                order_id=row.order_id,
                user_id=row.user_id,
                description=row.description,
                desired_resolution=cast(DesiredResolution, row.desired_resolution),
                diagnostic_snapshot=TroubleshootingTask.model_validate_json(row.diagnostic_json)
                if row.diagnostic_json
                else None,
                status=TicketStatus(row.status),
                version=row.version,
                created_at=row.created_at,
                updated_at=row.updated_at,
                events=[
                    TicketEvent(
                        version=e.version,
                        actor_type=cast(Literal["customer", "staff"], e.actor_type),
                        actor_id=e.actor_id,
                        from_status=e.from_status,
                        to_status=e.to_status,
                        comment=e.comment,
                        created_at=e.created_at,
                    )
                    for e in events
                ],
                outcome=SupportOutcome.model_validate(
                    {key: getattr(outcome, key) for key in SupportOutcome.model_fields}
                )
                if outcome
                else None,
            )
        except ValidationError as exc:
            raise DatabaseError("invalid stored support ticket") from exc

    async def list(self, user_id: str | None, *, limit: int = 50) -> list[SupportTicket]:
        statement = select(SupportTicketRow.ticket_id)
        if user_id is not None:
            statement = statement.where(SupportTicketRow.user_id == user_id)
        ids = list(
            await self.db.scalars(
                statement.order_by(
                    SupportTicketRow.updated_at.desc(), SupportTicketRow.ticket_id
                ).limit(limit)
            )
        )
        return [await self.get(ticket_id, user_id) for ticket_id in ids]

    def _event(
        self,
        row: SupportTicketRow,
        actor_type: str,
        actor_id: str,
        before: str | None,
        comment: str,
        trace_id: str,
    ) -> None:
        self.db.add(
            SupportTicketEventRow(
                ticket_id=row.ticket_id,
                version=row.version,
                actor_type=actor_type,
                actor_id=actor_id,
                from_status=before,
                to_status=row.status,
                comment=comment,
                trace_id=trace_id,
            )
        )

    async def create(
        self,
        payload: CreateSupportInput,
        session_id: str,
        user_id: str,
        confirmation_id: str,
        trace_id: str,
    ) -> SupportTicket:
        """Submit a reviewed draft once, including across distinct confirmations."""
        confirmation = await self.db.scalar(
            select(PendingActionRow)
            .where(PendingActionRow.action_id == confirmation_id)
            .execution_options(populate_existing=True)
        )
        if (
            confirmation is None
            or confirmation.status != "executing"
            or confirmation.session_id != session_id
            or confirmation.user_id != user_id
        ):
            raise InvalidRequestError("申请需要本人在原会话确认。")
        proposal = ActionProposal.model_validate_json(confirmation.proposal_json)
        if (
            proposal.tool_name != "create_support_ticket"
            or proposal.arguments != payload.model_dump()
        ):
            raise InvalidRequestError("确认提案与本次申请不符。")
        snapshot = await self.draft(session_id, user_id)
        draft = snapshot.draft
        if draft is None or draft.draft_id != payload.draft_id:
            raise support_conflict()
        existing = await self.db.scalar(
            select(SupportTicketRow).where(SupportTicketRow.draft_id == payload.draft_id)
        )
        if (
            existing is not None
            and existing.user_id == user_id
            and existing.draft_version == payload.draft_version
        ):
            return await self.get(existing.ticket_id, user_id)
        if (
            snapshot.version != payload.draft_version
            or draft.phase != "ready"
            or not draft.order_id
            or not draft.description
            or not draft.desired_resolution
        ):
            raise support_conflict()
        await self.check_order(draft.order_id, user_id)
        ticket_id = new_id("tkt_")[:20]
        submitted = draft.model_copy(
            update={"phase": "submitted", "submitted_ticket_id": ticket_id}
        )
        changed = await self.db.scalar(
            update(SupportDraftRow)
            .where(
                SupportDraftRow.session_id == session_id,
                SupportDraftRow.user_id == user_id,
                SupportDraftRow.version == payload.draft_version,
            )
            .values(
                version=payload.draft_version + 1,
                payload_json=submitted.model_dump_json(),
                updated_at=utcnow(),
            )
            .returning(SupportDraftRow.version)
        )
        if changed is None:
            existing = await self.db.scalar(
                select(SupportTicketRow).where(SupportTicketRow.draft_id == payload.draft_id)
            )
            if existing is not None and existing.draft_version == payload.draft_version:
                return await self.get(existing.ticket_id, user_id)
            raise support_conflict()
        row = SupportTicketRow(
            ticket_id=ticket_id,
            user_id=user_id,
            session_id=session_id,
            order_id=draft.order_id,
            draft_id=draft.draft_id,
            draft_version=payload.draft_version,
            confirmation_action_id=confirmation_id,
            description=draft.description,
            desired_resolution=draft.desired_resolution,
            diagnostic_json=draft.diagnostic_snapshot.model_dump_json()
            if draft.diagnostic_snapshot
            else None,
            status=TicketStatus.REQUESTED.value,
            version=1,
        )
        self.db.add(row)
        await self.db.flush()
        self._event(row, "customer", user_id, None, "用户确认提交故障售后申请。", trace_id)
        await self.db.flush()
        return await self.get(ticket_id, user_id)

    async def _change(
        self,
        row: SupportTicketRow,
        expected_version: int,
        target: str,
        actor_type: str,
        actor_id: str,
        comment: str,
        trace_id: str,
    ) -> SupportTicket:
        before = row.status
        changed = await self.db.scalar(
            update(SupportTicketRow)
            .where(
                SupportTicketRow.ticket_id == row.ticket_id,
                SupportTicketRow.version == expected_version,
                SupportTicketRow.status == before,
            )
            .values(status=target, version=expected_version + 1, updated_at=utcnow())
            .returning(SupportTicketRow.version)
        )
        if changed is None:
            raise support_conflict()
        row.status, row.version = target, expected_version + 1
        self._event(row, actor_type, actor_id, before, comment.strip(), trace_id)
        await self.db.flush()
        return await self.get(row.ticket_id, row.user_id)

    async def decide(
        self, ticket_id: str, command: StaffDecision, actor_id: str, trace_id: str
    ) -> SupportTicket:
        row = await self._row(ticket_id, None)
        if row.status != TicketStatus.REQUESTED.value:
            raise support_conflict()
        target = {
            "request_information": "needs_information",
            "approve": "approved",
            "reject": "rejected",
        }[command.decision]
        return await self._change(
            row, command.expected_version, target, "staff", actor_id, command.reason, trace_id
        )

    async def supplement(
        self, ticket_id: str, user_id: str, expected_version: int, content: str, trace_id: str
    ) -> SupportTicket:
        row = await self._row(ticket_id, user_id)
        if row.status != TicketStatus.NEEDS_INFORMATION.value:
            raise support_conflict()
        return await self._change(
            row, expected_version, "requested", "customer", user_id, content, trace_id
        )

    async def withdraw(
        self, ticket_id: str, user_id: str, expected_version: int, trace_id: str
    ) -> SupportTicket:
        row = await self._row(ticket_id, user_id)
        if row.status not in {"requested", "needs_information"}:
            raise support_conflict()
        return await self._change(
            row, expected_version, "cancelled", "customer", user_id, "用户撤回申请。", trace_id
        )

    async def start_processing(
        self, ticket_id: str, command: StartProcessing, actor_id: str, trace_id: str
    ) -> SupportTicket:
        """Only approved applications can enter actual staff processing."""
        row = await self._row(ticket_id, None)
        if row.status != "approved":
            raise support_conflict()
        return await self._change(
            row, command.expected_version, "processing", "staff", actor_id, command.note, trace_id
        )

    async def close(
        self, ticket_id: str, command: CloseTicket, actor_id: str, trace_id: str
    ) -> SupportTicket:
        """Atomically save one immutable result and close; never call a payment service."""
        row = await self._row(ticket_id, None)
        existing = await self.db.get(SupportOutcomeRow, ticket_id)
        if existing is not None:
            if (
                row.status == "closed"
                and existing.resolution == command.resolution
                and existing.summary == command.summary.strip()
                and existing.amount_cents == command.amount_cents
            ):
                return await self.get(ticket_id, None)
            raise support_conflict()
        if row.status != "processing" or row.version != command.expected_version:
            raise support_conflict()
        if command.resolution == "simulated_refund":
            order = await self.db.get(OrderRow, row.order_id)
            if (
                order is None
                or command.amount_cents is None
                or command.amount_cents > order.total_cents
            ):
                raise InvalidRequestError("模拟金额不能超过关联订单金额。")
        result = SupportOutcomeRow(
            ticket_id=ticket_id,
            reference_id=new_id("sim_" if command.resolution == "simulated_refund" else "result_")[
                :39
            ],
            resolution=command.resolution,
            summary=command.summary.strip(),
            amount_cents=command.amount_cents,
            simulated=command.resolution == "simulated_refund",
            actor_id=actor_id,
            trace_id=trace_id,
        )
        # Claim the version before inserting the unique result; losers roll back.
        await self._change(
            row,
            command.expected_version,
            "closed",
            "staff",
            actor_id,
            "模拟退款记录成功，已结单（无真实资金流转）。"
            if result.simulated
            else "人工记录处理结果并结单。",
            trace_id,
        )
        self.db.add(result)
        await self.db.flush()
        return await self.get(ticket_id, None)
