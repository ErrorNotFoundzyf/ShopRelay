"""Read authorized business history without copying source records into another SQL store."""

import json

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.time import utcnow
from app.repositories.models import (
    OrderItemRow,
    OrderRow,
    PresentedProductsRow,
    SessionRow,
    SupportOutcomeRow,
    SupportTicketEventRow,
    SupportTicketRow,
    TaskEventRow,
    UserDeviceReportRow,
    UserPreferenceRow,
)
from app.schemas.memory import (
    DeviceReport,
    EpisodeKind,
    MemoryEpisode,
    PreferenceChange,
    PresentedProduct,
)
from app.schemas.task import TroubleshootingTask

PRODUCTS = TypeAdapter(list[PresentedProduct])
EVENT_LIMIT = 60
STEP_LABELS = {
    "re_pair": "重新配对",
    "select_audio_output": "选择音频输出",
    "adjust_volume": "调整音量",
    "restart_device": "重启连接设备",
    "restart_headset": "重启耳机",
    "reset_headset": "重置耳机",
    "initialize_headset": "初始化耳机",
    "check_cable": "检查线缆",
    "select_call_device": "选择通话设备",
    "reduce_interference": "减少干扰",
    "prioritize_connection": "切换连接质量优先设置",
}


class MemoryRepository:
    """Session displays, profile slots and bounded cross-session projections."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def save_display(
        self, user_id: str, session_id: str, message_id: int, products: list[PresentedProduct]
    ) -> None:
        """Stage the exact list visible in the associated assistant reply."""
        self._db.add(
            PresentedProductsRow(
                message_id=message_id,
                session_id=session_id,
                user_id=user_id,
                products_json=PRODUCTS.dump_json(products).decode(),
            )
        )

    async def latest_display(self, user_id: str, session_id: str) -> list[PresentedProduct]:
        """Read the latest product list displayed in this owned conversation."""
        row = await self._db.scalar(
            select(PresentedProductsRow)
            .join(SessionRow, SessionRow.session_id == PresentedProductsRow.session_id)
            .where(
                PresentedProductsRow.session_id == session_id,
                PresentedProductsRow.user_id == user_id,
                SessionRow.user_id == user_id,
            )
            .order_by(PresentedProductsRow.message_id.desc())
            .limit(1)
        )
        return PRODUCTS.validate_json(row.products_json) if row else []

    def save_device_report(self, user_id: str, source_id: int, report: DeviceReport) -> None:
        """Stage a user statement with its originating message."""
        self._db.add(
            UserDeviceReportRow(user_id=user_id, source_message_id=source_id, **report.model_dump())
        )

    async def device_models(self, user_id: str, relation: str) -> list[str]:
        """Return latest effective self reports and, for purchases, active order items."""
        latest = (
            select(func.max(UserDeviceReportRow.source_message_id))
            .where(
                UserDeviceReportRow.user_id == user_id,
                UserDeviceReportRow.relation == relation,
            )
            .group_by(UserDeviceReportRow.model)
        )
        models = set(
            await self._db.scalars(
                select(UserDeviceReportRow.model).where(
                    UserDeviceReportRow.source_message_id.in_(latest),
                    UserDeviceReportRow.active.is_(True),
                )
            )
        )
        if relation == "purchased":
            from app.memory.preference import headphone_models

            names = await self._db.scalars(
                select(OrderItemRow.name)
                .join(OrderRow)
                .where(
                    OrderRow.user_id == user_id,
                    OrderRow.status.in_(("paid", "shipped", "delivered")),
                )
            )
            for name in names:
                models.update(headphone_models(name))
        return sorted(models)

    async def preference(self, user_id: str, field: str) -> str | None:
        """Retrieve just the requested profile slot."""
        row = await self._db.get(UserPreferenceRow, (user_id, field))
        return row.value if row else None

    async def change_preference(
        self, user_id: str, source_message_id: int, change: PreferenceChange
    ) -> None:
        """Stage an authorized slot write or deletion in the current transaction."""
        row = await self._db.get(UserPreferenceRow, (user_id, change.field))
        if change.value is None:
            if row:
                await self._db.delete(row)
        elif row:
            row.value = change.value
            row.source_message_id = source_message_id
            row.updated_at = utcnow()
        else:
            self._db.add(
                UserPreferenceRow(
                    user_id=user_id,
                    field=change.field,
                    value=change.value,
                    source_message_id=source_message_id,
                )
            )

    async def episodes(
        self, user_id: str, kind: EpisodeKind | None, object_id: str | None
    ) -> list[MemoryEpisode]:
        """Project compact, owner-checked events; exact identifiers never fall back."""
        events: list[MemoryEpisode] = []
        if kind in (None, "troubleshooting"):
            events.extend(await self._task_events(user_id, object_id))
        if kind in (None, "support"):
            events.extend(await self._support_events(user_id, object_id))
        if kind in (None, "products"):
            events.extend(await self._product_events(user_id, object_id))
        return sorted(events, key=lambda event: event.occurred_at, reverse=True)[:EVENT_LIMIT]

    async def _task_events(self, user_id: str, object_id: str | None) -> list[MemoryEpisode]:
        latest = (
            select(func.max(TaskEventRow.id))
            .join(SessionRow, SessionRow.session_id == TaskEventRow.session_id)
            .where(TaskEventRow.user_id == user_id, SessionRow.user_id == user_id)
            .group_by(TaskEventRow.session_id, TaskEventRow.task_id)
        )
        statement = select(TaskEventRow).where(TaskEventRow.id.in_(latest))
        if object_id:
            statement = statement.where(
                TaskEventRow.payload_json.contains(
                    json.dumps(object_id, ensure_ascii=False), autoescape=True
                )
            )
        rows = await self._db.scalars(statement.order_by(TaskEventRow.id.desc()).limit(EVENT_LIMIT))
        events = []
        for row in rows:
            try:
                task = TroubleshootingTask.model_validate_json(row.payload_json)
            except ValidationError:
                continue
            if not task.product_model or (object_id and task.product_model != object_id):
                continue
            for step in task.attempted_steps:
                events.append(
                    MemoryEpisode(
                        episode_id=f"task:{step.evidence.source_message_id or row.id}:{step.code}",
                        source_message_id=step.evidence.source_message_id,
                        kind="troubleshooting",
                        object_id=task.product_model,
                        group_id=row.task_id,
                        step_code=step.code,
                        device_os=task.device_os,
                        connection_type=task.connection_type,
                        symptom=task.symptom,
                        occurred_at=row.created_at,
                        text=(
                            f"{task.product_model}；系统：{task.device_os or '未记录'}；"
                            f"连接：{task.connection_type or '未记录'}；"
                            f"故障：{task.symptom or '未记录'}；"
                            f"用户确认已{STEP_LABELS[step.code]}；报告：{step.evidence.quote}"
                        ),
                    )
                )
        return events

    async def _support_events(self, user_id: str, object_id: str | None) -> list[MemoryEpisode]:
        statement = (
            select(SupportTicketEventRow, SupportTicketRow.order_id)
            .join(SupportTicketRow, SupportTicketRow.ticket_id == SupportTicketEventRow.ticket_id)
            .where(SupportTicketRow.user_id == user_id)
        )
        if object_id:
            statement = statement.where(
                (SupportTicketRow.ticket_id == object_id) | (SupportTicketRow.order_id == object_id)
            )
        rows = await self._db.execute(
            statement.order_by(SupportTicketEventRow.id.desc()).limit(EVENT_LIMIT)
        )
        events = [
            MemoryEpisode(
                episode_id=f"support:{row.id}",
                kind="support",
                object_id=row.ticket_id,
                order_id=order_id,
                event_type=(
                    "supplement"
                    if row.actor_type == "customer"
                    and row.from_status == "needs_information"
                    and row.to_status == "requested"
                    else row.to_status
                ),
                occurred_at=row.created_at,
                text=(
                    f"工单 {row.ticket_id}（订单 {order_id}）："
                    f"{row.from_status or '新建'} → {row.to_status}；{row.comment}"
                ),
            )
            for row, order_id in rows
        ]
        outcomes = (
            select(SupportOutcomeRow, SupportTicketRow.order_id)
            .join(SupportTicketRow, SupportTicketRow.ticket_id == SupportOutcomeRow.ticket_id)
            .where(SupportTicketRow.user_id == user_id)
        )
        if object_id:
            outcomes = outcomes.where(
                (SupportTicketRow.ticket_id == object_id) | (SupportTicketRow.order_id == object_id)
            )
        outcome_rows = await self._db.execute(
            outcomes.order_by(SupportOutcomeRow.created_at.desc()).limit(EVENT_LIMIT)
        )
        events.extend(
            MemoryEpisode(
                episode_id=f"outcome:{row.reference_id}",
                kind="support",
                object_id=row.ticket_id,
                order_id=order_id,
                occurred_at=row.created_at,
                text=f"工单 {row.ticket_id} 的历史处理结果：{row.summary}"
                + ("（模拟结果，不代表已退款）" if row.simulated else ""),
            )
            for row, order_id in outcome_rows
        )
        return events

    async def _product_events(self, user_id: str, object_id: str | None) -> list[MemoryEpisode]:
        statement = (
            select(PresentedProductsRow)
            .join(SessionRow, SessionRow.session_id == PresentedProductsRow.session_id)
            .where(PresentedProductsRow.user_id == user_id, SessionRow.user_id == user_id)
        )
        if object_id:
            statement = statement.where(
                PresentedProductsRow.products_json.contains(
                    json.dumps(object_id, ensure_ascii=False), autoescape=True
                )
            )
        rows = await self._db.scalars(
            statement.order_by(PresentedProductsRow.message_id.desc()).limit(EVENT_LIMIT)
        )
        events = []
        for row in rows:
            products = PRODUCTS.validate_json(row.products_json)
            if object_id and not any(product.sku == object_id for product in products):
                continue
            events.append(
                MemoryEpisode(
                    episode_id=f"products:{row.message_id}",
                    kind="products",
                    object_id=str(row.message_id),
                    occurred_at=row.created_at,
                    text="历史展示顺序：" + "；".join(f"{p.name}（{p.sku}）" for p in products),
                    products=products,
                )
            )
        return events
