"""Unified fault intake, human decisions and customer-visible ticket history."""

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.ids import new_id
from app.schemas.task import TroubleshootingTask

HEADPHONE_SKU = "SONY-WH-CH720N"
REQUEST_LABELS = {
    "return": "希望退货",
    "refund": "希望退款",
    "repair": "希望维修",
    "help": "请人工协助",
}


class TicketStatus(str, Enum):
    REQUESTED = "requested"
    NEEDS_INFORMATION = "needs_information"
    APPROVED = "approved"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    PROCESSING = "processing"
    CLOSED = "closed"


STATUS_LABELS = {
    "requested": "待审核",
    "needs_information": "待补充资料",
    "approved": "审核通过，待后续处理",
    "rejected": "审核未通过",
    "cancelled": "用户已撤回",
    "processing": "人工处理中",
    "closed": "已结单",
}
DesiredResolution = Literal["return", "refund", "repair", "help"]


class SupportDraft(BaseModel):
    """User-reported intake facts, persisted separately from diagnostic progress."""

    model_config = ConfigDict(extra="forbid")
    draft_id: str = Field(default_factory=lambda: new_id("draft_"), max_length=64)
    order_id: str | None = None
    description: str = Field(default="", max_length=1000)
    desired_resolution: DesiredResolution | None = None
    diagnostic_snapshot: TroubleshootingTask | None = None
    phase: Literal["collecting", "ready", "submitted", "cancelled"] = "collecting"
    awaiting_field: Literal["order_id", "description", "desired_resolution"] | None = None
    submitted_ticket_id: str | None = None
    evidence: list[str] = Field(default_factory=list, max_length=24)


class CreateSupportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft_id: str = Field(min_length=1, max_length=64)
    draft_version: int = Field(ge=1)


class TicketInformation(BaseModel):
    expected_version: int = Field(ge=1)
    content: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class TicketWithdrawal(BaseModel):
    expected_version: int = Field(ge=1)


class StaffDecision(BaseModel):
    expected_version: int = Field(ge=1)
    decision: Literal["request_information", "approve", "reject"]
    reason: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class TicketEvent(BaseModel):
    version: int
    actor_type: Literal["customer", "staff"]
    actor_id: str
    from_status: str | None
    to_status: str
    comment: str
    created_at: datetime


class StartProcessing(BaseModel):
    expected_version: int = Field(ge=1)
    note: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class CloseTicket(BaseModel):
    expected_version: int = Field(ge=1)
    resolution: Literal["assistance", "simulated_refund"]
    summary: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    amount_cents: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def validate_amount(self) -> "CloseTicket":
        if (self.resolution == "simulated_refund") != (self.amount_cents is not None):
            raise ValueError("only a simulated refund requires amount_cents")
        return self


class SupportOutcome(BaseModel):
    reference_id: str
    resolution: Literal["assistance", "simulated_refund"]
    summary: str
    amount_cents: int | None
    simulated: bool
    actor_id: str
    created_at: datetime


class SupportTicket(BaseModel):
    ticket_id: str
    order_id: str
    user_id: str
    product_model: str = "WH-CH720N"
    description: str
    desired_resolution: DesiredResolution
    diagnostic_snapshot: TroubleshootingTask | None = None
    status: TicketStatus
    version: int
    created_at: datetime
    updated_at: datetime
    events: list[TicketEvent] = Field(default_factory=list)
    outcome: SupportOutcome | None = None
