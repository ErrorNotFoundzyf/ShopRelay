"""Chat request/response and action-proposal schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy, ToolRisk
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.schemas.retrieval import Citation
from app.schemas.task import TroubleshootingTask


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    name: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    # HTTP identity comes from the bearer credential (or fixed local demo user).
    # Kept for trusted in-process callers and compatibility; HTTP mismatches fail.
    user_id: str = Field(default="anonymous", min_length=1, max_length=64)
    stream: bool = False
    # 上一轮返回的 pending_action.action_id；服务端据此找回并校验待确认动作。
    confirm_action_id: str | None = Field(default=None, min_length=1, max_length=64)
    cancel_action_id: str | None = Field(default=None, min_length=1, max_length=64)
    # 客户端为重复提交提供的去重键；它只用于写工具幂等，不构成执行授权。
    idempotency_key: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_action_command(self) -> "ChatRequest":
        """Action commands identify one proposal in its existing conversation."""
        if self.confirm_action_id and self.cancel_action_id:
            raise ValueError("confirm_action_id and cancel_action_id are mutually exclusive")
        if (self.confirm_action_id or self.cancel_action_id) and not self.session_id:
            raise ValueError("action commands require session_id")
        return self


class ActionProposal(BaseModel):
    # 用户下一轮确认时回传的令牌；服务端只把它当索引，不直接信任客户端带来的动作内容。
    action_id: str
    # tool_name 和 arguments 是提案的服务端事实来源，确认后执行器按这份内容执行。
    tool_name: str
    arguments: dict[str, Any]
    # risk 决定是否必须走人工确认；WRITE/DESTRUCTIVE 默认拒绝执行。
    risk: ToolRisk
    # 展示给用户的确认文案，必须说明影响且不能泄露敏感内部字段。
    summary: str
    expires_at: datetime | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    trace_id: str
    task: TroubleshootingTask | None = None
    intent: IntentLabel | None = None
    complexity: QueryComplexity | None = None
    strategy: RetrievalStrategy | None = None
    citations: list[Citation] = Field(default_factory=list)
    # 非空表示本轮只是提案，客户端应展示确认 UI，并在下一轮带回其 action_id。
    pending_action: ActionProposal | None = None
    refused: bool = False
    error_code: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
