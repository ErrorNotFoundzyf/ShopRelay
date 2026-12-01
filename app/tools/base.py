"""Tool base classes and execution context."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from app.core.enums import ToolRisk
from app.core.exceptions import InvalidRequestError, ToolExecutionError
from app.schemas.agent import ToolResult


class ToolContext(BaseModel):
    """Per-call context passed to every tool.

    Attributes:
        user_id: Owner of the conversation; scopes data access.
        session_id: Conversation session the call belongs to.
        trace_id: Correlation id shared across the request.
        confirmed_action_id: Set once a human has confirmed a write action.
        idempotency_key: Deduplication key so a retried write runs once.
    """

    user_id: str
    session_id: str
    trace_id: str
    # 确认凭证表示服务端已经校验过用户授权；它不是模型可以自行编造的普通参数。
    confirmed_action_id: str | None = None
    # 幂等键用于识别客户端重试；授权与去重是两条独立的安全边界。
    idempotency_key: str | None = None
    user_query: str = ""
    use_saved_preferences: bool = False


class BaseTool(Protocol):
    """Structural contract every tool must satisfy."""

    name: str
    description: str
    risk: ToolRisk
    input_model: type[BaseModel]

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        """Run the tool against raw arguments and return a structured result."""
        ...


class Tool:
    """Base class for concrete tools.

    Subclasses declare ``name``, ``description``, ``risk`` and ``input_model``,
    then implement :meth:`execute`. The base class validates arguments and wraps
    unexpected failures into :class:`ToolExecutionError` so the graph can degrade
    gracefully instead of crashing the turn.
    """

    name: str
    description: str
    # 默认按只读处理；任何写工具都必须在具体类里显式升级风险等级。
    risk: ToolRisk = ToolRisk.READ
    input_model: type[BaseModel]

    # 用 Pydantic 校验参数。
    def parse(self, arguments: dict[str, Any]) -> BaseModel:
        """Validate raw arguments against ``input_model``.

        Raises:
            InvalidRequestError: If the arguments do not match the schema.
        """
        # 所有原始参数先经过 Pydantic 校验，工具内部不能假设字段齐全或类型正确。
        try:
            return self.input_model.model_validate(arguments)
        except ValidationError as exc:
            raise InvalidRequestError(f"invalid arguments for {self.name}: {exc}") from exc

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        """Validate, then execute, mapping unexpected errors to a tool failure."""
        # 统一入口保证参数校验不可绕过；调用方不应直接调用 execute。
        parsed = self.parse(arguments)
        try:
            return await self.execute(parsed, context)
        except InvalidRequestError:
            # 参数错误保留原类型，便于执行器判断是否尝试只读降级。
            raise
        except Exception as exc:
            # 未预期异常统一包装，避免单个工具失败拖垮整轮对话。
            raise ToolExecutionError(f"{self.name} failed") from exc

    async def execute(self, parsed: BaseModel, context: ToolContext) -> ToolResult:
        """Perform the tool's work. Subclasses must override this."""
        raise NotImplementedError

    def openai_schema(self) -> dict[str, Any]:
        """Return the OpenAI function-calling schema for this tool."""
        # 该 schema 只告诉模型“可以怎样调用”，不是权限边界；真正校验在 run 和执行器。
        schema = self.input_model.model_json_schema()
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }
