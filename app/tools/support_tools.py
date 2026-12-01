"""Customer-only support tools; human approval is never an agent capability."""

from pydantic import BaseModel, Field

from app.core.enums import ToolRisk
from app.core.exceptions import InvalidRequestError
from app.core.request_scope import get_db_session
from app.repositories.support_repository import SupportRepository
from app.schemas.agent import ToolResult
from app.schemas.support import CreateSupportInput, TicketInformation, TicketWithdrawal
from app.tools.base import Tool, ToolContext


class EmptyInput(BaseModel):
    pass


class TicketQuery(BaseModel):
    ticket_id: str | None = Field(default=None, pattern=r"^tkt_[a-f0-9]{16}$")


class InformationInput(TicketInformation):
    ticket_id: str = Field(pattern=r"^tkt_[a-f0-9]{16}$")


class WithdrawalInput(TicketWithdrawal):
    ticket_id: str = Field(pattern=r"^tkt_[a-f0-9]{16}$")


class ListHeadphoneOrdersTool(Tool):
    name = "list_my_headphone_orders"
    description = "只读列出本人 WH-CH720N 订单供明确选择，不推断售后资格。"
    input_model = EmptyInput

    async def execute(self, parsed: BaseModel, context: ToolContext) -> ToolResult:
        return ToolResult(
            name=self.name,
            success=True,
            output={
                "orders": await SupportRepository(get_db_session()).headphone_orders(
                    context.user_id
                )
            },
        )


class GetSupportTicketsTool(Tool):
    name = "get_my_support_tickets"
    description = "只读查询本人故障售后申请和人工要求；无单号时列出本人申请。"
    input_model = TicketQuery

    async def execute(self, parsed: TicketQuery, context: ToolContext) -> ToolResult:
        repo = SupportRepository(get_db_session())
        rows = (
            [await repo.get(parsed.ticket_id, context.user_id)]
            if parsed.ticket_id
            else await repo.list(context.user_id)
        )
        return ToolResult(
            name=self.name,
            success=True,
            output={"tickets": [row.model_dump(mode="json") for row in rows]},
        )


class CreateSupportTicketTool(Tool):
    name = "create_support_ticket"
    description = "用户确认后提交服务端故障售后草稿，返回待审核工单，不批准资格或退款。"
    input_model = CreateSupportInput
    risk = ToolRisk.WRITE

    async def execute(self, parsed: CreateSupportInput, context: ToolContext) -> ToolResult:
        if not context.confirmed_action_id:
            raise InvalidRequestError("需要先确认申请摘要。")
        ticket = await SupportRepository(get_db_session()).create(
            parsed,
            context.session_id,
            context.user_id,
            context.confirmed_action_id,
            context.trace_id,
        )
        return ToolResult(
            name=self.name,
            success=True,
            output={"ticket": ticket.model_dump(mode="json")},
            risk=self.risk,
        )


class AddSupportInformationTool(Tool):
    name = "add_support_information"
    description = "确认后向本人待补充的申请追加资料，重新交由人工审核。"
    input_model = InformationInput
    risk = ToolRisk.WRITE

    async def execute(self, parsed: InformationInput, context: ToolContext) -> ToolResult:
        ticket = await SupportRepository(get_db_session()).supplement(
            parsed.ticket_id,
            context.user_id,
            parsed.expected_version,
            parsed.content,
            context.trace_id,
        )
        return ToolResult(
            name=self.name,
            success=True,
            output={"ticket": ticket.model_dump(mode="json")},
            risk=self.risk,
        )


class WithdrawSupportTicketTool(Tool):
    name = "withdraw_support_ticket"
    description = "确认后撤回本人审核决定前的申请，不撤销已完成的处理。"
    input_model = WithdrawalInput
    risk = ToolRisk.WRITE

    async def execute(self, parsed: WithdrawalInput, context: ToolContext) -> ToolResult:
        ticket = await SupportRepository(get_db_session()).withdraw(
            parsed.ticket_id, context.user_id, parsed.expected_version, context.trace_id
        )
        return ToolResult(
            name=self.name,
            success=True,
            output={"ticket": ticket.model_dump(mode="json")},
            risk=self.risk,
        )
