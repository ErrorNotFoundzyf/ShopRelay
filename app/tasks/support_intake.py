"""Bounded natural-language intake; model suggestions cannot approve an application."""

import re
from typing import cast

from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.ids import new_id
from app.core.request_scope import get_db_session
from app.repositories.confirmation_repository import ConfirmationRepository
from app.repositories.support_repository import SupportRepository
from app.schemas.chat import ActionProposal
from app.schemas.support import (
    REQUEST_LABELS,
    STATUS_LABELS,
    DesiredResolution,
    SupportDraft,
    SupportTicket,
)
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry

_ORDER = re.compile(r"\bORD\d+\b", re.I)
_TICKET = re.compile(r"\btkt_[a-f0-9]{16}\b", re.I)
_START = re.compile(r"(?:申请|我要|帮我|提交).{0,6}(?:售后|退货|退款|维修)|转人工|人工客服")
_QUESTION = re.compile(r"怎么|如何|能不能|是否|可以吗|[？?]")
_AUTHORIZATION_STATUS = re.compile(
    r"(?:(?:刚才|之前|这次|本次)\s*)?我\s*(?:有没有|是否|已经|有)?\s*(?:授权|确认)"
    r"(?:过|了)?\s*(?:提交|发起)?\s*(?:\s*WH[-\s]?CH720N\s*的?)?\s*"
    r"(?:故障)?售后(?:申请|工单)(?:过|了)?(?:吗|没有)?[？?。\s]*$",
    re.I,
)
_FAULT = re.compile(r"故障|坏了|有问题|无法|不能|没声音|无声|麦克风|断连|跳音|连不上")
_SOCIAL = re.compile(r"(?:你好|谢谢|好的|收到)[。！!\s]*$")
_READ_TARGET = re.compile(
    r"^\s*我的(?:售后)?(?:申请|工单)\s*$"
    r"|(?:我的(?:售后)?申请|售后(?:申请|工单)?|工单|(?:退款|退货|维修)申请)"
    r"(?:的)?(?:处理|审核)?(?:进度|状态|结果)"
    r"|(?:查询|查看|查一下|查查|看看)(?:一下)?(?:我的|本人)?"
    r"(?:售后(?:申请|工单)?|工单|(?:退款|退货|维修)?申请)"
    r"(?:的)?(?:进度|状态|结果|记录|$)"
    r"|(?:退款|退钱).{0,6}(?:到账|成功|进度|结果)|退款了吗"
)
_DESIRES = (
    ("return", "退货"),
    ("refund", "退款"),
    ("repair", "维修"),
    ("help", "人工协助|人工帮助|不确定"),
)


def ticket_text(ticket: SupportTicket) -> str:
    """Render only persisted facts; an approval is not a payment acknowledgement."""
    text = (
        f"申请 {ticket.ticket_id}（订单 {ticket.order_id}）：{STATUS_LABELS[ticket.status.value]}。"
    )
    if ticket.events:
        text += f"\n最新记录：{ticket.events[-1].comment}"
    if ticket.status.value == "needs_information":
        text += f"\n可回复：补充 {ticket.ticket_id}：你的补充内容。"
    if ticket.status.value == "approved":
        text += "\n人工批准表示进入后续处理，不代表已退款、已维修或已完成物流。"
    if ticket.outcome:
        text += f"\n人工处理结果：{ticket.outcome.summary}"
        if ticket.outcome.simulated:
            text += f"\n【模拟退款】记录 {ticket.outcome.reference_id}，金额 {ticket.outcome.amount_cents} 分；仅为模拟成功，无真实资金流转或实际到账。"
        else:
            text += "\n已由工作人员记录处理结果并结单；系统未执行支付或物流。"
    return text


def _proposal(registry: ToolRegistry, name: str, arguments: dict, summary: str) -> ActionProposal:
    tool = registry.get(name)
    tool.parse(arguments)
    return ActionProposal(
        action_id=new_id("act_"),
        tool_name=name,
        arguments=arguments,
        risk=tool.risk,
        summary=summary,
    )


def _positive_clauses(query: str) -> list[str]:
    return [
        clause
        for clause in re.split(r"[，,。！？!?；;\n]|而是|而非", query)
        if not re.match(
            r"\s*(?:我(?:现在|这次)?\s*)?(?:不是|并非|不要|不用|不想|不需要|无需|不查|不看)",
            clause,
        )
    ]


def _reads_support_record(query: str) -> bool:
    """Require a positive, clause-local request about a support record.

    Unclear or general policy questions continue through the normal RAG path.
    Negating one clause does not cancel an explicit lookup in another clause.
    """
    for clause in _positive_clauses(query):
        if _TICKET.search(clause) and re.search(r"查询|查看|进度|状态|结果", clause):
            return True
        if re.search(r"多久|时限|一般|通常|政策|规则", clause):
            continue
        if _READ_TARGET.search(clause):
            return True
    return False


def _collects_draft(query: str, current: SupportDraft | None) -> bool:
    active = current is not None and current.phase in {"collecting", "ready"}
    positive = _positive_clauses(query)
    wants_start = any(_START.search(clause) for clause in positive)
    if (
        _START.search(query)
        and not wants_start
        and not (active and any(re.search(r"改为|改成|希望|诉求", clause) for clause in positive))
    ):
        # A negated application is not a new request or a draft update,
        # even when the user wrote a statement without a question mark.
        return False
    if _SOCIAL.fullmatch(query) or _QUESTION.search(query):
        return False
    if re.search(r"不想申请|不申请|不要申请|不用申请|不需要售后", query):
        return False
    if re.search(r"吗|能否|可否|如果|假如", query) and re.search(
        r"售后|申请|退款|退货|维修", query
    ):
        # Rule questions need policy evidence, not an intake reply asking for an order.
        return False
    if not wants_start and not (
        active
        and current is not None
        and (
            query in {"提交申请", "继续申请"}
            or _ORDER.search(query)
            or _FAULT.search(query)
            or re.search(r"希望|诉求|改为|改成|描述|退货|退款|维修|人工协助|人工帮助|不确定", query)
            or (
                current.awaiting_field == "description"
                and not re.search(r"优惠|发票|物流|配送|推荐|价格|运费|规则|保修|库存", query)
            )
        )
    ):
        return False
    return True


def needs_support_workflow(state: AgentState) -> bool:
    """Check applicability before routing without reading or changing business data."""
    query = state["user_query"].strip()
    draft = state.get("support_draft")
    return bool(
        _AUTHORIZATION_STATUS.fullmatch(query)
        or _reads_support_record(query)
        or state.get("memory_ticket_id")
        or ("撤回" in query and (_TICKET.search(query) or "申请" in query))
        or re.match(r"补充\b|补充资料|补充信息|补充\s+tkt_", query)
        or (draft and query in {"先不申请了", "取消申请草稿", "取消售后申请"})
        or _collects_draft(query, draft)
    )


async def support_intake_node(state: AgentState, *, registry: ToolRegistry, enabled: bool) -> dict:
    """Collect explicit reports, clarify order choice and prepare one reviewable proposal."""
    if not enabled or state.get("confirmed_action"):
        return {}
    query = state["user_query"].strip()
    if _AUTHORIZATION_STATUS.fullmatch(query):
        status = await ConfirmationRepository(get_db_session()).latest_support_submission_status(
            state["session_id"], state["user_id"]
        )
        messages = {
            "completed": "系统记录显示：本会话最近一次售后申请已确认提交，提交不代表审核通过。",
            "pending": "本会话有一项售后申请待确认，系统未记录这项操作已确认提交。",
            "expired": "本会话最近一次待确认售后申请已过期，未通过该操作提交。",
            "cancelled": "本会话最近一次待确认售后操作已取消，未通过该操作提交。",
            "executing": "本会话最近一次售后操作尚未看到已提交结果，请查询申请状态。",
        }
        return {
            "support_handled": True,
            "strategy": RetrievalStrategy.AGENT,
            "support_reply": messages.get(
                status or "",
                "在本会话中，系统没有查到售后申请的有效确认记录。咨询流程不等于授权提交。",
            ),
        }
    current = state.get("support_draft")
    active = current is not None and current.phase in {"collecting", "ready"}
    ids = list(dict.fromkeys(value.lower() for value in _TICKET.findall(query)))
    is_read = _reads_support_record(query)
    if memory_ticket := state.get("memory_ticket_id"):
        if not re.search(r"撤回|申请退款|申请退货|提交|^补充", query):
            ids = [memory_ticket]
            is_read = True
    command = (
        "withdraw"
        if "撤回" in query and (ids or "申请" in query)
        else "information"
        if re.match(r"补充\b|补充资料|补充信息", query) or re.match(r"补充\s+tkt_", query)
        else None
    )
    base = {"support_handled": True, "strategy": RetrievalStrategy.AGENT}
    if state.get("memory_summary_failed") and (command or active or _START.search(query)):
        if not (is_read and not command):
            return {
                **base,
                "support_reply": "较早历史暂时无法核对。请在新会话明确提供订单和售后请求。",
            }
    context = ToolContext(
        user_id=state["user_id"], session_id=state["session_id"], trace_id=state["trace_id"]
    )
    repo = SupportRepository(get_db_session())
    if is_read or command:
        if len(ids) > 1:
            return {**base, "support_reply": "请一次选择一个申请编号。"}
        result = await registry.get("get_my_support_tickets").run(
            {"ticket_id": ids[0] if ids else None}, context
        )
        tickets = [SupportTicket.model_validate(row) for row in result.output["tickets"]]
        if not command:
            return {
                **base,
                "tool_results": [result],
                "support_reply": "\n\n".join(ticket_text(t) for t in tickets)
                or "本人暂时没有故障售后申请。",
            }
        if len(tickets) != 1 or not ids:
            return {
                **base,
                "support_reply": "请明确提供一个申请编号。\n"
                + "\n".join(ticket_text(t) for t in tickets),
            }
        ticket = tickets[0]
        args = {"ticket_id": ticket.ticket_id, "expected_version": ticket.version}
        if command == "withdraw":
            if ticket.status.value not in {"requested", "needs_information"}:
                return {
                    **base,
                    "support_reply": "该申请已作出审核决定，不能通过撤回申请撤销后续业务。",
                }
            action = _proposal(
                registry, "withdraw_support_ticket", args, f"确认后将撤回申请 {ticket.ticket_id}。"
            )
        else:
            content = (
                query.split("：", 1)[-1]
                if "：" in query
                else query.split(":", 1)[-1]
                if ":" in query
                else ""
            )
            if ticket.status.value != "needs_information":
                return {
                    **base,
                    "support_reply": "当前申请不处于待补充资料状态，请先查看人工处理记录。",
                }
            if not content.strip():
                return {**base, "support_reply": f"请使用：补充 {ticket.ticket_id}：你的补充内容。"}
            action = _proposal(
                registry,
                "add_support_information",
                {**args, "content": content.strip()[:1000]},
                f"确认后向申请 {ticket.ticket_id} 补充：{content.strip()[:1000]}。补充后重新进入待审核。",
            )
        return {**base, "pending_action": action, "support_reply": action.summary}
    if active and current is not None and query in {"先不申请了", "取消申请草稿", "取消售后申请"}:
        draft = current.model_copy(update={"phase": "cancelled"})
        return {
            **base,
            "support_draft": draft,
            "support_draft_changed": True,
            "support_reply": "已停止本次申请草稿收集，尚未创建工单。",
        }
    if not _collects_draft(query, current):
        return {}
    draft = (
        current.model_copy(deep=True)
        if active and current is not None
        else SupportDraft(diagnostic_snapshot=state.get("task"))
    )
    latest_task = state.get("task")
    if latest_task is not None and latest_task.product_model == "WH-CH720N":
        if (
            draft.diagnostic_snapshot is None
            or latest_task.task_id == draft.diagnostic_snapshot.task_id
        ):
            draft.diagnostic_snapshot = latest_task.model_copy(deep=True)
    elif draft.diagnostic_snapshot and draft.diagnostic_snapshot.product_model != "WH-CH720N":
        draft.diagnostic_snapshot = None
    orders = list(dict.fromkeys(value.upper() for value in _ORDER.findall(query)))
    if len(orders) > 1:
        return {**base, "support_reply": "检测到多个订单号，请明确本次申请针对哪一个订单。"}
    if orders:
        await repo.check_order(orders[0], state["user_id"])
        draft.order_id = orders[0]
    desires = set()
    for value, pattern in _DESIRES:
        if any(
            not re.search(r"不想|不要|不需要", query[max(0, match.start() - 4) : match.start()])
            for match in re.finditer(pattern, query)
        ):
            desires.add(value)
    if len(desires) > 1:
        return {
            **base,
            "support_reply": "请明确选择一种当前诉求：希望退货、希望退款、希望维修，或请人工协助。这里只记录诉求，不承诺办理结果。",
        }
    if desires:
        draft.desired_resolution = cast(DesiredResolution, next(iter(desires)))
    if description_match := re.search(r"(?:故障)?描述(?:改为|改成|是|为|：|:)\s*(.+)", query):
        draft.description = description_match.group(1)[:1000]
    elif _FAULT.search(query) or (
        active
        and current is not None
        and current.awaiting_field == "description"
        and not orders
        and not desires
    ):
        draft.description = query[:1000]
    elif (
        not draft.description
        and draft.diagnostic_snapshot
        and draft.diagnostic_snapshot.evidence.get("symptom")
    ):
        draft.description = draft.diagnostic_snapshot.evidence["symptom"].quote
    draft.awaiting_field = (
        "order_id"
        if not draft.order_id
        else "description"
        if not draft.description
        else "desired_resolution"
        if not draft.desired_resolution
        else None
    )
    draft.phase = "collecting" if draft.awaiting_field else "ready"
    if not draft.evidence or draft.evidence[-1] != query:
        draft.evidence = [*draft.evidence[-23:], query[:1000]]
    changed = current is None or current.model_dump() != draft.model_dump()
    base.update(support_draft=draft, support_draft_changed=changed)
    if draft.awaiting_field == "order_id":
        result = await registry.get("list_my_headphone_orders").run({}, context)
        options = "、".join(row["order_id"] for row in result.output["orders"])
        reply = (
            f"请选择本次故障对应的本人订单号。可选 WH-CH720N 订单：{options}。"
            if options
            else "暂未查到本人的 WH-CH720N 订单，无法自动受理。请先核对购买账号或联系人工核实。"
        )
        return {**base, "tool_results": [result], "support_reply": reply}
    if draft.awaiting_field:
        return {
            **base,
            "support_reply": "请描述当前故障现象。无需先完成全部排障。"
            if draft.awaiting_field == "description"
            else "请说明当前诉求：希望退货、希望退款、希望维修，或请人工协助。这里只记录诉求，结果由人工审核。",
        }
    version = state.get("support_draft_version", 0) + int(changed)
    steps = (
        "；".join(s.evidence.quote for s in draft.diagnostic_snapshot.attempted_steps)
        if draft.diagnostic_snapshot
        else "未提供"
    )
    request_label = REQUEST_LABELS[draft.desired_resolution or "help"]
    summary = f"请核对故障售后申请：\n订单：{draft.order_id}\n型号：WH-CH720N\n故障：{draft.description}\n诉求：{request_label}\n用户已报告的排障步骤：{steps or '未提供'}\n确认后提交人工审核，不代表已批准、已退款或已维修。"
    action = _proposal(
        registry,
        "create_support_ticket",
        {"draft_id": draft.draft_id, "draft_version": version},
        summary,
    )
    return {**base, "pending_action": action, "support_reply": summary}
