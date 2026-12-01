"""Tool execution node with argument fallback and retries."""

from __future__ import annotations

import hashlib
import json
import time

from pydantic import ValidationError

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.exceptions import (
    AppError,
    InvalidRequestError,
    ToolExecutionError,
    ToolPermissionError,
)
from app.core.request_scope import get_db_session
from app.memory.context import contextual_query
from app.observability.metrics import TOOL_CALLS
from app.repositories.idempotency import IdempotencyRepository
from app.retrieval.evidence import visible_chunks
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.agent import PlanStep, ToolResult
from app.schemas.common import LatencyBreakdown
from app.schemas.retrieval import RetrievedChunk
from app.tools.base import Tool, ToolContext
from app.tools.permissions import WRITE_RISKS, assert_permitted
from app.tools.registry import ToolRegistry

# 只给读工具配置降级路径；写工具故意不在表中，避免失败后自动换成另一个副作用操作。
READ_FALLBACKS: dict[str, list[str]] = {
    "get_order": ["search_knowledge"],
    "get_order_items": ["get_order", "search_knowledge"],
    "track_shipment": ["get_order", "search_knowledge"],
    "get_product_detail": ["search_products", "search_knowledge"],
    "search_products": ["search_knowledge"],
    "recommend_products": ["search_products", "search_knowledge"],
    "get_coupon": ["search_knowledge"],
    "get_warranty": ["search_knowledge"],
    "get_refund_status": ["search_knowledge"],
    "check_inventory": ["search_products", "search_knowledge"],
    "mcp_store_hours": ["search_knowledge"],
    "mcp_warehouse_cutoff": ["search_knowledge"],
}


def _fingerprint(tool_name: str, arguments: dict) -> str:
    # 参数先稳定排序再哈希：同工具同参数得到同指纹，任何参数变化都会得到不同指纹。
    payload = json.dumps(
        {"tool": tool_name, "arguments": arguments}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def fallback_arguments(tool_name: str, step: PlanStep, query: str) -> dict:
    if tool_name == "search_knowledge":
        return {"query": query[:200]}
    if tool_name in {"search_products", "recommend_products"}:
        return {"query": (step.arguments.get("query") or query)[:80]}
    return dict(step.arguments)


async def execute_with_fallback(
    tool: Tool,
    step: PlanStep,
    context: ToolContext,
    registry: ToolRegistry,
    query: str,
) -> ToolResult:
    """Execution-layer fallback: a failed read tool tries the next mapped tool."""
    try:
        result = await tool.run(step.arguments, context)
        if result.success:
            return result
        raise ToolExecutionError(result.error or f"{tool.name} returned success=false")
    except ToolPermissionError:
        # 权限拒绝是安全边界，不能通过降级到其他工具来绕过。
        raise
    except (AppError, InvalidRequestError) as exc:
        last_error = str(exc)
        # 仅对映射表里的读工具逐个尝试；写工具没有可用的自动降级路径。
        for fallback_name in READ_FALLBACKS.get(tool.name, []):
            if fallback_name not in registry.names():
                continue
            fallback = registry.get(fallback_name)
            try:
                fb_result = await fallback.run(
                    fallback_arguments(fallback_name, step, query), context
                )
                if fb_result.success:
                    merged = {
                        **fb_result.output,
                        "fallback_from": tool.name,
                        "fallback_error": last_error,
                    }
                    # 成功的是后备工具，所以标签记在 fallback_name 上并标记 fallback。
                    TOOL_CALLS.labels(tool=fallback_name, status="fallback").inc()
                    return fb_result.model_copy(update={"output": merged})
            except (AppError, InvalidRequestError):
                continue
        raise


async def executor_node(
    state: AgentState,
    *,
    registry: ToolRegistry,
    settings: Settings,
    evaluator: SelfRAGLoop | None = None,
) -> dict:
    plan = state.get("plan")
    if plan is None:
        return {"tool_results": []}
    if state.get("pending_action") and not state.get("confirm_action_id"):
        # 有待确认动作但没有确认凭证：本轮不执行任何工具，等用户明确确认。
        return {"tool_results": []}

    started = time.perf_counter()
    results: list[ToolResult] = []
    # 授权凭证和幂等键都来自服务端校验后的 state，工具不直接解析原始 HTTP 请求。
    context = ToolContext(
        user_id=state["user_id"],
        session_id=state["session_id"],
        trace_id=state["trace_id"],
        confirmed_action_id=state.get("confirm_action_id"),
        idempotency_key=state.get("idempotency_key"),
        user_query=state["user_query"],
        use_saved_preferences=state["user_id"] in settings.chat_api_tokens,
    )
    # 使用当前请求绑定的数据库会话；put 只暂存记录，最终由 ChatService 统一提交。
    idempotency = IdempotencyRepository(get_db_session())
    calls = 0
    query = contextual_query(state)
    for step in plan.steps:
        # 双重预算：单轮工具调用上限，以及整个 agent 的累计步骤上限。
        if (
            calls >= settings.max_tool_calls
            or (state.get("step_count") or 0) >= settings.max_agent_steps
        ):
            break
        if not step.tool_name:
            continue
        tool = registry.get(step.tool_name)
        # confirmed 只能由服务端回填的 confirm_action_id 推导，模型输出无法直接置为 True。
        confirmed = bool(state.get("confirm_action_id"))
        # TOOL_CALLS 按状态分支分别累加；一次调用若命中降级，会先记后备工具的 fallback，
        # 再在调用方记原工具的 ok。标签只用稳定工具名和有限状态，不含参数。
        try:
            if tool.risk in WRITE_RISKS:
                # 写操作先做权限判断，再查幂等；未授权请求不应占用或覆盖幂等记录。
                assert_permitted(tool, confirmed=confirmed)
                action = state.get("confirmed_action")
                if (
                    action is None
                    or action.action_id != context.confirmed_action_id
                    or action.tool_name != tool.name
                    or _fingerprint(tool.name, action.arguments)
                    != _fingerprint(tool.name, step.arguments)
                ):
                    raise ToolPermissionError("工具或参数与已确认提案不符。")
                # 确认 ID 优先：同一次确认的重复提交应复用首次结果。
                idem_key = context.confirmed_action_id or context.idempotency_key
                if idem_key:
                    fp = _fingerprint(tool.name, step.arguments)
                    existing = await idempotency.get_if_matches(idem_key, fp)
                    if existing is not None:
                        # 同 key 且同指纹：这是重试，复制首次响应即可，不再产生业务副作用。
                        results.append(
                            ToolResult(
                                name=tool.name, success=True, output=existing, risk=tool.risk
                            )
                        )
                        # 命中幂等只复用结果、不产生新副作用，单独记为 idempotent。
                        TOOL_CALLS.labels(tool=tool.name, status="idempotent").inc()
                        calls += 1
                        continue
                    # 首次执行成功后才记录响应；失败不缓存，允许用户修正后重试。
                    async with get_db_session().begin_nested():
                        result = await tool.run(step.arguments, context)
                        if not result.success:
                            raise ToolExecutionError(
                                result.error or "write tool returned success=false"
                            )
                        await idempotency.put(idem_key, fp, result.output)
                    # 写工具首次执行成功。
                    TOOL_CALLS.labels(tool=tool.name, status="ok").inc()
                    results.append(result)
                    calls += 1
                    continue
                # 正常情况下不会走到这里：WRITE/DESTRUCTIVE 必须先有确认 ID，
                # 而确认 ID 已在上面优先作为幂等键使用。
            # 读工具进入降级链；写工具即使走到这里也没有写降级表可命中。
            result = await execute_with_fallback(tool, step, context, registry, query)
            # 原计划工具记为 ok；若实际来自后备工具，execute_with_fallback 已另记 fallback。
            TOOL_CALLS.labels(tool=tool.name, status="ok").inc()
            results.append(result)
        except ToolPermissionError as exc:
            # 权限拒绝只记录失败结果，不进入读工具降级链。
            # 权限拒绝不会被计入 fallback，避免用降级掩盖安全边界。
            TOOL_CALLS.labels(tool=tool.name, status="denied").inc()
            results.append(
                ToolResult(name=tool.name, success=False, error=str(exc), risk=tool.risk)
            )
        except AppError as exc:
            if exc.error_code.value == "IDEMPOTENCY_CONFLICT":
                # 同幂等键携带不同参数属于冲突，必须报错而不是覆盖第一次结果。
                TOOL_CALLS.labels(tool=tool.name, status="conflict").inc()
            else:
                # 其他工具异常统一记为 error；原始错误仍写入对应的 ToolResult。
                TOOL_CALLS.labels(tool=tool.name, status="error").inc()
            results.append(
                ToolResult(name=tool.name, success=False, error=str(exc), risk=tool.risk)
            )
        calls += 1
    latency = state.get("latency") or LatencyBreakdown()
    latency.tool_ms = (time.perf_counter() - started) * 1000
    evidence: dict[str, RetrievedChunk] = {}
    for result in results:
        if result.success and result.name == "search_knowledge":
            for item in result.output.get("chunks") or []:
                try:
                    chunk = RetrievedChunk.model_validate(item)
                except ValidationError:
                    # Old/minimal tool payloads remain data, never fabricated citations.
                    continue
                evidence.setdefault(chunk.chunk_id, chunk)
    # tool_results 整体替换；step_count 按实际尝试的工具调用数累加。
    output: dict = {
        "tool_results": results,
        "step_count": (state.get("step_count") or 0) + calls,
        "retrieved_chunks": list(evidence.values()),
        "latency": latency,
    }
    if (
        results
        and evaluator is not None
        and all(r.success and r.name == "search_knowledge" for r in results)
    ):
        assessment = await evaluator.assess(query, visible_chunks(list(evidence.values())))
        output["evidence_assessment"] = assessment
        output["retrieval_trace"] = {
            "stop_reason": assessment.status,
            "source": "knowledge_tool",
            "tool_calls": calls,
        }
    return output
