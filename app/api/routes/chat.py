"""Chat routes: single-shot JSON and SSE streaming."""

from fastapi import APIRouter, Depends, Request
from sse_starlette import JSONServerSentEvent
from sse_starlette.sse import EventSourceResponse

from app.api.dependencies import authenticated_chat_request, get_container
from app.core.exceptions import AppError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.container import AppContainer

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    payload: ChatRequest = Depends(authenticated_chat_request),
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Answer one turn and return the full JSON response."""
    # 首次请求和确认请求共用同一入口；区别只在 ChatRequest.confirm_action_id 是否有值。
    # HITL 的令牌校验发生在 ChatService/executor，不由路由层信任请求体自带的动作内容。
    return await container.chat_service.chat(payload, trace_id=request.state.trace_id)


@router.post("/chat/stream")
async def chat_stream(
    request: Request,
    payload: ChatRequest = Depends(authenticated_chat_request),
    container: AppContainer = Depends(get_container),
) -> EventSourceResponse:
    """Answer one turn as an SSE stream of node, token and answer events."""
    # 流式接口同样复用 ChatRequest 和 ChatService，确认语义与普通 JSON 接口一致。
    # 前端拿到的 answer 事件包含最终 pending_action 或执行结果，不是在路由层直接执行工具。

    async def events():
        try:
            async for item in container.chat_service.stream(
                payload, trace_id=request.state.trace_id
            ):
                yield JSONServerSentEvent(item)
        except AppError as exc:
            # Headers may already be sent; emit a typed error and never a stale answer.
            yield JSONServerSentEvent(
                {
                    "event": "error",
                    "message": exc.message,
                    "error_code": exc.error_code.value,
                    "trace_id": request.state.trace_id,
                }
            )

    return EventSourceResponse(events())
