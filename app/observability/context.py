"""Request-scoped context variables for logs and traces."""

from contextvars import Token

from app.observability.logging import request_id_var, trace_id_var


def bind_request_context(*, trace_id: str, request_id: str) -> tuple[Token, Token]:
    # 返回 Token 而不是直接存值：reset 时可以精确恢复上一层上下文。
    return trace_id_var.set(trace_id), request_id_var.set(request_id)


def reset_request_context(tokens: tuple[Token, Token]) -> None:
    # 必须在请求结束时 reset，否则长生命周期协程可能继承上一个请求的 ID。
    trace_id_var.reset(tokens[0])
    request_id_var.reset(tokens[1])
