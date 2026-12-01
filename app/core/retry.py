"""Exponential backoff with full jitter.

Retry storms happen when many instances share the same delay schedule.
Full jitter (sleep = random(0, min(cap, base * 2^attempt))) spreads load.

Only retry transient failures: timeouts, 429, 502, 503, 504.
Never retry 400 / 401 / 403 — those will fail the same way again.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.core.exceptions import AppError, LLMProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_HTTP_STATUS = frozenset({400, 401, 402, 403, 404, 422})

# 可重试集合只列“原样重放仍可能成功”的状态码；确定性错误即使重试也不会改变结果。
# 具体供应商还可以通过不可重试集合提前处理确定性错误。


def is_retryable_status(status_code: int) -> bool:
    # 未知状态码默认不重试；这里不能把 401/403 等鉴权或权限错误混进来。
    return status_code in RETRYABLE_HTTP_STATUS


# 重试包装器：你把自己要执行的异步操作传进去，它负责在失败时判断是否重试、等待多久、什么时候放弃。
async def with_exponential_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.5,
    max_delay_seconds: float = 8.0,
    operation_name: str = "operation",
    trace_id: str | None = None,
) -> T:
    last_error: Exception | None = None
    # max_attempts 是总尝试次数，不是额外重试次数：3 表示首次调用加最多 2 次重试。
    for attempt in range(max_attempts):
        try:
            return await operation()
        except AppError as exc:
            last_error = exc
            # retryable 由异常类型/提供器决定；不可重试或已是最后一次时立即抛出。
            if not exc.retryable or attempt == max_attempts - 1:
                raise
            delay = _full_jitter_delay(attempt, base_delay_seconds, max_delay_seconds)
            # 日志只带 error_code，不带 exc.message。
            logger.warning(
                "retryable_failure",
                extra={
                    "operation": operation_name,
                    "attempt": attempt + 1,
                    "max_attempts": max_attempts,
                    "delay_seconds": round(delay, 3),
                    "error_code": exc.error_code.value,
                    "trace_id": trace_id,
                },
            )
            await asyncio.sleep(delay)
        except (TimeoutError, ConnectionError, OSError) as exc:
            # 没有被包装成 AppError 的底层网络异常也按瞬时故障处理；
            # 次数耗尽后统一转换为带 timeout 标记的 LLMProviderError。
            last_error = exc
            if attempt == max_attempts - 1:
                raise LLMProviderError(f"{operation_name} exhausted retries", timeout=True) from exc
            delay = _full_jitter_delay(attempt, base_delay_seconds, max_delay_seconds)
            logger.warning(
                "retryable_transport_failure",
                extra={
                    "operation": operation_name,
                    "attempt": attempt + 1,
                    "delay_seconds": round(delay, 3),
                    "trace_id": trace_id,
                },
            )
            await asyncio.sleep(delay)
    assert last_error is not None
    raise last_error


# 全抖动指数退避
def _full_jitter_delay(attempt: int, base: float, cap: float) -> float:
    # 第 attempt 次重试（从 0 计）的上界是 min(cap, base * 2^attempt)；
    # 再在 [0, ceiling] 内均匀取值，即 Full Jitter，避免多实例同时醒来。
    ceiling = min(cap, base * (2**attempt))
    return random.uniform(0.0, ceiling)
