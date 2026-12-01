"""Bounded-label stage metrics and request-local traces without conversation text."""

import logging
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from prometheus_client import Counter, Histogram

logger = logging.getLogger(__name__)
OPERATIONS = Histogram(
    "cs_operation_seconds",
    "Stage duration including its children",
    ["stage", "status"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 15, 30, 60, 120),
)
MODEL_TOKENS = Counter("cs_model_stage_tokens_total", "Provider-reported tokens", ["stage", "kind"])
CURRENT_STAGE: ContextVar[str] = ContextVar("performance_stage", default="other")


@dataclass
class PerformanceTrace:
    """One request's numeric observations; never attach prompts or identity data."""

    events: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        result: dict[str, dict] = {}
        for event in self.events:
            item = result.setdefault(event["stage"], {"calls": 0, "elapsed_ms": 0.0, "errors": 0})
            item["calls"] += 1
            item["elapsed_ms"] += event["elapsed_ms"]
            item["errors"] += event["status"] != "ok"
        return result


_TRACE: ContextVar[PerformanceTrace | None] = ContextVar("performance_trace", default=None)


def record(stage: str, seconds: float, status: str = "ok") -> None:
    """Record a fixed application stage; callers must not use user-derived labels."""
    OPERATIONS.labels(stage, status).observe(seconds)
    trace = _TRACE.get()
    if trace is not None:
        trace.events.append({"stage": stage, "elapsed_ms": seconds * 1000, "status": status})


@contextmanager
def capture_performance():
    """Collect numeric timings in this context, inherited by its async child tasks."""
    trace = PerformanceTrace()
    token = _TRACE.set(trace)
    try:
        yield trace
    finally:
        _TRACE.reset(token)


@contextmanager
def stage(name: str):
    """Time one operation, recording failures and cancellation as well as success."""
    token = CURRENT_STAGE.set(name)
    started, status = time.perf_counter(), "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        record(name, time.perf_counter() - started, status)
        CURRENT_STAGE.reset(token)


def measured(name: str):
    """Wrap an async application stage without modifying its result or exceptions."""

    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            with stage(name):
                return await function(*args, **kwargs)

        return wrapped

    return decorate


def trace_request(function: Callable[..., Coroutine[Any, Any, Any]]):
    """Log one aggregate trace even when a JSON request fails."""

    @wraps(function)
    async def wrapped(*args, **kwargs):
        with capture_performance() as trace:
            try:
                return await function(*args, **kwargs)
            finally:
                logger.info(
                    "request_performance",
                    extra={"trace_id": kwargs.get("trace_id"), "stages": trace.summary()},
                )

    return wrapped


def trace_stream(function):
    """Close the inner stream before restoring its request-local metrics context."""

    @wraps(function)
    async def wrapped(*args, **kwargs) -> AsyncIterator[dict]:
        with capture_performance() as trace:
            stream = function(*args, **kwargs)
            try:
                async for event in stream:
                    yield event
            finally:
                await stream.aclose()
                logger.info(
                    "request_performance",
                    extra={"trace_id": kwargs.get("trace_id"), "stages": trace.summary()},
                )

    return wrapped
