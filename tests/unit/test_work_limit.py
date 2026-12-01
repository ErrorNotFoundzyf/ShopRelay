"""Resource bounds must survive overload, wait cancellation and unkillable threads."""

import asyncio
import threading

import pytest

from app.core.exceptions import LLMProviderError
from app.infra.work_limit import WorkLimiter
from app.observability.performance import capture_performance


def limiter(**overrides):
    return WorkLimiter(
        "test",
        **{
            "concurrency": 1,
            "max_queue": 1,
            "wait_seconds": 0.2,
            "timeout_seconds": 1,
            **overrides,
        },
    )


async def test_active_and_waiting_work_have_separate_bounds():
    limit = limiter()
    started, release = asyncio.Event(), asyncio.Event()

    async def work():
        started.set()
        await release.wait()
        return "ok"

    first = asyncio.create_task(limit.run(work))
    await started.wait()
    second = asyncio.create_task(limit.run(work))
    await asyncio.sleep(0)
    try:
        with pytest.raises(LLMProviderError, match="capacity exhausted"):
            await limit.run(work)
    finally:
        release.set()
        assert await asyncio.gather(first, second) == ["ok", "ok"]


async def test_queue_timeout_and_cancelled_waiter_do_not_leak_capacity():
    limit = limiter(wait_seconds=0.02)
    started, release = asyncio.Event(), asyncio.Event()

    async def work():
        started.set()
        await release.wait()

    first = asyncio.create_task(limit.run(work))
    await started.wait()
    try:
        with pytest.raises(LLMProviderError, match="queue timed out"):
            await limit.run(work)
        queued = asyncio.create_task(limit.run(work))
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        with pytest.raises(LLMProviderError, match="queue timed out"):
            await limit.run(work)
    finally:
        release.set()
        await first
    assert await limit.run(lambda: asyncio.sleep(0, result=3)) == 3


@pytest.mark.parametrize("timeout", [False, True])
async def test_blocking_work_keeps_its_permit_after_caller_leaves(timeout):
    limit = limiter(max_queue=0, timeout_seconds=0.03 if timeout else 1)
    started, ended = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def thread():
        loop.call_soon_threadsafe(started.set)
        try:
            release.wait(timeout=2)
            return 5
        finally:
            loop.call_soon_threadsafe(ended.set)

    caller = asyncio.create_task(limit.run(lambda: asyncio.to_thread(thread), blocking=True))
    await started.wait()
    try:
        if timeout:
            with pytest.raises(LLMProviderError, match="work timed out"):
                await caller
        else:
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        with pytest.raises(LLMProviderError, match="capacity exhausted"):
            await limit.run(lambda: asyncio.sleep(0))
    finally:
        release.set()
        await asyncio.wait_for(ended.wait(), 2)
        await asyncio.gather(*list(limit._running), return_exceptions=True)
    assert await limit.run(lambda: asyncio.sleep(0, result=6)) == 6


async def test_async_timeout_cancels_work_and_releases_capacity():
    limit = limiter(timeout_seconds=0.02)
    cleaned = asyncio.Event()

    async def work():
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    with capture_performance() as trace:
        with pytest.raises(LLMProviderError, match="work timed out"):
            await limit.run(work)
    assert cleaned.is_set()
    assert "test_deadline" in trace.summary()
    assert await limit.run(lambda: asyncio.sleep(0, result=True))


async def test_stream_slot_releases_on_early_close_and_timeout():
    limit = limiter(timeout_seconds=0.02)
    with pytest.raises(LLMProviderError, match="stream timed out"):
        async with limit.slot():
            await asyncio.Event().wait()
    async with limit.slot():
        pass


@pytest.mark.parametrize(
    "options", [{"concurrency": 0}, {"max_queue": -1}, {"wait_seconds": 0}, {"timeout_seconds": 0}]
)
def test_invalid_resource_settings_fail_early(options):
    with pytest.raises(ValueError):
        limiter(**options)
