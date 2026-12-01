"""Per-instance async admission control; blocking work retains capacity after cancellation."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TypeVar

from app.core.exceptions import LLMProviderError
from app.observability.performance import record

T = TypeVar("T")


class WorkLimiter:
    """Bound active work, waiting callers and wait/execution durations per process.

    A synchronous thread cannot be killed by asyncio. For blocking work, its
    worker owns the permit until it actually finishes, even if the caller leaves.
    """

    def __init__(
        self,
        name: str,
        *,
        concurrency: int,
        max_queue: int,
        wait_seconds: float,
        timeout_seconds: float,
    ) -> None:
        if concurrency < 1 or max_queue < 0 or min(wait_seconds, timeout_seconds) <= 0:
            raise ValueError("invalid resource limits")
        self.name = name
        self._semaphore = asyncio.Semaphore(concurrency)
        self._waiting = 0
        self._max_queue = max_queue
        self._wait_seconds, self._timeout_seconds = wait_seconds, timeout_seconds
        self._running: set[asyncio.Task] = set()

    async def _acquire(self) -> None:
        started = time.perf_counter()
        if not self._semaphore.locked():
            await self._semaphore.acquire()
        else:
            if self._waiting >= self._max_queue:
                record(f"{self.name}_queue", 0, "rejected")
                raise LLMProviderError(f"{self.name} capacity exhausted", retryable=False)
            self._waiting += 1
            try:
                await asyncio.wait_for(self._semaphore.acquire(), self._wait_seconds)
            except TimeoutError as exc:
                record(f"{self.name}_queue", time.perf_counter() - started, "timeout")
                raise LLMProviderError(
                    f"{self.name} queue timed out", timeout=True, retryable=False
                ) from exc
            finally:
                self._waiting -= 1
        record(f"{self.name}_queue", time.perf_counter() - started)

    @asynccontextmanager
    async def slot(self):
        """Hold capacity and an execution deadline over an async streaming operation."""
        await self._acquire()
        started, status = time.perf_counter(), "ok"
        try:
            async with asyncio.timeout(self._timeout_seconds):
                yield
        except TimeoutError as exc:
            status = "timeout"
            raise LLMProviderError(
                f"{self.name} stream timed out", timeout=True, retryable=False
            ) from exc
        except BaseException:
            status = "error"
            raise
        finally:
            record(f"{self.name}_work", time.perf_counter() - started, status)
            self._semaphore.release()

    async def run(self, operation: Callable[[], Awaitable[T]], *, blocking: bool = False) -> T:
        """Admit work or fail explicitly; cancellation never frees a busy thread slot.

        Args:
            operation: Factory invoked only after admission.
            blocking: Keep its worker alive after caller cancellation/timeout.

        Returns:
            The original operation result.

        Raises:
            LLMProviderError: If queue capacity or wait/execution budget is exhausted.
        """
        await self._acquire()

        async def execute():
            begun, status = time.perf_counter(), "ok"
            try:
                return await operation()
            except BaseException:
                status = "error"
                raise
            finally:
                record(f"{self.name}_work", time.perf_counter() - begun, status)

        worker = asyncio.create_task(execute())
        self._running.add(worker)

        def finish(task):
            self._running.discard(task)
            self._semaphore.release()
            if not task.cancelled():
                task.exception()  # Retrieve orphaned thread failures, without logging private inputs.

        worker.add_done_callback(finish)
        try:
            return await asyncio.wait_for(asyncio.shield(worker), self._timeout_seconds)
        except BaseException as exc:
            if not blocking:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            if isinstance(exc, TimeoutError):
                record(f"{self.name}_deadline", self._timeout_seconds, "timeout")
                raise LLMProviderError(
                    f"{self.name} work timed out", timeout=True, retryable=False
                ) from exc
            raise
