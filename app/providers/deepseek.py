"""DeepSeek chat-completion provider."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator

import httpx

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.core.retry import (
    NON_RETRYABLE_HTTP_STATUS,
    is_retryable_status,
    with_exponential_backoff,
)
from app.infra.work_limit import WorkLimiter
from app.memory.request_budget import enforce_request_budget
from app.observability.performance import CURRENT_STAGE, MODEL_TOKENS
from app.providers.base import LLMResponse
from app.schemas.common import TokenUsage

logger = logging.getLogger(__name__)


class DeepSeekProvider:
    """OpenAI-compatible DeepSeek chat completions client.

    Timeouts are split so a hung connect does not block a worker forever.
    Definitive request, authorization and billing failures are not retried.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._limit = WorkLimiter(
            "llm",
            concurrency=settings.llm_max_concurrency,
            max_queue=settings.resource_max_queue,
            wait_seconds=settings.resource_queue_timeout_seconds,
            timeout_seconds=settings.resource_work_timeout_seconds,
        )
        # 四个超时分别约束连接、响应读取、请求写入和连接池等待；任何一个都不应无限等待。
        # read 使用配置值，默认 30 秒；其余三项保持较短，避免异常连接长期占用资源。
        self._client = client or httpx.AsyncClient(
            base_url=settings.deepseek_base_url.rstrip("/"),
            limits=httpx.Limits(
                max_connections=settings.llm_max_concurrency,
                max_keepalive_connections=settings.llm_max_concurrency,
            ),
            timeout=httpx.Timeout(
                connect=3.0,
                read=settings.llm_timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def ping(self) -> bool:
        """Do not call chat completions here — readiness must stay cheap."""
        return bool(self._settings.deepseek_api_key.get_secret_value())

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        api_key = self._settings.deepseek_api_key.get_secret_value()
        if not api_key:
            raise LLMProviderError("DeepSeek API key is not configured")

        payload: dict[str, object] = {
            "model": self._settings.deepseek_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        enforce_request_budget(payload, budget=self._settings.token_budget)

        # 同一个 payload 会在每次重试时复用，保证重试发送的是同一条请求。
        async def _call() -> LLMResponse:
            try:
                response = await self._client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                raise LLMProviderError("DeepSeek request timed out", timeout=True) from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError("DeepSeek transport error") from exc

            if response.status_code in NON_RETRYABLE_HTTP_STATUS:
                raise LLMProviderError(
                    f"DeepSeek HTTP {response.status_code}",
                    retryable=False,
                )
            if response.status_code == 429:
                # 429 单独映射为限流错误，但 LLMProviderError 默认仍可重试。
                raise LLMProviderError("DeepSeek rate limited", rate_limited=True)
            # 408/429/500/502/503/504 到这里仍会被标记为可重试。
            if is_retryable_status(response.status_code):
                raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
            if response.status_code >= 400:
                raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")

            body = response.json()
            try:
                content = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMProviderError("DeepSeek response missing choices") from exc
            usage_raw = body.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                total_tokens=int(usage_raw.get("total_tokens") or 0),
            )
            return LLMResponse(
                content=content or "", usage=usage, model=self._settings.deepseek_model
            )

        # generate 是整次模型调用的重试边界；只有拿到最终 LLMResponse 才返回。
        # max_attempts 来自配置，默认 3 次总尝试；这里没有传 trace_id，重试日志中的 trace_id 会是 None。
        result = await self._limit.run(
            lambda: with_exponential_backoff(
                _call,
                max_attempts=self._settings.llm_max_retries,
                operation_name="deepseek.generate",
            )
        )
        for kind in ("prompt_tokens", "completion_tokens"):
            MODEL_TOKENS.labels(CURRENT_STAGE.get(), kind).inc(getattr(result.usage, kind))
        return result

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        async with self._limit.slot():
            stream = self._stream_unlimited(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            try:
                async for chunk in stream:
                    yield chunk
            finally:
                await stream.aclose()

    async def _stream_unlimited(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncGenerator[str, None]:
        api_key = self._settings.deepseek_api_key.get_secret_value()
        if not api_key:
            raise LLMProviderError("DeepSeek API key is not configured")

        payload: dict[str, object] = {
            "model": self._settings.deepseek_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        enforce_request_budget(payload, budget=self._settings.token_budget)

        # 流式响应故意不包 with_exponential_backoff：一旦开始向下游 yield，就不能从头重放。
        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            ) as response:
                if response.status_code in NON_RETRYABLE_HTTP_STATUS:
                    raise LLMProviderError(
                        f"DeepSeek HTTP {response.status_code}",
                        retryable=False,
                    )
                if response.status_code == 429:
                    raise LLMProviderError("DeepSeek rate limited", rate_limited=True)
                if is_retryable_status(response.status_code):
                    raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {}).get("content") or ""
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
                    if delta:
                        yield delta
        except httpx.TimeoutException as exc:
            raise LLMProviderError("DeepSeek stream timed out", timeout=True) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError("DeepSeek stream transport error") from exc
