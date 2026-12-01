"""Oversized complete payloads are rejected before any provider network call."""

import httpx
import pytest

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.memory.request_budget import enforce_request_budget
from app.providers.deepseek import DeepSeekProvider


def test_budget_counts_evidence_tools_and_output_not_only_history():
    with pytest.raises(LLMProviderError) as exc:
        enforce_request_budget(
            {
                "messages": [{"role": "user", "content": "evidence" * 1000}],
                "tools": [{"description": "tool" * 1000}],
                "max_tokens": 700,
            },
            budget=1000,
        )
    assert not exc.value.retryable


def test_small_payload_reserves_output_and_protocol_space():
    assert enforce_request_budget({"messages": [], "max_tokens": 700}, budget=2000) > 956


@pytest.mark.parametrize("reserve", [None, -1, "700"])
def test_invalid_reserve_cannot_bypass_budget(reserve):
    with pytest.raises(LLMProviderError):
        enforce_request_budget({"max_tokens": reserve}, budget=2000)


@pytest.mark.parametrize("stream", [False, True])
async def test_oversized_payload_never_reaches_http_transport(stream):
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(transport)
    ) as client:
        provider = DeepSeekProvider(
            Settings(_env_file=None, deepseek_api_key="test", token_budget=1000), client
        )
        messages = [{"role": "system", "content": "x" * 2000}, {"role": "user", "content": "hi"}]
        with pytest.raises(LLMProviderError):
            if stream:
                await anext(provider.stream(messages))
            else:
                await provider.generate(messages)
    assert calls == []
