"""Conservative full-payload budget guard when no model tokenizer is available."""

import json
from collections.abc import Iterator
from typing import TypeVar

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError

Variant = TypeVar("Variant")


def enforce_request_budget(payload: dict[str, object], *, budget: int) -> int:
    """Check serialized request bytes plus output reserve before network I/O.

    UTF-8 byte length is deliberately conservative, not an exact token count or
    cost metric. The payload includes system instructions, history, evidence,
    tools and format definitions. Reserve extra space for protocol overhead.
    """
    input_bound = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    output_reserve = payload.get("max_tokens", 0)
    if not isinstance(output_reserve, int) or output_reserve < 0:
        raise LLMProviderError("invalid output token reserve", retryable=False)
    total_bound = input_bound + output_reserve + 256
    if total_bound > budget:
        raise LLMProviderError("request exceeds configured context budget", retryable=False)
    return total_bound


def fitting_messages(
    variants: Iterator[tuple[Variant, list[dict[str, str]]]],
    settings: Settings,
    *,
    max_tokens: int,
    temperature: float,
) -> tuple[Variant, list[dict[str, str]], int]:
    """Select the first explicitly rendered variant that fits the provider budget."""
    for value, messages in variants:
        try:
            bound = enforce_request_budget(
                {
                    "model": settings.deepseek_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                },
                budget=settings.token_budget,
            )
            return value, messages, bound
        except LLMProviderError:
            continue
    raise LLMProviderError("request exceeds configured context budget", retryable=False)
