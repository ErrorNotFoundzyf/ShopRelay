"""Opt-in evaluation tracing must preserve model results and restore the provider."""

import pytest

from app.agents.nodes.context import _REVIEW_SYSTEM, _SYSTEM
from app.providers.fake import FakeLLMProvider
from eval.business_cases import capture_context_calls


async def test_capture_only_context_and_preserve_raw_return_and_parameters():
    llm = FakeLLMProvider({"question": '{"resolved_query":"WH-CH720N充电"}'})
    original = llm.generate
    calls = []
    context = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "question"}]
    with capture_context_calls(llm, calls):
        response = await llm.generate(context, temperature=0, max_tokens=512)
        await llm.generate([{"role": "system", "content": "other"}])
        context[-1]["content"] = "changed after call"
    assert len(calls) == 1
    assert calls[0]["raw_output"] == response.content
    assert calls[0]["messages"][-1]["content"] == "question"
    assert calls[0]["parameters"] == {"temperature": 0, "max_tokens": 512}
    assert llm.generate == original


async def test_capture_exception_type_without_secret_error_message_and_restore():
    class Broken:
        async def generate(self, messages, **kwargs):
            raise RuntimeError("sensitive diagnostic detail")

    llm = Broken()
    original = llm.generate
    calls = []
    with pytest.raises(RuntimeError), capture_context_calls(llm, calls):
        await llm.generate([{"role": "system", "content": _SYSTEM}])
    assert calls[0]["error_type"] == "RuntimeError"
    assert "sensitive diagnostic detail" not in str(calls)
    assert llm.generate == original


async def test_capture_both_reference_phases_in_original_order():
    llm = FakeLLMProvider({"": '{"resolved_query":"sample"}'})
    calls = []
    with capture_context_calls(llm, calls):
        for system in [_SYSTEM, _REVIEW_SYSTEM]:
            await llm.generate([{"role": "system", "content": system}])
    assert [call["phase"] for call in calls] == ["resolve", "review"]
    assert all(call["raw_output"] == '{"resolved_query":"sample"}' for call in calls)
