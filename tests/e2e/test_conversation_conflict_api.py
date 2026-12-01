"""JSON and SSE expose a conflict without publishing a stale success."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import ConversationConflictError, LLMProviderError
from app.main import create_app


@pytest.mark.parametrize(
    "failure",
    [
        ConversationConflictError(),
        LLMProviderError("llm queue timed out", timeout=True, retryable=False),
    ],
)
def test_request_failure_is_explicit_for_json_and_sse(failure):
    app = create_app()

    async def stream(*args, **kwargs):
        yield {"event": "started", "trace_id": "t"}
        raise failure

    with TestClient(app) as client:
        app.state.container.chat_service = SimpleNamespace(
            chat=AsyncMock(side_effect=failure), stream=stream
        )
        payload = {"message": "continue", "session_id": "s"}
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == failure.http_status
        assert response.json()["error_code"] == failure.error_code.value
        streamed = client.post("/api/v1/chat/stream", json=payload)
        assert streamed.status_code == 200
        events = [
            json.loads(line[5:].strip())
            for line in streamed.text.splitlines()
            if line.startswith("data:")
        ]
        assert [e["event"] for e in events] == ["started", "error"]
        assert events[-1]["error_code"] == failure.error_code.value
        assert events[-1]["message"] == failure.message
