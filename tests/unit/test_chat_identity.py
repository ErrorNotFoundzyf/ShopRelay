"""HTTP identity must be bound before either chat transport runs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api.routes.chat import router
from app.config.settings import Settings
from app.core.exceptions import AppError
from app.schemas.chat import ChatResponse

ALICE_TOKEN = "alice-" + "a" * 32
BOB_TOKEN = "bob-" + "b" * 32


@pytest.fixture(autouse=True)
def isolate_sse_event_loop(monkeypatch):
    # sse-starlette 2.x retains a process-global event across TestClient loops.
    from sse_starlette.sse import AppStatus

    monkeypatch.setattr(AppStatus, "should_exit_event", None)


def client_for(settings: Settings):
    app = FastAPI()
    service = SimpleNamespace(
        chat=AsyncMock(return_value=ChatResponse(answer="ok", session_id="s", trace_id="t")),
        stream=Mock(),
    )
    app.state.container = SimpleNamespace(settings=settings, chat_service=service)
    app.include_router(router)

    @app.middleware("http")
    async def trace(request: Request, call_next):
        request.state.trace_id = "test"
        return await call_next(request)

    @app.exception_handler(AppError)
    async def error(request: Request, exc: AppError):
        return JSONResponse({"error_code": exc.error_code.value}, status_code=exc.http_status)

    return TestClient(app), service


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("authorization", [None, "Bearer invalid", "Basic anything"])
def test_production_requires_valid_identity_before_chat(path, authorization):
    settings = Settings(
        _env_file=None, app_env="production", chat_api_tokens={"alice": ALICE_TOKEN}
    )
    client, service = client_for(settings)
    headers = {"Authorization": authorization} if authorization else {}
    with client:
        response = client.post(path, json={"message": "hello"}, headers=headers)
    assert response.status_code == 401
    service.chat.assert_not_awaited()
    service.stream.assert_not_called()


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_identity_cannot_be_overridden_by_body(path):
    settings = Settings(_env_file=None, chat_api_tokens={"alice": ALICE_TOKEN, "bob": BOB_TOKEN})
    client, service = client_for(settings)
    with client:
        response = client.post(
            path,
            json={"message": "hello", "user_id": "bob"},
            headers={"Authorization": f"Bearer {ALICE_TOKEN}"},
        )
    assert response.status_code == 401
    service.chat.assert_not_awaited()
    service.stream.assert_not_called()


def test_valid_token_binds_omitted_user_id():
    client, service = client_for(Settings(_env_file=None, chat_api_tokens={"alice": ALICE_TOKEN}))
    with client:
        response = client.post(
            "/chat", json={"message": "hello"}, headers={"Authorization": f"Bearer {ALICE_TOKEN}"}
        )
    assert response.status_code == 200
    assert service.chat.await_args.args[0].user_id == "alice"


def test_valid_token_binds_stream_identity():
    client, service = client_for(Settings(_env_file=None, chat_api_tokens={"alice": ALICE_TOKEN}))

    async def events():
        yield {"event": "done"}

    service.stream.return_value = events()
    with client:
        response = client.post(
            "/chat/stream",
            json={"message": "hello"},
            headers={"Authorization": f"Bearer {ALICE_TOKEN}"},
        )
    assert response.status_code == 200
    assert service.stream.call_args.args[0].user_id == "alice"


def test_explicit_app_settings_reach_lifespan_and_auth(monkeypatch):
    from app.main import create_app

    settings = Settings(
        _env_file=None, app_env="production", chat_api_tokens={"alice": ALICE_TOKEN}
    )
    _, service = client_for(settings)
    container = SimpleNamespace(settings=settings, chat_service=service, aclose=AsyncMock())
    builder = AsyncMock(return_value=container)
    monkeypatch.setattr("app.main.build_container", builder)
    with TestClient(create_app(settings)) as client:
        assert client.post("/api/v1/chat", json={"message": "hello"}).status_code == 401
        response = client.post(
            "/api/v1/chat",
            json={"message": "hello"},
            headers={"Authorization": f"Bearer {ALICE_TOKEN}"},
        )
        assert response.status_code == 200
    builder.assert_awaited_once_with(settings)
    container.aclose.assert_awaited_once()


def test_credentials_are_redacted_and_do_not_allow_demo_fallback():
    settings = Settings(_env_file=None, chat_api_tokens={"alice": ALICE_TOKEN})
    assert ALICE_TOKEN not in repr(settings)
    assert ALICE_TOKEN not in settings.model_dump_json()
    client, service = client_for(settings)
    with client:
        assert client.post("/chat", json={"message": "hello"}).status_code == 401
    service.chat.assert_not_awaited()


def test_local_demo_has_fixed_server_identity():
    client, service = client_for(Settings(_env_file=None, app_env="development"))
    with client:
        assert client.post("/chat", json={"message": "hello"}).status_code == 200
        assert service.chat.await_args.args[0].user_id == "u_demo"
        assert (
            client.post("/chat", json={"message": "hello", "user_id": "alice"}).status_code == 401
        )


def test_production_without_tokens_is_closed():
    client, service = client_for(Settings(_env_file=None, app_env="production"))
    with client:
        assert client.post("/chat", json={"message": "hello"}).status_code == 401
    service.chat.assert_not_awaited()


@pytest.mark.parametrize(
    "tokens", [{"alice": "short"}, {"": ALICE_TOKEN}, {"alice": ALICE_TOKEN, "bob": ALICE_TOKEN}]
)
def test_invalid_token_configuration_is_rejected(tokens):
    with pytest.raises(ValueError):
        Settings(_env_file=None, chat_api_tokens=tokens)
