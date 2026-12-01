"""FastAPI dependency providers."""

import hmac

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.exceptions import UnauthorizedError
from app.schemas.chat import ChatRequest
from app.services.container import AppContainer

_chat_bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_chat_bearer),
    container: AppContainer = Depends(get_container),
) -> str:
    """Bind a chat request to a server-controlled user before opening an SSE stream.

    Configured bearer credentials are required in every environment. Without
    credentials configured, only local development/testing may use a fixed demo
    identity. The request body never selects the authenticated user.
    """
    settings = container.settings
    user_id = None
    if settings.chat_api_tokens:
        if credentials is None:
            raise UnauthorizedError("chat authentication required")
        supplied = credentials.credentials.encode("utf-8")
        for candidate, secret in settings.chat_api_tokens.items():
            if hmac.compare_digest(supplied, secret.get_secret_value().encode("utf-8")):
                user_id = candidate
        if user_id is None:
            raise UnauthorizedError("invalid chat credentials")
    elif settings.app_env == "production" or "authorization" in request.headers:
        raise UnauthorizedError("chat authentication required")
    else:
        user_id = settings.demo_user_id
    return user_id


def authenticated_chat_request(
    payload: ChatRequest, user_id: str = Depends(current_user)
) -> ChatRequest:
    """Bind chat bodies to the same identity used by customer ticket APIs."""
    if "user_id" in payload.model_fields_set and payload.user_id != user_id:
        raise UnauthorizedError("request identity does not match authenticated user")
    return payload.model_copy(update={"user_id": user_id})


def support_operator(request: Request, container: AppContainer = Depends(get_container)) -> str:
    """Require the configured staff credential even in local development."""
    token = container.settings.admin_api_token.get_secret_value()
    provided = request.headers.get("x-admin-token", "")
    if not token or not hmac.compare_digest(provided.encode(), token.encode()):
        raise UnauthorizedError("staff authentication required")
    return "staff_admin"
