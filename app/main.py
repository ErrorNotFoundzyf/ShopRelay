"""Application factory: lifespan wiring and FastAPI app creation."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from app.api.routes import admin, chat, health, support
from app.config.settings import Settings, get_settings
from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError
from app.core.ids import new_request_id, new_trace_id
from app.observability.context import bind_request_context, reset_request_context
from app.observability.logging import configure_logging
from app.schemas.common import APIErrorBody
from app.services.container import build_container

logger = logging.getLogger(__name__)


# 生命周期管理
# 在应用启动时做初始化（构建容器、加载知识库），在应用关闭时做清理（释放资源）。
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the container on startup and release it on shutdown."""
    settings = app.state.settings
    # 先配置日志，再构建容器；启动阶段的告警和模型加载日志才能使用统一的 JSON 格式。
    configure_logging(settings)
    # 应用启动即触发建库：build_container -> build_retrieval -> ingest_knowledge。
    # 因此知识文件在服务启动时完成切块、编码并写入 BM25/向量索引。
    container = await build_container(settings)
    app.state.container = container
    try:
        yield
    finally:
        await container.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application.

    Registers the routers under ``api_v1_prefix``, installs request-scoped
    context, and maps application errors to the stable JSON error envelope.

    Args:
        settings: Optional settings override; when omitted the cached settings
            are used. Passing an explicit value clears the settings cache first,
            which is what tests rely on.

    Returns:
        A fully wired FastAPI application with the container bound in ``lifespan``.
    """
    if settings is not None:
        from app.config.settings import clear_settings_cache

        clear_settings_cache()
    resolved = settings or get_settings()
    app = FastAPI(
        title="ShopRelay Customer Support",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    prefix = resolved.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(support.router, prefix=prefix)
    app.include_router(admin.router, prefix=prefix)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # 优先复用网关/前端传入的 ID；缺失时才生成，保证跨服务链路可拼接。
        trace_id = request.headers.get("x-trace-id") or new_trace_id()
        request_id = request.headers.get("x-request-id") or new_request_id()
        # ContextVar 按请求任务隔离；日志过滤器随后从这里读取 trace_id 和 request_id。
        tokens = bind_request_context(trace_id=trace_id, request_id=request_id)
        request.state.trace_id = trace_id
        request.state.request_id = request_id
        try:
            response = await call_next(request)
            # 正常响应把同一组 ID 写回响应头，客户端可凭 trace_id 反馈问题。
            response.headers["x-trace-id"] = trace_id
            response.headers["x-request-id"] = request_id
            return response
        finally:
            # 无论成功还是抛异常都要恢复上下文，避免协程复用后串用上一个请求的 ID。
            reset_request_context(tokens)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        # 业务错误和系统错误共用稳定的 JSON 包络，并把 trace_id 一并返回给调用方。
        body = APIErrorBody(
            error_code=exc.error_code,
            message=exc.message,
            trace_id=getattr(request.state, "trace_id", "-"),
        )
        return JSONResponse(status_code=exc.http_status, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Validator context may contain Python exceptions, which are not JSON values.
        # Keep useful field diagnostics without echoing raw request input or exception objects.
        details = (
            [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
            if resolved.app_env != "production"
            else None
        )
        body = APIErrorBody(
            error_code=ErrorCode.INVALID_REQUEST,
            message="invalid request",
            trace_id=getattr(request.state, "trace_id", "-"),
            details={"errors": details} if details else None,
        )
        return JSONResponse(status_code=422, content=body.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, StarletteHTTPException):
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        # 未捕获异常只在服务端记录堆栈；响应只暴露通用文案和 trace_id。
        logger.exception(
            "unhandled_error", extra={"trace_id": getattr(request.state, "trace_id", "-")}
        )
        body = APIErrorBody(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="internal error",
            trace_id=getattr(request.state, "trace_id", "-"),
        )
        return JSONResponse(status_code=500, content=body.model_dump(mode="json"))

    @app.get("/metrics")
    async def metrics() -> Response:
        # Prometheus 文本端点；指标保存在当前进程内，多 worker 时需分别抓取或做多进程聚合。
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # A built frontend is optional for local API-only development. Docker builds it.
    # Dockerfile 把 Node 阶段产物复制到 frontend/dist；存在时由 FastAPI 直接托管静态页面。
    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app
