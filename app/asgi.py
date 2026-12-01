"""ASGI entrypoint exposing the module-level FastAPI app."""

from app.main import create_app

# uvicorn 以 "app.asgi:app" 启动：导入模块时创建 FastAPI 对象，
# 真正的建库、连接池和模型初始化由 FastAPI 的 lifespan 在服务启动阶段执行。
app = create_app()
