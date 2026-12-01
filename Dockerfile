# 前端先在独立 Node 阶段构建；最终 Python 镜像只接收 dist，避免把 node_modules 带进运行镜像。
FROM node:24-alpine AS frontend
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json /web/
RUN npm ci
COPY frontend /web/
RUN npm run build

# 运行阶段使用精简 Python 镜像；业务代码、知识库和前端产物都从这里进入最终镜像。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 先创建非 root 用户，后面只把 /app 的权限交给它；容器运行时不使用 root。
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# 只复制运行时需要的应用代码、知识库和前端构建产物；测试、文档和 .env 不进镜像。
COPY pyproject.toml README.md /app/
COPY app /app/app
COPY knowledge /app/knowledge
COPY corpora /app/corpora
# 前端静态文件由上面的 Node 阶段产出，FastAPI 会在 /app/frontend/dist 存在时挂载它。
COPY --from=frontend /web/dist /app/frontend/dist
# 这里安装 rerank extra，保证 Cross-Encoder 可用；docs extra 没有在此安装，
# PDF/Office 解析需要另行安装，否则会使用 Markdown fallback。
RUN pip install --upgrade pip && pip install ".[rerank]" \
    && mkdir -p /app/data/local \
    && chown -R appuser:appuser /app

# 以非 root 用户启动 uvicorn；CMD 的模块路径对应 app/asgi.py 中的模块级 app 对象。
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
