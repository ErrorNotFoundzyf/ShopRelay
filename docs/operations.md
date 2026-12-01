# 运行与部署

## 本地体验

按 [README](../README.md#quickstart) 构建前端并启动离线演示。演示数据库每次启动单独创建。打开浏览器后，依次试下面三条路径。

1. 询问「WH-CH720N 蓝牙连接 Windows 11 没声音，应该先检查什么？」并查看引用。
2. 在同一会话回复「说错了，不是 Windows，是 Mac」，观察排障条件更新。
3. 开新会话发送「申请售后 ORD72001 没声音，希望维修」，核对确认卡片后点击确认，再发送「查看我的售后申请」核对工单。

开发前端时可单独运行 `npm run dev --prefix frontend`。Vite 默认将 API 请求代理至本机 8000 端口。

## 在线模型和存储

从 `.env.example` 复制配置，填入 `DEEPSEEK_API_KEY`。默认加载耳机知识库。设置 `KNOWLEDGE_PROFILE=legacy` 可以改用通用电商知识库。可选的本地 Embedding 与精排依赖用 `uv sync --locked --extra rerank` 安装，初次启用时需要已缓存模型或可用的权重下载通道。

`docker compose up --build` 启动 API、PostgreSQL、Redis 和 Qdrant。API 使用 production 配置。需要公开接入时，为 `CHAT_API_TOKENS` 和 `ADMIN_API_TOKEN` 分别配置独立凭证。首次启动会创建缺失表，已有数据库的 schema 升级使用 Alembic。前端顾客工作台适用于本地演示，认证的客户接入使用 HTTP API。

## API 和权限

| 入口 | 用途 |
| --- | --- |
| `POST /api/v1/chat` | 返回本轮完整 JSON |
| `POST /api/v1/chat/stream` | 以 SSE 返回进度和最终答复 |
| `GET /api/v1/support/tickets` | 查询当前用户的售后申请 |
| `/api/v1/admin/support/tickets` | 员工审核、处理与结单 |

客户凭证通过 `Authorization: Bearer …` 提交。前端 `/#review` 是审核工作台，员工 API 使用 `X-Admin-Token`。查询会话、订单和工单时仍由后端核对数据归属。完整请求字段可在服务启动后访问 `/docs` 查看。 [鉴权实现](../app/api/dependencies.py)

在聊天答复包含 `pending_action` 时，用户可在原会话提交 `confirm_action_id` 或 `cancel_action_id`。成功执行的同一确认可重放原结果。

## 健康检查与自动化

`/api/v1/health` 检查进程，`/api/v1/ready` 提供依赖就绪信息，`/metrics` 暴露 Prometheus 指标。请求返回 `trace_id`，可用它定位结构化日志。

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run mypy
uv run pytest -q --cov=app --cov=eval --cov-fail-under=70
npm test --prefix frontend
npm run build --prefix frontend
```
