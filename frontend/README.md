# ShopRelay Web 工作台

基于 React、TypeScript 和 Vite 的聊天工作台。界面采用 ChatGPT 式布局，支持流式回答、来源引用、本地会话搜索与人工确认卡片。

流式接口只在答案完成校验后发送可展示的文本，不向用户展示模型生成的内部 JSON、检索策略或耗时信息。生成过程中页面显示等待状态。

## 本地运行

需要 Node.js 20.19+ 或 22.12+，以及 npm。

先在仓库根目录启动 8000 端口的 FastAPI，再开一个终端：

```bash
cd frontend
npm ci
npm run dev
```

打开 `http://127.0.0.1:5173`。Vite 将 `/api` 代理到 `http://127.0.0.1:8000`，本地开发无需配置 CORS。

## 构建与检查

```bash
npm test
npm run build
```

构建结果在 `frontend/dist`。FastAPI 检测到该目录后会在 `/` 提供页面；Docker 镜像会在 Node 构建阶段自动生成并复制它。

GitHub Actions 的独立前端任务使用 Node.js 24（与 Docker 构建阶段一致），依次执行 `npm ci`、`npm test`、`npm run build`。测试覆盖 API/SSE 辅助逻辑和组件的静态渲染，不等于浏览器交互或完整业务验收。

## 数据与身份边界

- 浏览器以带版本号的 `localStorage` 保存会话列表和可见消息，最多保留 50 个会话，每个会话最多 100 条消息。后端目前没有历史列表接口；清除浏览器数据或换浏览器后，本地列表不会恢复。
- 后端返回的 `session_id` 会随会话保存，继续对话时复用。
- 待确认操作保存在后端数据库，确认有效期为 15 分钟。确认、取消及重复提交由后端核验用户、会话和动作状态。 [运行与 API 指南](../docs/operations.md#api-和权限)
- 未配置 `CHAT_API_TOKENS` 的本地演示中，后端使用固定的 `DEMO_USER_ID`（默认 `u_demo`）；请求体冒用其他 `user_id` 会被拒绝。`VITE_DEMO_USER_ID` 只用于构造演示请求，需与后端一致，不是身份凭证。
- 配置 `CHAT_API_TOKENS` 时，后端要求匹配的 Bearer 凭据。当前聊天前端尚未提供登录或 Bearer 传递界面，需要通过已接入认证的入口使用。
- `VITE_API_BASE` 可指向独立部署的 API；此时该 API 需要明确允许前端来源。
