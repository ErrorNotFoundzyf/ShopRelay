# ShopRelay

**基于 Adaptive-RAG 的电商售后客服**

ShopRelay 把商品资料、店铺政策和订单工具接进同一个客服工作台。顾客可以问「48 小时是保证送到吗」，也可以查自己的订单、继续之前的排障，或在核对操作内容后提交售后申请。工作人员通过独立的审核入口处理工单。

[快速体验](#quickstart) · [系统设计](docs/architecture.md) · [公开评测](#evaluation) · [数据集与复现](eval/README.md)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![React](https://img.shields.io/badge/Web-React%20%2B%20TypeScript-087EA4?logo=react&logoColor=white)
[![CI](https://github.com/ErrorNotFoundzyf/ShopRelay/actions/workflows/ci.yml/badge.svg)](https://github.com/ErrorNotFoundzyf/ShopRelay/actions/workflows/ci.yml)

![ShopRelay 顾客工作台，展示耳机排障资料和来源链接](docs/assets/shoprelay-chat.png)

## 你可以用它做什么

| 场景 | 一句可以试的问题 | 系统如何处理 |
| --- | --- | --- |
| **查资料** | 「WH-CH720N 蓝牙连 Windows 11 没声音，先检查什么？」 | 根据型号与使用条件查资料，附上可核对的来源 |
| **继续排障** | 「说错了，是 Mac。已经重新配对过了。」 | 更新本轮任务条件，带着纠正后的信息继续查 |
| **查订单和政策** | 「我的订单发货了吗？48 小时是保证送到吗？」 | 分别查询本人订单和店铺政策，合并答复与引用 |
| **提交售后** | 「申请售后 ORD72001，耳机没声音，希望维修。」 | 核对订单与故障信息，给出确认提案，确认后创建待审核工单 |

默认演示使用耳机商城语料和本地合成订单。工单流转与人工审核在应用内运行，退款结果采用模拟记录。

<a id="quickstart"></a>

## 快速体验

准备 **Python 3.11+**、[uv](https://docs.astral.sh/uv/) 和 **Node.js 22.12+ 或 24**。

```bash
git clone https://github.com/ErrorNotFoundzyf/ShopRelay.git
cd ShopRelay
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run --no-sync python -m scripts.run_demo
```

打开 **http://127.0.0.1:8000**。这是离线演示，启动时会创建独立的本地 SQLite 数据库，载入合成订单 `ORD72001`、`ORD72002`，并提供知识库节选及引用。可以按上表先试带引用的排障，再开新会话提交售后，最后发送「查看我的售后申请」核对状态。

要体验 DeepSeek 生成，把 `.env.example` 复制为 `.env`，填入 `DEEPSEEK_API_KEY`，然后运行 `uv run uvicorn app.asgi:app --port 8000`。常规启动使用自己的数据库配置，演示订单由上面的离线脚本单独准备。API 调试入口在 `/docs`。模型配置、认证、审核台和部署见[运行指南](docs/operations.md)。

## 系统设计

```mermaid
flowchart LR
    U["顾客工作台"] --> API["FastAPI · JSON / SSE"]
    API --> S["ChatService · 会话、事务、限流"]
    S --> G["LangGraph · 意图、记忆、五路路由"]
    G --> R["知识检索 · BM25 + 向量"]
    G --> T["业务工具 · 订单、商品、工单"]
    R --> E["融合、精排与证据检查"]
    E --> A["有据回答"]
    T --> A
    A --> S
    S --> DB[("关系型数据库")]
    R --> V[("Qdrant / 本地向量索引")]
```

- **自适应路由**　参考 Adaptive-RAG 按问题选择检索策略的思路，将直接回答、单跳检索、多轮补检、工具处理和拒答编排进同一张图。复杂问题可以沿证据缺口继续补查。 [Adaptive-RAG 论文](https://aclanthology.org/2024.naacl-long.389/)
- **三层记忆**　短期工作记忆保留近期原话、滚动摘要和当前任务。长期情景记忆按需找回历史排障与工单事件。用户画像供售后和推荐复用设备与偏好。
- **受控售后**　生成待确认提案，执行时校验订单归属、确认状态与参数，并支持幂等回放。员工审核与顾客聊天使用独立权限。

<a id="evaluation"></a>

## 评测结果 · 通用电商数据集

下表来自 **2026-10-27 通用电商基准**的归档报告，使用旧通用知识库、DeepSeek 和本地 BGE 模型。该组结果对应当次评测配置。

| 评测 | 规模 | 实测 |
| --- | ---: | --- |
| 意图识别 | 100 条 | 准确率 **100%**（含规则覆盖层） |
| 知识检索 | 65 条 | BM25 → 混合召回 + BGE 精排，Precision@1 **80.0% → 89.23%**，Recall@3 **90.0% → 96.15%**，MRR **0.8556 → 0.9321** |
| 有据生成 | 65 条 | 同模型裁判下，RAG 答复的忠实度 **100%**，回答关键词命中 **93.85%** |
| 端到端 | 16 条 | 按各项适用样本计算，拒答与工具路径检查均为 **100%** |

这是开发基准，生成指标使用同模型裁判。通用电商与耳机商城两套数据、各自结果及运行方式见[评测目录](eval/README.md)。

## 仓库与许可

| 目录 | 内容 |
| --- | --- |
| [`app/`](app/) | HTTP API、Agent、检索、会话与售后工具 |
| [`frontend/`](frontend/) | React 顾客工作台与审核台 |
| [`corpora/`](corpora/) · [`knowledge/`](knowledge/) | 耳机商城与通用电商知识库 |
| [`eval/`](eval/) · [`tests/`](tests/) | 数据集、评测结果与自动化测试 |

ShopRelay 基于 [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 的代码开发，沿用原仓库的 [MIT 许可证](LICENSE)。
