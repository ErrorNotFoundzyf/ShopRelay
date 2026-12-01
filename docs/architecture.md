# ShopRelay 系统设计

## 一轮请求

普通聊天由 FastAPI 校验输入与身份，`ChatService` 加载会话并进入 LangGraph。图识别本轮诉求，按需读取记忆并补全上下文，再选择处理路径。

```mermaid
flowchart TD
    IN["加载会话 · 消息、摘要、任务"] --> GUARD["输入护栏"]
    GUARD -->|普通请求| INTENT["识别意图与记忆需求"]
    GUARD -->|已核验确认| TOOLS["工具计划与执行"]
    GUARD -->|拒绝| REFUSE["拒答"]
    INTENT --> MEMORY["按需读历史和画像 · 理解指代"]
    MEMORY --> ROUTE{"五路路由"}
    ROUTE -->|DIRECT| ANSWER["组织答复或澄清"]
    ROUTE -->|SINGLE / MULTI| SEARCH["召回、精排与证据核验"]
    ROUTE -->|AGENT| BUSINESS["售后受理、业务工具或复合诉求"]
    ROUTE -->|REFUSE| REFUSE
    BUSINESS --> TOOLS
    BUSINESS --> ANSWER
    TOOLS --> ANSWER
    SEARCH --> ANSWER
    ANSWER --> PERSIST["整理结果 · 提交本轮事务"]
    REFUSE --> PERSIST
```

冻结回复前，运行时会校验需要事实依据的答复。SSE 在执行中推送节点进度，数据库提交后再推送最终文本与结构化结果。 [工作流源码](../app/agents/graph.py) · [服务层](../app/services/chat_service.py)

## 检索和证据

知识文档结构化切块，保留章节、型号、来源和版本。BM25 和稠密向量召回以 RRF 融合，由 BGE Cross-Encoder 精排候选。检索范围根据用户给出的型号、系统、连接方式等条件缩小。

单跳路径将整理后的问题及改写候选送入检索。多轮路径检查有哪些要点缺证据，只围绕缺口补查，并受候选、查询和轮数预算约束。生成、忠实性检查和引用使用同一组可见证据。有一部分证据时，答复会交代能确认的范围。 [检索实现](../app/retrieval/)

## 三层记忆

| 层 | 持久化内容 | 典型读取 |
| --- | --- | --- |
| 工作记忆 | 原始消息、带消息水位的滚动摘要、当前任务及商品展示顺序 | 用户说「刚才第二款」或纠正操作系统 |
| 情景记忆 | 排障、工单和商品展示等可追溯的事件 | 按本人和对象查 SQL，模糊描述时可用 Qdrant 召回后回表 |
| 用户画像 | 明确的用户偏好和设备关系 | 获认证用户在售后排障或推荐时按字段复用 |

正常一问一答下，未摘要历史积累到 16 条时，将较早的 8 条并入滚动摘要。原始消息持续保留，最新的任务约束单独记录。生成前还会检查完整请求预算。SQLite 是本地数据库，Compose 使用 PostgreSQL。Redis 用于检索缓存与限流。 [摘要实现](../app/memory/snapshot.py) · [历史与画像读取](../app/agents/nodes/layered_memory.py)

## 售后与确认

售后受理节点可以核对订单归属、追问缺失条件、查看工单或生成待确认提案。用户回传确认 ID 后，服务端恢复原工具和参数，核验提案状态，再执行并保存可回放结果。工作人员通过独立权限审核，通过后按业务流程处理和结单。

例如「查 ORD72002 的状态，另外 48 小时是不是保证送到？」会分别查订单数据与店铺政策。答案、引用与生成使用的证据在复合请求结束时一起汇总。 [确认仓库](../app/repositories/confirmation_repository.py) · [售后处理](../app/tasks/support_intake.py)
