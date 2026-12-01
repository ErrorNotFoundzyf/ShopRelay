"""Shared agent state passed between graph nodes."""

from typing import Any, TypedDict

from app.core.enums import QueryComplexity, RetrievalStrategy
from app.schemas.agent import AgentPlan, ComplexityResult, IntentResult, ToolResult
from app.schemas.chat import ActionProposal, ChatMessage
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.schemas.memory import DeviceReport, MemoryEpisode, PreferenceChange, PresentedProduct
from app.schemas.retrieval import Citation, EvidenceAssessment, RetrievedChunk
from app.schemas.support import SupportDraft
from app.schemas.task import TroubleshootingTask


class AgentState(TypedDict, total=False):
    """LangGraph state. Partial updates replace listed keys; no infinite append reducer.

    The request loader restores a rolling summary and recent raw messages.
    Partial updates replace keys rather than appending unbounded history.
    """

    # total=False 只影响类型检查，运行时仍允许缺键；节点读取时必须使用 get 或默认值。
    # 节点返回 {} 表示不更新；显式返回某个键（即使值是 None）会覆盖原值。
    # ---- 请求身份与追踪；由 ChatService 初始化，图内只读 ----
    trace_id: str
    session_id: str
    user_id: str
    user_query: str
    # ---- Conversation memory; record_turn replaces messages with a copied list. ----
    messages: list[ChatMessage]
    # Rolling summary restored from the versioned SessionRow.summary checkpoint.
    summary: str
    summary_through_id: int
    memory_recent_only: bool
    memory_backlog: bool
    memory_summary_failed: bool
    recent_products: list[PresentedProduct]
    resolved_product_query: str
    referenced_product: PresentedProduct
    memory_ticket_id: str
    memory_episodes: list[MemoryEpisode]
    memory_reply: str
    device_change: DeviceReport
    profile_model: str
    profile_preferences: dict[str, str]
    preference_change: PreferenceChange
    displayed_products: list[PresentedProduct]
    catalog_rendered: bool
    conversation_version: int
    prepared_summary: str | None
    resolved_query: str
    clarification_question: str
    task: TroubleshootingTask | None
    task_version: int
    task_changed: bool
    task_context_applies: bool
    task_reply: str
    # ---- 路由结果；intent 是完整分类结果，strategy 才决定下一节点 ----
    intent: IntentResult | None
    # complexity 保留完整 ComplexityResult；query_complexity 只是拆出的枚举，供响应展示。
    complexity: ComplexityResult | None
    strategy: RetrievalStrategy | None
    query_complexity: QueryComplexity | None
    # ---- 检索、规划与工具链的中间产物 ----
    rewritten_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    evidence_chunks: list[RetrievedChunk]
    evidence_assessment: EvidenceAssessment
    retrieval_trace: dict[str, Any]
    plan: AgentPlan | None
    tool_results: list[ToolResult]
    # ---- 人工确认状态；pending 表示等待确认，confirmed 表示本轮已确认 ----
    # pending_action 由规划器写入；confirmed_action 由 ChatService 校验确认 ID 后回填。
    # confirm_action_id 是授权凭证，idempotency_key 是重试去重凭证，两者不可混用。
    pending_action: ActionProposal | None
    confirmed_action: ActionProposal | None
    confirm_action_id: str | None
    idempotency_key: str | None
    # ---- 最终输出与安全状态 ----
    final_answer: str | None
    citations: list[Citation]
    refused: bool
    error: str | None
    # ---- 观测数据；latency 由多个节点原地补各自的分段 ----
    # step_count 目前由 executor 按工具调用数累加，不是 LangGraph 的节点执行步数。
    step_count: int
    token_usage: TokenUsage
    latency: LatencyBreakdown
    # ---- 扩展信息袋；作为整体替换，不做字典深合并 ----
    extra: dict[str, Any]
    support_draft: SupportDraft | None
    support_draft_version: int
    support_draft_changed: bool
    support_handled: bool
    support_reply: str
