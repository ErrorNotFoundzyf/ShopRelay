"""Chat orchestration: graph execution, streaming and persistence."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.graph import build_graph
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import QueryComplexity, RetrievalStrategy
from app.core.exceptions import (
    AppError,
    GuardrailError,
    InvalidRequestError,
    LLMOutputError,
    LLMProviderError,
    RateLimitError,
)
from app.core.ids import new_id
from app.core.request_scope import request_session
from app.infra.rate_limit import RateLimiter
from app.memory.episode_index import EpisodeIndex
from app.memory.snapshot import (
    MemorySnapshot,
    SummaryCheckpoint,
    build_conversation_memory,
)
from app.observability.metrics import REQUEST_LATENCY, REQUESTS, ROUTING, STAGE_LATENCY, TOKEN_USAGE
from app.observability.performance import measured, trace_request, trace_stream
from app.providers.base import LLMProvider
from app.repositories.confirmation_repository import ConfirmationRepository
from app.repositories.memory_repository import MemoryRepository
from app.repositories.session_repository import SessionRepository
from app.repositories.support_repository import DraftSnapshot, SupportRepository
from app.repositories.task_repository import TaskRepository
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker
from app.schemas.chat import ActionProposal, ChatRequest, ChatResponse
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.tools.factory import build_tool_registry
from app.tools.permissions import WRITE_RISKS
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        retriever: HybridRetriever,
        reranker: DocumentReranker,
        session_factory: async_sessionmaker[AsyncSession],
        rate_limiter: RateLimiter,
        registry: ToolRegistry | None = None,
        episode_index: EpisodeIndex | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._memory = build_conversation_memory(
            llm, max_batches=settings.memory_max_summary_batches
        )
        self._retriever = retriever
        self._reranker = reranker
        self._session_factory = session_factory
        self._rate_limiter = rate_limiter
        self.registry = registry or build_tool_registry(
            retriever,
            settings.knowledge_profile,
            query_scope_enabled=settings.retrieval_query_scope_enabled,
        )
        # 构图时只注入依赖；精排模型在第一次检索调用时才懒加载。
        self._graph = build_graph(
            llm=llm,
            settings=settings,
            retriever=retriever,
            reranker=reranker,
            registry=self.registry,
            episode_index=episode_index,
            layered_memory_enabled=True,
        )

    @trace_request
    async def chat(self, request: ChatRequest, *, trace_id: str) -> ChatResponse:
        await self._enforce_rate_limit(request.user_id)
        # 计时从限流之后开始，因此 total_ms 不含限流耗时；包含图执行、持久化和事务提交。
        started = time.perf_counter()
        session_id = request.session_id or new_id("sess_")
        async with request_session(self._session_factory) as db:
            confirmed, response = await self._prepare_action(db, request, session_id, trace_id)
            if response is None:
                state = await self._initial_state(db, request, session_id, trace_id, confirmed)
                version, checkpoint = state["conversation_version"], state.get("prepared_summary")
                result = await self._invoke(state)
                response = self._to_response(result, session_id=session_id, trace_id=trace_id)
                await self._persist(
                    db,
                    request,
                    response,
                    result,
                    expected_version=version,
                    summary_checkpoint=checkpoint,
                )
                await self._finish_action(db, request, response, result)
            await db.commit()
        self._observe(response, started)
        return response

    @trace_stream
    async def stream(self, request: ChatRequest, *, trace_id: str) -> AsyncIterator[dict]:
        """SSE: report progress, then send only the validated user-facing answer."""
        await self._enforce_rate_limit(request.user_id)
        # 流式路径的 total_ms 覆盖到 _observe 调用为止；之后逐段 yield 的网络发送时间不计入。
        started = time.perf_counter()
        session_id = request.session_id or new_id("sess_")
        async with request_session(self._session_factory) as db:
            confirmed, replay = await self._prepare_action(db, request, session_id, trace_id)
            if replay is not None:
                await db.commit()
                self._observe(replay, started)
                yield {"event": "started", "trace_id": trace_id}
                yield {"event": "answer", "data": replay.model_dump(mode="json")}
                yield {"event": "done", "trace_id": trace_id}
                return
            state = await self._initial_state(db, request, session_id, trace_id, confirmed)
            version, checkpoint = state["conversation_version"], state.get("prepared_summary")
            yield {"event": "started", "trace_id": trace_id}
            queue: asyncio.Queue[dict | None] = asyncio.Queue()
            # stream_mode="updates" 每次产出一个 {节点名: 局部状态更新}，需要在这里重放合并。
            holder: dict = {"merged": dict(state), "guardrail": None, "error": None}

            async def _run_graph() -> None:
                try:
                    async for update in self._graph.astream(state, stream_mode="updates"):
                        for node, payload in update.items():
                            if isinstance(payload, dict):
                                # 与 LangGraph 状态语义一致：只替换 payload 中出现的键，不追加列表。
                                holder["merged"].update(payload)
                            event: dict = {"event": "node", "node": node}
                            if isinstance(payload, dict) and payload.get("intent"):
                                event["intent"] = payload["intent"].label.value
                            if isinstance(payload, dict) and payload.get("strategy"):
                                event["strategy"] = payload["strategy"].value
                            await queue.put(event)
                except GuardrailError as exc:
                    holder["guardrail"] = exc
                except Exception as exc:  # graph failures surface after the queue drains
                    holder["error"] = exc
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_run_graph())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
                await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

            if holder["guardrail"] is not None:
                exc = holder["guardrail"]
                if request.confirm_action_id:
                    await ConfirmationRepository(db).finish(
                        request.confirm_action_id, session_id, request.user_id, None, trace_id
                    )
                await SessionRepository(db).commit_turn(
                    session_id, request.user_id, expected_version=version
                )
                await db.commit()
                yield {
                    "event": "answer",
                    "data": ChatResponse(
                        answer=exc.message,
                        session_id=session_id,
                        trace_id=trace_id,
                        refused=True,
                        error_code=exc.error_code.value,
                    ).model_dump(mode="json"),
                }
                yield {"event": "done", "trace_id": trace_id}
                return
            if holder["error"] is not None:
                raise holder["error"]
            merged: AgentState = holder["merged"]
            response = self._to_response(merged, session_id=session_id, trace_id=trace_id)
            await self._persist(
                db,
                request,
                response,
                merged,
                expected_version=version,
                summary_checkpoint=checkpoint,
            )
            await self._finish_action(db, request, response, merged)
            await db.commit()
        self._observe(response, started)
        # Never stream the LLM's JSON envelope or an answer that may still be
        # replaced by the faithfulness check. Only the final answer is public.
        for index in range(0, len(response.answer), 48):
            yield {"event": "token", "text": response.answer[index : index + 48]}
        yield {"event": "answer", "data": response.model_dump(mode="json")}
        yield {"event": "done", "trace_id": trace_id}

    async def _enforce_rate_limit(self, user_id: str) -> None:
        allowed = await self._rate_limiter.allow(f"user:{user_id}")
        if not allowed:
            raise RateLimitError()

    @measured("memory_prepare")
    async def _initial_state(
        self,
        db: AsyncSession,
        request: ChatRequest,
        session_id: str,
        trace_id: str,
        confirmed_action: ActionProposal | None = None,
    ) -> AgentState:
        sessions = SessionRepository(db)
        row = await sessions.get_or_create(session_id, request.user_id)
        task = await TaskRepository(db).load(session_id, request.user_id)
        support = (
            await SupportRepository(db).draft(session_id, request.user_id)
            if self._settings.knowledge_profile == "headphones_v1"
            else DraftSnapshot()
        )
        memory = None
        summary_failed = False
        if confirmed_action is None:
            try:
                memory = await self._memory.load(
                    sessions,
                    session_id=session_id,
                    stored_summary=row.summary,
                    persist=False,
                    history_budget=max(
                        1, self._settings.token_budget // 2 - len(request.message.encode())
                    ),
                )
            except (LLMProviderError, LLMOutputError):
                summary_failed = True
                logger.warning("memory_summary_degraded")
                checkpoint = SummaryCheckpoint.decode(row.summary)
                if checkpoint.through_id and not await sessions.summary_anchor_exists(
                    session_id, checkpoint.through_id
                ):
                    checkpoint = SummaryCheckpoint()
                rows = await sessions.messages_after(
                    session_id, after_id=checkpoint.through_id, limit=None
                )
                memory = MemorySnapshot(
                    summary=checkpoint.text,
                    messages=[message for _, message in rows],
                    through_id=checkpoint.through_id,
                    recent_only=False,
                    backlog_remaining=False,
                )
        recent_products = (
            await MemoryRepository(db).latest_display(request.user_id, session_id)
            if confirmed_action is None
            else []
        )
        return {
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": request.user_id,
            "user_query": request.message,
            "messages": memory.messages if memory else [],
            "summary": memory.summary if memory else "",
            "summary_through_id": memory.through_id if memory else 0,
            "memory_recent_only": memory.recent_only if memory else True,
            # The loader includes every uncompressed row, even when more batches are due.
            "memory_backlog": False,
            "memory_summary_failed": summary_failed,
            "recent_products": recent_products,
            "conversation_version": row.version,
            "prepared_summary": SummaryCheckpoint(
                text=memory.summary, through_id=memory.through_id
            ).encode()
            if memory and memory.through_id != SummaryCheckpoint.decode(row.summary).through_id
            else None,
            "task": task.task,
            "task_version": task.version,
            "task_changed": False,
            "task_context_applies": False,
            "task_reply": "",
            "support_draft": support.draft,
            "support_draft_version": support.version,
            "support_draft_changed": False,
            "support_handled": False,
            "support_reply": "",
            "retrieved_chunks": [],
            "tool_results": [],
            "citations": [],
            "refused": False,
            "step_count": 0,
            "token_usage": TokenUsage(),
            "latency": LatencyBreakdown(),
            # 原始凭证供权限判断；confirmed_action 是服务端回查后的可信动作。
            "confirm_action_id": request.confirm_action_id,
            "confirmed_action": confirmed_action,
            "strategy": RetrievalStrategy.AGENT if confirmed_action else None,
            "query_complexity": QueryComplexity.TOOL_REQUIRED if confirmed_action else None,
            # 客户端重试键原样透传，最终与工具参数指纹一起参与幂等判断。
            "idempotency_key": request.idempotency_key,
        }

    async def _prepare_action(
        self,
        db: AsyncSession,
        request: ChatRequest,
        session_id: str,
        trace_id: str,
    ) -> tuple[ActionProposal | None, ChatResponse | None]:
        """Handle explicit commands using server-side proposals, before any model call."""
        confirmations = ConfirmationRepository(db)
        if request.cancel_action_id:
            changed = await confirmations.cancel(
                request.cancel_action_id, session_id, request.user_id, trace_id
            )
            response = ChatResponse(
                answer="已取消这次待确认操作，未执行业务操作。",
                session_id=session_id,
                trace_id=trace_id,
            )
            if changed:
                await self._persist(db, request, response, {})
            return None, response
        if request.confirm_action_id:
            resolution = await confirmations.claim(
                request.confirm_action_id, session_id, request.user_id
            )
            if resolution.response is not None:
                return None, resolution.response.model_copy(
                    update={
                        "trace_id": trace_id,
                        "token_usage": TokenUsage(),
                        "latency": LatencyBreakdown(),
                    }
                )
            tool = self.registry.get(resolution.action.tool_name)
            if tool.risk not in WRITE_RISKS or tool.risk != resolution.action.risk:
                raise InvalidRequestError("工具风险定义已变化，请重新发起操作。")
            tool.parse(resolution.action.arguments)
            return resolution.action, None
        return None, None

    async def _finish_action(
        self,
        db: AsyncSession,
        request: ChatRequest,
        response: ChatResponse,
        result: AgentState,
    ) -> None:
        if not request.confirm_action_id:
            return
        tools = result.get("tool_results") or []
        action = result.get("confirmed_action")
        succeeded = bool(
            action
            and len(tools) == 1
            and tools[0].success
            and tools[0].name == action.tool_name
            and not response.refused
        )
        # Never commit local business writes without a successful replayable response.
        if tools and any(tool.success for tool in tools) and not succeeded:
            raise InvalidRequestError("确认操作结果不完整，事务已回滚，请重试。")
        if not succeeded and not response.error_code:
            response.error_code = "TOOL_EXECUTION_FAILED"
        await ConfirmationRepository(db).finish(
            request.confirm_action_id,
            response.session_id,
            request.user_id,
            response if succeeded else None,
            response.trace_id,
        )

    @measured("graph")
    async def _invoke(self, state: AgentState) -> AgentState:
        try:
            # LangGraph widens the state to dict[str, Any]; the graph contract is AgentState.
            # ainvoke 返回整张图运行结束后的最终状态，而不是单个节点的局部更新。
            return cast(AgentState, await self._graph.ainvoke(state))
        except GuardrailError as exc:
            return {
                **state,
                "final_answer": exc.message,
                "refused": True,
                "error": exc.error_code.value,
            }
        except AppError:
            raise

    @measured("persist")
    async def _persist(
        self,
        db: AsyncSession,
        request: ChatRequest,
        response: ChatResponse,
        result: AgentState,
        *,
        expected_version: int | None = None,
        summary_checkpoint: str | None = None,
    ) -> None:
        sessions = SessionRepository(db)
        if expected_version is None:
            # Server-only commands such as cancellation do not consume model context.
            owned = await sessions.get_or_create(response.session_id, request.user_id)
            expected_version = owned.version
        await sessions.commit_turn(
            response.session_id,
            request.user_id,
            expected_version=expected_version,
            summary=summary_checkpoint,
        )
        # Raw messages and the loader's summary checkpoint commit atomically.
        source_id = await sessions.append_message(response.session_id, "user", request.message)
        answer_id = await sessions.append_message(response.session_id, "assistant", response.answer)
        memories = MemoryRepository(db)
        if not response.refused and (products := result.get("displayed_products")):
            await memories.save_display(request.user_id, response.session_id, answer_id, products)
        if (
            not response.refused
            and request.user_id in self._settings.chat_api_tokens
            and (change := result.get("preference_change"))
        ):
            await memories.change_preference(request.user_id, source_id, change)
        if (
            not response.refused
            and request.user_id in self._settings.chat_api_tokens
            and (report := result.get("device_change"))
        ):
            memories.save_device_report(request.user_id, source_id, report)
        draft = result.get("support_draft")
        if result.get("support_draft_changed") and draft is not None:
            await SupportRepository(db).save_draft(
                response.session_id,
                request.user_id,
                draft,
                result.get("support_draft_version", 0),
                source_id,
            )
        if response.pending_action is not None:
            tool = self.registry.get(response.pending_action.tool_name)
            if tool.risk not in WRITE_RISKS or tool.risk != response.pending_action.risk:
                raise InvalidRequestError("无效的待确认工具风险定义。")
            tool.parse(response.pending_action.arguments)
            response.pending_action = await ConfirmationRepository(db).create(
                response.pending_action,
                response.session_id,
                request.user_id,
                source_id,
                response.trace_id,
            )
        task = result.get("task")
        if result.get("task_changed") and task is not None:
            await TaskRepository(db).save(
                response.session_id,
                request.user_id,
                task,
                expected_version=result.get("task_version", 0),
                source_message_id=source_id,
            )
            response.task = task

    def _to_response(
        self,
        result: AgentState,
        *,
        session_id: str,
        trace_id: str,
    ) -> ChatResponse:
        answer = result.get("final_answer") or "暂时无法回答，请稍后重试。"
        strategy = result.get("strategy")
        intent = result.get("intent")
        return ChatResponse(
            answer=answer,
            session_id=session_id,
            trace_id=trace_id,
            task=result.get("task"),
            intent=intent.label if intent else None,
            complexity=result.get("query_complexity"),
            strategy=strategy,
            # 这里只透传节点留下的引用，不重新做答案到证据的匹配。
            citations=result.get("citations") or [],
            pending_action=result.get("pending_action"),
            refused=bool(result.get("refused")),
            error_code=result.get("error"),
            token_usage=result.get("token_usage") or TokenUsage(),
            latency=result.get("latency") or LatencyBreakdown(),
        )

    def _observe(self, response: ChatResponse, started: float) -> None:
        # 端到端耗时是 perf_counter 的墙钟差；它和 intent/retrieval/llm 分段之和不必相等。
        total_ms = (time.perf_counter() - started) * 1000
        response.latency.total_ms = total_ms
        # 标签只区分策略、意图、是否拒答；未捕获异常在到达这里前已抛出，所以没有 error 状态。
        REQUESTS.labels(
            strategy=(response.strategy.value if response.strategy else "unknown"),
            intent=(response.intent.value if response.intent else "unknown"),
            status="ok" if not response.refused else "refused",
        ).inc()
        # 只有识别出策略才记录；无策略的失败请求不会进入这个计数器。
        if response.strategy:
            ROUTING.labels(strategy=response.strategy.value).inc()
        # Prometheus Histogram 要求统一单位，这里把毫秒换算成秒。
        REQUEST_LATENCY.observe(total_ms / 1000)
        # 当前只上报三段时间；tool_ms 已在 executor 计算，但没有写入 STAGE_LATENCY。
        STAGE_LATENCY.labels(stage="intent").observe(response.latency.intent_ms / 1000)
        STAGE_LATENCY.labels(stage="retrieval").observe(response.latency.retrieval_ms / 1000)
        STAGE_LATENCY.labels(stage="llm").observe(response.latency.llm_ms / 1000)
        # 只上报 total_tokens；TokenUsage 缺省为 0 时也会写一次 0。
        TOKEN_USAGE.labels(kind="total").inc(response.token_usage.total_tokens)
        # 指标看趋势，这条日志保留本次请求的 trace_id 与最终策略，二者互相补充。
        logger.info(
            "chat_completed",
            extra={
                "trace_id": response.trace_id,
                "strategy": response.strategy.value if response.strategy else None,
                "intent": response.intent.value if response.intent else None,
                "latency_ms": round(total_ms, 1),
            },
        )
