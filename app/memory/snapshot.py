"""Persist rolling summaries with a message watermark in the existing text column."""

import json
import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from app.memory.summarizer import ConversationSummarizer
from app.observability.performance import measured
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatMessage

_PREFIX = "memory:v1:"
RECENT_MESSAGES = 8
BATCH_MESSAGES = 16
logger = logging.getLogger(__name__)


class SummaryCheckpoint(BaseModel):
    """Summary covers only messages at or below through_id."""

    text: str = ""
    through_id: int = Field(default=0, ge=0)

    @classmethod
    def decode(cls, value: str) -> "SummaryCheckpoint":
        """Read legacy plain summaries without assuming any messages were covered."""
        if not value.startswith(_PREFIX):
            return cls(text=value)
        try:
            return cls.model_validate_json(value[len(_PREFIX) :])
        except ValidationError:
            # A broken checkpoint must not silently skip unsummarized history.
            return cls()

    def encode(self) -> str:
        """Serialize a versioned checkpoint without changing the database schema."""
        return _PREFIX + self.model_dump_json()


@dataclass
class MemorySnapshot:
    """Conversation data for one request, never an authorization source."""

    summary: str
    messages: list[ChatMessage]
    through_id: int = 0
    recent_only: bool = False
    backlog_remaining: bool = False


class ConversationMemory:
    """Summarize oldest messages before selecting the recent conversation window."""

    def __init__(
        self, summarizer: ConversationSummarizer, *, offline: bool = False, max_batches: int = 4
    ) -> None:
        self._summarizer = summarizer
        self._offline = offline
        if max_batches < 1:
            raise ValueError("max_batches must be positive")
        self._max_batches = max_batches

    @measured("memory_load")
    async def load(
        self,
        repository: SessionRepository,
        *,
        session_id: str,
        stored_summary: str,
        persist: bool = True,
        history_budget: int | None = None,
    ) -> MemorySnapshot:
        """Prepare memory inside the caller's transaction.

        A failed summary leaves the checkpoint unchanged. The caller can recover
        the previous checkpoint and all remaining raw messages. Offline requests
        use that complete view without advancing the checkpoint.

        Args:
            repository: Repository bound to this request's database session.
            session_id: Previously ownership-checked conversation.
            stored_summary: Exact persisted checkpoint read with the conversation revision.
            persist: Save by summary CAS for standalone callers; chat defers saving
                until the turn's revision, messages and business state commit together.
            history_budget: Optional conservative size limit for the serialized history.

        Returns:
            Summary and every subsequent raw message. The backlog flag indicates
            that compaction can continue on the next turn.

        Raises:
            ConversationConflictError: If standalone saving finds a changed predecessor.
            LLMProviderError: If summarization is unavailable; no partial checkpoint is saved.
            LLMOutputError: If a summary is invalid.
        """
        checkpoint = SummaryCheckpoint.decode(stored_summary)
        original_id = checkpoint.through_id
        if checkpoint.through_id and not await repository.summary_anchor_exists(
            session_id, checkpoint.through_id
        ):
            # A foreign/nonexistent anchor must not skip retained conversation history.
            checkpoint = SummaryCheckpoint()
        if self._offline:
            return MemorySnapshot(
                summary=checkpoint.text,
                messages=[
                    message
                    for _, message in await repository.messages_after(
                        session_id, after_id=checkpoint.through_id, limit=None
                    )
                ],
                through_id=checkpoint.through_id,
                recent_only=False,
            )
        batches, backlog = 0, False
        while True:
            rows = await repository.messages_after(
                session_id, after_id=checkpoint.through_id, limit=BATCH_MESSAGES
            )
            oversized = (
                history_budget is not None
                and len(
                    json.dumps(
                        [checkpoint.text, [message.model_dump() for _, message in rows]],
                        ensure_ascii=False,
                    ).encode()
                )
                > history_budget
            )
            if len(rows) < BATCH_MESSAGES and not oversized:
                break
            cut = min(BATCH_MESSAGES - RECENT_MESSAGES, len(rows))
            if len(rows) < BATCH_MESSAGES:
                cut = max(0, len(rows) - 2) or len(rows)
            # End a batch at a complete exchange, including legacy uneven histories.
            while (
                cut
                and rows[cut - 1][1].role != "assistant"
                and not (cut < len(rows) and rows[cut][1].role == rows[cut - 1][1].role == "user")
            ):
                cut -= 1
            if not cut:
                backlog = len(rows) == BATCH_MESSAGES
                break
            if batches >= self._max_batches:
                backlog = True
                break
            older = rows[:cut]
            text = await self._summarizer.summarize(
                [message for _, message in older], previous_summary=checkpoint.text
            )
            checkpoint = SummaryCheckpoint(text=text, through_id=older[-1][0])
            batches += 1
        if persist and checkpoint.through_id != original_id:
            await repository.save_summary(
                session_id, checkpoint.encode(), expected_summary=stored_summary
            )
        logger.info(
            "conversation_memory_prepared",
            extra={
                "summary_batches": batches,
                "through_id": checkpoint.through_id,
                "backlog_remaining": backlog,
            },
        )
        return MemorySnapshot(
            summary=checkpoint.text,
            messages=[
                message
                for _, message in await repository.messages_after(
                    session_id, after_id=checkpoint.through_id, limit=None
                )
            ]
            if backlog
            else [message for _, message in rows],
            through_id=checkpoint.through_id,
            backlog_remaining=backlog,
        )


def build_conversation_memory(llm: LLMProvider, *, max_batches: int = 4) -> ConversationMemory:
    """Build the request memory loader using the configured provider mode."""
    return ConversationMemory(
        ConversationSummarizer(llm),
        offline=isinstance(llm, OfflineLLMProvider),
        max_batches=max_batches,
    )
