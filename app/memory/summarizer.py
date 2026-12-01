"""LLM-backed conversation summarisation."""

from app.core.exceptions import LLMOutputError
from app.observability.performance import measured
from app.prompts.summary import SUMMARY_SYSTEM, SUMMARY_USER
from app.providers.base import LLMProvider
from app.providers.json_parser import extract_json_object
from app.schemas.chat import ChatMessage


class ConversationSummarizer:
    # 摘要器只负责把消息压成文本；跨请求的加载与保存由 ChatService 负责。
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    @measured("memory_summary")
    async def summarize(self, messages: list[ChatMessage], *, previous_summary: str = "") -> str:
        """Merge the previous summary and all messages selected by the bounded loader.

        Fail rather than advancing a checkpoint with a fabricated or empty summary.
        """
        history = "\n".join(f"{m.role}: {m.content}" for m in messages)
        response = await self._llm.generate(
            [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {
                    "role": "user",
                    "content": SUMMARY_USER.format(
                        history=history, previous_summary=previous_summary or "(无)"
                    ),
                },
            ],
            # temperature=0.0 减少随机性，便于同一段历史得到相对稳定的摘要。
            temperature=0.0,
            max_tokens=256,
            response_format={"type": "json_object"},
        )
        payload = extract_json_object(response.content)
        summary = payload.get("summary")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 1600:
            raise LLMOutputError("invalid conversation summary")
        return summary.strip()
