"""Faithfulness scoring against retrieved evidence."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.exceptions import LLMOutputError, LLMProviderError
from app.observability.performance import measured
from app.prompts.faithfulness import FAITHFULNESS_SYSTEM, FAITHFULNESS_USER
from app.providers.base import LLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.evidence import format_evidence
from app.schemas.retrieval import RetrievedChunk


class FaithfulnessResult(BaseModel):
    supported: bool
    hallucinated_spans: list[str] = Field(default_factory=list)
    rationale: str = ""


class FaithfulnessChecker:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    @measured("faithfulness")
    async def check(
        self,
        *,
        query: str,
        answer: str,
        chunks: list[RetrievedChunk],
        tool_results_text: str,
    ) -> FaithfulnessResult:
        # 只把前 8 条证据交给裁判模型，控制上下文成本；截断也可能导致误判。
        evidence = format_evidence(chunks)
        try:
            # 裁判规则放 system，查询/答案/证据放 user，避免证据文本冒充裁判指令。
            response = await self._llm.generate(
                [
                    {"role": "system", "content": FAITHFULNESS_SYSTEM},
                    {
                        "role": "user",
                        "content": FAITHFULNESS_USER.format(
                            query=query,
                            answer=answer,
                            evidence=evidence,
                            tool_results=tool_results_text or "(none)",
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            return parse_model(response.content, FaithfulnessResult)
        except (LLMProviderError, LLMOutputError):
            # 无法完成判定时按“不支持”处理（fail-closed），不把未经验证的答案直接放行。
            return FaithfulnessResult(supported=False, rationale="checker_unavailable")
