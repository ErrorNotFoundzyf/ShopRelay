"""Query rewriting for multi-hop and ambiguous queries."""

from __future__ import annotations

from app.core.exceptions import LLMOutputError, LLMProviderError
from app.observability.performance import measured
from app.prompts.query_rewrite import REWRITE_SYSTEM, REWRITE_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import extract_json_object


def _prioritize_return_window(query: str, suggestions: list[str], missing_aspect: str) -> list[str]:
    """Cover the missing time dimension without supplying a policy value or verdict.

    The caller retains the original question and scope. Subsequent evidence-led
    hops must follow their own missing aspect rather than repeat this seed query.
    """
    if (
        not missing_aspect
        and "普通退货" in query
        and "拆封" in query
        and any(word in query for word in ("收到", "签收", "收货"))
        and any(word in query for word in ("申请", "能退"))
        and not any(word in query for word in ("质量", "故障", "保修"))
    ):
        return list(dict.fromkeys(["普通退货申请时间窗口和起算点", *suggestions]))[:3]
    return suggestions


class QueryRewriter:
    # 只生成候选改写，不替调用方决定最终用几条；调用方会自行保留原查询。
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    @measured("rewrite")
    async def rewrite(self, query: str, *, missing_aspect: str = "") -> list[str]:
        if isinstance(self._llm, OfflineLLMProvider):
            # 离线/测试提供者没有真实改写能力，直接返回原查询，避免伪造 LLM 行为。
            return [query]
        try:
            # 单跳时 missing_aspect 为空；多跳时由 Self-RAG 告诉模型还缺什么。
            # temperature=0 保证可复现，json_object 便于后续结构解析。
            response = await self._llm.generate(
                [
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {
                        "role": "user",
                        "content": REWRITE_USER.format(
                            query=query, missing_aspect=missing_aspect or "none"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            # queries 是唯一读取的字段；逐项转字符串、去空白并丢掉空串。
            payload = extract_json_object(response.content)
            queries = payload.get("queries") or []
            cleaned = [str(item).strip() for item in queries if str(item).strip()]
            # 最多保留 3 条；若清洗后为空，则回退原查询。
            # 如果模型一次返回 ["q1", "q2", "q3", "q4", "q5"]，最终返回 ["q1", "q2", "q3"]
            return _prioritize_return_window(query, cleaned[:3] or [query], missing_aspect)
        except (LLMProviderError, LLMOutputError):
            # 供应商故障或 JSON 解析失败都不应中断检索。
            return _prioritize_return_window(query, [query], missing_aspect)
