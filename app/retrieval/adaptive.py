"""Adaptive-RAG complexity routing.

Paper mapping (Jeong et al., ACL 2024):
- simple      -> DIRECT (no retrieval) or REFUSE
- single_hop  -> SINGLE (one-shot hybrid retrieval)
- multi_hop   -> MULTI  (Self-RAG iterative retrieval)
- tool needs  -> AGENT  (planner + tools, optional retrieval)

LLM classifier is preferred. Rule fallback keeps the system testable and
available when the model is down.
"""

from __future__ import annotations

import re

from app.core.constants import PROMPT_VERSION_COMPLEXITY
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.observability.performance import measured
from app.prompts.complexity import COMPLEXITY_SYSTEM, COMPLEXITY_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.schemas.agent import ComplexityResult, IntentResult

# 多跳线索是启发式词表；“一个连接词 + 长度 > 18”才算多跳，不是语义理解。
_MULTI_HOP_CUES = (
    "同时",
    "并且",
    "还是",
    "如果",
    "但是已经",
    "过了",
    "既",
    "又",
    " besides",
    "and then",
)
# 工具线索包含业务实体；它让“没有订单号但明确要查订单/物流”的请求也走 AGENT。
_TOOL_CUES = (
    "订单",
    "物流",
    "快递",
    "运单",
    "退款进度",
    "取消订单",
    "我的单",
    "order",
    "tracking",
)
# 订单号正则使用 \b 词边界；中文与字母紧贴时可能不命中，测试/输入通常保留空格。
_ORDER_ID = re.compile(r"\b(?:ORD[-_]?\d{4,}|\d{12,})\b", re.IGNORECASE)


def rule_based_complexity(query: str, intent: IntentResult) -> ComplexityResult:
    # 规则兜底不依赖网络；判断顺序决定优先级，越靠前越先命中。
    text = query.strip()
    # 规则只使用 query 和 intent.label，不读取 intent.confidence 或 rationale。
    if intent.label == IntentLabel.OUT_OF_SCOPE:
        # 1. 边界问题直接拒答，不进入检索或工具链；图随后按 REFUSE 条件边进入拒答节点。
        return ComplexityResult(
            complexity=QueryComplexity.OUT_OF_SCOPE,
            strategy=RetrievalStrategy.REFUSE,
            confidence=0.95,
            rationale="intent_out_of_scope",
        )
    if intent.label in {IntentLabel.GREETING, IntentLabel.CHITCHAT}:
        # 2. 问候和闲聊不需要证据，直接生成回答。
        return ComplexityResult(
            complexity=QueryComplexity.SIMPLE,
            strategy=RetrievalStrategy.DIRECT,
            confidence=0.9,
            rationale="social_or_greeting",
        )
    # policy_question 先排除订单号；“规则是什么”属于政策问题而非工具动作。
    policy_question = not _ORDER_ID.search(text) and any(
        cue in text
        for cue in (
            "规则",
            "政策",
            "条件",
            "怎么算",
            "可以吗",
            "能不能",
            "怎么退",
            "能退吗",
            "能取消吗",
        )
    )
    if policy_question and intent.label in {
        IntentLabel.CANCEL_ORDER,
        IntentLabel.REFUND,
        IntentLabel.RETURN_EXCHANGE,
    }:
        # 3. 没有订单号的通用政策问题优先按单跳检索处理，
        # 避免 refund/return 意图把“退货规则是什么”误送到订单工具。
        return ComplexityResult(
            complexity=QueryComplexity.SINGLE_HOP,
            strategy=RetrievalStrategy.SINGLE,
            confidence=0.78,
            rationale="general_policy_without_order",
        )
    transactional = intent.label in {
        IntentLabel.ORDER_INQUIRY,
        IntentLabel.LOGISTICS,
        IntentLabel.CANCEL_ORDER,
        IntentLabel.HUMAN_HANDOFF,
    }
    needs_account_data = intent.label in {IntentLabel.REFUND, IntentLabel.RETURN_EXCHANGE} and (
        bool(_ORDER_ID.search(text))
        or any(cue in text for cue in ("我的", "帮我退", "申请退款", "退款进度", "到账"))
    )
    # 交易型意图、账户数据需求、订单号或工具词都走 AGENT；该判断先于多跳。
    if (
        transactional
        or needs_account_data
        or _ORDER_ID.search(text)
        or any(cue in text.lower() for cue in _TOOL_CUES)
    ):
        # 4. 明确交易请求、订单号或账户数据需求走 AGENT；此判断先于多跳。
        return ComplexityResult(
            complexity=QueryComplexity.TOOL_REQUIRED,
            strategy=RetrievalStrategy.AGENT,
            confidence=0.8,
            rationale="entity_or_transactional_intent",
        )
    hop_cues = sum(1 for cue in _MULTI_HOP_CUES if cue in text)
    if hop_cues >= 1 and len(text) > 18:
        # 5. 出现连接词且文本足够长，视为多约束问题，交给 Self-RAG 多跳检索。
        # 这只是复杂度启发式，不保证查询真的存在两个可分解的子问题。
        return ComplexityResult(
            complexity=QueryComplexity.MULTI_HOP,
            strategy=RetrievalStrategy.MULTI,
            confidence=0.7,
            rationale="multi_constraint_query",
        )
    # 其余问题默认 SINGLE，是最保守的一次混合检索路径。
    return ComplexityResult(
        # 6. 其余 FAQ/政策问题默认单跳混合检索。
        complexity=QueryComplexity.SINGLE_HOP,
        strategy=RetrievalStrategy.SINGLE,
        confidence=0.75,
        rationale="single_policy_or_faq",
    )


class AdaptiveRouter:
    # 模型是主判断；规则结果先算好，既作失败兜底，也用于覆盖两个明确错误。
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    @measured("routing")
    async def route(self, query: str, intent: IntentResult) -> ComplexityResult:
        # 先用兜底规则计算规则结果，后续可据此校验模型输出。
        fallback = rule_based_complexity(query, intent)
        if isinstance(self._llm, OfflineLLMProvider):
            # 离线/测试模式不调用 LLM，保证路由逻辑可测且无网络依赖。
            return fallback
        try:
            # 模型同时看到用户问题和意图，输出受 ComplexityResult 的字段约束。
            response = await self._llm.generate(
                [
                    {"role": "system", "content": COMPLEXITY_SYSTEM},
                    {
                        "role": "user",
                        "content": COMPLEXITY_USER.format(
                            query=query,
                            intent=intent.label.value,
                            prompt_version=PROMPT_VERSION_COMPLEXITY,
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            parsed = parse_model(response.content, ComplexityResult)
            # 注意：模型返回的 complexity 与 strategy 未做跨字段一致性校验。
            # 通用政策问题不能被模型误升级为需要订单数据的 AGENT。
            if (
                fallback.rationale == "general_policy_without_order"
                and parsed.strategy == RetrievalStrategy.AGENT
            ):
                return fallback
            # 带明确订单号的查询必须走工具，避免模型忽略关键实体。
            if _ORDER_ID.search(query) and fallback.strategy == RetrievalStrategy.AGENT:
                return fallback
            # 其余情况直接采用模型结果；score/confidence 不会改变图的分支。
            return parsed
        except (LLMProviderError, LLMOutputError):
            # 网络或解析失败时仍返回可用路由，不把异常传给上层。
            return fallback
