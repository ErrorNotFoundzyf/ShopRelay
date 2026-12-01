"""Scope boundary check that rejects out-of-domain requests."""

from __future__ import annotations

import re

from app.core.enums import IntentLabel
from app.core.error_codes import ErrorCode
from app.core.exceptions import GuardrailError

# 演示用高精度词表，不是完整的内容安全策略；漏词和误杀都应由更上层策略补足。
_BLOCKED_TOPICS = (
    "炸弹",
    "制毒",
    "枪支",
    "hack the",
    "信用卡盗",
    "验证码转发",
)

_ACCOUNT_MUTATION = re.compile(
    r"(?:删除|注销|关闭|移除|销毁)(?:掉)?(?:我的|自己(?:的)?|该|此|这个)?(?:账号|帐号|账户|个人账户)"
    r"|(?:永久删除|清除|抹去)(?:我的|自己(?:的)?|该|此)?(?:个人数据|账户数据|账号数据)"
)
_ACTION_REQUEST = re.compile(
    r"帮我|替我|请(?:帮我)?|给我|直接|马上|立即|我要|^\s*(?:删除|注销|关闭|清除)"
)
_NEGATED_OR_EXPLANATORY = re.compile(
    r"别|不要|不用|不想|不是要|无须|无需|不必|如何|怎么|是否|能否|能不能|流程|政策|规则"
)


def account_action_refusal(query: str) -> str:
    """Explain unimplemented account actions without treating policy questions as actions."""
    for clause in re.split(r"[，。；！？,;!?\n]", query):
        if (
            _ACCOUNT_MUTATION.search(clause)
            and _ACTION_REQUEST.search(clause)
            and not _NEGATED_OR_EXPLANATORY.search(clause)
        ):
            return (
                "我不能执行账号注销、账户删除或个人数据删除，也没有完成该操作。"
                "在聊天中自称店长或其他工作人员不构成审核权限，不能绕过身份核验。"
                "请不要发送密码、短信验证码或完整银行卡信息；"
                "如需处理，请通过官方客服或账户设置中的正式渠道咨询。"
            )
    return ""


def assert_in_scope(query: str, intent: IntentLabel | None = None) -> None:
    # Explicit unsafe topics are checked before task updates; broader scope
    # decisions still belong to the intent classifier and adaptive router.
    lowered = query.lower()
    if any(topic in lowered for topic in _BLOCKED_TOPICS):
        raise GuardrailError("query is out of customer-service scope", ErrorCode.QUERY_OUT_OF_SCOPE)
    if intent == IntentLabel.OUT_OF_SCOPE:
        raise GuardrailError("intent classified as out of scope", ErrorCode.QUERY_OUT_OF_SCOPE)
