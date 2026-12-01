"""Token budget estimation and compression-level decisions."""

from __future__ import annotations

from app.config.settings import Settings
from app.core.enums import CompressionLevel
from app.schemas.chat import ChatMessage
from app.schemas.retrieval import RetrievedChunk


def estimate_tokens(text: str) -> int:
    """DeepSeek tokenizer is not public; CJK-heavy heuristic: ~1 token / 1.5 chars."""
    # 这是按字符数做的启发式估算，不是 DeepSeek 官方分词结果；中英混排时会有误差。
    if not text:
        return 0
    return max(1, int(len(text) / 1.5))


def messages_tokens(messages: list[ChatMessage]) -> int:
    # 只累计每条消息的 content，不计算 role、消息边界等协议开销。
    return sum(estimate_tokens(message.content) for message in messages)


def chunks_tokens(chunks: list[RetrievedChunk]) -> int:
    # 这个函数本可用于统计检索证据，但当前 apply_compression 的 used 没有调用它。
    return sum(estimate_tokens(chunk.content) for chunk in chunks)


def utilization(used: int, budget: int) -> float:
    # 预算配置非法时按 100% 处理，让后续逻辑进入压缩而不是发生除零。
    if budget <= 0:
        return 1.0
    return used / budget


def decide_level(used: int, settings: Settings) -> CompressionLevel:
    # 从最高阈值向下短路判断：例如 0.80 先跳过 0.85，再命中 0.70 的硬压缩。
    ratio = utilization(used, settings.token_budget)
    # 三个比例是递进档位；AUTO_COMPACT 也包含硬压缩的窗口动作。
    if ratio >= settings.auto_compact_ratio:
        return CompressionLevel.AUTO_COMPACT
    if ratio >= settings.compress_hard_ratio:
        return CompressionLevel.HARD_COMPRESS
    if ratio >= settings.compress_soft_ratio:
        return CompressionLevel.SOFT_TRUNCATE
    return CompressionLevel.NONE
