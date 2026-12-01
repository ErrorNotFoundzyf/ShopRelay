"""Progressive context compression.

50–70% budget: truncate bulky tool payloads.
70–85%: shrink older turns to bullets.
>85%: auto-compact — keep last K turns + a running summary.
"""

from __future__ import annotations

from app.config.settings import Settings
from app.core.enums import CompressionLevel
from app.memory.budget import decide_level, estimate_tokens, messages_tokens
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatMessage

# 窗口按消息条数保留：正常一问一答占两条，因此 4 轮约等于最近 8 条消息。
KEEP_RECENT_TURNS = 4
# 工具结果限制按字符数计量，不是按 token 数。
TOOL_SOFT_CHARS = 400
TOOL_HARD_CHARS = 160


def compress_tool_results(
    results: list[ToolResult],
    level: CompressionLevel,
) -> list[ToolResult]:
    # NONE 档仍保留一个宽松上限，避免单条工具输出无限增长。
    limit = {
        CompressionLevel.NONE: 10_000,
        CompressionLevel.SOFT_TRUNCATE: TOOL_SOFT_CHARS,
        CompressionLevel.HARD_COMPRESS: TOOL_HARD_CHARS,
        CompressionLevel.AUTO_COMPACT: TOOL_HARD_CHARS,
    }[level]
    compressed: list[ToolResult] = []
    for result in results:
        # 深拷贝后修改，避免压缩本轮结果时污染其他仍引用原对象的代码。
        cloned = result.model_copy(deep=True)
        # str() 得到 Python 表示，preview 不保证是可直接解析的 JSON。
        text = str(cloned.output)
        if len(text) > limit:
            cloned.output = {"truncated": True, "preview": text[:limit]}
            cloned.truncated = True
        compressed.append(cloned)
    return compressed


def sliding_window(
    messages: list[ChatMessage], *, keep: int = KEEP_RECENT_TURNS
) -> list[ChatMessage]:
    # 最多保留 keep * 2 条消息；若角色不是成对出现，这里不是严格的“轮次”切分。
    if len(messages) <= keep * 2:
        return list(messages)
    return list(messages[-(keep * 2) :])


def apply_compression(
    messages: list[ChatMessage],
    tool_results: list[ToolResult],
    summary: str,
    settings: Settings,
) -> tuple[list[ChatMessage], list[ToolResult], CompressionLevel, str]:
    # 当前预算只统计消息正文和旧摘要；检索 chunks、工具结果等未计入 used。
    used = messages_tokens(messages) + estimate_tokens(summary)
    level = decide_level(used, settings)
    tools = compress_tool_results(tool_results, level)
    # HARD 和 AUTO 都会截取消息窗口；AUTO 的额外摘要步骤在 memory_node 中执行。
    if level in {CompressionLevel.HARD_COMPRESS, CompressionLevel.AUTO_COMPACT}:
        window = sliding_window(messages)
        # 旧摘要以 system 消息插在窗口最前面，避免被滑动窗口截掉。
        if summary:
            window = [ChatMessage(role="system", content=f"对话摘要：{summary}")] + window
        return window, tools, level, summary
    # SOFT_TRUNCATE 只处理工具结果，消息列表保持完整。
    if level == CompressionLevel.SOFT_TRUNCATE:
        return messages, tools, level, summary
    return messages, tools, level, summary
