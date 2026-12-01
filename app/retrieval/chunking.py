"""Markdown chunking with stable chunk identifiers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.core.enums import DocumentCategory
from app.retrieval.cleaning import normalize_text
from app.schemas.retrieval import RetrievedChunk

# 第一层结构分段：Markdown 降级路径只把 1~3 级标题视为章节边界。
_HEADING = re.compile(r"^#{1,3}\s+(.*)$")
# 第二层段内滑窗：每块最多 500 字符，相邻块保留 60 字符重叠。
MAX_CHUNK_CHARS = 500
OVERLAP_CHARS = 60


def stable_chunk_id(document_id: str, chunk_index: int) -> str:
    """IDs are deterministic across ingest runs so citations stay stable."""
    # 只依赖文档 ID 和文档内顺序号；同一文件按相同顺序重跑时 ID 不变。
    # 注意：序号不是内容哈希，前文增删会让后续切片的序号整体后移。
    # 02d 只保证至少两位；序号超过 99 时会自然扩展为三位及以上。
    return f"{document_id}_{chunk_index:02d}"


def document_id_from_path(path: Path) -> str:
    # 文件名转小写并统一空格，让 document_id 既可读又相对稳定。
    stem = path.stem.lower().replace(" ", "_")
    # 用绝对路径的前 8 位 SHA1 区分不同目录下的同名文件。
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    # 同一路径重复入库会得到同一 ID；移动文件或改目录会得到新 ID。
    return f"{stem}_{digest}"


# 负责markdown的两层切分
def chunk_markdown(
    text: str,
    *,
    document_id: str,
    title: str,
    category: DocumentCategory,
    source: str,
    policy_version: str = "v1",
) -> list[RetrievedChunk]:
    # 第一层：按 Markdown 标题把全文切成有序 section。
    # 注意：Markdown 降级路径不识别表格；表格保护只在 Unstructured 元素路径生效。
    # _split_sections 按 # 到 ### 标题分段。
    sections = _split_sections(text)
    chunks: list[RetrievedChunk] = []
    # chunk_index 跨 section 连续编号，而不是每个 section 从 0 重新开始。
    chunk_index = 0
    for section_title, body in sections:
        # 第二层：在单个 section 内按字符窗口滑动切分。
        for piece in _window(body, MAX_CHUNK_CHARS, OVERLAP_CHARS):
            # 切片内容先规范化；空切片直接跳过，不占用 chunk_index。
            content = normalize_text(piece, join_hard_breaks=True)
            if not content:
                continue
            chunks.append(
                RetrievedChunk(
                    # 稳定标识由 document_id 和当前文档内全局序号共同决定。
                    chunk_id=stable_chunk_id(document_id, chunk_index),
                    document_id=document_id,
                    title=title,
                    content=content,
                    score=0.0,
                    category=category,
                    section=normalize_text(section_title, join_hard_breaks=False) or section_title,
                    chunk_index=chunk_index,
                    policy_version=policy_version,
                    # 解析器与来源留在 metadata 中，供引用展示和排查使用。
                    metadata={"source": source, "parser": "markdown"},
                    source="ingest",
                )
            )
            chunk_index += 1
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    # 第一个标题出现前的内容暂归到 body 节。
    current_title = "body"
    buffer: list[str] = []
    for line in lines:
        heading = _HEADING.match(line)
        if heading:
            # 新标题意味着上一节结束；先输出上一节缓冲的正文。
            if buffer:
                sections.append((current_title, "\n".join(buffer)))
                buffer = []
            # 标题行只作为 section 名，不进入正文内容。
            current_title = heading.group(1).strip()
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_title, "\n".join(buffer)))
    # 没有识别到任何标题时，整篇文本作为 body 节返回。
    return sections or [("body", text)]


def _window(text: str, size: int, overlap: int) -> list[str]:
    # 先压缩多余空行并去掉首尾空白，避免空白字符影响切片边界。
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    # 短文本直接作为唯一一块；空文本不产生块。
    if len(cleaned) <= size:
        return [cleaned] if cleaned else []
    pieces: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        pieces.append(cleaned[start:end])
        if end == len(cleaned):
            break
        # 下一块回退 overlap 个字符形成重叠；max 保证起点至少前进 1 个字符，
        # 即使 overlap >= size 也不会陷入死循环。
        start = max(end - overlap, start + 1)
    return pieces
