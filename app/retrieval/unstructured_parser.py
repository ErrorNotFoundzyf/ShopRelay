"""Unstructured parsing for PDF/Office/HTML/images with a Markdown fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.retrieval.chunking import (
    MAX_CHUNK_CHARS,
    OVERLAP_CHARS,
    _window,
    chunk_markdown,
    stable_chunk_id,
)
from app.retrieval.cleaning import normalize_text, redact_chunk_pii
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# list_knowledge_files() 只会把这些格式交给后续解析流程。
SUPPORTED_SUFFIXES = frozenset(
    {
        ".md",
        ".pdf",
        ".docx",
        ".pptx",
        ".html",
        ".htm",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tiff",
        ".tif",
    }
)
MARKDOWN_SUFFIXES = frozenset({".md"})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif"})
# PDF 和图片需要版面分析或 OCR 参数；普通 Office/HTML 文件不走这个参数分支。
LAYOUT_SUFFIXES = frozenset({".pdf"}) | IMAGE_SUFFIXES

# Unstructured 会把文件解析成不同类别的元素，下面四组决定各类别如何转成 chunk。
_SKIP_CATEGORIES = frozenset({"Header", "Footer", "PageBreak"})
_TITLE_CATEGORIES = frozenset({"Title"})
_TABLE_CATEGORIES = frozenset({"Table"})
_IMAGE_CATEGORIES = frozenset({"Image", "Figure"})

# 表格 HTML 只作为辅助元数据保存，限制长度以免单个 chunk 元数据过大。
TABLE_HTML_MAX_CHARS = 4000
# 测试可以注入一个假的解析函数；它接收文件路径并返回 Unstructured 风格的元素列表。
PartitionFn = Callable[[Path], list[Any]]

# 缓存可选依赖的探测结果，避免每解析一个文件都重复导入 unstructured。
_partition_fn: Any | None = None
_partition_error: str | None = None
_partition_probed = False


@dataclass(frozen=True)
class ParsedElement:
    """项目内部统一的文档元素，屏蔽 Unstructured 各元素类之间的差异。

    Attributes:
        category: 元素类别，例如 Title、NarrativeText、Table 或 Image。
        text: 从该元素提取出的纯文本。
        page_number: 可选页码，主要来自 PDF、PPT 或图片解析。
        table_html: 表格的可选 HTML 表示，用于保留行列结构。
    """

    category: str
    text: str
    page_number: str = ""
    table_html: str = ""


def list_knowledge_files(directory: Path) -> list[Path]:
    """列出知识目录下受支持的非隐藏文件，并按路径排序以保证处理顺序稳定。"""
    # 目录不存在时按空知识库处理，不在这里抛出文件系统异常。
    if not directory.is_dir():
        return []
    files = [
        path
        for path in directory.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files)


def unstructured_should_load(settings: Settings) -> bool:
    """根据环境和开关判断本次运行是否允许加载 Unstructured。"""
    return settings.unstructured_configured


def unstructured_available() -> bool:
    """探测 Unstructured 的 partition 函数能否导入。"""
    return _resolve_partition() is not None


def _resolve_partition() -> Any | None:
    """延迟导入并缓存 ``unstructured.partition.auto.partition``。"""
    global _partition_fn, _partition_error, _partition_probed
    # 已探测过就直接复用成功结果或失败结果，避免反复 import 和记录警告。
    if _partition_probed:
        return _partition_fn
    _partition_probed = True
    try:
        from unstructured.partition.auto import partition
    except ImportError:
        _partition_error = "unstructured missing; pip install -e '.[docs]'"
        logger.warning("unstructured_sdk_missing")
        return None
    _partition_fn = partition
    return _partition_fn


def ocr_languages(value: str) -> list[str]:
    """将 ``chi_sim+eng`` 或逗号分隔配置转换为 OCR 所需的语言列表。"""
    return [part.strip() for part in value.replace(",", "+").split("+") if part.strip()]


def coerce_element(raw: Any) -> ParsedElement:
    """把 Unstructured 元素或测试替身转换成统一的 ParsedElement。"""
    # 已经是内部类型时无需再次转换。
    if isinstance(raw, ParsedElement):
        return raw
    # 不同 Unstructured 元素类拥有相似但不完全固定的属性，因此用 getattr 安全读取。
    category = str(getattr(raw, "category", "") or type(raw).__name__)
    text = str(getattr(raw, "text", "") or "")
    metadata = getattr(raw, "metadata", None)
    page_number = ""
    table_html = ""
    if metadata is not None:
        # 页码和表格 HTML 位于 Unstructured 元素的 metadata 中。
        page = getattr(metadata, "page_number", None)
        if page is not None:
            page_number = str(page)
        html = getattr(metadata, "text_as_html", None)
        if html:
            table_html = str(html)
    return ParsedElement(
        category=category,
        text=text,
        page_number=page_number,
        table_html=table_html,
    )


def elements_to_chunks(
    elements: Iterable[Any],
    *,
    document_id: str,
    title: str,
    category: DocumentCategory,
    source: str,
    policy_version: str = "v1",
) -> list[RetrievedChunk]:
    """将 Unstructured 元素流整理成可检索的 RetrievedChunk 列表。

    普通正文先进入 buffer，遇到标题、表格、图片或文件结尾时再批量切块；
    表格与有文字说明的图片单独成块，以保留它们的结构和元素类型。
    """
    # 调用链：parse_path -> elements_to_chunks -> flush_buffer/_window
    # -> _build_chunk -> stable_chunk_id。
    chunks: list[RetrievedChunk] = []
    # 当前章节名。遇到 Title 元素后更新，之后产生的 chunk 都归属该章节。
    section = "body"
    # 连续的 NarrativeText、ListItem 等普通文字先暂存在这里，稍后合并切块。
    buffer: list[ParsedElement] = []

    def flush_buffer() -> None:
        """把当前连续正文合并、按窗口切分，并追加到外层 chunks。"""
        nonlocal buffer
        if not buffer:
            return
        # 将连续文字元素拼成正文，忽略纯空白元素。
        body = "\n".join(item.text.strip() for item in buffer if item.text.strip())
        pages = [item.page_number for item in buffer if item.page_number]
        types = {item.category for item in buffer}
        # 缓冲区只有一种元素类型时保留它；混合类型统一记为 NarrativeText。
        element_type = types.pop() if len(types) == 1 else "NarrativeText"
        # 一个正文块目前只记录缓冲区中第一个可用页码。
        page_number = pages[0] if pages else ""
        # 长正文按 500 字窗口切分，相邻窗口保留 60 字重叠。
        for piece in _window(body, MAX_CHUNK_CHARS, OVERLAP_CHARS):
            chunks.append(
                _build_chunk(
                    document_id=document_id,
                    title=title,
                    category=category,
                    source=source,
                    policy_version=policy_version,
                    content=piece,
                    section=section,
                    # 使用当前文档已有块数作为全局序号，序号从 0 开始连续递增。
                    chunk_index=len(chunks),
                    parser="unstructured",
                    element_type=element_type,
                    page_number=page_number,
                )
            )
        # 已经写入 chunks，清空缓冲区以收集下一段正文。
        buffer = []

    for raw in elements:
        # 先统一第三方元素类型，后续逻辑只依赖 ParsedElement。
        element = coerce_element(raw)
        kind = element.category
        # 页眉、页脚和分页符不承载有效知识，直接丢弃。
        if kind in _SKIP_CATEGORIES:
            continue
        if kind in _TITLE_CATEGORIES:
            # 标题意味着上一章节结束：先输出已有正文，再切换当前 section。
            flush_buffer()
            heading = normalize_text(element.text, join_hard_breaks=False)
            if heading:
                section = heading
            continue
        if kind in _TABLE_CATEGORIES:
            # 表格不与前后正文混合，也不经过普通正文的窗口切分。
            flush_buffer()
            content = element.text.strip()
            if not content and not element.table_html:
                continue
            chunks.append(
                _build_chunk(
                    document_id=document_id,
                    title=title,
                    category=category,
                    source=source,
                    policy_version=policy_version,
                    content=content or element.table_html.strip(),
                    section=section,
                    # 表格即使超过 MAX_CHUNK_CHARS 也保持为一整块。
                    chunk_index=len(chunks),
                    parser="unstructured",
                    element_type="Table",
                    page_number=element.page_number,
                    table_html=element.table_html,
                )
            )
            continue
        if kind in _IMAGE_CATEGORIES:
            # 图片本身不能直接检索；只有解析器提取出说明文字或 OCR 文本时才建块。
            flush_buffer()
            content = element.text.strip()
            if not content:
                continue
            chunks.append(
                _build_chunk(
                    document_id=document_id,
                    title=title,
                    category=category,
                    source=source,
                    policy_version=policy_version,
                    content=content,
                    section=section,
                    chunk_index=len(chunks),
                    parser="unstructured",
                    element_type=kind,
                    page_number=element.page_number,
                )
            )
            continue
        if not element.text.strip():
            continue
        # 其余普通元素连续收集，等待标题、特殊元素或文件结尾触发 flush。
        buffer.append(element)
    # 文件结束后没有下一个标题触发 flush，因此必须手动输出最后一段正文。
    flush_buffer()
    return chunks


def parse_path(
    path: Path,
    *,
    document_id: str,
    title: str,
    category: DocumentCategory,
    settings: Settings,
    policy_version: str = "v1",
    partition_fn: PartitionFn | None = None,
) -> list[RetrievedChunk]:
    """解析一份知识文件，是 KnowledgeIngestor 调用的统一入口。

    优先使用传入的 ``partition_fn`` 或可用的 Unstructured；如果没有安装、未启用或
    解析失败，Markdown 文件会降级到内置标题切分，其他格式则返回空列表。
    """
    # 解析分叉点：
    # 1. Unstructured 可用：_partition_file -> elements_to_chunks -> _build_chunk
    # 2. Markdown 降级：_markdown_fallback -> chunk_markdown
    # 两条分支最终都产出带稳定 chunk_id 的 RetrievedChunk。
    # source 被写进 chunk.metadata，便于检索结果追溯到原文件。
    source = str(path)
    suffix = path.suffix.lower()
    # 注入 partition_fn 主要用于测试；正式运行则同时要求配置允许且依赖可导入。
    use_unstructured = partition_fn is not None or (
        unstructured_should_load(settings) and unstructured_available()
    )
    if use_unstructured:
        try:
            # 测试使用注入函数；正式运行交给 _partition_file() 调用 Unstructured。
            elements = (
                partition_fn(path) if partition_fn is not None else _partition_file(path, settings)
            )
            # Unstructured 的元素列表还不是检索数据，需要进一步整理成 RetrievedChunk。
            chunks = elements_to_chunks(
                elements,
                document_id=document_id,
                title=title,
                category=category,
                source=source,
                policy_version=policy_version,
            )
            # 非 Markdown 可能来自外部 PDF、Office 或 OCR，入库前执行敏感信息脱敏。
            return _maybe_redact(chunks, suffix)
        except Exception as exc:
            logger.warning(
                "unstructured_partition_failed",
                extra={"path": source, "error": str(exc)},
            )
            if suffix in MARKDOWN_SUFFIXES:
                # Unstructured 解析 Markdown 失败时，仍可用仓库内置解析器继续处理。
                return _markdown_fallback(
                    path,
                    document_id=document_id,
                    title=title,
                    category=category,
                    source=source,
                    policy_version=policy_version,
                )
            # PDF、Office 和图片没有内置解析器，Unstructured 失败后只能跳过该文件。
            return []
    if suffix in MARKDOWN_SUFFIXES:
        # 未启用或未安装 Unstructured 时，Markdown 直接走轻量内置解析。
        return _markdown_fallback(
            path,
            document_id=document_id,
            title=title,
            category=category,
            source=source,
            policy_version=policy_version,
        )
    # 非 Markdown 文件依赖 Unstructured；不可用时记录原因并跳过。
    logger.warning("skip_non_markdown_without_unstructured", extra={"path": source})
    return []


def _partition_file(path: Path, settings: Settings) -> list[Any]:
    """使用 Unstructured 自动识别文件类型并返回原始元素列表。"""
    partition = _resolve_partition()
    if partition is None:
        raise RuntimeError(_partition_error or "unstructured unavailable")
    kwargs: dict[str, Any] = {"filename": str(path)}
    if path.suffix.lower() in LAYOUT_SUFFIXES:
        # PDF/图片需要指定版面解析策略，并可配置中文、英文等 OCR 语言。
        kwargs["strategy"] = settings.unstructured_strategy
        langs = ocr_languages(settings.unstructured_ocr_languages)
        if langs:
            kwargs["languages"] = langs
    return list(partition(**kwargs))


def _markdown_fallback(
    path: Path,
    *,
    document_id: str,
    title: str,
    category: DocumentCategory,
    source: str,
    policy_version: str,
) -> list[RetrievedChunk]:
    """读取 Markdown 文本，并用仓库内置的标题和滑动窗口规则切块。"""
    # utf-8-sig 同时兼容普通 UTF-8 和带 BOM 的 UTF-8 Markdown。
    text = path.read_text(encoding="utf-8-sig")
    # Markdown 路径的切块与稳定 ID 全部在 chunking.chunk_markdown 内完成。
    return chunk_markdown(
        text,
        document_id=document_id,
        title=title,
        category=category,
        source=source,
        policy_version=policy_version,
    )


def _build_chunk(
    *,
    document_id: str,
    title: str,
    category: DocumentCategory,
    source: str,
    policy_version: str,
    content: str,
    section: str,
    chunk_index: int,
    parser: str,
    element_type: str,
    page_number: str = "",
    table_html: str = "",
) -> RetrievedChunk:
    """清洗一段解析结果，并补齐统一的文本块字段和来源元数据。"""
    # 表格保留换行来维持行结构；普通正文可以合并硬换行，减少排版噪声。
    join_hard_breaks = element_type != "Table"
    normalized = normalize_text(content, join_hard_breaks=join_hard_breaks)
    # metadata 保存解析方式和元素类型，便于调试、展示或后续过滤。
    metadata = {
        "source": source,
        "parser": parser,
        "element_type": element_type,
    }
    if page_number:
        metadata["page_number"] = page_number
    if table_html:
        # HTML 仅作辅助，不让超大表格无限撑大元数据。
        metadata["table_html"] = table_html[:TABLE_HTML_MAX_CHARS]
    return RetrievedChunk(
        # document_id + chunk_index 生成稳定 ID，重复入库同一文件时 ID 不变。
        chunk_id=stable_chunk_id(document_id, chunk_index),
        document_id=document_id,
        title=title,
        content=normalized,
        score=0.0,
        category=category,
        section=normalize_text(section, join_hard_breaks=False) or section,
        chunk_index=chunk_index,
        policy_version=policy_version,
        metadata=metadata,
        source="ingest",
    )


def _maybe_redact(chunks: list[RetrievedChunk], suffix: str) -> list[RetrievedChunk]:
    """对非 Markdown 来源执行手机号、邮箱等敏感信息脱敏。"""
    # 仓库维护的 Markdown 被视为受控知识源，保持原文；外部格式逐块脱敏。
    if suffix in MARKDOWN_SUFFIXES:
        return chunks
    # 脱敏发生在 _build_chunk 之后、入库之前，不会改变 chunk_id。
    return [redact_chunk_pii(chunk) for chunk in chunks]
