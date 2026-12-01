"""Text normalisation, near-duplicate detection and PII redaction."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata

from app.core.security import mask_pii
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# 64 位 SimHash 的默认近重复阈值：汉明距离不超过 3 时只记录日志，不删除文本块。
NEAR_DUP_HAMMING = 3

# translate() 使用的删除表：移除零宽空格、BOM 和软连字符等不可见字符。
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)
# 删除制表/换行以外、可能干扰存储和检索的 ASCII 控制字符。
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 将同一行内的空格、制表符等连续空白统一成一个普通空格，但保留换行符。
_INLINE_SPACE = re.compile(r"[^\S\n]+")
# 三个及以上连续换行压缩成两个换行，即最多保留一个空行。
_MULTI_NEWLINE = re.compile(r"\n{3,}")
# PDF 等文件常把一行中文硬拆开；仅删除两侧都是汉字的单个换行。
_CJK_HARD_BREAK = re.compile(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])")


def normalize_text(text: str, *, join_hard_breaks: bool = True) -> str:
    """统一文本字符和空白格式，使同一内容更容易检索和去重。

    Args:
        text: 解析器得到的原始文字。
        join_hard_breaks: 是否合并汉字之间的换行；正文使用 True，表格使用 False。

    Returns:
        删除不可见字符、完成 NFKC 规范化并整理空白后的文本。
    """
    if not text:
        return ""
    # 例如删除 BOM、零宽空格；这些字符看不见，却会影响匹配和内容哈希。
    cleaned = text.translate(_ZERO_WIDTH)
    # NFKC 将全角数字/字母等兼容字符转为常用形式，例如 “７” -> “7”。
    # 它不会把中文数字“七”转换为阿拉伯数字“7”。
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # 删除可能来自文件解析过程的控制字符。
    cleaned = _CONTROL.sub("", cleaned)
    if join_hard_breaks:
        # “无理\n由”变成“无理由”；表格禁用该步骤以保留行结构。
        cleaned = _CJK_HARD_BREAK.sub("", cleaned)
    # 同一行的连续空白压成一个空格，连续空行最多保留一个。
    cleaned = _INLINE_SPACE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE.sub("\n\n", cleaned)
    # 去掉整段文本首尾的空格和换行。
    return cleaned.strip()


def content_sha1(text: str) -> str:
    """为完整正文生成稳定 SHA-1 摘要，用于判断内容是否完全相同。"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def simhash64(text: str) -> int:
    """根据相邻两个字符组成的特征，生成 64 位近似内容指纹。

    相似文本的 SimHash 往往只有少量二进制位不同，适合发现标点或少数字词有差异的
    近重复内容；这里自行实现以避免引入额外依赖。
    """
    if not text:
        return 0
    # “退货政策”拆成 [“退货”, “货政”, “政策”]；单字符文本直接使用自身。
    grams = [text[index : index + 2] for index in range(len(text) - 1)] or [text]
    # 每一位分别累计所有 2-gram 对该位的正负投票。
    weights = [0] * 64
    for gram in grams:
        # SHA-256 提供稳定哈希，这里只取前 64 位参与 SimHash。
        value = int.from_bytes(hashlib.sha256(gram.encode("utf-8")).digest()[:8], "big")
        for bit in range(64):
            weights[bit] += 1 if (value >> bit) & 1 else -1
    # 某一位总票数非负则将指纹对应位置为 1，否则保持 0。
    fingerprint = 0
    for bit, score in enumerate(weights):
        if score >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming64(left: int, right: int) -> int:
    """计算两个 64 位指纹有多少个二进制位不同。"""
    # 异或后为 1 的位就是差异位，bit_count() 统计这些位的数量。
    return (left ^ right).bit_count()


def redact_chunk_pii(chunk: RetrievedChunk) -> RetrievedChunk:
    """复制文本块，并遮蔽正文和表格 HTML 中的手机号、证件号等敏感信息。"""
    # 深拷贝后再修改，避免清洗过程污染调用方持有的原始 RetrievedChunk。
    updated = chunk.model_copy(deep=True)
    updated.content = mask_pii(updated.content)
    html = updated.metadata.get("table_html")
    if html:
        # 表格正文和 HTML 元数据都可能包含敏感信息，必须同时处理。
        updated.metadata["table_html"] = mask_pii(html)
    return updated


def dedupe_chunks(
    chunks: list[RetrievedChunk],
    *,
    near_dup_bits: int = NEAR_DUP_HAMMING,
) -> list[RetrievedChunk]:
    """删除正文完全相同的块，并记录跨文档近重复块但不删除它们。

    Args:
        chunks: 所有知识文件解析后汇总的文本块，列表顺序决定精确重复时保留哪一块。
        near_dup_bits: SimHash 汉明距离阈值；越大越容易被判断为近重复。

    Returns:
        删除精确重复项后的列表。近重复项仍会全部保留。
    """
    kept: list[RetrievedChunk] = []
    # SHA-1 摘要 -> 第一次出现该正文的 chunk_id。
    seen: dict[str, str] = {}
    for chunk in chunks:
        digest = content_sha1(chunk.content)
        if chunk.metadata.get("corpus_id"):
            # Identical wording under different provenance/applicability must not
            # erase a model/system-specific document or its citation identity.
            digest += repr(
                (
                    chunk.document_id,
                    chunk.section,
                    *(
                        chunk.metadata.get(key)
                        for key in (
                            "corpus_id",
                            "corpus_version",
                            "source_id",
                            "product_model",
                            "device_os",
                            "connection_type",
                            "symptom",
                        )
                    ),
                )
            )
        prior = seen.get(digest)
        if prior is not None:
            # 正文逐字符完全相同：保留先出现的块，记录日志并丢弃当前块。
            logger.info(
                "ingest_exact_duplicate_dropped",
                extra={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "kept_chunk_id": prior,
                },
            )
            continue
        seen[digest] = chunk.chunk_id
        kept.append(chunk)

    # 精确去重完成后，为保留下来的每一块计算近似指纹。
    fingerprints = [(chunk.document_id, chunk.chunk_id, simhash64(chunk.content)) for chunk in kept]
    for index, (doc_a, chunk_a, hash_a) in enumerate(fingerprints):
        # 只比较后续项，保证每一对文本块仅计算一次。
        for doc_b, chunk_b, hash_b in fingerprints[index + 1 :]:
            # 同一文档内相邻窗口本来就有重叠，只检查跨文档近重复，避免大量无意义日志。
            if doc_a == doc_b:
                continue
            distance = hamming64(hash_a, hash_b)
            if distance <= near_dup_bits:
                # 近重复可能是合法的相似政策，因此只记录以供审查，不自动删除。
                logger.info(
                    "ingest_near_duplicate",
                    extra={
                        "chunk_id_a": chunk_a,
                        "chunk_id_b": chunk_b,
                        "document_id_a": doc_a,
                        "document_id_b": doc_b,
                        "hamming": distance,
                    },
                )
    return kept
