"""Shared tokenisation helper."""

from __future__ import annotations

import re

try:
    import jieba
except ImportError:  # pragma: no cover
    # jieba 是可选依赖；缺失时不让模块导入失败，转到下方二元切分降级路径。
    jieba = None

_HAN = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Chinese-aware tokenizer.

    jieba is preferred. If unavailable, fall back to CJK bigrams + latin words
    so BM25 still has a working inverted index.
    """
    # 建库和查询都走这里；统一小写后，英文型号和订单号才能大小写不敏感地匹配。
    text = text.strip().lower()
    if not text:
        return []
    if jieba is not None:
        # 优先使用 jieba 的中文词边界；只过滤空白，标点仍可能作为 token 保留。
        # 当前未加载业务自定义词典，未登录领域词可能被切碎；二元降级则覆盖更高但噪声更多。
        return [token for token in jieba.lcut(text) if token.strip() and not token.isspace()]
    tokens: list[str] = []
    # 没有 jieba 时，连续汉字按重叠二元组切分，例如“退货政策” -> 退货/货政/政策。
    for block in _HAN.findall(text):
        if len(block) == 1:
            tokens.append(block)
        else:
            tokens.extend(block[i : i + 2] for i in range(len(block) - 1))
    # 英文和数字也单独切出，保证 ORD10001、SKU、2024 等精确串仍可被匹配。
    tokens.extend(_WORD.findall(text))
    return tokens
