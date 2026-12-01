"""Reciprocal Rank Fusion.

RRF(d) = sum_i 1 / (k + rank_i(d))

k=60 is the original Cormack, Clarke, Buettcher default. We use rank rather
than raw scores because BM25 and cosine are not on the same scale.
Duplicate chunk_ids are merged; first-seen metadata wins, scores are fused.
"""

from __future__ import annotations

from app.core.constants import DEFAULT_RRF_K
from app.schemas.retrieval import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    # 每个子列表必须已经按该路检索器自己的分数排好序；本函数只读取列表位置。
    if k <= 0:
        raise ValueError("RRF k must be positive")
    # scores 累加同一 chunk_id 在各路中的倒数排名贡献。
    scores: dict[str, float] = {}
    # canonical 保存每个 chunk_id 第一次出现时的对象，后续只累加分数、不替换元数据。这个canonical用于下面的Python稳定排序
    canonical: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        # RRF 的 rank 从 1 开始；这里不读取 chunk.rank，也不使用原始 score。
        for rank_position, chunk in enumerate(ranked, start=1):
            # 同一块被多路召回时，两路贡献相加，体现“多路共识”。
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank_position)
            if chunk.chunk_id not in canonical:
                # 深拷贝避免后续改写 score/rank/source 时污染检索器返回的原对象。
                canonical[chunk.chunk_id] = chunk.model_copy(deep=True)
    fused = []
    # Python 排序稳定：融合分相同时，也要决出一个先后，这里保留 chunk_id 第一次进入 scores 的顺序，用到canonical。
    for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        chunk = canonical[chunk_id]
        # 用融合分覆盖该路原来的 BM25/向量分数，并标记最终来源。
        chunk.score = score
        chunk.source = "rrf"
        fused.append(chunk)
    # 最终 rank 是融合后的名次，从 1 重新编号，供后续精排和展示使用。
    for index, chunk in enumerate(fused, start=1):
        chunk.rank = index
    return fused
