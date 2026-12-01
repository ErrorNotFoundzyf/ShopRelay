"""Offline evaluation metrics: accuracy, precision/recall@k, MRR and latency percentiles."""

from __future__ import annotations

from collections import defaultdict


def accuracy(pairs: list[tuple[str, str]]) -> float:
    # 空样本无法做除法；约定返回 0，聚合层同时保留 n 以便判断分数是否有意义。
    if not pairs:
        return 0.0
    # 逐条比较金标与预测，分母是全部样本数。
    return sum(gold == pred for gold, pred in pairs) / len(pairs)


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    # 只看前 k 条；先截断，后续所有计算都基于 top。
    top = retrieved[:k]
    # 检索结果可能不足 k 条，因此分母必须用实际返回条数 len(top)，不是固定 k。
    if not top:
        return 0.0
    # 返回列表中的相关项比例，衡量“拿到的内容有多少是对的”。
    return sum(item in relevant for item in top) / len(top)


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    # 金标为空时没有可覆盖的目标，约定为 0。
    if not relevant:
        return 0.0
    # 分母是全部相关文档数；分子只统计前 k 条中命中的那部分。
    return sum(item in relevant for item in retrieved[:k]) / len(relevant)


def hit_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    # 二元指标：前 k 条至少命中一个相关项就记 1，不关心命中几个或排在第几。
    return 1.0 if any(item in relevant for item in retrieved[:k]) else 0.0


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    # 排名从 1 开始；只返回首个相关项的倒数排名，后续命中不重复加分。
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], p: float) -> float:
    # 没有样本时返回 0，避免调用方聚合空列表出错。
    if not values:
        return 0.0
    ordered = sorted(values)
    # 将 p 映射到已排序数组的离散下标，并夹在合法范围内；不进行线性插值。
    index = min(len(ordered) - 1, max(0, round((p / 100) * (len(ordered) - 1))))
    return float(ordered[index])


def classification_report(pairs: list[tuple[str, str]]) -> dict[str, float]:
    # 按金标类别分组，统计组内预测正确的比例；这是 per-label accuracy，
    # 不等同于 sklearn 中同时包含 precision、recall、F1 的报告。
    by_label: dict[str, list[bool]] = defaultdict(list)
    for gold, pred in pairs:
        by_label[gold].append(gold == pred)
    # hits 是该金标类别下每条样本“预测是否正确”的布尔列表。
    return {label: (sum(hits) / len(hits) if hits else 0.0) for label, hits in by_label.items()}
