"""Offline eval harness for resume-quantifiable metrics.

python -m eval.runner --task all --llm
python -m eval.runner --task intent --llm
python -m eval.runner --task retrieval
python -m eval.runner --task generation --llm
python -m eval.runner --task e2e --llm
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.metrics import (
    accuracy,
    classification_report,
    hit_at_k,
    mrr,
    percentile,
    precision_at_k,
    recall_at_k,
)

ROOT = Path(__file__).resolve().parents[1]
# 三套固定数据集：意图、检索与生成共用、端到端；评测只从这里读取样本。
INTENT_PATH = ROOT / "eval/dataset/intent_100.jsonl"
RAG_PATH = ROOT / "eval/dataset/rag_eval.jsonl"
E2E_PATH = ROOT / "eval/dataset/e2e_eval.jsonl"
# 报告是本地运行产物；仓库忽略 eval/reports，稳定口径另存于 MEASURED.md。
REPORT_DIR = ROOT / "eval/reports"


def load_jsonl(path: Path) -> list[dict]:
    # JSONL 约定一行一个样本；空行跳过，某行不是合法 JSON 时会直接抛错。
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    # 保持文件顺序，便于 mismatches 与原始样本按下标对应。
    return rows


def _doc_stem(document_id: str) -> str:
    # 切片 ID 形如“文档名_序号”，去掉最后一个下划线后缀即可还原文档名。
    return document_id.rsplit("_", 1)[0]


def _unique_stems(chunks) -> list[str]:
    # 检索金标是文档名而非切片 ID；同一文档的多个切片只保留首次出现的一次。
    stems: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        stem = _doc_stem(chunk.document_id)
        if stem not in seen:
            seen.add(stem)
            # 保留首次出现的顺序，后续 @k 才等价于“文档排名”。
            stems.append(stem)
    return stems


def _summarize_scores(values: list[float]) -> dict:
    # 这里聚合的是“每个 query 一个分数”的列表，输出跨样本的均值与极值。
    # mean 用于对照表，min/max 是同一批样本上的观测范围，不是置信区间或提升幅度。
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(sum(values) / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    # 空关键词表示该样本不检查；非空时使用 AND 语义，必须每个关键词都出现。
    if not keywords:
        return True
    return all(word in answer for word in keywords)


def eval_intent_rules() -> dict:
    # 规则基线不调用 LLM；它与 intent_100.jsonl 的金标逐条配对。
    from app.agents.nodes.intent import rule_based_intent

    rows = load_jsonl(INTENT_PATH)
    # pairs 的元素是（金标，预测），accuracy 只比较这两个字符串。
    pairs = [(row["intent"], rule_based_intent(row["query"]).label.value) for row in rows]
    return {
        "backend": "rules",
        "prompt_version": "intent_rules_v1",
        "n": len(pairs),
        "accuracy": round(accuracy(pairs), 4),
        "per_label": {k: round(v, 4) for k, v in classification_report(pairs).items()},
    }


async def eval_intent_llm(*, version: str, overlay: bool) -> dict:
    # 同一批数据切换 prompt 版本与覆盖层开关，用于做版本消融对照。
    from app.agents.nodes.intent import IntentClassifier
    from app.config.settings import get_settings
    from app.prompts.intent import INTENT_SYSTEM, INTENT_SYSTEM_V1, INTENT_SYSTEM_V2
    from app.providers.deepseek import DeepSeekProvider

    settings = get_settings()
    if not settings.llm_configured:
        raise SystemExit("DEEPSEEK_API_KEY missing")
    # 版本只切换 system prompt；overlay 决定分类器是否再经过高精度覆盖层。
    if version == "intent_v1":
        system = INTENT_SYSTEM_V1
    elif version == "intent_v2":
        system = INTENT_SYSTEM_V2
    else:
        system = INTENT_SYSTEM
    # overlay=False 时这是纯 LLM 行；v3 传入 True，因此生产 100% 含覆盖层修正。
    classifier = IntentClassifier(
        DeepSeekProvider(settings),
        system_prompt=system,
        prompt_version=version,
        apply_overlay=overlay,
    )
    rows = load_jsonl(INTENT_PATH)
    # 并发上限 4，避免 100 条请求同时打满外部 API。
    semaphore = asyncio.Semaphore(4)
    errors = 0

    async def _one(row: dict) -> tuple[str, str]:
        nonlocal errors
        async with semaphore:
            try:
                pred = (await classifier.classify(row["query"])).label.value
                return row["intent"], pred
            except Exception:
                errors += 1
                # 单条异常记为 ERROR 并继续，最终会作为错误预测拉低 accuracy。
                return row["intent"], "ERROR"

    pairs = list(await asyncio.gather(*[_one(row) for row in rows]))
    mismatches = [
        {"query": rows[i]["query"], "gold": gold, "pred": pred}
        for i, (gold, pred) in enumerate(pairs)
        if gold != pred
    ]
    return {
        "backend": "deepseek",
        "prompt_version": version,
        "overlay": overlay,
        "n": len(pairs),
        "errors": errors,
        "accuracy": round(accuracy(pairs), 4),
        "per_label": {k: round(v, 4) for k, v in classification_report(pairs).items()},
        "mismatches": mismatches,
    }


def eval_intent_overlay() -> dict:
    # 单独评覆盖层；返回 None 表示它没有高置信判断，记为 NONE 并累计 uncovered。
    from app.agents.nodes.intent_overlay import high_precision_intent

    rows = load_jsonl(INTENT_PATH)
    pairs = []
    uncovered = 0
    for row in rows:
        pred = high_precision_intent(row["query"])
        if pred is None:
            uncovered += 1
            pairs.append((row["intent"], "NONE"))
        else:
            pairs.append((row["intent"], pred.value))
    return {
        "backend": "overlay",
        "prompt_version": "intent_overlay_v1",
        "n": len(pairs),
        "uncovered": uncovered,
        "accuracy": round(accuracy(pairs), 4),
        "per_label": {k: round(v, 4) for k, v in classification_report(pairs).items()},
    }


async def eval_retrieval() -> dict:
    # 检索评测让 BM25、向量和混合检索共用同一知识库与同一批 query，只改变召回策略。
    from app.config.settings import get_settings
    from app.providers.embeddings import build_embedding_provider
    from app.providers.reranker import CrossEncoderRerankProvider, LexicalRerankProvider
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.ingest import ingest_to_memory
    from app.retrieval.reranker import DocumentReranker
    from app.retrieval.vector import VectorRetriever

    settings = get_settings()
    # 建库与查询必须复用同一个 embedder；模型不同会让两侧向量落在不可比较的空间。
    embedder = build_embedding_provider(settings)
    dense_backend = getattr(embedder, "backend", "vector")
    # 哈希后端只是可运行性降级；单独命名后不会把约 3% 的命中率误报成语义模型能力。
    vector_label = "hash-vector" if dense_backend == "hash" else dense_backend
    hybrid_label = f"bm25+{vector_label}+rrf"
    bm25, store, _ = await ingest_to_memory("knowledge", embedder)
    vector = VectorRetriever(store, embedder)
    # rrf_k=60 与线上配置保持一致；该值也是报告口径的一部分。
    hybrid = HybridRetriever(bm25, vector, rrf_k=60)
    rows = load_jsonl(RAG_PATH)
    # rag_eval.jsonl 同时提供检索金标和生成答案关键词；本函数只使用 relevant_doc_ids。

    async def _run(name: str, retrieve) -> dict:
        # 每个查询先算一组单样本分数，最后再对其他查询做 mean/min/max。
        precs1, recalls3, hits1, hits3, mrrs = [], [], [], [], []
        for row in rows:
            chunks = await retrieve(row["query"])
            # 切片按文档去重并保留首次出现顺序，使 @k 实际衡量文档排名。
            stems = _unique_stems(chunks)
            # 金标同样使用文档名，与 stems 的粒度一致。
            relevant = set(row["relevant_doc_ids"])
            precs1.append(precision_at_k(relevant, stems, 1))
            recalls3.append(recall_at_k(relevant, stems, 3))
            hits1.append(hit_at_k(relevant, stems, 1))
            hits3.append(hit_at_k(relevant, stems, 3))
            mrrs.append(mrr(relevant, stems))
        return {
            "backend": name,
            "n": len(rows),
            "precision_at_1": _summarize_scores(precs1),
            "recall_at_3": _summarize_scores(recalls3),
            "hit_at_1": _summarize_scores(hits1),
            "hit_at_3": _summarize_scores(hits3),
            "mrr": _summarize_scores(mrrs),
        }

    async def _bm25(query: str):
        # 三套基础系统统一取 top 5；这样 BM25、向量、RRF 的对比只改变召回方式。
        return bm25.search(query, top_k=5)

    async def _vector(query: str):
        return await vector.search(query, top_k=5)

    async def _hybrid(query: str):
        return await hybrid.retrieve(query, top_k=5)

    # 三行先落基线：BM25、单路 dense、RRF；Cross-Encoder 行稍后追加，顺序即消融顺序。
    systems = [
        await _run("bm25", _bm25),
        await _run(vector_label, _vector),
        await _run(hybrid_label, _hybrid),
    ]
    ce_provider = CrossEncoderRerankProvider(settings)
    # 只有真实加载成功才追加第四行；加载失败不能生成一个名义上的 CE 数字。
    if ce_provider.available:
        reranker = DocumentReranker(ce_provider)

        async def _hybrid_cross_encoder(query: str):
            # 混合检索先取 8 条候选，精排后只保留 5 条；top_k 与 top_n 属于两个阶段。
            fused = await hybrid.retrieve(query, top_k=8)
            return await reranker.rerank(query, fused, top_n=5)

        systems.append(await _run("hybrid+cross-encoder", _hybrid_cross_encoder))
        note = (
            f"Rerank is local Cross-Encoder ({settings.cross_encoder_model}). "
            f"Dense side is {vector_label}."
        )
    else:
        # 没有 Cross-Encoder 时保留一条可运行路径，但名字明确写 lexical-fallback。
        fallback = DocumentReranker(LexicalRerankProvider())

        async def _hybrid_lexical(query: str):
            fused = await hybrid.retrieve(query, top_k=8)
            return await fallback.rerank(query, fused, top_n=5)

        systems.append(await _run("hybrid+lexical-fallback", _hybrid_lexical))
        # 这不是 Cross-Encoder；报告不能把它与 hybrid+cross-encoder 混为一谈。
        # Kept out of the f-string on purpose: a backslash inside an f-string
        # expression is a SyntaxError on Python 3.11 (PEP 701 landed in 3.12).
        rerank_hint = ce_provider.load_error or 'pip install -e ".[rerank]"'
        note = (
            "Cross-Encoder not loaded; hybrid+cross-encoder skipped. "
            f"{rerank_hint}. "
            "Lexical fallback is CI-only, not a Cross-Encoder."
        )
    return {
        # note 记录 dense 与 rerank 的真实后端，指标数字必须和这些条件一起引用。
        "n": len(rows),
        "dense_backend": vector_label,
        "local_embedding_configured": settings.local_embedding_configured,
        "cross_encoder_configured": settings.cross_encoder_configured,
        "cross_encoder_available": ce_provider.available,
        # 模型名来自配置；引用指标时必须与实测记录一致，不能凭印象替换成别的模型。
        "cross_encoder_model": settings.cross_encoder_model,
        "note": note,
        "systems": systems,
    }


async def _generate_answer(llm, query: str, evidence: str) -> str:
    from app.agents.nodes.generate import AnswerPayload
    from app.prompts.answer import ANSWER_SYSTEM, ANSWER_USER
    from app.providers.json_parser import parse_model

    response = await llm.generate(
        [
            {"role": "system", "content": ANSWER_SYSTEM},
            {
                "role": "user",
                "content": ANSWER_USER.format(
                    query=query,
                    resolved_query=query,
                    conversation="{}",
                    intent="faq_policy",
                    strategy="single",
                    evidence=evidence,
                    tool_results="(无)",
                ),
            },
        ],
        temperature=0.0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )
    return parse_model(response.content, AnswerPayload).answer


async def eval_generation() -> dict:
    from app.config.settings import get_settings
    from app.guardrails.hallucination import FaithfulnessChecker
    from app.providers.deepseek import DeepSeekProvider
    from app.providers.embeddings import build_embedding_provider
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.ingest import ingest_to_memory
    from app.retrieval.vector import VectorRetriever

    settings = get_settings()
    if not settings.llm_configured:
        raise SystemExit("DEEPSEEK_API_KEY missing")
    llm = DeepSeekProvider(settings)
    # 同一个 DeepSeek 实例既生成答案又担任忠实度裁判，结果会偏乐观。
    checker = FaithfulnessChecker(llm)
    embedder = build_embedding_provider(settings)
    bm25, store, _ = await ingest_to_memory("knowledge", embedder)
    retriever = HybridRetriever(bm25, VectorRetriever(store, embedder), rrf_k=60)
    rows = load_jsonl(RAG_PATH)
    semaphore = asyncio.Semaphore(3)

    naive_supported = 0
    rag_supported = 0
    checked_supported = 0
    naive_keyword = 0
    rag_keyword = 0
    checked_keyword = 0
    naive_hallucinated = 0
    rag_hallucinated = 0
    checked_hallucinated = 0
    # 三组计数对应同一条链路上的三个消融档，不是三个独立模型。

    async def _one(row: dict) -> None:
        nonlocal naive_supported, rag_supported, checked_supported
        nonlocal naive_keyword, rag_keyword, checked_keyword
        nonlocal naive_hallucinated, rag_hallucinated, checked_hallucinated
        async with semaphore:
            chunks = await retriever.retrieve(row["query"], top_k=5)
            # 上游只返回 5 条，所以这里的 [:6] 不会额外增加证据；保留为上限表达。
            evidence = (
                "\n\n".join(f"[{c.chunk_id}] {c.content}" for c in chunks[:6]) or "(无检索结果)"
            )
            # naive 完全没有证据；RAG 使用检索证据。二者复用 _generate_answer。
            naive = await _generate_answer(llm, row["query"], "(无检索结果)")
            rag = await _generate_answer(llm, row["query"], evidence)
            # 两份答案各做一次忠实度判断；supported=False 计入幻觉。
            naive_judge = await checker.check(
                query=row["query"], answer=naive, chunks=chunks, tool_results_text=""
            )
            rag_judge = await checker.check(
                query=row["query"], answer=rag, chunks=chunks, tool_results_text=""
            )
            checked = rag
            checked_judge = rag_judge
            # 自纠错是条件分支：只有 RAG 首答被判不支持时才多问模型一次。
            if not rag_judge.supported:
                from app.agents.nodes.faithfulness import self_correct_answer

                checked, checked_judge, _ = await self_correct_answer(
                    llm=llm,
                    checker=checker,
                    query=row["query"],
                    answer=rag,
                    chunks=chunks,
                    tool_results_text="",
                    first_result=rag_judge,
                )
            keywords = row.get("gold_answer_contains") or []
            # 关键词命中是独立于裁判的硬指标；必须所有关键词都出现才算命中。
            if naive_judge.supported:
                naive_supported += 1
            else:
                naive_hallucinated += 1
            if rag_judge.supported:
                rag_supported += 1
            else:
                rag_hallucinated += 1
            if checked_judge.supported:
                checked_supported += 1
            else:
                checked_hallucinated += 1
            if _keyword_hit(naive, keywords):
                naive_keyword += 1
            if _keyword_hit(rag, keywords):
                rag_keyword += 1
            if _keyword_hit(checked, keywords):
                checked_keyword += 1
            # 自纠错只改不被支持的答案，不补标准关键词；关键词命中不保证随忠实度上升。

    await asyncio.gather(*[_one(row) for row in rows])
    n = len(rows)
    # 三个比例的分母都是样本数 n；faithfulness 与 hallucination_rate 互补。
    naive_h = naive_hallucinated / n
    checked_h = checked_hallucinated / n
    # 相对下降以 naive 的幻觉率为基准；基准为 0 时约定为 0，避免除零。
    drop = ((naive_h - checked_h) / naive_h) if naive_h else 0.0
    # 对比端是 naive 与 RAG+自纠错；引用“相对下降”时必须同时说明这两端配置。
    return {
        "n": n,
        "judge": "deepseek-faithfulness_v1",
        # 报告同时保留三组对照，避免只摘 RAG 的有利数字而省略 naive 基线。
        "naive_no_context": {
            "faithfulness": round(naive_supported / n, 4),
            "hallucination_rate": round(naive_h, 4),
            "keyword_hit": round(naive_keyword / n, 4),
        },
        "rag": {
            "faithfulness": round(rag_supported / n, 4),
            "hallucination_rate": round(rag_hallucinated / n, 4),
            "keyword_hit": round(rag_keyword / n, 4),
        },
        "rag_plus_self_check": {
            "faithfulness": round(checked_supported / n, 4),
            "hallucination_rate": round(checked_h, 4),
            "keyword_hit": round(checked_keyword / n, 4),
        },
        "hallucination_relative_drop": round(drop, 4),
        # 裁判与生成器同模型，hallucination 只表示“裁判判不支持”，不是人工真值。
        "note": "Hallucination = LLM judge supported=false. Relative drop is naive vs RAG+self-check.",
    }


async def eval_e2e() -> dict:
    import os

    # E2E 串行执行 16 条完整请求；临时放宽限流，避免被系统自身保护机制拦截。
    os.environ["RATE_LIMIT_PER_MINUTE"] = "1000"
    from app.config.settings import clear_settings_cache, get_settings
    from app.schemas.chat import ChatRequest
    from app.services.container import build_container

    clear_settings_cache()
    settings = get_settings().model_copy(update={"knowledge_profile": "legacy"})
    if not settings.llm_configured:
        raise SystemExit("DEEPSEEK_API_KEY missing")
    container = await build_container(settings, seed=True)
    rows = load_jsonl(E2E_PATH)
    # 四类延迟都按“每样本一个数”收集，最后统一取分位；空列表由 percentile 返回 0。
    latencies: list[float] = []
    intent_ms: list[float] = []
    retrieval_ms: list[float] = []
    llm_ms: list[float] = []
    tool_ms: list[float] = []
    refuse_ok = 0
    refuse_n = 0
    keyword_ok = 0
    keyword_n = 0
    toolish_ok = 0
    toolish_n = 0
    details = []
    try:
        for row in rows:
            request = ChatRequest(message=row["query"], user_id=row.get("user_id") or "u_demo")
            started = time.perf_counter()
            response = await container.chat_service.chat(request, trace_id=f"eval_{row['id']}")
            total_ms = (time.perf_counter() - started) * 1000
            # 优先采用服务端 LatencyBreakdown 的总耗时；缺失时才用客户端计时兜底。
            latencies.append(response.latency.total_ms or total_ms)
            intent_ms.append(response.latency.intent_ms)
            retrieval_ms.append(response.latency.retrieval_ms)
            llm_ms.append(response.latency.llm_ms)
            tool_ms.append(response.latency.tool_ms)
            if row.get("expect_refused"):
                # 分母只包含期望拒答的样本，普通问答不能拉高或拉低拒答率。
                refuse_n += 1
                if response.refused:
                    refuse_ok += 1
            keywords = row.get("expect_keywords") or []
            if keywords:
                # 分母只包含配置了关键词的样本；空关键词样本不参与该指标。
                keyword_n += 1
                if _keyword_hit(response.answer, keywords):
                    keyword_ok += 1
            if any(token in row["query"] for token in ("ORD", "库存", "取消")):
                # 先按问题中的 ORD、库存、取消挑出“应走工具”的样本。
                toolish_n += 1
                # 命中条件是启发式：答案含订单号或库存，或系统产生了待确认动作。
                # 它没有校验具体工具名和参数，因此只能当链路冒烟指标。
                if "ORD" in response.answer or response.pending_action or "库存" in response.answer:
                    toolish_ok += 1
            details.append(
                {
                    "id": row["id"],
                    "refused": response.refused,
                    "strategy": response.strategy.value if response.strategy else None,
                    "intent": response.intent.value if response.intent else None,
                    "latency_ms": round(latencies[-1], 1),
                }
            )
    finally:
        await container.aclose()
    return {
        # P95 是离散分位；n=16 时它只是排序后的某个实测值，不能当成稳定的线上分位。
        "n": len(rows),
        "refuse_accuracy": round(refuse_ok / refuse_n, 4) if refuse_n else None,
        "keyword_hit": round(keyword_ok / keyword_n, 4) if keyword_n else None,
        "tool_path_hit": round(toolish_ok / toolish_n, 4) if toolish_n else None,
        # 分段 P50 对全部 16 条求值；未走检索或工具的样本以 0 参与，中位数可能为 0。
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0,
            "intent_p50": round(percentile(intent_ms, 50), 1),
            "retrieval_p50": round(percentile(retrieval_ms, 50), 1),
            "llm_p50": round(percentile(llm_ms, 50), 1),
            "tool_p50": round(percentile(tool_ms, 50), 1),
        },
        "cases": details,
    }


def _resume_bullets(report: dict) -> list[str]:
    # 这里只格式化已有报告，不重新计算；摘要必须保留 n、backend 和裁判口径。
    bullets = []
    intent_rules = report.get("intent_rules")
    intent_v1 = report.get("intent_v1")
    intent_v2 = report.get("intent_v2")
    intent_v3 = report.get("intent_v3")
    overlay = report.get("intent_overlay")
    if intent_v3:
        # 意图摘要保留规则基线、v1/v2 与 v3+覆盖层，避免只报最高分。
        parts = [f"intent_v3+overlay {intent_v3['accuracy']:.1%}"]
        if intent_v2:
            parts.insert(0, f"intent_v2 {intent_v2['accuracy']:.1%}")
        if intent_v1:
            parts.insert(0, f"intent_v1 {intent_v1['accuracy']:.1%}")
        extra = f"；规则 {intent_rules['accuracy']:.1%}" if intent_rules else ""
        if overlay:
            extra += f"；仅覆盖层 {overlay['accuracy']:.1%}"
        bullets.append(f"意图识别：{intent_v3['n']} 条 " + " → ".join(parts) + extra)
    retrieval = report.get("retrieval")
    if retrieval:
        bm25 = next((s for s in retrieval["systems"] if s["backend"] == "bm25"), None)
        # dense 行显式排除 hybrid 与降级重排，避免把融合或 fallback 当成单路基线。
        dense = next(
            (
                s
                for s in retrieval["systems"]
                if s["backend"] not in {"bm25", "hybrid+cross-encoder", "hybrid+lexical-fallback"}
                and not str(s["backend"]).endswith("+rrf")
            ),
            None,
        )
        hybrid_rrf = next((s for s in retrieval["systems"] if s["backend"].endswith("+rrf")), None)
        cross_encoder = next(
            (s for s in retrieval["systems"] if s["backend"] == "hybrid+cross-encoder"), None
        )
        if bm25:
            bullets.append(
                f"BM25 Precision@1 {bm25['precision_at_1']['mean']:.1%}，Recall@3 {bm25['recall_at_3']['mean']:.1%}，MRR {bm25['mrr']['mean']:.2f}"
            )
        if dense:
            bullets.append(
                f"{dense['backend']} Precision@1 {dense['precision_at_1']['mean']:.1%}，"
                f"Recall@3 {dense['recall_at_3']['mean']:.1%}"
            )
        if hybrid_rrf:
            # 即使 RRF 与单路数字相同也照实输出，不能为了叙事删掉零增益结果。
            bullets.append(
                f"{hybrid_rrf['backend']} Precision@1 {hybrid_rrf['precision_at_1']['mean']:.1%}，"
                f"Recall@3 {hybrid_rrf['recall_at_3']['mean']:.1%}"
            )
        if cross_encoder:
            bullets.append(
                f"Hybrid+Cross-Encoder Precision@1 {cross_encoder['precision_at_1']['mean']:.1%}，"
                f"Recall@3 {cross_encoder['recall_at_3']['mean']:.1%}"
            )
    gen = report.get("generation")
    if gen:
        naive = gen["naive_no_context"]
        rag = gen["rag"]
        checked = gen["rag_plus_self_check"]
        bullets.append(
            f"Faithfulness：无检索 {naive['faithfulness']:.0%} → RAG {rag['faithfulness']:.0%} → RAG+自纠错 {checked['faithfulness']:.0%}"
        )
        bullets.append(
            f"幻觉率：无检索 {naive['hallucination_rate']:.0%} → RAG+自纠错 {checked['hallucination_rate']:.0%}，相对下降 {gen['hallucination_relative_drop']:.0%}"
        )
    e2e = report.get("e2e")
    if e2e:
        lat = e2e["latency_ms"]
        bullets.append(
            f"E2E {e2e['n']} 条：P50 {lat['p50']}ms / P95 {lat['p95']}ms；拒答准确率 {e2e['refuse_accuracy']}；关键词命中 {e2e['keyword_hit']}"
        )
    return bullets


async def run_all(*, llm: bool) -> dict:
    # 不依赖外部模型的规则、覆盖层和检索总是运行；--llm 只追加 LLM 相关任务。
    report: dict = {
        "generated_at": datetime.now(UTC).isoformat(),
        "intent_rules": eval_intent_rules(),
        "intent_overlay": eval_intent_overlay(),
        "retrieval": await eval_retrieval(),
    }
    if llm:
        # v1/v2 关闭覆盖层，v3 打开；三者使用同一批 intent_100 样本做版本消融。
        report["intent_v1"] = await eval_intent_llm(version="intent_v1", overlay=False)
        report["intent_v2"] = await eval_intent_llm(version="intent_v2", overlay=False)
        # intent_v3 是“LLM + 覆盖层”；引用 100% 时必须说明覆盖层，不能写成纯模型能力。
        report["intent_v3"] = await eval_intent_llm(version="intent_v3", overlay=True)
        report["generation"] = await eval_generation()
        report["e2e"] = await eval_e2e()
    report["resume_bullets"] = _resume_bullets(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["all", "intent", "retrieval", "generation", "e2e"],
        default="all",
    )
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()

    async def _go() -> dict:
        if args.task == "all":
            return await run_all(llm=args.llm)
        if args.task == "intent":
            result: dict[str, Any] = {
                "intent_rules": eval_intent_rules(),
                "intent_overlay": eval_intent_overlay(),
            }
            if args.llm:
                result["intent_v1"] = await eval_intent_llm(version="intent_v1", overlay=False)
                result["intent_v2"] = await eval_intent_llm(version="intent_v2", overlay=False)
                result["intent_v3"] = await eval_intent_llm(version="intent_v3", overlay=True)
            result["resume_bullets"] = _resume_bullets(result)
            return result
        if args.task == "retrieval":
            return {"retrieval": await eval_retrieval()}
        if args.task == "generation":
            return {"generation": await eval_generation()}
        return {"e2e": await eval_e2e()}

    report = asyncio.run(_go())
    # 报告是单次运行快照；不同日期、模型或降级路径的数字不能拼成一组消融。
    # 报告只写本地 JSON，不写业务数据库；eval/reports 被 .gitignore 忽略。
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # 带时间戳的文件保留每次运行，latest.json 方便脚本读取最近一次结果。
    path = REPORT_DIR / f"{args.task}_{stamp}.json"
    latest = REPORT_DIR / "latest.json"
    text = json.dumps(report, ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")
    latest.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
