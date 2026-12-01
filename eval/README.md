# 数据集与评测

仓库提供通用电商与耳机商城两套开发基准。两套语料、题目与评分口径分别管理。报告中的来源摘要可用于核对归档原始报告。

## 通用电商

语料位于 [`knowledge/`](../knowledge/)，覆盖订单、配送、退款、优惠等通用场景。

| 数据 | 用途 |
| --- | --- |
| [意图 100 条](dataset/intent_100.jsonl) | 意图识别准确率 |
| [检索与生成 65 条](dataset/rag_eval.jsonl) | 文档召回、重排序、忠实度和关键词覆盖 |
| [端到端 16 条](dataset/e2e_eval.jsonl) | 路由、拒答、工具路径和答复 |

[通用电商评测结果](results/legacy-commerce.json)来自 2026-10-27 的完整归档运行。检索单位是文档，精排使用 `BAAI/bge-reranker-base`。生成质量由同模型裁判评分。首页展示这套结果。

## 耳机商城

语料位于 [`corpora/headphones_commerce_v1/`](../corpora/headphones_commerce_v1/)。样本依据产品资料、模拟店铺政策与合成业务记录构造。

| 评测 | 数据 | 结果 |
| --- | --- | --- |
| 意图识别 | [100 条意图问题](dataset/headphones_commerce_v1/intent_development_100.jsonl) | [意图识别](results/headphone-intent.json) |
| 知识检索 | [60 条与证据标注](dataset/headphones_commerce_v1/retrieval_development_60_v2.jsonl) | [检索评测](results/headphone-retrieval.json) |
| 有据生成 | [24 条生成评分项](dataset/headphones_commerce_v1/generation_24.jsonl) | [生成评测](results/headphone-generation.json) |
| 多轮记忆 | [8 个场景、20 项事实](dataset/headphones_commerce_v1/memory.jsonl) | [记忆回放](results/headphone-memory.json) |
| 端到端 | [20 个场景、35 轮](dataset/headphones_commerce_v1/e2e_reviewed_20_v1.jsonl) · [评分规则](dataset/headphones_commerce_v1/e2e_reviewed_20_v1_rubric.jsonl) | [工程 35/35 · 语义通过 30/35](results/headphone-e2e.json) |

端到端为 2026-12-01 真实 API 运行。44 项必要事实均有证据和引用。语义统计按既定裁判格式兼容口径，5 轮为不确定。记忆回放通过 8/8 场景、20/20 项事实，衡量任务状态、历史事实和摘要操作。各报告保留原测量配置与适用范围。

## 运行评测

先用 `uv sync --locked --extra dev --extra rerank` 安装依赖。真实生成、意图识别和语义裁判需要配置 `DEEPSEEK_API_KEY`。语义检索使用已下载的本地 Embedding 与精排模型快照。

```bash
# 通用电商本地检索。配置 KNOWLEDGE_PROFILE=legacy
uv run python -m eval.runner --task retrieval

# 耳机数据校验与检索 smoke test，无需模型 API
uv run python -m eval.calibrated_e2e --validate-only
uv run python -m eval.retrieval_benchmark --mode smoke \
  --registry eval/dataset/headphones_commerce_v1/retrieval60_v2_manifest.json \
  --passage-k 5

# 耳机 60 条语义检索
uv run python -m eval.retrieval_benchmark --mode semantic \
  --registry eval/dataset/headphones_commerce_v1/retrieval60_v2_manifest.json \
  --passage-k 5 --query-scope \
  --embedding-path /path/to/bge-embedding \
  --reranker-path /path/to/bge-reranker \
  --output eval/reports/retrieval.json

# 8 场景记忆 API 回放
uv run python -m eval.layered_memory_e2e --memory-dataset \
  --embedding-path /path/to/bge-embedding \
  --reranker-path /path/to/bge-reranker \
  --output eval/reports/memory.json
```

35 轮端到端使用 `eval.calibrated_e2e`。先用 `--freeze-only --freeze eval/reports/e2e-freeze.json` 冻结输入和模型配置，再使用同一配置和 `--prefix eval/reports/e2e-run` 执行。两次命令都需要传入 `--embedding-path` 和 `--reranker-path`。评测输出默认放在本地 `eval/reports/`，公开结果单独存放于 [`eval/results/`](results/)。
