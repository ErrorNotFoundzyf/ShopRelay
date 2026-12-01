# 耳机场景验收规格 v1

`acceptance.jsonl` 是已确认业务范围的机器可读验收规格，不是已执行的模型评测结果。
它不使用旧店铺政策或旧相关文档 ID，也不由现有 `eval.runner` 默认加载。

- 型号：Sony WH-CH720N。
- `turns` 为场景中的用户输入示例；准备步骤和断言见 `checks`。
- `sources.json` 只登记来源 URL；不包含说明书全文或已分发语料。
- `source_ids` 仅为待核验的证据来源，不是已经标注完成的切片级检索金标。
- 自动评分前还需准备独立 fixture、逐轮工具/DB 预期、已核验片段及真实语料版本。
- 旧 181 条评测输入保持原位，本组不与其合并汇总。后续另建留出集。

当前对应的确定性工程回归见 `tests/unit/test_context_resolution.py`、
`tests/integration/test_conversation_memory.py`，不据此声称真实模型任务完成率。

第三批新增任务层回归：`tests/unit/test_troubleshooting_task.py`、
`tests/integration/test_task_persistence.py`。覆盖按需创建、补字段、纠正、已试步骤、恢复和事件版本，
并不代表这 20 个业务规格已经全部通过；资料金标和售后 fixture 仍需完善。

第四批新增 `retrieval.jsonl`：12 条小规模开发检索样本，与 `acceptance.jsonl` 的 20 条业务规格分别管理。相关文档 ID 对应 `corpora/headphones_v1/manifest.json` 的 13 张事实摘要卡，来源列表已补齐；10 条计算排序指标，2 条要求空结果。scope 由测试直接给出，并不评价自然语言解析。

运行 `python -m eval.headphones --write-report` 对比 BM25、hash 向量、混合和词面精排。报告记录版本、后端、逐样本结果及负例命中，保存在忽略跟踪的 `eval/reports/`。这是参与开发的小集合，不是独立留出集；hash 不具备语义嵌入能力，不能把分数作为真实模型质量、正式消融或完整业务验收结果。

旧 `eval.runner` 的 E2E 历史回归显式选择 legacy；其他历史检索/生成评测沿用原 `knowledge_dir`。它们不会将旧数据的相关 ID 套在新语料上。

## 带指纹的真实模型评测入口

新增 `benchmark_manifest.json` 固定现有开发样本和语料的指纹，`holdout=null` 表示独立留出集尚未准备，不能执行正式留出评测。12 条开发样本与 20 条业务规格保持原样。

新实验运行 `python -m eval.retrieval_benchmark --mode smoke --validate-only` 检查输入，或使用 `--mode semantic --embedding-path <本地向量模型目录> --reranker-path <本地精排模型目录> --write-report` 进行四组对比。真实模式禁止下载和静默降级，细节与指标限制见 [评测说明](../../../docs/implementation/09-rag-evaluation-baseline.md)。

未来金标可增加 `required_evidence_sets`：例如 `[["doc_a", "doc_b"], ["doc_c"]]` 表示同时命中 a+b 或命中等价的完整证据 c 均可；`relevant_doc_ids` 仍包含所有相关文档。没有这个标注时不计算完整证据覆盖率，不将任意命中偷换成证据充分。
