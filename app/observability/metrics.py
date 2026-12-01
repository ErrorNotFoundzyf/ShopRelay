"""In-process Prometheus metrics. Redis is not required for this."""

from prometheus_client import Counter, Histogram

# 这些对象是进程级单例；名称和标签维度在进程生命周期内固定。
# 标签值必须来自有限集合，不要把 user_id、trace_id、订单号等高基数字段放进 labels。
REQUESTS = Counter(
    "cs_requests_total",
    "Chat requests",
    ["strategy", "intent", "status"],
)
# 端到端秒数；最高桶为 16 秒，超过 16 秒的观测落入 +Inf，无法再细分上限。
REQUEST_LATENCY = Histogram(
    "cs_request_latency_seconds",
    "End-to-end chat latency",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)
# 分阶段秒数；最高桶为 8 秒。当前只打 intent/retrieval/llm，tool/rerank 尚未接入。
# 各 stage 是不同节点的局部耗时，不能简单相加当作端到端总耗时。
STAGE_LATENCY = Histogram(
    "cs_stage_latency_seconds",
    "Per-stage latency",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8),
)
# 工具调用按最终路径计数；status 取值见 executor：ok/denied/error/conflict/idempotent/fallback。
TOOL_CALLS = Counter("cs_tool_calls_total", "Tool invocations", ["tool", "status"])
# 目前只在 ChatService 里以 kind="total" 累加，不是 prompt/completion 分开统计。
TOKEN_USAGE = Counter("cs_tokens_total", "LLM tokens", ["kind"])
# 无标签计数器，统计首轮忠实度检查失败的次数；自纠错成功后也不会回退。
HALLUCINATION_FLAGS = Counter("cs_hallucination_flags_total", "Faithfulness failures")
# 策略分布；只记录有 strategy 的响应，和 REQUESTS 的 strategy 标签有重叠。
ROUTING = Counter("cs_routing_total", "Adaptive-RAG routing decisions", ["strategy"])
