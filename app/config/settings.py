"""Environment-backed settings with a cached accessor."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):  # 配置类，规定了有那些配置项以及其类型和默认值
    """Environment-backed runtime configuration.

    Secrets stay in SecretStr so accidental str() / logs do not leak keys.
    """

    # .env 只负责本地默认值；Docker Compose 的 env_file/environment 会覆盖同名环境变量。
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # production 会影响模型/解析器的默认加载策略和日志级别，不应沿用 development。
    app_env: Literal["development", "testing", "production"] = "development"
    app_name: str = "adaptive-rag-cs"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    chat_api_tokens: dict[str, SecretStr] = Field(default_factory=dict, repr=False)
    demo_user_id: str = Field(default="u_demo", min_length=1, max_length=64, pattern=r"^[\w-]+$")

    @field_validator("chat_api_tokens")
    @classmethod
    def validate_chat_tokens(cls, tokens: dict[str, SecretStr]) -> dict[str, SecretStr]:
        """Reject ambiguous identities and weak or malformed static API credentials."""
        seen: set[str] = set()
        for user_id, secret in tokens.items():
            token = secret.get_secret_value()
            if not user_id or len(user_id) > 64 or user_id.strip() != user_id:
                raise ValueError("chat token user IDs must contain 1 to 64 non-padded characters")
            if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
                raise ValueError(
                    "chat tokens must contain at least 32 non-whitespace ASCII characters"
                )
            if token in seen:
                raise ValueError("chat tokens must be unique per user")
            seen.add(token)
        return tokens

    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3

    # Per process/provider instance. Local CPU/GPU models default to one active call.
    llm_max_concurrency: int = Field(default=4, ge=1, le=32)
    embedding_max_concurrency: int = Field(default=1, ge=1, le=16)
    rerank_max_concurrency: int = Field(default=1, ge=1, le=16)
    retrieval_max_concurrency: int = Field(default=4, ge=1, le=32)
    resource_max_queue: int = Field(default=16, ge=0, le=256)
    resource_queue_timeout_seconds: float = Field(default=5, gt=0, le=60)
    resource_work_timeout_seconds: float = Field(default=60, gt=0, le=300)
    # Opt in after measuring the deployment's CPU / remote-vector workload.
    retrieval_parallel_enabled: bool = False
    retrieval_query_concurrency: int = Field(default=2, ge=1, le=4)

    # 远端嵌入 API 配置；key 与 base_url 同时存在时才优先使用远端。
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = ""
    embedding_model: str = "bge-small-zh-v1.5"
    # 向量维度必须与嵌入模型输出以及 Qdrant collection 配置一致。
    embedding_dim: int = 512
    # 本地 BGE 模型配置；测试环境默认跳过下载，避免 CI 依赖模型权重。
    local_embedding_enabled: bool = True
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"
    local_embedding_device: str = ""
    local_embedding_force: bool = False

    # Cross-Encoder 精排配置：默认使用本地 BAAI/bge-reranker-base，不是 Cohere。
    cross_encoder_enabled: bool = True
    cross_encoder_model: str = "BAAI/bge-reranker-base"
    cross_encoder_device: str = ""
    # max_length 限制 query 与 document 拼接后的总 token 数。
    cross_encoder_max_length: int = 512
    # 测试环境默认不加载权重；设为 true 可强制使用真实精排模型。
    cross_encoder_force: bool = False

    # 本地默认 SQLite；Compose 会覆盖为 postgresql+asyncpg://... 连接 postgres 服务。
    database_url: str = "sqlite+aiosqlite:///./data/local/app.db"
    redis_url: str = ""
    # qdrant_url 为空时建库与查询都退回 InMemoryVectorStore。
    qdrant_url: str = ""
    qdrant_collection: str = "cs_knowledge"

    # SINGLE 单跳检索的召回条数；这也是其余非 MULTI 路径使用的默认值。
    retrieval_top_k_simple: int = 3
    # MULTI 每一跳的召回条数，不是最终保留的证据总数；最终条数还受精排 top_n 限制。
    retrieval_top_k_complex: int = 8
    # RRF 平滑常数，不是返回条数；默认沿用 Cormack 等人的 60。
    rrf_k: int = 60
    # 精排后最多保留的结果数；当前实现对全部去重候选打分，再截取前 N 条。
    rerank_top_n: int = 5
    # Self-RAG 最多迭代几跳；每跳都会额外调用改写、检索、精排和评分。
    max_retrieval_hops: int = 3
    retrieval_context_enabled: bool = True
    retrieval_query_scope_enabled: bool = True
    max_retrieval_queries: int = Field(default=6, ge=1, le=24)
    max_retrieval_candidates: int = Field(default=32, ge=1, le=128)

    # Full model-request guard uses a conservative byte bound plus output reserve;
    # this is a configured safety budget, not a precise billing token count.
    token_budget: int = 128_000
    memory_max_summary_batches: int = Field(default=4, ge=1, le=16)
    memory_allow_remote_embedding: bool = False
    # Legacy compression helpers retain these thresholds for compatibility;
    # runtime rolling memory uses message checkpoints rather than these ratios.
    compress_soft_ratio: float = 0.50
    compress_hard_ratio: float = 0.70
    auto_compact_ratio: float = 0.85

    max_agent_steps: int = 8
    max_tool_calls: int = 6

    rate_limit_per_minute: int = 60
    retrieval_cache_ttl_seconds: int = 60
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout: int = 30
    admin_api_token: SecretStr = SecretStr("")
    knowledge_dir: str = "knowledge"
    knowledge_profile: Literal["legacy", "headphones_v1"] = "headphones_v1"

    @property
    def active_knowledge_dir(self) -> str:
        """New headphone content is isolated from the historical policy corpus."""
        if self.knowledge_profile == "headphones_v1":
            return str(Path(__file__).resolve().parents[2] / "corpora" / "headphones_commerce_v1")
        return self.knowledge_dir

    unstructured_enabled: bool = True
    unstructured_strategy: str = "auto"
    unstructured_ocr_languages: str = "chi_sim+eng"
    unstructured_force: bool = False
    mcp_enabled: bool = True
    mcp_remote_url: str = ""

    @property
    def llm_configured(self) -> bool:
        return bool(self.deepseek_api_key.get_secret_value())

    @property
    def embedding_configured(self) -> bool:
        # 远端 API 必须同时提供密钥和地址，避免只配一半时静默走错路径。
        return bool(self.embedding_api_key.get_secret_value() and self.embedding_base_url)

    @property
    def local_embedding_configured(self) -> bool:
        """True when production will attempt to load the local dense model."""
        return self.local_embedding_enabled and (
            self.app_env != "testing" or self.local_embedding_force
        )

    @property
    def cross_encoder_configured(self) -> bool:
        """True when production path will attempt to load the Cross-Encoder.

        Tests stay on lexical fallback unless CROSS_ENCODER_FORCE is set.
        """
        # 与 _should_load 保持一致：测试默认只走 lexical 降级。
        return self.cross_encoder_enabled and (
            self.app_env != "testing" or self.cross_encoder_force
        )

    @property
    def unstructured_configured(self) -> bool:
        """True when ingest will attempt Unstructured partition.

        Tests stay on markdown heading split unless UNSTRUCTURED_FORCE is set.
        """
        return self.unstructured_enabled and (self.app_env != "testing" or self.unstructured_force)

    @property
    def redis_configured(self) -> bool:
        return bool(self.redis_url)

    @property
    def qdrant_configured(self) -> bool:
        # 该属性只判断是否配置地址；实际连通失败时 ingest 会回退内存库。
        return bool(self.qdrant_url)

    @property
    def use_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    """Used by tests after monkeypatching environment variables."""
    get_settings.cache_clear()
