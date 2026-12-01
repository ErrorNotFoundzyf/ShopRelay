"""Freeze acceptance inputs before inference and reserve one recorded attempt."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from app.config.settings import Settings
from eval.business_cases import REGISTRY, ROOT


def isolated_settings() -> Settings:
    """Use synthetic identity and local memory stores, retaining the configured LLM."""
    return Settings(
        app_env="testing",
        knowledge_profile="headphones_v1",
        chat_api_tokens={},
        demo_user_id="u_demo",
        unstructured_enabled=False,
        redis_url="",
        qdrant_url="",
    )


def freeze_identity(
    registry: dict,
    settings: Settings,
    embedding: str,
    reranker: str,
    *,
    registry_path: Path = REGISTRY,
    split: str = "acceptance",
) -> dict:
    """Fingerprint the working tree, labels and non-secret runtime controls."""
    paths = sorted([*ROOT.glob("app/**/*.py"), *ROOT.glob("eval/**/*.py")])
    paths += [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    code = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    registry_path = registry_path.resolve()
    inputs = [
        registry_path,
        registry_path.parent / registry[split]["file"],
        *sorted((ROOT / "corpora/headphones_commerce_v1").rglob("*.md")),
        ROOT / "corpora/headphones_commerce_v1/manifest.json",
    ]
    inputs += [
        registry_path.parent / registry[name]["file"]
        for name in ("rubric", "audit", "reviewed_from")
        if name in registry
    ]
    prefixes = ("llm_", "retrieval_", "rerank_", "max_", "memory_", "compress_", "unstructured_")
    names = {
        "deepseek_base_url",
        "deepseek_model",
        "cross_encoder_max_length",
        "embedding_dim",
        "token_budget",
        "auto_compact_ratio",
        "knowledge_profile",
    }
    controls = {
        key: getattr(settings, key)
        for key in type(settings).model_fields
        if key in names or key.startswith(prefixes)
    }
    return {
        "corpus_fingerprint": registry["corpus_fingerprint"],
        "cases": registry[split],
        "code_sha256": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        "code_files": code,
        "input_files": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs
        },
        "controls": controls,
        "embedding_snapshot": str(Path(embedding).resolve()),
        "reranker_snapshot": str(Path(reranker).resolve()),
        "review_status": "assistant_source_checked_not_independent_blind",
    }


def write_freeze(path: Path, identity: dict) -> None:
    """Write an exclusive pre-inference record; never overwrite an earlier freeze."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            {"frozen_at": datetime.now(UTC).isoformat(), "identity": identity},
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")


def reserve_attempt(path: Path, identity: dict, output: Path) -> dict:
    """Reject changed inputs or repeat attempts, including previously interrupted runs."""
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["identity"] != identity:
        raise ValueError("frozen code, settings or dataset changed; do not score this as frozen")
    if output.exists():
        raise ValueError("acceptance output already exists")
    started = path.with_suffix(".started.json")
    with started.open("x", encoding="utf-8") as stream:
        json.dump(
            {"started_at": datetime.now(UTC).isoformat(), "output": str(output.resolve())}, stream
        )
    return frozen
