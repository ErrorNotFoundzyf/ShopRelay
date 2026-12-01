"""Verify budget enforcement and the isolated episode-index contract."""

import importlib.util
import json
from pathlib import Path

from qdrant_client import QdrantClient
from sqlalchemy import create_engine, inspect, text

from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.agents.nodes.generate import generate_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.core.time import utcnow
from app.memory.episode_index import EpisodeIndex
from app.memory.preference import preference_command, preference_value
from app.providers.fake import FakeLLMProvider
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatMessage
from app.schemas.memory import MemoryEpisode
from app.schemas.retrieval import EvidenceAspect, EvidenceAssessment, RetrievedChunk


def chunk(chunk_id, content):
    return RetrievedChunk(
        chunk_id=chunk_id, document_id="doc", title="Policy", content=content, score=1
    )


async def test_answer_budget_drops_only_optional_history_and_evidence():
    source = "必要证据：只有未拆封时才适用。"
    state = {
        "user_query": "可退吗",
        "strategy": RetrievalStrategy.SINGLE,
        "messages": [
            ChatMessage(role="user", content="无关" * 2500),
            ChatMessage(role="assistant", content="收到"),
        ],
        "retrieved_chunks": [chunk("needed", source), chunk("optional", "无关证据" * 2500)],
        "evidence_assessment": EvidenceAssessment(
            status="sufficient",
            aspects=[
                EvidenceAspect(question_span="可退吗", status="supported", chunk_ids=["needed"])
            ],
        ),
        "tool_results": [
            ToolResult(
                name="search_knowledge",
                success=True,
                output={"chunks": [{"chunk_id": "needed", "content": source}]},
            )
        ],
    }
    provider = FakeLLMProvider(
        {
            "新增历史": '{"summary":"客户已收到回复"}',
            "": '{"answer":"未拆封才适用","citation_chunk_ids":["needed"]}',
        }
    )
    result = await generate_node(state, provider, Settings(_env_file=None, token_budget=12000))
    assert not result["refused"], result
    assert [item.chunk_id for item in result["evidence_chunks"]] == ["needed"]
    assert [item.chunk_id for item in result["citations"]] == ["needed"]
    serialized = json.dumps(provider.calls[-1], ensure_ascii=False)
    assert serialized.count(source) == 1 and "无关证据" not in serialized
    assert state["messages"][0].content == "无关" * 2500
    impossible = FakeLLMProvider()
    result = await generate_node(state, impossible, Settings(_env_file=None, token_budget=10))
    assert (
        result["refused"]
        and not result["citations"]
        and all("新增历史" in c[-1]["content"] for c in impossible.calls)
    )


class ExampleEmbedder:
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] if "重置" in t or "断掉" in t else [0.0, 1.0] for t in texts]


async def test_episode_index_filters_owner_and_effective_ids():
    index = EpisodeIndex("http://unused", "private_test", ExampleEmbedder())
    index._client = QdrantClient(":memory:")

    def event(episode_id, text):
        return MemoryEpisode(
            episode_id=episode_id,
            kind="troubleshooting",
            object_id="WH-CH720N",
            occurred_at=utcnow(),
            text=text,
        )

    stale = event("task:old:reset", "用户已重置")
    effective = event("task:new:repair", "用户已重新配对")
    assert await index.recall("alice", "总是断掉", [stale]) == [stale.episode_id]
    assert await index.recall("alice", "总是断掉", [effective]) == []
    assert await index.recall("bob", "总是断掉", [effective]) == []
    points, _ = index._client.scroll("private_test")
    assert len(points) == 3
    assert all(set(point.payload) == {"user_id", "fingerprint"} for point in points)
    index._client.close()


def test_profile_commands_ignore_transient_and_ambiguous_preferences():
    assert preference_command("记住这次要头戴式") is None
    assert preference_command("不要保存我的偏好") is None
    assert preference_command("记住我平时喜欢头戴式，又想买入耳式") is None
    assert preference_value("不是头戴式，是半入耳式", "wear_style") == "半入耳式"


def test_layered_memory_migration_preserves_existing_data():
    spec = importlib.util.spec_from_file_location(
        "layered_migration", Path("alembic/versions/0008_layered_memory.py")
    )
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sessions (session_id VARCHAR(64) PRIMARY KEY)"))
        connection.execute(text("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)"))
        connection.execute(text("INSERT INTO messages VALUES (1, 'original text')"))
        migration.op = Operations(MigrationContext.configure(connection))
        migration.upgrade()
        for table in ("presented_products", "user_preferences"):
            assert inspect(connection).has_table(table)
        migration.downgrade()
        for table in ("presented_products", "user_preferences"):
            assert not inspect(connection).has_table(table)
        assert (
            connection.execute(text("SELECT content FROM messages")).scalar_one() == "original text"
        )
    engine.dispose()
