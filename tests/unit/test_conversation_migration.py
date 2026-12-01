"""Conversation revision migration preserves existing data and remains reversible."""

import importlib.util
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

from alembic.migration import MigrationContext
from alembic.operations import Operations


def test_conversation_migration_preserves_old_sessions_and_messages():
    spec = importlib.util.spec_from_file_location(
        "conversation_migration", Path("alembic/versions/0007_conversation_consistency.py")
    )
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE sessions (session_id VARCHAR(64) PRIMARY KEY, user_id VARCHAR(64) NOT NULL, summary TEXT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id VARCHAR(64) NOT NULL, role VARCHAR(16), content TEXT)"
            )
        )
        conn.execute(text("INSERT INTO sessions VALUES ('s','alice','legacy summary')"))
        conn.execute(text("INSERT INTO messages VALUES (1,'s','user','不是 Windows，是 Mac')"))
        migration.op = Operations(MigrationContext.configure(conn))
        migration.upgrade()
        assert conn.execute(text("SELECT version FROM sessions")).scalar_one() == 0
        assert "ix_messages_session_id_id" in {
            i["name"] for i in inspect(conn).get_indexes("messages")
        }
        migration.downgrade()
        assert "version" not in {c["name"] for c in inspect(conn).get_columns("sessions")}
        assert conn.execute(text("SELECT summary FROM sessions")).scalar_one() == "legacy summary"
        assert (
            conn.execute(text("SELECT content FROM messages")).scalar_one()
            == "不是 Windows，是 Mac"
        )
    engine.dispose()
