"""Closure migration remains reversible in isolated storage."""

import importlib.util
from pathlib import Path

from sqlalchemy import create_engine, inspect

from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.repositories.models import Base


def test_outcome_migration():
    spec = importlib.util.spec_from_file_location(
        "outcome_migration", Path("alembic/versions/0006_support_outcomes.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        Base.metadata.create_all(
            conn, tables=[t for t in Base.metadata.sorted_tables if t.name != "support_outcomes"]
        )
        module.op = Operations(MigrationContext.configure(conn))
        module.upgrade()
        assert {c["name"] for c in inspect(conn).get_columns("support_outcomes")} == set(
            Base.metadata.tables["support_outcomes"].columns.keys()
        )
        assert inspect(conn).get_pk_constraint("support_outcomes")["constrained_columns"] == [
            "ticket_id"
        ]
        module.downgrade()
        assert "support_outcomes" not in inspect(conn).get_table_names()
    engine.dispose()
