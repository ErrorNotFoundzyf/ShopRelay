"""The fixed migration matches support ORM columns without touching developer data."""

import importlib.util
from pathlib import Path

from sqlalchemy import create_engine, inspect

from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.repositories.models import Base


def test_support_upgrade_downgrade_and_constraints():
    spec = importlib.util.spec_from_file_location(
        "support_migration", Path("alembic/versions/0005_support_tickets.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = {"support_drafts", "support_tickets", "support_ticket_events"}
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        Base.metadata.create_all(
            connection,
            tables=[table for table in Base.metadata.sorted_tables if table.name not in names],
        )
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        schema = inspect(connection)
        for name in names:
            assert {col["name"] for col in schema.get_columns(name)} == set(
                Base.metadata.tables[name].columns.keys()
            )
        assert len(schema.get_unique_constraints("support_tickets")) == 2
        assert len(schema.get_foreign_keys("support_tickets")) == 3
        assert schema.get_unique_constraints("support_ticket_events")[0]["column_names"] == [
            "ticket_id",
            "version",
        ]
        module.downgrade()
        assert not names & set(inspect(connection).get_table_names())
        assert "orders" in inspect(connection).get_table_names()
    engine.dispose()
