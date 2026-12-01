"""Add immutable staff closure and explicitly simulated refund results.

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "support_outcomes",
        sa.Column(
            "ticket_id", sa.String(32), sa.ForeignKey("support_tickets.ticket_id"), primary_key=True
        ),
        sa.Column("reference_id", sa.String(40), nullable=False, unique=True),
        sa.Column("resolution", sa.String(32), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("amount_cents", sa.Integer(), nullable=True),
        sa.Column("simulated", sa.Boolean(), nullable=False),
        sa.Column("actor_id", sa.String(64), nullable=False),
        sa.Column("trace_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("support_outcomes")
