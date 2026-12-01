"""Record sourced user-device relations."""

import sqlalchemy as sa

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user_device_reports",
        sa.Column(
            "source_message_id", sa.Integer(), sa.ForeignKey("messages.id"), primary_key=True
        ),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("relation", sa.String(16), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_user_device_reports_user_id", "user_device_reports", ["user_id"])


def downgrade() -> None:
    op.drop_table("user_device_reports")
