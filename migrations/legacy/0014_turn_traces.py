"""Add `turn_traces`: the Langfuse trace of every chat turn, so `/forget` can delete them.

A turn's trace holds what the person typed, whether or not the turn was saved. Its id is recorded
here before the turn's first model call (`obs/turn_traces.py`), with the Langfuse instance it goes
to. Deleting a user sets `user_id` to NULL on their rows, and NULL means "delete this trace": the
ids outlive the user, tied to nobody, until Langfuse has been told twice.

Turns saved before this migration are filled in from `messages.trace_id`, once for each instance,
since nothing says which one `LANGFUSE` named then. Deleting a trace an instance never had does
nothing. Turns that failed before this migration are in no table with their user, so they are
missing here (docs/phases/p4.md).

Downgrade drops the table, and with it any deletion Langfuse has not been told of yet.

Ids, an instance's name and times, no text (`test_no_verbatim.py`).

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-19 18:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FILL_FROM_MESSAGES = (
    "INSERT INTO turn_traces (trace_id, instance, user_id) "
    "SELECT DISTINCT m.trace_id, i.instance, c.user_id FROM messages m "
    "JOIN conversations c ON c.id = m.conversation_id "
    "CROSS JOIN (VALUES ('local'), ('cloud')) AS i (instance) "
    "WHERE m.trace_id IS NOT NULL"
)


def upgrade() -> None:
    op.create_table(
        "turn_traces",
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("instance", sa.Text(), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("instance IN ('local', 'cloud')", name=op.f("ck_turn_traces_instance")),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_turn_traces_user_id_users"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("trace_id", "instance", name=op.f("pk_turn_traces")),
    )
    op.create_index("ix_turn_traces_user_id", "turn_traces", ["user_id"])
    op.execute(FILL_FROM_MESSAGES)


def downgrade() -> None:
    op.drop_table("turn_traces")
