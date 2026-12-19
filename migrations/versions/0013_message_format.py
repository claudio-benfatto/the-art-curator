"""Add `messages.format`: what shape a message's `content` is in (ADR 0002, step 5).

Chat moves from the Messages API's own content blocks to Pydantic AI's messages, and a row says
which it holds: `anthropic` for every row written before this migration, `pydantic-ai` for one
serialised `ModelMessage`. The column is added with `anthropic` as its default, to fill the rows
already there, and the default is then dropped, so every new row must name its format.

Every open conversation is ended here, its point dropped as ending one always does
(`agent/store.py`): the loop cannot replay `anthropic` rows, so each user's next turn opens a new
conversation, with the profile they have. Nothing is deleted: ended conversations keep their
messages and feedback.

Downgrade drops the column and ends whatever is open then too, since the code before this
revision cannot replay `pydantic-ai` rows. It reopens nothing.

A word naming a format, no text (`test_no_verbatim.py`).

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-17 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0013"
down_revision: str | Sequence[str] | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FORMATS = "format IN ('anthropic', 'pydantic-ai')"
END_OPEN_CONVERSATIONS = (
    "UPDATE conversations SET ended_at = now(), location = NULL, located_at = NULL "
    "WHERE ended_at IS NULL"
)


def upgrade() -> None:
    op.add_column(
        "messages",
        sa.Column("format", sa.Text(), nullable=False, server_default="anthropic"),
    )
    op.alter_column("messages", "format", server_default=None)
    op.create_check_constraint(op.f("ck_messages_format"), "messages", FORMATS)
    op.execute(END_OPEN_CONVERSATIONS)


def downgrade() -> None:
    op.execute(END_OPEN_CONVERSATIONS)
    op.drop_constraint(op.f("ck_messages_format"), "messages", type_="check")
    op.drop_column("messages", "format")
