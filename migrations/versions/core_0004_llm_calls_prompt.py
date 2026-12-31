"""`llm_calls.prompt`: which version of the curator's prompt a call was sent (P6a, PR 54; ADR 0006).

Null for the calls already there, which did not record it, and for every call that is not the
curator's. Run it before the code that writes the column: that code cannot record a call without it,
and the code before does not mind it.

Revision ID: core_0004
Revises: core_0003
Create Date: 2026-12-31 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "core_0004"
down_revision: str | Sequence[str] | None = "core_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("llm_calls", sa.Column("prompt", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("llm_calls", "prompt")
