"""Add `users.turns_day`, `users.turns_today` and `users.turns_per_day`, and allow `eval_chat` in
`llm_calls.purpose` (ADR 0003, step 4).

The first two count the turns a person has begun on one local day (`agent/limits.py`). Nobody has
begun any yet, as far as they say: turns from before are not counted. `turns_per_day` is a
person's own cap, set with `cli user limit`; NULL, as for everyone to start with, means
USER_TURNS_PER_DAY.

`eval_chat` is the curator's turns under `eval-curation`, until now recorded as `chat`. The daily
chat budget adds up `chat`, and an eval run must not use it up. Earlier runs keep `chat`: nothing
in their rows tells them from a person's turns.

Downgrade fails once an `eval_chat` row exists, as 0003's does for `discover`: `llm_calls` is the
record of spend, so rows are relabelled by hand if at all.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-20 17:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0016"
down_revision: str | Sequence[str] | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

BEFORE = "purpose IN ('chat', 'discover', 'extract', 'embed', 'judge', 'smoke')"
AFTER = "purpose IN ('chat', 'eval_chat', 'discover', 'extract', 'embed', 'judge', 'smoke')"


def upgrade() -> None:
    op.add_column("users", sa.Column("turns_day", sa.Date(), nullable=True))
    op.add_column(
        "users",
        sa.Column("turns_today", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column("users", sa.Column("turns_per_day", sa.Integer(), nullable=True))
    op.create_check_constraint(op.f("ck_users_turns_per_day"), "users", "turns_per_day >= 0")
    op.drop_constraint(op.f("ck_llm_calls_purpose"), "llm_calls", type_="check")
    op.create_check_constraint(op.f("ck_llm_calls_purpose"), "llm_calls", AFTER)


def downgrade() -> None:
    op.drop_constraint(op.f("ck_llm_calls_purpose"), "llm_calls", type_="check")
    op.create_check_constraint(op.f("ck_llm_calls_purpose"), "llm_calls", BEFORE)
    op.drop_column("users", "turns_per_day")
    op.drop_column("users", "turns_today")
    op.drop_column("users", "turns_day")
