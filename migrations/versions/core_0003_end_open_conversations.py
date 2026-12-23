"""End every open conversation: the curator now serves from the canonical tables (P5, PR 48).

A conversation opened before P5 PR 46 holds the ids search gave then (`x:`, `a:`, `g:`), which
`get_events` no longer takes, and its prompt was not rendered from the tenant's file. Each user's
next turn opens a new conversation, with the profile they have. As when any conversation ends, its
point is dropped (`agent/store.py`). Nothing is deleted: an ended conversation keeps its messages
and feedback. The schema does not change, and a new deployment has no conversation to end.

Run it with the API stopped, so that no turn is under way.

Downgrade ends whatever is open then too, since the code before cannot use `e:` ids. It reopens
nothing.

Revision ID: core_0003
Revises: core_0002
Create Date: 2026-12-23 12:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "core_0003"
down_revision: str | Sequence[str] | None = "core_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

END_OPEN_CONVERSATIONS = (
    "UPDATE conversations SET ended_at = now(), location = NULL, located_at = NULL "
    "WHERE ended_at IS NULL"
)


def upgrade() -> None:
    op.execute(END_OPEN_CONVERSATIONS)


def downgrade() -> None:
    op.execute(END_OPEN_CONVERSATIONS)
