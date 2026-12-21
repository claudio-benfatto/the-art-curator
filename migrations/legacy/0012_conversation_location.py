"""Add `location` and `located_at` to `conversations`: where the person said they are.

A client that knows where the person is (the Telegram bot, P4) shares it with
`PUT /users/{client}/{user}/location`, and the point is kept on their open conversation. The
curator never sees it: `search_events(near_me=true)` reads it server-side and measures from it in
SQL (CLAUDE.md § 8). A point lasts as long as its conversation: the next share replaces it, and
ending the conversation (idle, midnight or /new) or forgetting the user deletes it.

`located_at` is when it was shared. A point shared after the conversation's last turn began is
announced to the model, once, at the start of the next turn (`agent/store.py`).

Coordinates and a time, no text (`test_no_verbatim.py`). No spatial index: one row is read at a
time, by user.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-12 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geography

# revision identifiers, used by Alembic.
revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

LOCATION_MARKER = "(location IS NULL) = (located_at IS NULL)"


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("location", Geography("POINT", srid=4326, spatial_index=False), nullable=True),
    )
    op.add_column(
        "conversations", sa.Column("located_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.create_check_constraint(
        op.f("ck_conversations_location_marker"), "conversations", LOCATION_MARKER
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_conversations_location_marker"), "conversations", type_="check")
    op.drop_column("conversations", "located_at")
    op.drop_column("conversations", "location")
