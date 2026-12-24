"""Correct the winter times stored before the sync read GRAF's times as Barcelona clock times.

GRAF writes `+02:00` on every date, and until this revision's PR the sync believed it, so a time in
winter (`+01:00` in Barcelona) was stored an hour early. A new sync rewrites only the occurrences
GRAF still serves. The rest are history GRAF will not serve again, and only this corrects them.

Each time is written back as GRAF wrote it, at `+02:00`, then read in Europe/Madrid. A summer time
comes out as it went in.

Only rows last seen before `FIXED_AT` change. No sync had the correction by then, so every one of
them was stored the old way, and a row a corrected sync has written since is never corrected twice:
this may run before or after that sync. A row the old code last wrote after `FIXED_AT` is not
corrected here, but by the next sync, if GRAF still serves it.

Downgrade changes the same rows back.

Revision ID: graf_0002
Revises: graf_0001
Create Date: 2026-12-24 21:45:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "graf_0002"
down_revision: str | Sequence[str] | None = "graf_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FIXED_AT = "TIMESTAMPTZ '2026-12-24 21:45+00'"

GRAF_OFFSET = "INTERVAL '2 hours'"
BARCELONA = "'Europe/Madrid'"


def _reread(written_in: str, read_in: str) -> None:
    """Keep each time's clock reading in `written_in`, and take it as a reading in `read_in`."""

    def reread(column: str) -> str:
        return f"({column} AT TIME ZONE {written_in}) AT TIME ZONE {read_in}"

    op.execute(
        "UPDATE graf.event_occurrences "
        f"SET starts_at = {reread('starts_at')}, ends_at = {reread('ends_at')} "
        f"WHERE source = 'graf' AND last_seen_at < {FIXED_AT} "
        f"AND (starts_at <> {reread('starts_at')} OR ends_at <> {reread('ends_at')})"
    )


def upgrade() -> None:
    _reread(written_in=GRAF_OFFSET, read_in=BARCELONA)


def downgrade() -> None:
    _reread(written_in=BARCELONA, read_in=GRAF_OFFSET)
