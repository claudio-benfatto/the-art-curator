"""An occurrence may leave out a day its source does not know (P5, PR 45).

The venue sites' exhibitions often give no end date, which means "may still be on", and a few
give no start. `contract.Occurrence` carries a missing day as missing, so `starts_on` takes NULL
too, and a CHECK keeps at least one of the two days.

Revision ID: core_0002
Revises: core_0001
Create Date: 2026-12-21 18:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "core_0002"
down_revision: str | Sequence[str] | None = "core_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column("occurrences", "starts_on", nullable=True)
    op.create_check_constraint(
        op.f("ck_occurrences_a_day"),
        "occurrences",
        "starts_on IS NOT NULL OR ends_on IS NOT NULL",
    )


def downgrade() -> None:
    # Refused, not silently lossy, if an occurrence without a start was loaded since.
    op.drop_constraint(op.f("ck_occurrences_a_day"), "occurrences", type_="check")
    op.alter_column("occurrences", "starts_on", nullable=False)
