"""Add `invites` and `users.revoked_at`: people are admitted by invite (ADR 0003, step 3).

A `users` row now means its person is admitted, unless `revoked_at` is set. Every row already here
has none, so everyone who has talked to the curator stays admitted.

`invites` holds a code's hash, never the code. Redeeming one sets `redeemed_at` and `user_id`
together, and deleting the user deletes the invite they used.

Downgrade drops both, and with them who was revoked.

Hashes, ids and times, and `note`, the admin's own words (`test_no_verbatim.py`).

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-20 14:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0015"
down_revision: str | Sequence[str] | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True))
    op.create_table(
        "invites",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("code_sha256", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("redeemed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("user_id", sa.BigInteger(), nullable=True),
        sa.CheckConstraint(
            "(redeemed_at IS NULL) = (user_id IS NULL)", name=op.f("ck_invites_redeemed_marker")
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_invites_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_invites")),
        sa.UniqueConstraint("code_sha256", name=op.f("uq_invites_code_sha256")),
    )
    op.create_index("ix_invites_user_id", "invites", ["user_id"])


def downgrade() -> None:
    op.drop_table("invites")
    op.drop_column("users", "revoked_at")
