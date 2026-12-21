"""Move GRAF's working tables into a `graf` schema, and create the canonical tables beside them
(ADR 0004).

The canonical `venues` and `places` take the names GRAF's tables had, so those move first:
`venues`, `event_snapshots`, `event_occurrences`, `venue_pages`, `venue_seeds`, `exhibitions`,
`art_events`, and Catalunya's open-data `places`. A table keeps its rows, constraints, indexes and
identity sequence when it changes schema, so nothing is copied and no id changes. The curator
still serves from them until the queries read the canonical tables (P5, PR 46).

This is the last migration of the legacy chain. It leaves exactly the schema the `core` and `graf`
baselines make (`tests/test_migrations.py` diffs them), and `migrations/legacy.ini` says how the
Catalunya database is then stamped onto them.

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-21 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geography
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Text
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0017"
down_revision: str | Sequence[str] | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

GRAF = "graf"
# Every table GRAF's sync, the crawl and extraction own, and the places `load-places` fills.
GRAF_TABLES = (
    "venues",
    "event_snapshots",
    "event_occurrences",
    "venue_pages",
    "venue_seeds",
    "exhibitions",
    "art_events",
    "places",
)
EMBED_DIMENSIONS = 1024  # `db.models.EMBED_DIMENSIONS` when this revision was written
MEDIA = (
    "media <@ ARRAY['painting', 'drawing', 'sculpture', 'installation', 'photography', 'video', "
    "'film', 'sound', 'performance', 'print', 'textile', 'ceramics', 'digital', 'architecture', "
    "'design', 'mixed_media', 'other']::text[]"
)
EMBED_MARKER = (
    "(embedding IS NULL) = (embed_model IS NULL) AND (embedding IS NULL) = (embedded_hash IS NULL)"
)
ITEM_KIND = (
    "kind IN ('exhibition', 'opening', 'talk', 'workshop', 'performance', 'screening', "
    "'guided_tour', 'concert', 'fair', 'other')"
)


def upgrade() -> None:
    op.execute(f"CREATE SCHEMA {GRAF}")
    for table in GRAF_TABLES:
        op.execute(f"ALTER TABLE public.{table} SET SCHEMA {GRAF}")

    # As `core_0001` creates them.
    op.create_table(
        "places",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "aliases", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("within", sa.Text(), nullable=True),
        sa.Column("geom", Geography("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("rank >= 0", name=op.f("ck_places_rank")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_places")),
        sa.UniqueConstraint("source", "external_id", name=op.f("uq_places_source_external_id")),
    )
    op.create_table(
        "venues",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("address", sa.Text(), nullable=True),
        sa.Column("city", sa.Text(), nullable=True),
        sa.Column("region", sa.Text(), nullable=True),
        sa.Column("postcode", sa.Text(), nullable=True),
        sa.Column("country", sa.Text(), nullable=True),
        sa.Column("geom", Geography("POINT", srid=4326, spatial_index=False), nullable=True),
        sa.Column("website_url", sa.Text(), nullable=True),
        sa.Column(
            "attributes",
            postgresql.JSONB(astext_type=Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_venues")),
        sa.UniqueConstraint("source", "external_id", name=op.f("uq_venues_source_external_id")),
    )
    op.create_index("ix_venues_geom", "venues", ["geom"], unique=False, postgresql_using="gist")
    op.create_table(
        "items",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("category", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("title_en", sa.Text(), nullable=True),
        sa.Column(
            "artists", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column(
            "media", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column(
            "themes", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("description_origin", sa.Text(), nullable=True),
        sa.Column("is_free", sa.Boolean(), nullable=True),
        sa.Column("price_min", sa.Numeric(precision=8, scale=2), nullable=True),
        sa.Column("price_max", sa.Numeric(precision=8, scale=2), nullable=True),
        sa.Column("currency", sa.Text(), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("at_venue", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("is_online", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("parent_item_id", sa.BigInteger(), nullable=True),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(EMBED_DIMENSIONS), nullable=True),
        sa.Column("embed_model", sa.Text(), nullable=True),
        sa.Column("embedded_hash", sa.Text(), nullable=True),
        sa.Column(
            "attributes",
            postgresql.JSONB(astext_type=Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("currency ~ '^[A-Z]{3}$'", name=op.f("ck_items_currency")),
        sa.CheckConstraint(
            "description_origin IN ('owner', 'generated')", name=op.f("ck_items_origin")
        ),
        sa.CheckConstraint(
            ITEM_KIND,
            name=op.f("ck_items_kind"),
        ),
        sa.CheckConstraint(
            MEDIA,
            name=op.f("ck_items_media"),
        ),
        sa.CheckConstraint(
            "(description IS NULL) = (description_origin IS NULL)",
            name=op.f("ck_items_description_marker"),
        ),
        sa.CheckConstraint(
            EMBED_MARKER,
            name=op.f("ck_items_embed_marker"),
        ),
        sa.CheckConstraint("price_min <= price_max", name=op.f("ck_items_prices")),
        sa.ForeignKeyConstraint(
            ["parent_item_id"],
            ["items.id"],
            name=op.f("fk_items_parent_item_id_items"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(["venue_id"], ["venues.id"], name=op.f("fk_items_venue_id_venues")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_items")),
        sa.UniqueConstraint("source", "external_id", name=op.f("uq_items_source_external_id")),
    )
    op.create_index("ix_items_parent_item_id", "items", ["parent_item_id"], unique=False)
    op.create_index("ix_items_venue_id", "items", ["venue_id"], unique=False)
    op.create_table(
        "occurrences",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("starts_on", sa.Date(), nullable=False),
        sa.Column("ends_on", sa.Date(), nullable=True),
        sa.Column("start_time", sa.Time(), nullable=True),
        sa.CheckConstraint("ends_on >= starts_on", name=op.f("ck_occurrences_dates")),
        sa.ForeignKeyConstraint(
            ["item_id"], ["items.id"], name=op.f("fk_occurrences_item_id_items"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_occurrences")),
        sa.UniqueConstraint(
            "item_id", "external_id", name=op.f("uq_occurrences_item_id_external_id")
        ),
    )
    op.create_index("ix_occurrences_starts_on", "occurrences", ["starts_on"], unique=False)


def downgrade() -> None:
    op.drop_table("occurrences")
    op.drop_table("items")
    op.drop_table("venues")
    op.drop_table("places")
    for table in GRAF_TABLES:
        op.execute(f"ALTER TABLE {GRAF}.{table} SET SCHEMA public")
    op.execute(f"DROP SCHEMA {GRAF}")
