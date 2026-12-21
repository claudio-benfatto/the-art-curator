"""The GRAF baseline: the GRAF pipeline's working tables, in their own `graf` schema (ADR 0004).

Applied only where the GRAF pipeline runs, so a new tenant's database never has a GRAF table. The
tables are as migrations 0001 to 0016 left them in `public`: venue terms with their profile join,
event snapshots and occurrences, crawled pages, discovery seeds, extractions, and Catalunya's
open-data places. CLAUDE.md § 1's rules for them are unchanged.

Catalunya's database reaches this point through `migrations/legacy/` and a stamp
(`migrations/legacy.ini`), not by running this file.

Revision ID: graf_0001
Revises:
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
revision: str = "graf_0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = ("graf",)
# The extensions its columns use are created by the core baseline.
depends_on: str | Sequence[str] | None = "core_0001"

EMBED_DIMENSIONS = 1024  # `db.models.EMBED_DIMENSIONS` when this revision was written
MEDIA = (
    "media <@ ARRAY['painting', 'drawing', 'sculpture', 'installation', 'photography', 'video', "
    "'film', 'sound', 'performance', 'print', 'textile', 'ceramics', 'digital', 'architecture', "
    "'design', 'mixed_media', 'other']::text[]"
)
EMBED_MARKER = (
    "(embedding IS NULL) = (embed_model IS NULL) AND (embedding IS NULL) = (embedded_hash IS NULL)"
)
EVENT_KIND = (
    "kind IN ('opening', 'talk', 'workshop', 'performance', 'screening', 'guided_tour', "
    "'concert', 'fair', 'other')"
)
EXTRACT_MARKER = (
    "extract_status IS NULL OR (extracted_hash IS NOT NULL AND extract_version IS NOT NULL"
    " AND extract_model IS NOT NULL AND extracted_at IS NOT NULL)"
)


def upgrade() -> None:
    op.execute("CREATE SCHEMA graf")

    op.create_table(
        "places",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "aliases", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("within", sa.Text(), nullable=True),
        sa.Column("geom", Geography("POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "kind IN ('barri', 'district', 'municipality')", name=op.f("ck_places_kind")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_places")),
        sa.UniqueConstraint("kind", "code", name=op.f("uq_places_kind_code")),
        schema="graf",
    )
    op.create_table(
        "venues",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), server_default=sa.text("'graf'"), nullable=False),
        sa.Column("source_venue_id", sa.Integer(), nullable=False),
        sa.Column("source_profile_id", sa.Integer(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("address", sa.Text(), nullable=True),
        sa.Column("city", sa.Text(), nullable=True),
        sa.Column("province", sa.Text(), nullable=True),
        sa.Column("postcode", sa.Text(), nullable=True),
        sa.Column("geom", Geography("POINT", srid=4326, spatial_index=False), nullable=True),
        sa.Column("website_url", sa.Text(), nullable=True),
        sa.Column("instagram_url", sa.Text(), nullable=True),
        sa.Column("crawl_enabled", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("is_pilot", sa.Boolean(), server_default=sa.text("false"), nullable=False),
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
        sa.UniqueConstraint(
            "source", "source_venue_id", name=op.f("uq_venues_source_source_venue_id")
        ),
        schema="graf",
    )
    op.create_index(
        "ix_venues_geom", "venues", ["geom"], unique=False, schema="graf", postgresql_using="gist"
    )
    op.create_table(
        "event_snapshots",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), server_default=sa.text("'graf'"), nullable=False),
        sa.Column("source_event_id", sa.Integer(), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("title_en", sa.Text(), nullable=True),
        sa.Column("source_category_id", sa.Integer(), nullable=True),
        sa.Column("is_free", sa.Boolean(), nullable=True),
        sa.Column("price_min", sa.Numeric(precision=8, scale=2), nullable=True),
        sa.Column("price_max", sa.Numeric(precision=8, scale=2), nullable=True),
        sa.Column("is_online", sa.Boolean(), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("web_url_ca", sa.Text(), nullable=True),
        sa.Column("web_url_es", sa.Text(), nullable=True),
        sa.Column("web_url_en", sa.Text(), nullable=True),
        sa.Column("source_modified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["venue_id"], ["graf.venues.id"], name=op.f("fk_event_snapshots_venue_id_venues")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_event_snapshots")),
        sa.UniqueConstraint(
            "source", "source_event_id", name=op.f("uq_event_snapshots_source_source_event_id")
        ),
        schema="graf",
    )
    op.create_index(
        "ix_event_snapshots_venue_id", "event_snapshots", ["venue_id"], unique=False, schema="graf"
    )
    op.create_table(
        "exhibitions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("title_key", sa.Text(), nullable=False),
        sa.Column(
            "artists", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("start_date", sa.Date(), nullable=True),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("at_venue", sa.Boolean(), nullable=False),
        sa.Column("detail_url", sa.Text(), nullable=True),
        sa.Column("summary_en", sa.Text(), nullable=True),
        sa.Column(
            "themes", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column(
            "media", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("extract_version", sa.Integer(), nullable=False),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("embedding", VECTOR(EMBED_DIMENSIONS), nullable=True),
        sa.Column("embed_model", sa.Text(), nullable=True),
        sa.Column("embedded_hash", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "confidence IN ('high', 'medium', 'low')", name=op.f("ck_exhibitions_confidence")
        ),
        sa.CheckConstraint(
            MEDIA,
            name=op.f("ck_exhibitions_media"),
        ),
        sa.CheckConstraint(
            EMBED_MARKER,
            name=op.f("ck_exhibitions_embed_marker"),
        ),
        sa.ForeignKeyConstraint(
            ["venue_id"], ["graf.venues.id"], name=op.f("fk_exhibitions_venue_id_venues")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_exhibitions")),
        sa.UniqueConstraint(
            "venue_id", "title_key", name=op.f("uq_exhibitions_venue_id_title_key")
        ),
        schema="graf",
    )
    op.create_table(
        "venue_pages",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), server_default=sa.text("'listing'"), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("content_hash", sa.Text(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("links", postgresql.JSONB(none_as_null=True, astext_type=Text()), nullable=True),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("extract_status", sa.Text(), nullable=True),
        sa.Column("extracted_hash", sa.Text(), nullable=True),
        sa.Column("extract_version", sa.Integer(), nullable=True),
        sa.Column("extract_model", sa.Text(), nullable=True),
        sa.Column("extracted_items", sa.Integer(), nullable=True),
        sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "extract_status IN ('ok', 'failed')", name=op.f("ck_venue_pages_extract_status")
        ),
        sa.CheckConstraint("kind IN ('listing', 'detail')", name=op.f("ck_venue_pages_kind")),
        sa.CheckConstraint(
            "status IN ('ok', 'thin', 'blocked', 'robots', 'error')",
            name=op.f("ck_venue_pages_status"),
        ),
        sa.CheckConstraint(
            EXTRACT_MARKER,
            name=op.f("ck_venue_pages_extract_marker"),
        ),
        sa.CheckConstraint(
            "links IS NULL OR raw_text IS NOT NULL", name=op.f("ck_venue_pages_links_with_text")
        ),
        sa.ForeignKeyConstraint(
            ["venue_id"], ["graf.venues.id"], name=op.f("fk_venue_pages_venue_id_venues")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_venue_pages")),
        sa.UniqueConstraint("url", name=op.f("uq_venue_pages_url")),
        schema="graf",
    )
    op.create_index(
        "ix_venue_pages_purge",
        "venue_pages",
        ["fetched_at"],
        unique=False,
        schema="graf",
        postgresql_where=sa.text("raw_text IS NOT NULL"),
    )
    op.create_index(
        "ix_venue_pages_venue_id", "venue_pages", ["venue_id"], unique=False, schema="graf"
    )
    op.create_table(
        "venue_seeds",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("page_type", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("dated_items", sa.Integer(), nullable=False),
        sa.Column("language", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column(
            "discovered_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "confidence IN ('high', 'medium', 'low')", name=op.f("ck_venue_seeds_confidence")
        ),
        sa.CheckConstraint(
            "language IN ('ca', 'es', 'en', 'other')", name=op.f("ck_venue_seeds_language")
        ),
        sa.CheckConstraint(
            "page_type IN ('current_listing', 'agenda', 'past_archive', 'single_show', 'other')",
            name=op.f("ck_venue_seeds_page_type"),
        ),
        sa.CheckConstraint(
            "status IN ('accepted', 'rejected', 'ambiguous')", name=op.f("ck_venue_seeds_status")
        ),
        sa.CheckConstraint("dated_items >= 0", name=op.f("ck_venue_seeds_dated_items")),
        sa.ForeignKeyConstraint(
            ["venue_id"], ["graf.venues.id"], name=op.f("fk_venue_seeds_venue_id_venues")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_venue_seeds")),
        sa.UniqueConstraint("venue_id", "url", name=op.f("uq_venue_seeds_venue_id_url")),
        schema="graf",
    )
    op.create_table(
        "art_events",
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("start_time", sa.Time(), nullable=True),
        sa.Column("exhibition_id", sa.BigInteger(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("venue_id", sa.BigInteger(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("title_key", sa.Text(), nullable=False),
        sa.Column(
            "artists", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("start_date", sa.Date(), nullable=True),
        sa.Column("end_date", sa.Date(), nullable=True),
        sa.Column("at_venue", sa.Boolean(), nullable=False),
        sa.Column("detail_url", sa.Text(), nullable=True),
        sa.Column("summary_en", sa.Text(), nullable=True),
        sa.Column(
            "themes", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column(
            "media", postgresql.ARRAY(Text()), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("extract_version", sa.Integer(), nullable=False),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("embedding", VECTOR(EMBED_DIMENSIONS), nullable=True),
        sa.Column("embed_model", sa.Text(), nullable=True),
        sa.Column("embedded_hash", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "confidence IN ('high', 'medium', 'low')", name=op.f("ck_art_events_confidence")
        ),
        sa.CheckConstraint(
            EVENT_KIND,
            name=op.f("ck_art_events_kind"),
        ),
        sa.CheckConstraint(
            MEDIA,
            name=op.f("ck_art_events_media"),
        ),
        sa.CheckConstraint(
            EMBED_MARKER,
            name=op.f("ck_art_events_embed_marker"),
        ),
        sa.ForeignKeyConstraint(
            ["exhibition_id"],
            ["graf.exhibitions.id"],
            name=op.f("fk_art_events_exhibition_id_exhibitions"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["venue_id"], ["graf.venues.id"], name=op.f("fk_art_events_venue_id_venues")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_art_events")),
        sa.UniqueConstraint(
            "venue_id",
            "title_key",
            "start_date",
            name=op.f("uq_art_events_venue_id_title_key_start_date"),
            postgresql_nulls_not_distinct=True,
        ),
        schema="graf",
    )
    op.create_index(
        "ix_art_events_exhibition_id", "art_events", ["exhibition_id"], unique=False, schema="graf"
    )
    op.create_table(
        "event_occurrences",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("source", sa.Text(), server_default=sa.text("'graf'"), nullable=False),
        sa.Column("event_id", sa.BigInteger(), nullable=False),
        sa.Column("source_occurrence_id", sa.BigInteger(), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["event_id"],
            ["graf.event_snapshots.id"],
            name=op.f("fk_event_occurrences_event_id_event_snapshots"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_event_occurrences")),
        sa.UniqueConstraint(
            "source",
            "source_occurrence_id",
            name=op.f("uq_event_occurrences_source_source_occurrence_id"),
        ),
        schema="graf",
    )
    op.create_index(
        "ix_event_occurrences_event_id",
        "event_occurrences",
        ["event_id"],
        unique=False,
        schema="graf",
    )
    op.create_index(
        "ix_event_occurrences_starts_at",
        "event_occurrences",
        ["starts_at"],
        unique=False,
        schema="graf",
    )


def downgrade() -> None:
    op.drop_index("ix_event_occurrences_starts_at", table_name="event_occurrences", schema="graf")
    op.drop_index("ix_event_occurrences_event_id", table_name="event_occurrences", schema="graf")
    op.drop_table("event_occurrences", schema="graf")
    op.drop_index("ix_art_events_exhibition_id", table_name="art_events", schema="graf")
    op.drop_table("art_events", schema="graf")
    op.drop_table("venue_seeds", schema="graf")
    op.drop_index("ix_venue_pages_venue_id", table_name="venue_pages", schema="graf")
    op.drop_index(
        "ix_venue_pages_purge",
        table_name="venue_pages",
        schema="graf",
        postgresql_where=sa.text("raw_text IS NOT NULL"),
    )
    op.drop_table("venue_pages", schema="graf")
    op.drop_table("exhibitions", schema="graf")
    op.drop_index("ix_event_snapshots_venue_id", table_name="event_snapshots", schema="graf")
    op.drop_table("event_snapshots", schema="graf")
    op.drop_index("ix_venues_geom", table_name="venues", schema="graf", postgresql_using="gist")
    op.drop_table("venues", schema="graf")
    op.drop_table("places", schema="graf")

    op.execute("DROP SCHEMA graf")
