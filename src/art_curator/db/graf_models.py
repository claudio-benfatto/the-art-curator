"""GRAF's working tables, in the `graf` schema: what the GRAF sync, the venue crawl and extraction
read and write, and Catalunya's open-data places. They are the pipeline's state, not the core's
(ADR 0004): GRAF's snapshot history, which its live window cannot serve again, and the extraction
markers that keep an unchanged page from being paid for twice.

Until the GRAF pipeline emits batches (P5, PR 45) and the queries read the canonical tables
(PR 46), the curator still serves from these. PR 45 moves this module into
`pipelines/graf/`. A new tenant's database has none of these tables: they are on the `graf`
Alembic branch, applied only where the pipeline runs.

CLAUDE.md § 1: source-fact tables hold facts only, no description/summary/body columns. Third-party
text exists only in `venue_pages.raw_text` and `links`, a 7-day processing cache.
`tests/test_no_verbatim.py` enforces both.
"""

from datetime import date, datetime, time
from decimal import Decimal

from geoalchemy2 import Geography, WKBElement
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Identity,
    Index,
    MetaData,
    Numeric,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from art_curator.db.models import (
    EMBED_DIMENSIONS,
    EMBED_MARKER,
    EVENT_KINDS,
    MEDIA,
    NAMING_CONVENTION,
    TYPE_ANNOTATIONS,
    all_of,
    one_of,
    set_on_insert,
)

SCHEMA = "graf"


class GrafBase(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA, naming_convention=NAMING_CONVENTION)
    type_annotation_map = TYPE_ANNOTATIONS


def _source() -> Mapped[str]:
    return mapped_column(server_default=text("'graf'"))


# What `ingest/discover.py` can say about a page. `tests/test_seeds.py` checks these against its
# Literals, so a new page type cannot reach the database without a migration.
SEED_PAGE_TYPES = ("current_listing", "agenda", "past_archive", "single_show", "other")
SEED_CONFIDENCES = ("high", "medium", "low")
SEED_LANGUAGES = ("ca", "es", "en", "other")
SEED_STATUSES = ("accepted", "rejected", "ambiguous")

# What a fetch can leave on a `venue_pages` row: `ingest/pages.PageStatus` without `unavailable`,
# which is no answer at all and is never written (`tests/test_crawl.py` checks the pair).
PAGE_STATUSES = ("ok", "thin", "blocked", "robots", "error")
PAGE_KINDS = ("listing", "detail")  # a seed or pin, or a show's own page named by extraction
EXTRACT_STATUSES = ("ok", "failed")

# What `llm/extract.py` can answer with. `tests/test_extraction.py` checks these against its
# Literals, so a new value cannot reach the database without a migration.
EXTRACT_CONFIDENCES = ("high", "medium", "low")

# What `ingest/places.py` loads, most specific first: `resolve_place` prefers them in this order.
PLACE_KINDS = ("barri", "district", "municipality")


# --- Facts (source) ------------------------------------------------------------------------------


class Venue(GrafBase):
    """A venue term from an event source, joined in P1 to the venue's profile for its URL.

    `source` identifies which event source `source_venue_id` / `source_profile_id` are scoped to
    (today, always GRAF's `event-venues` term id / matched `users` profile id).

    A term is a *space* and a profile an *organisation*, so many rows may share one
    `source_profile_id` — MACBA is one profile and four terms (migration 0002). The join, the URLs,
    `crawl_enabled` and `is_pilot` are derived, and `ingest/sync.py` recomputes them every run.
    """

    __tablename__ = "venues"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = _source()
    source_venue_id: Mapped[int]  # event-venues term id, scoped to `source`
    source_profile_id: Mapped[int | None]  # venue profile, if matched; scoped to `source`
    name: Mapped[str]
    slug: Mapped[str]
    address: Mapped[str | None]
    city: Mapped[str | None]
    province: Mapped[str | None]  # GRAF `state`
    postcode: Mapped[str | None]
    # Geography, not geometry: ST_DWithin / ST_Distance then work in metres (CLAUDE.md § 8).
    geom: Mapped[WKBElement | None] = mapped_column(
        Geography("POINT", srid=4326, spatial_index=False)
    )
    website_url: Mapped[str | None]
    instagram_url: Mapped[str | None]
    crawl_enabled: Mapped[bool] = mapped_column(server_default=text("false"))
    is_pilot: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = set_on_insert()
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("ix_venues_geom", "geom", postgresql_using="gist"),
        UniqueConstraint("source", "source_venue_id"),
    )


class EventSnapshot(GrafBase):
    """One row per source event (a GRAF WordPress post, today) ever seen. `/events` is a live
    window, not an archive, so this table is the only history we have (CLAUDE.md § The GRAF API).

    Dates live on `event_occurrences`, not here: an event has one or more occurrences.
    `source_event_id` is stable across edits but only unique within `source`.
    """

    __tablename__ = "event_snapshots"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = _source()
    source_event_id: Mapped[int]  # post id; stable across edits, scoped to `source`
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("graf.venues.id"))
    # Titles are persisted as dedup identifiers — decided, not an oversight (CLAUDE.md § 1).
    title: Mapped[str]  # WordPress `title.rendered`
    title_en: Mapped[str | None]
    source_category_id: Mapped[int | None]  # acf.event_category (taxonomy term id)
    is_free: Mapped[bool | None]
    price_min: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    price_max: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    is_online: Mapped[bool | None]
    source_url: Mapped[str]
    web_url_ca: Mapped[str | None]
    web_url_es: Mapped[str | None]
    web_url_en: Mapped[str | None]
    source_modified_at: Mapped[datetime | None]
    first_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (
        Index("ix_event_snapshots_venue_id", "venue_id"),
        UniqueConstraint("source", "source_event_id"),
    )


class EventOccurrence(GrafBase):
    """When a source event happens (GRAF's `/events/{id}/occurrences`, today). A multi-week
    exhibition is one occurrence spanning its run; a recurring event would have several.

    If the source ever regenerates an occurrence (e.g. on a date edit), the old row stays behind
    with stale dates. `last_seen_at` is how the sync tells a superseded occurrence from a current
    one. `source_occurrence_id` is only unique within `source`.
    """

    __tablename__ = "event_occurrences"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = _source()
    event_id: Mapped[int] = mapped_column(ForeignKey("graf.event_snapshots.id", ondelete="CASCADE"))
    source_occurrence_id: Mapped[int] = mapped_column(BigInteger)
    starts_at: Mapped[datetime]
    ends_at: Mapped[datetime | None]
    first_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (
        Index("ix_event_occurrences_event_id", "event_id"),
        Index("ix_event_occurrences_starts_at", "starts_at"),
        UniqueConstraint("source", "source_occurrence_id"),
    )


# --- Derived (processing cache) -----------------------------------------------------------------


class VenuePage(GrafBase):
    """A crawled venue page. `raw_text` is all visible text (`ingest/pages.py`) and is
    purged (set NULL) after 7 days; the row survives so `content_hash` can still skip unchanged
    pages. Only an `ok` page holds text or a hash: a page we could not use is a status and nothing
    else.

    `links` is a listing page's numbered same-site links, `[{number, url, text}]`, which
    extraction answers with to name a show's own page. Their text is third-party too, so they
    are purged with `raw_text` and cannot exist without it.

    The `extract*` columns say what the last extraction saw: the hash, `EXTRACT_VERSION` and model
    it ran with. A page is extracted again only when one of the three moves, including a page
    that failed, so an unchanged page is never paid for twice. They outlive the purge, like
    `content_hash`."""

    __tablename__ = "venue_pages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    venue_id: Mapped[int] = mapped_column(ForeignKey("graf.venues.id"))
    url: Mapped[str] = mapped_column(unique=True)
    kind: Mapped[str] = mapped_column(server_default=text("'listing'"))  # one of PAGE_KINDS
    status: Mapped[str]  # what the last fetch found; one of PAGE_STATUSES
    http_status: Mapped[int | None]
    content_hash: Mapped[str | None]  # sha256 hex of raw_text
    raw_text: Mapped[str | None]  # 7-day TTL — the only third-party prose in the database
    # none_as_null: a page without links is SQL NULL, not a JSON `null` the CHECK would count.
    links: Mapped[list[dict[str, str | int]] | None] = mapped_column(JSONB(none_as_null=True))
    fetched_at: Mapped[datetime]
    extract_status: Mapped[str | None]  # one of EXTRACT_STATUSES; NULL until first extracted
    extracted_hash: Mapped[str | None]  # content_hash the last extraction read
    extract_version: Mapped[int | None]
    extract_model: Mapped[str | None]
    extracted_items: Mapped[int | None]  # exhibitions + events; NULL when it failed
    extracted_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (
        Index("ix_venue_pages_venue_id", "venue_id"),
        # Drives the purge job: only rows still holding text need scanning.
        Index(
            "ix_venue_pages_purge",
            "fetched_at",
            postgresql_where=text("raw_text IS NOT NULL"),
        ),
        CheckConstraint(one_of("status", PAGE_STATUSES), name="status"),
        CheckConstraint("links IS NULL OR raw_text IS NOT NULL", name="links_with_text"),
        CheckConstraint(one_of("kind", PAGE_KINDS), name="kind"),
        CheckConstraint(one_of("extract_status", EXTRACT_STATUSES), name="extract_status"),
        CheckConstraint(
            "extract_status IS NULL OR (extracted_hash IS NOT NULL AND extract_version IS NOT NULL"
            " AND extract_model IS NOT NULL AND extracted_at IS NOT NULL)",
            name="extract_marker",
        ),
    )


class VenueSeed(GrafBase):
    """What `discover` concluded about one candidate listing page: the machine's state. Human
    decisions live in `ingest/seeds.yaml` and are never written here.

    Every column is an enum, a count, a URL or an id. There is deliberately no reasoning column:
    the pass that fills this table reads third-party page text, and anything it wrote in prose
    could quote it (CLAUDE.md § 1).
    """

    __tablename__ = "venue_seeds"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    venue_id: Mapped[int] = mapped_column(ForeignKey("graf.venues.id"))
    url: Mapped[str]
    page_type: Mapped[str]
    confidence: Mapped[str]
    dated_items: Mapped[int]
    language: Mapped[str]
    status: Mapped[str]
    model: Mapped[str]
    discovered_at: Mapped[datetime] = mapped_column(server_default=func.now())
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (
        UniqueConstraint("venue_id", "url"),
        CheckConstraint(one_of("page_type", SEED_PAGE_TYPES), name="page_type"),
        CheckConstraint(one_of("confidence", SEED_CONFIDENCES), name="confidence"),
        CheckConstraint(one_of("language", SEED_LANGUAGES), name="language"),
        CheckConstraint(one_of("status", SEED_STATUSES), name="status"),
        CheckConstraint("dated_items >= 0", name="dated_items"),
    )


class _Extracted:
    """What `exhibitions` and `art_events` share: one item as extraction read it off a venue page.

    Facts (title, artists, dates, `detail_url`) plus `summary_en`, which is **ours**: written by
    the model, and checked by `extract.longest_shared_run` before it gets here (CLAUDE.md § 1).
    There is no column for anything the page itself said. `ingest/extraction.py` merges a
    show seen on several pages into one row; `source_url`, `content_hash`, `model` and
    `extract_version` say which page and which run wrote it last.
    """

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    venue_id: Mapped[int] = mapped_column(ForeignKey("graf.venues.id"))
    # Titles are persisted as dedup identifiers — decided, not an oversight (CLAUDE.md § 1).
    title: Mapped[str]
    title_key: Mapped[str]  # `normalize_name(title)`: what makes two titles one show
    artists: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    start_date: Mapped[date | None]
    end_date: Mapped[date | None]
    at_venue: Mapped[bool]
    detail_url: Mapped[str | None]
    summary_en: Mapped[str | None]  # ours, never the page's; NULL when the guard dropped it
    themes: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    media: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    confidence: Mapped[str]
    source_url: Mapped[str]
    content_hash: Mapped[str]
    model: Mapped[str]
    extract_version: Mapped[int]
    first_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(server_default=func.now())
    # What `search_events(query=...)` ranks by (`ingest/embedding.py`): a vector of our own
    # summary, themes and media, never of a page's text (CLAUDE.md § 1), with the model that made
    # it and the hash of the text it was made from. All three or none (`EMBED_MARKER`).
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBED_DIMENSIONS))
    embed_model: Mapped[str | None]
    embedded_hash: Mapped[str | None]


class Exhibition(_Extracted, GrafBase):
    __tablename__ = "exhibitions"

    __table_args__ = (
        UniqueConstraint("venue_id", "title_key"),
        CheckConstraint(one_of("confidence", EXTRACT_CONFIDENCES), name="confidence"),
        CheckConstraint(all_of("media", MEDIA), name="media"),
        CheckConstraint(EMBED_MARKER, name="embed_marker"),
    )


class ArtEvent(_Extracted, GrafBase):
    """An opening, talk, workshop… A guided tour repeats under one title, so the start date is
    part of the key, and a missing one counts as a value (`NULLS NOT DISTINCT`)."""

    __tablename__ = "art_events"

    kind: Mapped[str]
    start_time: Mapped[time | None]
    exhibition_id: Mapped[int | None] = mapped_column(
        ForeignKey("graf.exhibitions.id", ondelete="SET NULL")
    )

    __table_args__ = (
        UniqueConstraint("venue_id", "title_key", "start_date", postgresql_nulls_not_distinct=True),
        Index("ix_art_events_exhibition_id", "exhibition_id"),
        CheckConstraint(one_of("confidence", EXTRACT_CONFIDENCES), name="confidence"),
        CheckConstraint(all_of("media", MEDIA), name="media"),
        CheckConstraint(one_of("kind", EVENT_KINDS), name="kind"),
        CheckConstraint(EMBED_MARKER, name="embed_marker"),
    )


# --- Reference ----------------------------------------------------------------------------------


class Place(GrafBase):
    """A named area to measure distance from: a Barcelona barri or district, or a Catalan
    municipality. Open data, facts only (`ingest/places.py` names the sources and their licences),
    and replaced whole by every `load-places`.

    `geom` is one point: a barri's or district's centroid, a municipality's seat. `within` is what
    tells two places of one name apart ("Canyelles", barri of Nou Barris or municipality of the
    Garraf). `aliases` are other names the place answers to, such as the name without its article.
    """

    __tablename__ = "places"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[str]  # one of PLACE_KINDS
    code: Mapped[str]  # the source's own code: barri or district number, INE municipality code
    name: Mapped[str]
    aliases: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    within: Mapped[str | None]  # a barri's district, a district's city, a municipality's comarca
    geom: Mapped[WKBElement] = mapped_column(Geography("POINT", srid=4326, spatial_index=False))
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (
        UniqueConstraint("kind", "code"),
        CheckConstraint(one_of("kind", PLACE_KINDS), name="kind"),
    )
