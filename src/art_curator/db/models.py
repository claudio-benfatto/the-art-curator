"""ORM models. Each table lands in the phase that first writes it (PLAN.md § 4).

CLAUDE.md § 1: source-fact tables hold facts only — no description/summary/body columns.
Third-party text exists only in `venue_pages.raw_text`, a 7-day processing cache.
`tests/test_no_verbatim.py` enforces both.

Every fact table carries a `source` column (currently always `"graf"`) so a second event
source can land without renaming columns or widening uniqueness after the fact — external
ids are only unique per source, not globally.
"""

from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from geoalchemy2 import Geography, WKBElement
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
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

LLM_PURPOSES = ("chat", "eval_chat", "discover", "extract", "embed", "judge", "smoke")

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
MEDIA = (
    "painting", "drawing", "sculpture", "installation", "photography", "video", "film", "sound",
    "performance", "print", "textile", "ceramics", "digital", "architecture", "design",
    "mixed_media", "other",
)  # fmt: skip
EVENT_KINDS = (
    "opening", "talk", "workshop", "performance", "screening", "guided_tour", "concert", "fair",
    "other",
)  # fmt: skip

# Every embedding is this long whichever candidate made it, so one pgvector column holds either
# and the A/B compares like with like. Titan V2 offers 256/512/1024, Cohere v4 256 to 1536.
EMBED_DIMENSIONS = 1024

# What `ingest/places.py` loads, most specific first: `resolve_place` prefers them in this order.
PLACE_KINDS = ("barri", "district", "municipality")

MESSAGE_ROLES = ("user", "assistant")
# The shape `messages.content` is in: `anthropic`, a list of the Messages API's content blocks
# (rows written before migration 0013); `pydantic-ai`, one serialised Pydantic AI message.
MESSAGE_FORMATS = ("anthropic", "pydantic-ai")
FEEDBACK_RATINGS = ("good", "bad")
# The Langfuse instances `LANGFUSE` can name besides `off` (`config.py`).
LANGFUSE_INSTANCES = ("local", "cloud")
# What a remembered fact is about (`agent/profile.py`); the `remember` tool offers these and no
# others, so a new topic needs a migration.
PROFILE_TOPICS = ("media", "themes", "area", "budget", "language", "access", "other")


def _one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def _all_of(column: str, values: tuple[str, ...]) -> str:
    """Every element of the array `column` is one of `values`."""
    return f"{column} <@ ARRAY[" + ", ".join(f"'{v}'" for v in values) + "]::text[]"


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {datetime: DateTime(timezone=True), str: Text}


def _created_at() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


def _source() -> Mapped[str]:
    return mapped_column(server_default=text("'graf'"))


# --- Facts (source) ------------------------------------------------------------------------------


class Venue(Base):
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
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("ix_venues_geom", "geom", postgresql_using="gist"),
        UniqueConstraint("source", "source_venue_id"),
    )


class EventSnapshot(Base):
    """One row per source event (a GRAF WordPress post, today) ever seen. `/events` is a live
    window, not an archive, so this table is the only history we have (CLAUDE.md § The GRAF API).

    Dates live on `event_occurrences`, not here: an event has one or more occurrences.
    `source_event_id` is stable across edits but only unique within `source`.
    """

    __tablename__ = "event_snapshots"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = _source()
    source_event_id: Mapped[int]  # post id; stable across edits, scoped to `source`
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("venues.id"))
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


class EventOccurrence(Base):
    """When a source event happens (GRAF's `/events/{id}/occurrences`, today). A multi-week
    exhibition is one occurrence spanning its run; a recurring event would have several.

    If the source ever regenerates an occurrence (e.g. on a date edit), the old row stays behind
    with stale dates. `last_seen_at` is how the sync tells a superseded occurrence from a current
    one. `source_occurrence_id` is only unique within `source`.
    """

    __tablename__ = "event_occurrences"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = _source()
    event_id: Mapped[int] = mapped_column(ForeignKey("event_snapshots.id", ondelete="CASCADE"))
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


class VenuePage(Base):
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
    venue_id: Mapped[int] = mapped_column(ForeignKey("venues.id"))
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
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        Index("ix_venue_pages_venue_id", "venue_id"),
        # Drives the purge job: only rows still holding text need scanning.
        Index(
            "ix_venue_pages_purge",
            "fetched_at",
            postgresql_where=text("raw_text IS NOT NULL"),
        ),
        CheckConstraint(_one_of("status", PAGE_STATUSES), name="status"),
        CheckConstraint("links IS NULL OR raw_text IS NOT NULL", name="links_with_text"),
        CheckConstraint(_one_of("kind", PAGE_KINDS), name="kind"),
        CheckConstraint(_one_of("extract_status", EXTRACT_STATUSES), name="extract_status"),
        CheckConstraint(
            "extract_status IS NULL OR (extracted_hash IS NOT NULL AND extract_version IS NOT NULL"
            " AND extract_model IS NOT NULL AND extracted_at IS NOT NULL)",
            name="extract_marker",
        ),
    )


class VenueSeed(Base):
    """What `discover` concluded about one candidate listing page: the machine's state. Human
    decisions live in `ingest/seeds.yaml` and are never written here.

    Every column is an enum, a count, a URL or an id. There is deliberately no reasoning column:
    the pass that fills this table reads third-party page text, and anything it wrote in prose
    could quote it (CLAUDE.md § 1).
    """

    __tablename__ = "venue_seeds"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    venue_id: Mapped[int] = mapped_column(ForeignKey("venues.id"))
    url: Mapped[str]
    page_type: Mapped[str]
    confidence: Mapped[str]
    dated_items: Mapped[int]
    language: Mapped[str]
    status: Mapped[str]
    model: Mapped[str]
    discovered_at: Mapped[datetime] = mapped_column(server_default=func.now())
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("venue_id", "url"),
        CheckConstraint(_one_of("page_type", SEED_PAGE_TYPES), name="page_type"),
        CheckConstraint(_one_of("confidence", SEED_CONFIDENCES), name="confidence"),
        CheckConstraint(_one_of("language", SEED_LANGUAGES), name="language"),
        CheckConstraint(_one_of("status", SEED_STATUSES), name="status"),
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
    venue_id: Mapped[int] = mapped_column(ForeignKey("venues.id"))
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


EMBED_MARKER = (
    "(embedding IS NULL) = (embed_model IS NULL) AND (embedding IS NULL) = (embedded_hash IS NULL)"
)


class Exhibition(_Extracted, Base):
    __tablename__ = "exhibitions"

    __table_args__ = (
        UniqueConstraint("venue_id", "title_key"),
        CheckConstraint(_one_of("confidence", EXTRACT_CONFIDENCES), name="confidence"),
        CheckConstraint(_all_of("media", MEDIA), name="media"),
        CheckConstraint(EMBED_MARKER, name="embed_marker"),
    )


class ArtEvent(_Extracted, Base):
    """An opening, talk, workshop… A guided tour repeats under one title, so the start date is
    part of the key, and a missing one counts as a value (`NULLS NOT DISTINCT`)."""

    __tablename__ = "art_events"

    kind: Mapped[str]
    start_time: Mapped[time | None]
    exhibition_id: Mapped[int | None] = mapped_column(
        ForeignKey("exhibitions.id", ondelete="SET NULL")
    )

    __table_args__ = (
        UniqueConstraint("venue_id", "title_key", "start_date", postgresql_nulls_not_distinct=True),
        Index("ix_art_events_exhibition_id", "exhibition_id"),
        CheckConstraint(_one_of("confidence", EXTRACT_CONFIDENCES), name="confidence"),
        CheckConstraint(_all_of("media", MEDIA), name="media"),
        CheckConstraint(_one_of("kind", EVENT_KINDS), name="kind"),
        CheckConstraint(EMBED_MARKER, name="embed_marker"),
    )


# --- Reference ----------------------------------------------------------------------------------


class Place(Base):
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
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("kind", "code"),
        CheckConstraint(_one_of("kind", PLACE_KINDS), name="kind"),
    )


# --- User ---------------------------------------------------------------------------------------


class User(Base):
    """Someone talking to the curator, as a client knows them. `client` is an opaque string, the
    name the client's API key is listed under ("cli", say), and `external_id` its id for the
    person: the backend never learns what the client is (CLAUDE.md § 3).

    A row means the person is admitted to the API, unless `revoked_at` is set
    (`agent/admission.py`)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    client: Mapped[str]
    external_id: Mapped[str]
    created_at: Mapped[datetime] = _created_at()
    revoked_at: Mapped[datetime | None]
    # How many turns they began on `turns_day`, a day in SITE_TIMEZONE (`agent/limits.py`).
    turns_day: Mapped[date | None]
    turns_today: Mapped[int] = mapped_column(server_default=text("0"))
    # Their own cap on turns a day, set with `cli user limit`; NULL is USER_TURNS_PER_DAY.
    turns_per_day: Mapped[int | None]

    __table_args__ = (
        UniqueConstraint("client", "external_id"),
        CheckConstraint("turns_per_day >= 0", name="turns_per_day"),
    )


class Invite(Base):
    """A single-use code that admits one person (`agent/admission.py`), kept as its hash. It names
    no client: the one that redeems it decides whose user the person is."""

    __tablename__ = "invites"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    code_sha256: Mapped[str] = mapped_column(unique=True)
    note: Mapped[str | None]  # the admin's own reminder of who it is for
    created_at: Mapped[datetime] = _created_at()
    expires_at: Mapped[datetime]
    redeemed_at: Mapped[datetime | None]
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))

    __table_args__ = (
        CheckConstraint("(redeemed_at IS NULL) = (user_id IS NULL)", name="redeemed_marker"),
        Index("ix_invites_user_id", "user_id"),
    )


class Conversation(Base):
    """One conversation: the context block it opened with, frozen, and the local day that block's
    calendar starts from. `agent/store.py` ends it after `IDLE` without a turn or once `day` is
    past, and `ended_at` is when it was closed, which is never before that.

    `location` is the point the person shared, which `search_events(near_me=true)` measures from;
    the model never sees it. It goes when the conversation ends (migration 0012)."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    context: Mapped[str]  # the first block of the first user turn (`agent/prompt.py`)
    day: Mapped[date]  # today, in SITE_TIMEZONE, when it opened: where the calendar starts
    # When the last saved turn began; at first, when the conversation opened.
    last_turn_at: Mapped[datetime] = mapped_column(server_default=func.now())
    ended_at: Mapped[datetime | None]
    location: Mapped[WKBElement | None] = mapped_column(
        Geography("POINT", srid=4326, spatial_index=False)
    )
    located_at: Mapped[datetime | None]  # when `location` was shared
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        CheckConstraint("(location IS NULL) = (located_at IS NULL)", name="location_marker"),
        Index("ix_conversations_user_id", "user_id"),
        # At most one open conversation a user: the one a new turn joins.
        Index(
            "uq_conversations_open_user_id",
            "user_id",
            unique=True,
            postgresql_where=text("ended_at IS NULL"),
        ),
    )


class Message(Base):
    """One message of a conversation, `content` exactly as sent and received: thinking parts
    with their signatures, tool calls, tool results. The loop replays them unchanged, since any
    edit to history breaks the cache from that point on (CLAUDE.md § 6).

    `format` says what `content` holds (MESSAGE_FORMATS). New rows are one serialised Pydantic AI
    `ModelMessage` (ADR 0002): `role` is `user` for a `ModelRequest`, `assistant` for a
    `ModelResponse`. It has no default, so every writer names it.

    `content` is `json`, not `jsonb`: `jsonb` reorders an object's keys, so a tool call's input
    would come back in another order than the model wrote it, and the replayed request would no
    longer start with the one before it.

    Every message of a turn carries the turn's `trace_id`; the last assistant message of a turn
    carries its `iteration_count`, and is the reply that feedback rates."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    position: Mapped[int]  # 0, 1, 2… within the conversation
    role: Mapped[str]  # one of MESSAGE_ROLES
    format: Mapped[str]  # one of MESSAGE_FORMATS
    # A list of content blocks (`anthropic`) or one message's object (`pydantic-ai`).
    content: Mapped[Any] = mapped_column(JSON)
    trace_id: Mapped[str | None]
    iteration_count: Mapped[int | None]
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("conversation_id", "position"),
        CheckConstraint(_one_of("role", MESSAGE_ROLES), name="role"),
        CheckConstraint(_one_of("format", MESSAGE_FORMATS), name="format"),
        CheckConstraint(
            "iteration_count IS NULL OR role = 'assistant'", name="iteration_count_on_reply"
        ),
    )


class Feedback(Base):
    """What the user made of one reply: `good` or `bad`. One verdict a reply; a second replaces
    the first."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), unique=True
    )
    rating: Mapped[str]  # one of FEEDBACK_RATINGS
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (CheckConstraint(_one_of("rating", FEEDBACK_RATINGS), name="rating"),)


class ProfileFact(Base):
    """One thing the curator learned about a user, in its own words: what `remember` wrote.
    Append-only: a correction is a new fact, and the one it replaces points at it through
    `superseded_by`. The live profile is the facts nothing has superseded (`agent/profile.py`)."""

    __tablename__ = "profile_facts"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    topic: Mapped[str]  # one of PROFILE_TOPICS
    fact: Mapped[str]  # one short English sentence the model wrote
    superseded_by: Mapped[int | None] = mapped_column(ForeignKey("profile_facts.id"))
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        Index("ix_profile_facts_user_id", "user_id"),
        CheckConstraint(_one_of("topic", PROFILE_TOPICS), name="topic"),
    )


# --- Telemetry ----------------------------------------------------------------------------------


class TurnTrace(Base):
    """The Langfuse trace of one chat turn, recorded before its first model call so that a failed
    turn's is known too (`obs/turn_traces.py`). Nothing is recorded with Langfuse off.

    Deleting the user sets `user_id` to NULL, which means "delete this trace": the row stays,
    tied to nobody, until Langfuse has been sent it twice."""

    __tablename__ = "turn_traces"

    trace_id: Mapped[str] = mapped_column(primary_key=True)  # OTel, hex
    instance: Mapped[str] = mapped_column(primary_key=True)  # one of LANGFUSE_INSTANCES
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = _created_at()
    submitted_at: Mapped[datetime | None]  # when Langfuse was first asked to delete it

    __table_args__ = (
        Index("ix_turn_traces_user_id", "user_id"),
        CheckConstraint(_one_of("instance", LANGFUSE_INSTANCES), name="instance"),
    )


class LlmCall(Base):
    """One row per model call, written by `llm/client.py` and nothing else (CLAUDE.md § 2).
    Holds metadata only — never prompt or completion bodies."""

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = _created_at()
    trace_id: Mapped[str | None]  # OTel, hex
    span_id: Mapped[str | None]
    provider: Mapped[str]  # which Bedrock endpoint served it; values are set by llm/client.py
    model: Mapped[str]
    purpose: Mapped[str]
    request_id: Mapped[str | None]  # provider request id, for AWS-side lookup
    input_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    cache_creation_input_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    cache_read_input_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    latency_ms: Mapped[int]
    stop_reason: Mapped[str | None]
    error_type: Mapped[str | None]  # exception class on failure; failed calls are recorded too

    __table_args__ = (
        CheckConstraint(
            "purpose IN (" + ", ".join(f"'{p}'" for p in LLM_PURPOSES) + ")", name="purpose"
        ),
        Index("ix_llm_calls_created_at", "created_at"),
        Index("ix_llm_calls_trace_id", "trace_id"),
    )
