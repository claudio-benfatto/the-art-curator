"""ORM models of the core: the canonical tables every source loads into, the conversations, and
`llm_calls`. A deployment serves one tenant (ADR 0004), so no table has a tenant column.

The canonical tables (`venues`, `items`, `occurrences`, `places`) are written by `ingest/load.py`
and nothing else: a source reaches them only as a batch of `contract.py`. Every row a source fed
carries `source` and that source's own `external_id`, unique together, so two sources never share
an id space and a source's ids may be any text (a CRM's UUID fits).

What prose may be stored depends on who owns it (ADR 0005, CLAUDE.md § 1): `items.description` is
the tenant's own text (`owner`) or a summary we wrote (`generated`), never a third party's. The
other canonical tables hold facts only. `tests/test_no_verbatim.py` enforces both.

GRAF's working tables are not here: they are `db/graf_models.py`, in the `graf` schema.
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

# The product's vocabulary (ADR 0004): a source maps onto it, and keeps its own label in
# `items.category`. A new value needs a migration, since a CHECK holds every column to it.
MEDIA = (
    "painting", "drawing", "sculpture", "installation", "photography", "video", "film", "sound",
    "performance", "print", "textile", "ceramics", "digital", "architecture", "design",
    "mixed_media", "other",
)  # fmt: skip
EVENT_KINDS = (
    "opening", "talk", "workshop", "performance", "screening", "guided_tour", "concert", "fair",
    "other",
)  # fmt: skip
# What an item is: an exhibition, or an event of one of EVENT_KINDS.
ITEM_KINDS = ("exhibition", *EVENT_KINDS)
# Who wrote `items.description` (ADR 0005): the tenant, who owns it, or our model.
DESCRIPTION_ORIGINS = ("owner", "generated")

# Every embedding is this long whichever candidate made it, so one pgvector column holds either
# and the A/B compares like with like. Titan V2 offers 256/512/1024, Cohere v4 256 to 1536.
EMBED_DIMENSIONS = 1024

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


def one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def all_of(column: str, values: tuple[str, ...]) -> str:
    """Every element of the array `column` is one of `values`."""
    return f"{column} <@ ARRAY[" + ", ".join(f"'{v}'" for v in values) + "]::text[]"


# Shared with `db/graf_models.py`, so a constraint has the same name in either schema.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}
TYPE_ANNOTATIONS = {datetime: DateTime(timezone=True), str: Text}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = TYPE_ANNOTATIONS


def set_on_insert() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


def set_on_change() -> Mapped[datetime]:
    return mapped_column(server_default=func.now(), onupdate=func.now())


def text_array() -> Mapped[list[str]]:
    return mapped_column(ARRAY(Text), server_default=text("'{}'"))


def attributes() -> Mapped[dict[str, Any]]:
    """A source's own facts, which the canonical columns have no place for (GRAF's profile id,
    say). Short values only: `contract.py` refuses anything that could hold a sentence."""
    return mapped_column(JSONB, server_default=text("'{}'::jsonb"))


EMBED_MARKER = (
    "(embedding IS NULL) = (embed_model IS NULL) AND (embedding IS NULL) = (embedded_hash IS NULL)"
)


# --- Canonical: what every source loads into (ADR 0004) -----------------------------------------


class Venue(Base):
    """A place items happen at, as one source knows it. The core never matches venues across
    sources: two sources that know one museum make two rows, and merging them is the pipeline's
    job, before the batch."""

    __tablename__ = "venues"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str]
    external_id: Mapped[str]
    name: Mapped[str]
    address: Mapped[str | None]
    city: Mapped[str | None]
    region: Mapped[str | None]
    postcode: Mapped[str | None]
    country: Mapped[str | None]
    # Geography, not geometry: ST_DWithin / ST_Distance then work in metres (CLAUDE.md § 8).
    # NULL when the source has no point: geocoding is the pipeline's job, not the core's.
    geom: Mapped[WKBElement | None] = mapped_column(
        Geography("POINT", srid=4326, spatial_index=False)
    )
    website_url: Mapped[str | None]
    attributes: Mapped[dict[str, Any]] = attributes()
    created_at: Mapped[datetime] = set_on_insert()
    updated_at: Mapped[datetime] = set_on_change()  # last changed, not last loaded

    __table_args__ = (
        Index("ix_venues_geom", "geom", postgresql_using="gist"),
        UniqueConstraint("source", "external_id"),
    )


class Item(Base):
    """An exhibition or an event: what the curator recommends. Its dates are `occurrences`.

    `venue_id` may name a venue of another source (a ticketing source's items at a CRM's venues).
    `parent_item_id` is an event's exhibition, of the same source. `withdrawn_at` is set when a
    `snapshot` batch of the item's source no longer carries it, and cleared if one does again;
    search skips a withdrawn item.

    `description` is the only column that holds a sentence, and `description_origin` says whose:
    `owner`, the tenant's own text, stored and shown as given, or `generated`, our summary of
    text we do not own (ADR 0005). `content_hash` is the hash of the item as loaded, occurrences
    included, so a load that changes nothing writes nothing."""

    __tablename__ = "items"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str]
    external_id: Mapped[str]
    venue_id: Mapped[int | None] = mapped_column(ForeignKey("venues.id"))
    kind: Mapped[str]  # one of ITEM_KINDS
    category: Mapped[str | None]  # the source's own label for what it is
    # Titles are persisted as identifiers — decided, not an oversight (CLAUDE.md § 1).
    title: Mapped[str]
    title_en: Mapped[str | None]
    artists: Mapped[list[str]] = text_array()
    media: Mapped[list[str]] = text_array()  # each one of MEDIA
    themes: Mapped[list[str]] = text_array()
    description: Mapped[str | None]  # the owner's text, or our summary: never a third party's
    description_origin: Mapped[str | None]  # one of DESCRIPTION_ORIGINS
    is_free: Mapped[bool | None]
    price_min: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    price_max: Mapped[Decimal | None] = mapped_column(Numeric(8, 2))
    currency: Mapped[str | None]  # ISO 4217
    url: Mapped[str | None]  # the item's own page, for a visitor
    source_url: Mapped[str | None]  # where the source's record of it is
    at_venue: Mapped[bool] = mapped_column(server_default=text("true"))
    is_online: Mapped[bool] = mapped_column(server_default=text("false"))
    parent_item_id: Mapped[int | None] = mapped_column(ForeignKey("items.id", ondelete="SET NULL"))
    withdrawn_at: Mapped[datetime | None]
    content_hash: Mapped[str]
    # What `search_events(query=...)` will rank by: a vector of the description, themes and
    # media, with the model that made it and the hash of the text it was made from. All three or
    # none (`EMBED_MARKER`).
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBED_DIMENSIONS))
    embed_model: Mapped[str | None]
    embedded_hash: Mapped[str | None]
    attributes: Mapped[dict[str, Any]] = attributes()
    first_seen_at: Mapped[datetime] = set_on_insert()
    updated_at: Mapped[datetime] = set_on_change()  # last changed, not last loaded

    __table_args__ = (
        UniqueConstraint("source", "external_id"),
        Index("ix_items_venue_id", "venue_id"),
        Index("ix_items_parent_item_id", "parent_item_id"),
        CheckConstraint(one_of("kind", ITEM_KINDS), name="kind"),
        CheckConstraint(all_of("media", MEDIA), name="media"),
        CheckConstraint(one_of("description_origin", DESCRIPTION_ORIGINS), name="origin"),
        CheckConstraint(
            "(description IS NULL) = (description_origin IS NULL)", name="description_marker"
        ),
        CheckConstraint("price_min <= price_max", name="prices"),
        CheckConstraint("currency ~ '^[A-Z]{3}$'", name="currency"),
        CheckConstraint(EMBED_MARKER, name="embed_marker"),
    )


class Occurrence(Base):
    """When an item happens: local days and a local time, in the tenant's timezone. The pipeline
    converts, so the core does date arithmetic on dates (CLAUDE.md § 8) and converts nothing. An
    exhibition is usually one occurrence spanning its run; a recurring event has several.
    `external_id` is unique within its item."""

    __tablename__ = "occurrences"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"))
    external_id: Mapped[str]
    starts_on: Mapped[date]
    ends_on: Mapped[date | None]  # NULL: a single day
    start_time: Mapped[time | None]

    __table_args__ = (
        UniqueConstraint("item_id", "external_id"),
        Index("ix_occurrences_starts_on", "starts_on"),
        CheckConstraint("ends_on >= starts_on", name="dates"),
    )


class Place(Base):
    """A named area to measure distance from (`search_events(near=...)`), as one source names
    it. `kind` is the source's word for it ("barri", "county"); `rank` is how specific it is, and
    `resolve_place` prefers the lowest when one name means several places. `within` tells two
    places of one name apart. Facts only."""

    __tablename__ = "places"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str]
    external_id: Mapped[str]
    name: Mapped[str]
    aliases: Mapped[list[str]] = text_array()
    kind: Mapped[str]
    rank: Mapped[int]
    within: Mapped[str | None]
    geom: Mapped[WKBElement] = mapped_column(Geography("POINT", srid=4326, spatial_index=False))
    created_at: Mapped[datetime] = set_on_insert()
    updated_at: Mapped[datetime] = set_on_change()

    __table_args__ = (
        UniqueConstraint("source", "external_id"),
        CheckConstraint("rank >= 0", name="rank"),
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
    created_at: Mapped[datetime] = set_on_insert()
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
    created_at: Mapped[datetime] = set_on_insert()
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
    created_at: Mapped[datetime] = set_on_insert()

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
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (
        UniqueConstraint("conversation_id", "position"),
        CheckConstraint(one_of("role", MESSAGE_ROLES), name="role"),
        CheckConstraint(one_of("format", MESSAGE_FORMATS), name="format"),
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
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (CheckConstraint(one_of("rating", FEEDBACK_RATINGS), name="rating"),)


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
    created_at: Mapped[datetime] = set_on_insert()

    __table_args__ = (
        Index("ix_profile_facts_user_id", "user_id"),
        CheckConstraint(one_of("topic", PROFILE_TOPICS), name="topic"),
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
    created_at: Mapped[datetime] = set_on_insert()
    submitted_at: Mapped[datetime | None]  # when Langfuse was first asked to delete it

    __table_args__ = (
        Index("ix_turn_traces_user_id", "user_id"),
        CheckConstraint(one_of("instance", LANGFUSE_INSTANCES), name="instance"),
    )


class LlmCall(Base):
    """One row per model call, written by `llm/client.py` and nothing else (CLAUDE.md § 2).
    Holds metadata only — never prompt or completion bodies."""

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = set_on_insert()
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
