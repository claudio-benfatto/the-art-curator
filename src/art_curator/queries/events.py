"""The shared query module (PLAN.md § 3): the curator's view of the canonical tables (ADR 0004).
`search_events` and `get_events` are its tools; `resolve_place` is what `near` means; `venues`
and `llm_costs` are for the dev MCP server.

Every function takes an `AsyncSession`, only reads, and returns frozen dataclasses. Whoever calls
them owns the session and its transaction; `mcp_server.py` makes it a read-only one.

Rules the code encodes:

- **No source is special.** Every row came in a batch of `contract.py`, through `ingest/load.py`,
  and whatever rule one source needs (which of its events are still on, which two rows are one
  show) ran in its pipeline before the batch. What is left is the same for every source: an item
  its source withdrew (`withdrawn_at`) is never searched or hydrated.
- **Dates are decided in Postgres** (CLAUDE.md § 8), on the local days and times the pipeline
  converted to, so nothing here converts a timestamp. An occurrence with no start may already
  have begun. One with no end lasts its start day if it is an event, and is open-ended if it is
  an exhibition: the rule `contract.Occurrence` states.
- **One prose column.** `items.description` is the tenant's own text or our summary, never a
  third party's (ADR 0005), and only `get_events` returns it, with whose it is.
- **Rows are capped by the caller's `limit`.** These rows land in a conversation, so a query
  that could return hundreds takes one.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass, field, fields
from datetime import date, datetime, time
from decimal import Decimal
from typing import Annotated, Any

from geoalchemy2 import Geography, Geometry
from pydantic import WithJsonSchema
from sqlalchemy import (
    Date,
    Float,
    Numeric,
    Select,
    Text,
    and_,
    case,
    cast,
    func,
    literal,
    literal_column,
    null,
    or_,
    select,
    union_all,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import CompoundSelect

from art_curator.contract import ITEM_KINDS
from art_curator.db.models import Item, LlmCall, Occurrence, Place, Venue

VENUES = Venue.__table__
ITEMS = Item.__table__
OCCURRENCES = Occurrence.__table__
PLACES = Place.__table__
CALLS = LlmCall.__table__


async def _rows[T](
    session: AsyncSession, row_type: type[T], query: Select | CompoundSelect
) -> list[T]:
    return [row_type(**row._mapping) for row in await session.execute(query)]


# A time of day at the venue's clock, "19:00:00". Its JSON schema is a pattern, not pydantic's
# `format: time`: that format is RFC 3339's full-time, which has an offset, so an MCP client that
# checks formats refuses every start time the dev server returns (found 2026-11-23).
LocalTime = Annotated[
    time, WithJsonSchema({"type": "string", "pattern": r"^\d{2}:\d{2}(:\d{2}(\.\d+)?)?$"})
]


def latitude(geom: Any) -> ColumnElement[float]:
    # ST_X / ST_Y take a geometry, not a geography. Same type and SRID, so the cast is exact.
    return func.ST_Y(cast(geom, Geometry("POINT", srid=4326)))


def longitude(geom: Any) -> ColumnElement[float]:
    return func.ST_X(cast(geom, Geometry("POINT", srid=4326)))


# --- venues --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VenueRow:
    id: int
    source: str
    external_id: str  # the source's own id for it
    name: str
    city: str | None
    website_url: str | None
    latitude: float | None  # NULL: the source gave no point
    longitude: float | None
    items: int  # items at it, of any source, that are not withdrawn


async def venues(
    session: AsyncSession,
    *,
    name: str | None = None,
    source: str | None = None,
    limit: int = 100,
) -> list[VenueRow]:
    """Venues by name. `name` matches any part of it, ignoring case."""
    items = (
        select(func.count())
        .where(ITEMS.c.venue_id == VENUES.c.id, ITEMS.c.withdrawn_at.is_(None))
        .scalar_subquery()
    )
    query = (
        select(
            VENUES.c.id,
            VENUES.c.source,
            VENUES.c.external_id,
            VENUES.c.name,
            VENUES.c.city,
            VENUES.c.website_url,
            latitude(VENUES.c.geom).label("latitude"),
            longitude(VENUES.c.geom).label("longitude"),
            items.label("items"),
        )
        .order_by(VENUES.c.name, VENUES.c.id)
        .limit(limit)
    )
    if name:
        query = query.where(VENUES.c.name.icontains(name, autoescape=True))
    if source is not None:
        query = query.where(VENUES.c.source == source)
    return await _rows(session, VenueRow, query)


# --- search and hydrate: the curator's tools -----------------------------------------------------
#
# One row per occurrence of an item that is not withdrawn (PLAN.md § 8, P3). Its id, `e:` and the
# occurrence's id, is the one id space the model sees: an exhibition is usually one occurrence,
# and an event on several dates is listed once for each. An item with no occurrence, a show with
# no date at all, is in no window and so is never searched.
#
# Distance is to the venue's point. An item shown elsewhere (`at_venue` false) or online has no
# place, so it has no distance and never falls inside a radius.
#
# A `query` (semantic ranking, PLAN.md § 8, P3) decides only which rows survive `limit`: the ones
# whose vector is closest to it, the rows without one of its model last (items with no
# description). The rows kept still come nearest first, so a query changes nothing until the list
# is cut.

KINDS = ITEM_KINDS
MAX_HYDRATE = 10  # ids per `get_events` call (PLAN.md § 5)

EVENT_ID_PATTERN = r"^e:([0-9]+)$"  # a plain group: tool schemas take it as is
_EVENT_ID = re.compile(EVENT_ID_PATTERN)


def event_id(occurrence_id: int) -> str:
    """How the model names an occurrence: `e:12`."""
    return f"e:{occurrence_id}"


def parse_event_id(text: str) -> int:
    """`"e:12"` -> 12, the occurrence's id. Raises ValueError for anything else."""
    match = _EVENT_ID.match(text)
    if match is None:
        raise ValueError(f"{text!r} is not an id from search_events (e:12)")
    return int(match.group(1))


def _event_id(column: Any) -> ColumnElement[str]:
    """`e:` || id, in SQL. NULL stays NULL."""
    return literal("e:").concat(cast(column, Text))


def first_day_on() -> ColumnElement[date | None]:
    """The first day it is on. NULL: some day before its end, which may have passed."""
    return OCCURRENCES.c.starts_on


def last_day_on() -> ColumnElement[date | None]:
    """The last day it is on: its end, or with none, its start day for an event. NULL is an
    exhibition with no end date, which may still be on."""
    return case(
        (ITEMS.c.kind == "exhibition", OCCURRENCES.c.ends_on),
        else_=func.coalesce(OCCURRENCES.c.ends_on, OCCURRENCES.c.starts_on),
    )


def place_of() -> ColumnElement[Any]:
    """The point an item is at: its venue's, unless it is shown elsewhere or online."""
    return case((and_(ITEMS.c.at_venue, ~ITEMS.c.is_online), VENUES.c.geom))


def occurrence_rows() -> Any:
    """Occurrences with their item and its venue: what search and hydrate read from."""
    return OCCURRENCES.join(ITEMS, ITEMS.c.id == OCCURRENCES.c.item_id).outerjoin(
        VENUES, VENUES.c.id == ITEMS.c.venue_id
    )


NOT_WITHDRAWN = ITEMS.c.withdrawn_at.is_(None)


# --- places: what `near` measures from ----------------------------------------------------------
#
# A name becomes a point here, never in the model (CLAUDE.md § 8). It names a place (`places`, of
# whatever kinds the tenant's sources name: barris, counties, towns) or a venue that has a point.
# A place answers to its name, its aliases, and its name with what it lies within ("Canyelles,
# Garraf"); a venue to its name, and its name with its city ("PiRA, Barcelona"). Case, accents
# and punctuation never count: both sides go through `_match_key`.
#
# The matches are the names equal to what was asked or, when none is, those that hold every word
# of it: a name or alias, never the qualified form, and only from MIN_PART_CHARS characters, so a
# stray "22" or "de" is no place. Matches all within MERGE_RADIUS_KM of the first are one spot,
# and the first is taken: a place before a venue, the most specific place (the lowest `rank`),
# then the shortest name. That is how "Les Corts" is the barri rather than also its district
# (centroids 1.4 km apart), and "Barcelona" the city rather than also a venue of that name.
# Matches further apart are candidates, for whoever asked to pick one of: "Canyelles" is a barri
# of Nou Barris and a town in the Garraf.

VENUE_KIND = "venue"  # what `PlaceRow.kind` says for a venue
MERGE_RADIUS_KM = 1.5
MIN_PART_CHARS = 4  # "22@" holds no word of four characters, so it is not "Aparador 22"
MAX_CANDIDATES = 10


def _match_key(column: Any) -> ColumnElement[str]:
    """A name made comparable in SQL: decomposed (NFKD) with its accents dropped, lower case, `&`
    as ` and `, every other run of non-alphanumerics one space. It follows `text.title_key`. Both
    names of a comparison go through this one expression, so the two sides can never disagree
    about how a name is normalised."""
    decomposed = func.normalize(column, literal_column("NFKD"))
    unaccented = func.lower(func.regexp_replace(decomposed, "[\u0300-\u036f]", "", "g"))
    spaced = func.regexp_replace(func.replace(unaccented, "&", " and "), "[^[:alnum:]]+", " ", "g")
    return func.btrim(spaced)


@dataclass(frozen=True)
class PlaceRow:
    name: str
    kind: str  # the source's word for a place ("barri", "county"), or "venue"
    # What it lies within: a barri's district, a municipality's comarca, a venue's city.
    within: str | None
    latitude: float
    longitude: float

    def qualified(self) -> str:
        """How to ask for this one and nothing else: "Canyelles, Garraf"."""
        return f"{self.name}, {self.within}" if self.within else self.name


@dataclass(frozen=True)
class PlaceMatch:
    place: PlaceRow | None  # what the name means; None when it means nothing, or several things
    candidates: list[PlaceRow]  # the several things, most specific first; empty when unknown


class UnresolvedPlace(ValueError):
    """`near` names no place, or several far apart."""

    def __init__(self, asked: str, candidates: list[PlaceRow]) -> None:
        self.candidates = candidates
        if candidates:
            listed = "; ".join(f"{c.qualified()!r} ({c.kind})" for c in candidates)
            message = f"{asked!r} could be any of: {listed}. Ask again with one of those names."
        else:
            message = f"No place or venue is called {asked!r}."
        super().__init__(message)


def _names() -> CompoundSelect:
    """One row per name a place or venue answers to. `whole_only` marks a name qualified by where
    it is, which only an exact match may use: its words would otherwise match every venue in a
    town. A venue has no rank and comes after every place. A venue without a point is nowhere to
    measure from, so it has no names here."""
    p, v = PLACES.c, VENUES.c

    def row(
        is_venue: bool,
        kind: Any,
        rank: Any,
        id_: Any,
        name: Any,
        within: Any,
        geom: Any,
        label: Any,
        whole_only: bool,
    ) -> Select:
        return select(
            literal(is_venue).label("is_venue"),
            kind.label("kind"),
            rank.label("rank"),
            id_.label("id"),
            name.label("name"),
            within.label("within"),
            geom.label("geom"),
            label.label("label"),
            literal(whole_only).label("whole_only"),
        )

    own = func.unnest(func.array_prepend(p.name, p.aliases), type_=Text)
    qualified_place = p.name.concat(", ").concat(p.within)
    qualified_venue = v.name.concat(", ").concat(v.city)
    venue, no_rank = literal(VENUE_KIND, Text), cast(null(), p.rank.type)
    return union_all(
        row(False, p.kind, p.rank, p.id, p.name, p.within, p.geom, own, False),
        row(False, p.kind, p.rank, p.id, p.name, p.within, p.geom, qualified_place, True),
        row(True, venue, no_rank, v.id, v.name, v.city, v.geom, v.name, False)
        .where(v.geom.is_not(None)),
        row(True, venue, no_rank, v.id, v.name, v.city, v.geom, qualified_venue, True)
        .where(v.geom.is_not(None)),
    )  # fmt: skip


def point(lat: float, lon: float) -> ColumnElement[Any]:
    """A point to measure from, of the type the `geom` columns have."""
    return cast(func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326), Geography("POINT", srid=4326))


async def resolve_place(session: AsyncSession, name: str) -> PlaceMatch:
    """The place or venue `name` means, or the candidates when it could mean several far apart
    (rules at the top of this section)."""
    asked = _match_key(literal(name, Text))
    names = _names().subquery("names")
    key = _match_key(names.c.label)
    holds_every_word = func.string_to_array(key, " ").op("@>")(func.string_to_array(asked, " "))
    tier = case(
        (key == asked, 0),
        (
            and_(~names.c.whole_only, func.length(asked) >= MIN_PART_CHARS, holds_every_word),
            1,
        ),
    )
    # One row per place or venue, at the best tier any of its names reached.
    matched = (
        select(
            names.c.is_venue,
            names.c.kind,
            names.c.rank,
            names.c.id,
            names.c.name,
            names.c.within,
            names.c.geom,
            tier.label("tier"),
        )
        .where(asked != "", tier.is_not(None))
        .distinct(names.c.is_venue, names.c.id)
        .order_by(names.c.is_venue, names.c.id, tier)
        .subquery("matched")
    )
    m = matched.c
    order = [m.tier, m.is_venue, m.rank, func.length(m.name), m.name]
    query = select(
        m.tier,
        m.name,
        m.kind,
        m.within,
        latitude(m.geom).label("latitude"),
        longitude(m.geom).label("longitude"),
        func.ST_DWithin(
            m.geom, func.first_value(m.geom).over(order_by=order), MERGE_RADIUS_KM * 1000
        ).label("near_first"),
    ).order_by(*order)

    rows = (await session.execute(query)).all()
    best = [row for row in rows if row.tier == rows[0].tier]
    places = [PlaceRow(r.name, r.kind, r.within, r.latitude, r.longitude) for r in best]
    if places and all(row.near_first for row in best):
        return PlaceMatch(place=places[0], candidates=[])
    return PlaceMatch(place=None, candidates=places[:MAX_CANDIDATES])


async def resolve_origin(
    session: AsyncSession, *, near: str | None, lat: float | None, lon: float | None
) -> PlaceRow | None:
    """The place `near` names, to measure from, or None without one. Raises UnresolvedPlace when it
    names nothing, or several places far apart, and ValueError when `near`, `lat` and `lon` do not
    go together."""
    if (lat is None) != (lon is None):
        raise ValueError("lat and lon come together")
    if near is None:
        return None
    if lat is not None:
        raise ValueError("near or lat and lon, not both")
    match = await resolve_place(session, near)
    if match.place is None:
        raise UnresolvedPlace(near, match.candidates)
    return match.place


@dataclass(frozen=True)
class EventRow:
    """One thing to see, as `search_events` lists it: what the model ranks by, ~50 tokens.
    Never a description: hydrating the shortlist with `get_events` is what that is for."""

    id: str  # e:12, the occurrence
    kind: str  # one of KINDS: what `kinds` filters on
    category: str | None  # the source's own label (seminari, festival…), finer than `kind`
    title: str
    venue: str | None  # NULL for an item with no venue
    start: date | None  # NULL: no start given; it may already be on
    end: date | None  # NULL: an exhibition with no end date, which may still be on
    ends_in_days: int | None  # from date_from to `end`: 0 means it ends on date_from
    distance_km: float | None  # from the point asked about; NULL with no point or no place
    at_venue: bool  # False: shown elsewhere (a fair, another space) or online
    is_free: bool | None  # NULL is unknown, not paid
    artists: list[str]
    media: list[str]
    themes: list[str]


@dataclass(frozen=True)
class QueryVector:
    """A search's `query`, embedded. Only items embedded by the same model are ranked by it: a
    vector of another model's is not comparable."""

    model: str
    vector: list[float] = field(repr=False)


@dataclass(frozen=True)
class SearchResult:
    total: int  # rows that matched; more than len(events) when `limit` cut the list
    events: list[EventRow]
    near: PlaceRow | None = None  # what `near` was taken to mean, so a wrong guess shows


def _listing_order(distance_km: Any, last_day: Any, first_day: Any, id_: Any) -> list[Any]:
    """How a search lists its rows: nearest first (`distance_km` is NULL for every row when there
    is no point), then the soonest to end, open-ended last."""
    return [distance_km.nulls_last(), last_day.nulls_last(), first_day.nulls_first(), id_]


# Selected to order by, and left out of the rows returned.
_NOT_RETURNED = ("occurrence_id", "total")


async def search_events(
    session: AsyncSession,
    *,
    date_from: date,
    date_to: date,
    near: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    radius_km: float | None = None,
    closes_by: date | None = None,
    kinds: Collection[str] | None = None,
    free_only: bool = False,
    query: QueryVector | None = None,
    limit: int = 40,
) -> SearchResult:
    """Everything on at some point from `date_from` to `date_to` (local days), from every source.
    Dates and distances are worked out here, never by the model (CLAUDE.md § 8).

    `near` names where to measure from: a place or a venue (`resolve_place`), or `lat`/`lon` give
    the point itself. A point gives each row its distance and puts the nearest first; `radius_km`
    then keeps only the rows inside it. A `near` that names nothing, or several places far apart,
    raises UnresolvedPlace with the candidates.

    `closes_by` keeps the exhibitions whose last day is that day or before. One with no end date may
    still be on after it, so it is left out. So is every event: a tour's last day is not its
    exhibition's, and listed alone it reads as if the exhibition closed then.

    `kinds` keeps those of the listed KINDS. `free_only` drops what is known to cost money: an
    item whose price is unknown stays, with `is_free` NULL.

    Rows come nearest first when there is a point, then the soonest to end, open-ended last. If
    `limit` cuts the list, what goes is what is furthest away and on longest, or, with a `query`,
    what is furthest from it in meaning, the rows it cannot rank first. `total` says how many
    matched, so a cut shows.
    """
    if date_from > date_to:
        raise ValueError(f"date_from {date_from} is after date_to {date_to}")
    if closes_by is not None and closes_by < date_from:
        raise ValueError(f"closes_by {closes_by} is before date_from {date_from}")
    if radius_km is not None and near is None and lat is None:
        raise ValueError("radius_km needs near, or lat and lon")
    if kinds is not None and (unknown := set(kinds) - set(KINDS)):
        raise ValueError(f"unknown kinds {sorted(unknown)}; known: {', '.join(KINDS)}")
    origin = await resolve_origin(session, near=near, lat=lat, lon=lon)
    if origin is not None:
        lat, lon = origin.latitude, origin.longitude

    first_day, last_day, place = first_day_on(), last_day_on(), place_of()
    distance_km: ColumnElement[float | None] = cast(null(), Float)
    within: list[ColumnElement[bool]] = []
    if lat is not None:
        start = point(lat, lon)
        # Geography: metres on the spheroid, rounded to 100 m.
        distance_km = cast(
            func.round(cast(func.ST_Distance(place, start) / 1000, Numeric), 1), Float
        )
        if radius_km is not None:
            within.append(func.ST_DWithin(place, start, radius_km * 1000))
    # Which rows `limit` keeps: the listing order itself, unless a query ranks them first.
    kept_first = _listing_order(distance_km, last_day, first_day, OCCURRENCES.c.id)
    if query is not None:
        # Cosine distance; NULL for a row with no vector of the query's model.
        meaning = case(
            (ITEMS.c.embed_model == query.model, ITEMS.c.embedding.cosine_distance(query.vector))
        )
        kept_first.insert(0, meaning.nulls_last())

    selected = (
        select(
            _event_id(OCCURRENCES.c.id).label("id"),
            ITEMS.c.kind,
            ITEMS.c.category,
            ITEMS.c.title,
            VENUES.c.name.label("venue"),
            first_day.label("start"),
            last_day.label("end"),
            (last_day - date_from).label("ends_in_days"),
            distance_km.label("distance_km"),
            ITEMS.c.at_venue,
            ITEMS.c.is_free,
            ITEMS.c.artists,
            ITEMS.c.media,
            ITEMS.c.themes,
            OCCURRENCES.c.id.label("occurrence_id"),
            func.count().over().label("total"),  # before LIMIT: every row that matched
        )
        .select_from(occurrence_rows())
        .where(
            NOT_WITHDRAWN,
            or_(first_day.is_(None), first_day <= date_to),
            or_(last_day.is_(None), last_day >= date_from),
            *within,
        )
        .order_by(*kept_first)
        .limit(limit)
    )
    if closes_by is not None:  # a NULL last day is not before any day
        selected = selected.where(ITEMS.c.kind == "exhibition", last_day <= closes_by)
    if kinds is not None:
        selected = selected.where(ITEMS.c.kind.in_(list(kinds)))
    if free_only:
        selected = selected.where(ITEMS.c.is_free.is_not(False))
    if query is not None:
        kept = selected.subquery("kept")
        selected = select(*kept.c).order_by(
            *_listing_order(kept.c.distance_km, kept.c.end, kept.c.start, kept.c.occurrence_id)
        )

    rows = (await session.execute(selected)).mappings().all()
    events = [EventRow(**{k: v for k, v in row.items() if k not in _NOT_RETURNED}) for row in rows]
    return SearchResult(total=rows[0]["total"] if rows else 0, events=events, near=origin)


@dataclass(frozen=True)
class EventDetail:
    """One occurrence hydrated: every fact held on its item, the description, and where it is."""

    id: str
    kind: str
    category: str | None  # the source's own label, as in EventRow
    title: str
    title_en: str | None  # the source's English title, when it has one
    artists: list[str]
    media: list[str]
    themes: list[str]
    # The one prose field (ADR 0005), and whose it is: `owner`, the venue's own words, or
    # `generated`, our summary of a page we do not own. NULL: no description at all.
    description: str | None
    description_origin: str | None
    start: date | None
    end: date | None  # an event without one lasts its start day, as in search_events
    start_time: LocalTime | None  # on the venue's clock
    at_venue: bool
    is_online: bool
    is_free: bool | None
    price_min: Decimal | None
    price_max: Decimal | None
    currency: str | None  # ISO 4217, when there is a price
    url: str | None  # its own page, for a visitor
    source_url: str | None  # where the source's record of it is
    part_of: str | None  # the exhibition an event belongs to, as an e: id, when the source said
    venue_id: int | None
    venue: str | None
    address: str | None
    city: str | None
    website: str | None


def _part_of() -> ColumnElement[str | None]:
    """The e: id of the parent item's first occurrence. NULL when there is no parent, it was
    withdrawn, or it has no occurrence to name it by."""
    parent, first = ITEMS.alias("parent"), OCCURRENCES.alias("parent_occurrence")
    return (
        select(_event_id(func.min(first.c.id)))
        .join_from(first, parent, parent.c.id == first.c.item_id)
        .where(parent.c.id == ITEMS.c.parent_item_id, parent.c.withdrawn_at.is_(None))
        .scalar_subquery()
    )


# The detail fields that are not an `items` column of the same name.
_DETAIL_COLUMNS = {
    "id": _event_id(OCCURRENCES.c.id),
    "start": first_day_on(),
    "end": last_day_on(),
    "start_time": OCCURRENCES.c.start_time,
    "part_of": _part_of(),
    "venue_id": VENUES.c.id,
    "venue": VENUES.c.name,
    "address": VENUES.c.address,
    "city": VENUES.c.city,
    "website": VENUES.c.website_url,
}


async def get_events(session: AsyncSession, ids: Collection[str]) -> list[EventDetail]:
    """The occurrences `ids` name (from `search_events`), in the order asked, at most MAX_HYDRATE.
    An id that names nothing, or an item its source withdrew, is left out; one that is not an id
    at all raises ValueError."""
    wanted = list(dict.fromkeys(map(parse_event_id, ids)))  # e:012 is e:12
    if len(wanted) > MAX_HYDRATE:
        raise ValueError(f"{len(wanted)} ids; at most {MAX_HYDRATE} at a time")
    if not wanted:
        return []

    columns = [
        (_DETAIL_COLUMNS[f.name] if f.name in _DETAIL_COLUMNS else ITEMS.c[f.name]).label(f.name)
        for f in fields(EventDetail)
    ]
    query = (
        select(*columns)
        .select_from(occurrence_rows())
        .where(NOT_WITHDRAWN, OCCURRENCES.c.id.in_(wanted))
    )
    found = {row.id: row for row in await _rows(session, EventDetail, query)}
    return [found[event_id(n)] for n in wanted if event_id(n) in found]


# --- cost ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CostRow:
    """The `llm_calls` of one purpose and model, added up."""

    purpose: str
    model: str
    calls: int
    errors: int  # calls that raised; recorded and costed like the rest
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    cost_usd: Decimal
    first_call: datetime
    last_call: datetime


async def llm_costs(
    session: AsyncSession,
    *,
    timezone: str,
    since: date | None = None,
    purpose: str | None = None,
) -> list[CostRow]:
    """Model calls by purpose and model, costliest first. `since` is a local day in `timezone`,
    the tenant's."""

    def total(column: Any) -> Any:
        return func.sum(column).label(column.name)

    query = (
        select(
            CALLS.c.purpose,
            CALLS.c.model,
            func.count().label("calls"),
            func.count(CALLS.c.error_type).label("errors"),
            total(CALLS.c.input_tokens),
            total(CALLS.c.output_tokens),
            total(CALLS.c.cache_creation_input_tokens),
            total(CALLS.c.cache_read_input_tokens),
            total(CALLS.c.cost_usd),
            func.min(CALLS.c.created_at).label("first_call"),
            func.max(CALLS.c.created_at).label("last_call"),
        )
        .group_by(CALLS.c.purpose, CALLS.c.model)
        .order_by(func.sum(CALLS.c.cost_usd).desc(), CALLS.c.purpose, CALLS.c.model)
    )
    if since is not None:
        query = query.where(cast(func.timezone(timezone, CALLS.c.created_at), Date) >= since)
    if purpose is not None:
        query = query.where(CALLS.c.purpose == purpose)
    return await _rows(session, CostRow, query)
