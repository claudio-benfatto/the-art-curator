"""The GRAF pipeline's batches (ADR 0004): the canonical rows, built from its working tables.

The pipeline hands the core three batches of `contract.py`, which `ingest/load.py` loads in this
order, so every reference resolves:

- **`open-data`, `upsert`:** the places `load-places` keeps in `graf.places`. A place's rank is its
  kind's position in `PLACE_KINDS` (barri 0, district 1, municipality 2), which is how
  `resolve_place` has always preferred them.
- **`graf`, `snapshot`:** every venue term, and the events GRAF still serves. Two rules that lived
  in `queries/events.py` run here instead, so the core never learns them:
  - **The live window.** An occurrence is carried only if the sync that last saw its event also
    saw it, and that sync is GRAF's latest: an occurrence GRAF regenerated is left behind with
    stale dates, and an event that left the window before it ended was taken down. As a snapshot,
    the batch withdraws every GRAF item it no longer carries.
  - **The twin rule.** A GRAF occurrence of a show extraction also found is left out, so one show
    is not listed twice (`_has_extracted_twin`). An event whose every occurrence is left out is
    not carried.
- **`venue-sites`, `snapshot`:** the exhibitions and events extraction read off the venues' pages,
  at GRAF's venues (a cross-source reference: the core never matches venues). The summary is ours,
  so it is the description, as `generated` (ADR 0005). The pipeline never marks text `owner`: it
  holds no text the tenant wrote.

Dates are local days and times in the deployment's timezone, worked out in Postgres (CLAUDE.md
§ 8). An extracted show's missing start date may have passed, and its missing end date may still be
to come: the contract carries both as missing (`contract.Occurrence`). A show with no date at all
gets no occurrence. A GRAF occurrence always has a start, and without an end it lasts its day.

Nothing here writes: `build` reads, and the CLI hands the batches to `ingest/load.py`. No model is
called, so a run costs nothing, and the loader makes a second run of unchanged tables write
nothing. Every table read here holds facts and our summaries only; `venue_pages`, where page text
waits for its purge, is not read at all (CLAUDE.md § 1).
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, time
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import (
    Date,
    Select,
    Time,
    and_,
    cast,
    exists,
    func,
    literal_column,
    or_,
    select,
    union_all,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from art_curator.contract import CONTRACT_VERSION, Batch, Item, Occurrence, Place, Venue, VenueRef
from art_curator.pipelines.graf import TIMEZONE
from art_curator.pipelines.graf.api import CATEGORIES
from art_curator.pipelines.graf.api import SOURCE as GRAF_SOURCE
from art_curator.pipelines.graf.models import (
    PLACE_KINDS,
    ArtEvent,
    EventOccurrence,
    EventSnapshot,
    Exhibition,
)
from art_curator.pipelines.graf.models import Place as PlaceRow
from art_curator.pipelines.graf.models import Venue as VenueRow

# What the contract takes as a URL (`contract.Url`).
WEB_URL = re.compile(r"^https?://\S{1,1990}$")

PLACES_SOURCE = "open-data"
VENUE_SITES_SOURCE = "venue-sites"

VENUES = VenueRow.__table__
SNAPSHOTS = EventSnapshot.__table__
OCCURRENCES = EventOccurrence.__table__
EXHIBITIONS = Exhibition.__table__
EVENTS = ArtEvent.__table__
PLACES = PlaceRow.__table__


@dataclass(frozen=True)
class Batches:
    """What one run hands the loader. A batch is None when the tables hold nothing for it: a
    `snapshot` with no items would withdraw everything its source has, so it is not sent."""

    places: Batch | None
    graf: Batch | None
    venue_sites: Batch | None
    twins: int  # GRAF occurrences left out because extraction found the same show

    def in_load_order(self) -> list[Batch]:
        return [b for b in (self.places, self.graf, self.venue_sites) if b is not None]


async def build(session: AsyncSession) -> Batches:
    graf_items, twins = await _graf_items(session)
    places = await _places(session)
    venue_sites = await _venue_site_items(session)
    return Batches(
        places=_batch(PLACES_SOURCE, "upsert", places=places) if places else None,
        graf=(
            _batch(GRAF_SOURCE, "snapshot", venues=await _venues(session), items=graf_items)
            if graf_items
            else None
        ),
        venue_sites=(
            _batch(VENUE_SITES_SOURCE, "snapshot", items=venue_sites) if venue_sites else None
        ),
        twins=twins,
    )


def _batch(source: str, mode: str, **rows: list[Any]) -> Batch:
    return Batch(contract_version=CONTRACT_VERSION, source=source, mode=mode, **rows)


# --- dates, as the deployment names them ---------------------------------------------------------


def _local_day(column: Any) -> ColumnElement[date]:
    return cast(func.timezone(TIMEZONE, column), Date)


def _local_time(column: Any) -> ColumnElement[time]:
    return cast(func.timezone(TIMEZONE, column), Time)


def _latitude(geom: Any) -> ColumnElement[float]:
    return func.ST_Y(cast(geom, Geometry))


def _longitude(geom: Any) -> ColumnElement[float]:
    return func.ST_X(cast(geom, Geometry))


# --- places ---------------------------------------------------------------------------------------


async def _places(session: AsyncSession) -> list[Place]:
    rows = await session.execute(
        select(
            PLACES.c.kind,
            PLACES.c.code,
            PLACES.c.name,
            PLACES.c.aliases,
            PLACES.c.within,
            _latitude(PLACES.c.geom).label("latitude"),
            _longitude(PLACES.c.geom).label("longitude"),
        ).order_by(PLACES.c.kind, PLACES.c.code)
    )
    return [
        Place(
            external_id=f"{row.kind}:{row.code}",
            name=row.name,
            aliases=row.aliases,
            kind=row.kind,
            rank=PLACE_KINDS.index(row.kind),
            within=row.within,
            latitude=row.latitude,
            longitude=row.longitude,
        )
        for row in rows
    ]


# --- GRAF: venues and the events still in the window ---------------------------------------------


def _venue_key(term_id: int) -> str:
    """A GRAF venue's `external_id`: its term id, which both batches name it by."""
    return str(term_id)


async def _venues(session: AsyncSession) -> list[Venue]:
    rows = await session.execute(
        select(
            VENUES.c.source_venue_id,
            VENUES.c.source_profile_id,
            VENUES.c.name,
            VENUES.c.address,
            VENUES.c.city,
            VENUES.c.province,
            VENUES.c.postcode,
            VENUES.c.website_url,
            VENUES.c.instagram_url,
            _latitude(VENUES.c.geom).label("latitude"),
            _longitude(VENUES.c.geom).label("longitude"),
        )
        .where(VENUES.c.source == GRAF_SOURCE)
        .order_by(VENUES.c.source_venue_id)
    )
    return [
        Venue(
            external_id=_venue_key(row.source_venue_id),
            name=row.name,
            address=row.address,
            city=row.city,
            region=row.province,
            postcode=row.postcode,
            website_url=row.website_url,
            latitude=row.latitude,
            longitude=row.longitude,
            # The profile the term was joined to, and its Instagram: facts with no canonical
            # column. `crawl_enabled` and `is_pilot` are the pipeline's own state.
            attributes={
                key: value
                for key, value in (
                    ("profile_id", row.source_profile_id),
                    ("instagram_url", row.instagram_url),
                )
                if value is not None
            },
        )
        for row in rows
    ]


def _match_key(column: Any) -> ColumnElement[str]:
    """A title made comparable in SQL: decomposed (NFKD) with its accents dropped, lower case, `&`
    as ` and `, every other run of non-alphanumerics one space. It follows `text.title_key`. Both
    titles of a comparison go through this one expression, so the two sides can never disagree
    about how a title is normalised."""
    decomposed = func.normalize(column, literal_column("NFKD"))
    unaccented = func.lower(func.regexp_replace(decomposed, "[\u0300-\u036f]", "", "g"))
    spaced = func.regexp_replace(func.replace(unaccented, "&", " and "), "[^[:alnum:]]+", " ", "g")
    return func.btrim(spaced)


def _overlap(first_a: Any, last_a: Any, first_b: Any, last_b: Any) -> ColumnElement[bool]:
    """Two runs of days share at least one. A NULL first day is open towards the past and a NULL
    last day towards the future."""
    return and_(
        or_(first_a.is_(None), last_b.is_(None), first_a <= last_b),
        or_(last_a.is_(None), first_b.is_(None), last_a >= first_b),
    )


def _graf_first_day() -> ColumnElement[date]:
    return _local_day(OCCURRENCES.c.starts_at)


def _graf_last_day() -> ColumnElement[date]:
    """The day it ends, or its start day if it has no end. GRAF has served an end before the
    start; that occurrence lasts its start day too."""
    return func.greatest(
        _local_day(func.coalesce(OCCURRENCES.c.ends_at, OCCURRENCES.c.starts_at)),
        _graf_first_day(),
    )


def _graf_live() -> list[ColumnElement[bool]]:
    """The occurrences GRAF still serves: the sync that last saw the event also saw this
    occurrence, and that sync is GRAF's latest. Every row one sync touches has the same
    `last_seen_at`, so both are equalities."""
    latest_sync = (
        select(func.max(SNAPSHOTS.c.last_seen_at))
        .where(SNAPSHOTS.c.source == GRAF_SOURCE)
        .scalar_subquery()
    )
    return [
        OCCURRENCES.c.last_seen_at == SNAPSHOTS.c.last_seen_at,
        SNAPSHOTS.c.last_seen_at == latest_sync,
    ]


def _extracted_runs() -> Select:
    """Every extracted show as a run of days, the way the venue-sites batch carries it. A show with
    no date at all gets no occurrence there (`_dates`), so it is no twin: leaving out GRAF's dated
    listing for it would leave the show out of search altogether."""
    exhibitions = select(
        EXHIBITIONS.c.venue_id,
        EXHIBITIONS.c.title,
        EXHIBITIONS.c.start_date.label("first_day"),
        EXHIBITIONS.c.end_date.label("last_day"),
    ).where(or_(EXHIBITIONS.c.start_date.is_not(None), EXHIBITIONS.c.end_date.is_not(None)))
    events = select(
        EVENTS.c.venue_id,
        EVENTS.c.title,
        EVENTS.c.start_date.label("first_day"),
        func.coalesce(EVENTS.c.end_date, EVENTS.c.start_date).label("last_day"),
    ).where(or_(EVENTS.c.start_date.is_not(None), EVENTS.c.end_date.is_not(None)))
    return union_all(exhibitions, events)


def _has_extracted_twin() -> ColumnElement[bool]:
    """The GRAF overlap rule (PLAN.md § 8, P3): extraction found the same show at a venue of the
    same organisation (the same venue, or one sharing its `source_profile_id`), under the same
    title and with dates that overlap. Exact, in SQL. The same title is GRAF's own or its English
    one, whole or up to its first ". ": GRAF writes "Title. Artist", and a venue page the title
    alone (the 2026-11-23 eval listed àngels' "Viaje al centro de la tierra" twice, once as "Viaje
    al centro de la tierra. Carlos Casas"). A translated title is not caught."""
    runs = _extracted_runs().subquery("runs")
    run_venue = VENUES.alias("run_venue")
    graf_titles = [SNAPSHOTS.c.title, SNAPSHOTS.c.title_en]
    same_titles = [_match_key(title) for title in graf_titles] + [
        _match_key(func.split_part(title, ". ", 1)) for title in graf_titles
    ]
    return (
        exists()
        .select_from(runs.join(run_venue, run_venue.c.id == runs.c.venue_id))
        .where(
            or_(
                run_venue.c.id == SNAPSHOTS.c.venue_id,
                and_(
                    run_venue.c.source == VENUES.c.source,
                    run_venue.c.source_profile_id == VENUES.c.source_profile_id,
                ),
            ),
            _match_key(runs.c.title).in_(same_titles),
            _overlap(runs.c.first_day, runs.c.last_day, _graf_first_day(), _graf_last_day()),
        )
    )


async def _graf_items(session: AsyncSession) -> tuple[list[Item], int]:
    """The events GRAF still serves, each with its live occurrences that are not twins, and how
    many live occurrences were left out as twins."""
    rows = await session.execute(
        select(
            SNAPSHOTS.c.source_event_id,
            VENUES.c.source_venue_id,
            SNAPSHOTS.c.title,
            SNAPSHOTS.c.title_en,
            SNAPSHOTS.c.source_category_id,
            SNAPSHOTS.c.is_free,
            SNAPSHOTS.c.price_min,
            SNAPSHOTS.c.price_max,
            SNAPSHOTS.c.is_online,
            SNAPSHOTS.c.source_url,
            SNAPSHOTS.c.web_url_en,
            SNAPSHOTS.c.web_url_es,
            SNAPSHOTS.c.web_url_ca,
            OCCURRENCES.c.source_occurrence_id,
            _graf_first_day().label("starts_on"),
            _graf_last_day().label("ends_on"),
            _local_time(OCCURRENCES.c.starts_at).label("start_time"),
            _has_extracted_twin().label("is_twin"),
        )
        .select_from(
            OCCURRENCES.join(SNAPSHOTS, SNAPSHOTS.c.id == OCCURRENCES.c.event_id).outerjoin(
                VENUES, VENUES.c.id == SNAPSHOTS.c.venue_id
            )
        )
        .where(SNAPSHOTS.c.source == GRAF_SOURCE, *_graf_live())
        .order_by(SNAPSHOTS.c.source_event_id, OCCURRENCES.c.source_occurrence_id)
    )
    events: dict[int, Any] = {}
    occurrences: dict[int, list[Occurrence]] = defaultdict(list)
    twins = 0
    for row in rows:
        if row.is_twin:
            twins += 1
            continue
        events.setdefault(row.source_event_id, row)
        occurrences[row.source_event_id].append(
            Occurrence(
                external_id=str(row.source_occurrence_id),
                starts_on=row.starts_on,
                ends_on=row.ends_on,
                start_time=row.start_time,
            )
        )
    return [_graf_item(row, occurrences[event_id]) for event_id, row in events.items()], twins


def _graf_item(row: Any, occurrences: list[Occurrence]) -> Item:
    category = CATEGORIES.get(row.source_category_id)
    online = bool(row.is_online)
    return Item(
        external_id=str(row.source_event_id),
        venue=_venue_key(row.source_venue_id) if row.source_venue_id is not None else None,
        kind=category.kind if category else "other",
        category=category.slug if category else None,
        title=row.title,
        title_en=row.title_en,
        is_free=row.is_free,
        price_min=row.price_min,
        price_max=row.price_max,
        url=_web_url(row.web_url_en, row.web_url_es, row.web_url_ca),
        source_url=row.source_url,
        at_venue=not online,
        is_online=online,
        occurrences=occurrences,
    )


def _web_url(*candidates: str | None) -> str | None:
    """The event's own page: English first, then Spanish, then Catalan. GRAF's editors type these,
    so one that is not a web address is passed over rather than refusing the whole batch."""
    return next((url for url in candidates if url and WEB_URL.match(url)), None)


# --- venue sites: what extraction found ----------------------------------------------------------


def _exhibition_key(row_id: int) -> str:
    return f"exhibition-{row_id}"


def _event_key(row_id: int) -> str:
    return f"event-{row_id}"


def _dates(
    start: date | None, end: date | None, start_time: time | None = None
) -> list[Occurrence]:
    """An extracted show's one occurrence, or none when it has no date at all."""
    if start is None and end is None:
        return []
    return [Occurrence(external_id="1", starts_on=start, ends_on=end, start_time=start_time)]


def _summary(summary: str | None) -> dict[str, str]:
    """Our summary as the description: written by our model and checked against its page by
    `extract.longest_shared_run` before it was stored (CLAUDE.md § 1)."""
    return {"description": summary, "description_origin": "generated"} if summary else {}


async def _venue_site_items(session: AsyncSession) -> list[Item]:
    shared = (VENUES.c.source.label("venue_source"), VENUES.c.source_venue_id)
    exhibitions = await session.execute(
        select(EXHIBITIONS, *shared)
        .join_from(EXHIBITIONS, VENUES, VENUES.c.id == EXHIBITIONS.c.venue_id)
        .order_by(EXHIBITIONS.c.id)
    )
    events = await session.execute(
        select(EVENTS, *shared)
        .join_from(EVENTS, VENUES, VENUES.c.id == EVENTS.c.venue_id)
        .order_by(EVENTS.c.id)
    )
    items = [
        Item(
            external_id=_exhibition_key(row.id),
            venue=VenueRef(source=row.venue_source, external_id=_venue_key(row.source_venue_id)),
            kind="exhibition",
            title=row.title,
            artists=row.artists,
            media=row.media,
            themes=row.themes,
            url=row.detail_url,
            source_url=row.source_url,
            at_venue=row.at_venue,
            occurrences=_dates(row.start_date, row.end_date),
            **_summary(row.summary_en),
        )
        for row in exhibitions
    ]
    items += [
        Item(
            external_id=_event_key(row.id),
            venue=VenueRef(source=row.venue_source, external_id=_venue_key(row.source_venue_id)),
            kind=row.kind,
            title=row.title,
            artists=row.artists,
            media=row.media,
            themes=row.themes,
            url=row.detail_url,
            source_url=row.source_url,
            at_venue=row.at_venue,
            parent=_exhibition_key(row.exhibition_id) if row.exhibition_id is not None else None,
            occurrences=_dates(row.start_date, row.end_date, row.start_time),
            **_summary(row.summary_en),
        )
        for row in events
    ]
    return items
