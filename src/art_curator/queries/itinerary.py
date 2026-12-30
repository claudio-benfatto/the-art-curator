"""One day's visit, put in order: `build_itinerary` takes the ids the curator chose and returns the
stops one after another, when to be at each, the way there and a Google Maps link for each way
(docs/phases/p6.md).

Like `queries/events.py`, whose rules for days and places it shares, it only reads, names no
source and knows nothing of who asks. It works for any tenant whose venues have points.

- **SQL finds the facts, Python the order.** What is on that day, where it is, and every straight
  line between two places come from Postgres/PostGIS (CLAUDE.md § 8). How long the way takes comes
  from the tenant's `TravelTimes` (`queries/travel.py`). The order, the times and the links are
  pure functions over them, so the model works out none of it.
- **One stop per venue.** Several items at one venue are one stop.
- **Order is nearest neighbour**, from the place asked about. Without one, the day starts at the
  first id given that is not tied to a time, if it fits before the first that is.
- **An event with a start time is an appointment** (`contract.Occurrence`), and appointments keep
  their time order. Before each one go the nearest stops there is still time for. What fits before
  none of them goes after the last. A show at an event's own venue is seen before it, if there is
  time, or else after.
- **The times are suggestions**: VISIT_MINUTES a stop, and the travel times between them. Only
  `fixed_at` is on record, and no opening hours are.
- **A link for each way, not one for the day.** Maps does not show in what order it visits the
  stops of a longer route (Claudio, 2026-12-30), and a link with one start and one end cannot be
  misread. It opens on public transport, with live times.
- **A link names each venue**, by its name and address: Maps labels a pair of coordinates with
  whatever it knows nearby. A venue with no address on record goes by its coordinates.
- **Nothing is dropped silently.** Whatever cannot be placed refuses the whole call, and the
  refusal names every problem at once, so one more call can mend them all.
"""

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any, Literal
from urllib.parse import urlencode

from sqlalchemy import Float, and_, case, cast, func, literal, or_, select, union_all
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.queries.events import (
    ITEMS,
    NOT_WITHDRAWN,
    OCCURRENCES,
    VENUE_KIND,
    VENUES,
    LocalTime,
    PlaceRow,
    event_id,
    first_day_on,
    last_day_on,
    latitude,
    longitude,
    occurrence_rows,
    parse_event_id,
    place_of,
    point,
    resolve_origin,
)
from art_curator.queries.travel import Pair, Travel, TravelTimes, estimated

MAX_IDS = 8
MAX_STOPS = 4  # more is not a curated afternoon

VISIT_MINUTES = 45  # an estimate: no record says how long a show takes
MIDNIGHT = 24 * 60

MAPS_URL = "https://www.google.com/maps/dir/"
MAPS_URL_MAX_CHARS = 2048  # what Google takes


class ItineraryRefused(ValueError):
    """The ids cannot make one day's visit. The message says why, for whoever asked to act on."""


@dataclass(frozen=True)
class Leg:
    """The way to a stop, from the one before or from where the day starts. All of it is an
    estimate, unless the tenant has a router."""

    walk_km: float
    walk_minutes: int
    transit_minutes: int | None  # None: not known; the link has live times
    planned_by: Literal["walk", "transit"]  # which of the two `arrive` allows for


@dataclass(frozen=True)
class ItineraryStop:
    venue: str
    ids: list[str]  # what to see there, as e: ids, in the order given
    # Suggested. For an event, its start, or earlier if there is something else to see there.
    arrive: LocalTime | None  # None: past midnight
    stay_minutes: int  # suggested
    fixed_at: LocalTime | None  # when its (first) event starts; None: any time
    tight: bool  # little time to make its event: hard to reach, or it clashes with another there
    leg: Leg | None  # None: the day starts here
    # Google Maps from the stop before; for the first, from where the day starts, or else from the
    # person's phone. None: they are already there.
    directions_url: str | None


@dataclass(frozen=True)
class Itinerary:
    near: str | None  # the place the day starts from, as `near` was understood
    stops: list[ItineraryStop]  # in the order to visit them


# --- facts, from the database --------------------------------------------------------------------


@dataclass(frozen=True)
class MapPoint:
    """A place, as a link gives it to Maps."""

    latitude: float
    longitude: float
    name: str | None  # what Maps can look it up by (`maps_name`); None: only its coordinates

    def coordinates(self) -> str:
        return f"{self.latitude:.5f},{self.longitude:.5f}"  # about a metre


@dataclass
class Stop:
    """A venue to visit, before it has a place in the order."""

    venue_id: int
    venue: str
    point: MapPoint
    ids: list[str] = field(default_factory=list)
    appointments: list[time] = field(default_factory=list)  # when its events start, in order
    untimed: bool = False  # it also has something to see at any time

    def be_there(self) -> int:
        """When to arrive for its first event, in minutes since midnight: by its start, or a visit
        earlier when there is something else to see."""
        return _minute(self.appointments[0]) - (VISIT_MINUTES if self.untimed else 0)


ORIGIN = 0  # where the day starts, among venues' ids: identity columns count from 1


async def _chosen(session: AsyncSession, ids: list[int], day: date) -> dict[int, Any]:
    """Each occurrence with its venue and what decides whether it can be visited on `day`."""
    first_day, last_day = first_day_on(), last_day_on()
    query = (
        select(
            OCCURRENCES.c.id,
            VENUES.c.id.label("venue_id"),
            VENUES.c.name.label("venue"),
            VENUES.c.address,
            VENUES.c.city,
            VENUES.c.country,
            latitude(VENUES.c.geom).label("latitude"),
            longitude(VENUES.c.geom).label("longitude"),
            ITEMS.c.is_online,
            ITEMS.c.at_venue,
            place_of().is_not(None).label("has_place"),
            and_(
                or_(first_day.is_(None), first_day <= day),
                or_(last_day.is_(None), last_day >= day),
            ).label("is_on"),
            # The contract's rule: an event on its first day, never an exhibition.
            case(
                (and_(ITEMS.c.kind != "exhibition", first_day == day), OCCURRENCES.c.start_time)
            ).label("appointment"),
        )
        .select_from(occurrence_rows())
        .where(NOT_WITHDRAWN, OCCURRENCES.c.id.in_(ids))
    )
    return {row.id: row for row in await session.execute(query)}


async def _origin_point(session: AsyncSession, place: PlaceRow) -> MapPoint:
    """The place the day starts from. Only a venue has an address to be looked up by: the name of
    a neighbourhood alone could take Maps to another one."""
    name = None
    if place.kind == VENUE_KIND:
        here = point(place.latitude, place.longitude)
        venue = (
            await session.execute(
                select(VENUES.c.name, VENUES.c.address, VENUES.c.city, VENUES.c.country)
                .where(VENUES.c.name == place.name, VENUES.c.geom.is_not(None))
                .order_by(func.ST_Distance(VENUES.c.geom, here), VENUES.c.id)
                .limit(1)
            )
        ).one()
        name = maps_name(venue.name, venue.address, venue.city, venue.country)
    return MapPoint(place.latitude, place.longitude, name)


async def _distances(
    session: AsyncSession, venue_ids: list[int], origin: tuple[float, float] | None
) -> dict[Pair, float]:
    """Metres from every venue, and from `origin` when there is one, to every other venue."""
    places = select(VENUES.c.id, VENUES.c.geom).where(VENUES.c.id.in_(venue_ids))
    starts = places
    if origin is not None:
        starts = union_all(places, select(literal(ORIGIN), point(*origin)))
    a, b = starts.subquery("a"), places.subquery("b")
    query = select(
        a.c.id.label("from_id"),
        b.c.id.label("to_id"),
        cast(func.ST_Distance(a.c.geom, b.c.geom), Float).label("metres"),
    ).where(a.c.id != b.c.id)
    return {(row.from_id, row.to_id): row.metres for row in await session.execute(query)}


def _problem(row: Any | None, day: date) -> str | None:
    """Why this occurrence cannot be a stop on `day`, to follow its id. None: it can."""
    if row is None:
        return "is not on record"
    if not row.is_on:
        return f"is not on {day}"
    if row.is_online:
        return "is online, so it is nowhere to go"
    if not row.at_venue:
        return "is shown away from its venue, at a place not on record"
    if not row.has_place:
        return "is at a venue whose location is not on record"
    return None


# --- the order, worked out from them -------------------------------------------------------------


def _minute(clock: time) -> int:
    """Minutes since midnight."""
    return clock.hour * 60 + clock.minute


def _clock(minute: int) -> time | None:
    """The time of day `minute` minutes after midnight; None once the day is over."""
    return time(*divmod(minute, 60)) if minute < MIDNIGHT else None


@dataclass(frozen=True)
class Visit:
    """A stop in its place in the order."""

    stop: Stop
    travel: Travel | None  # from the one before; None: nothing is before it
    arrive: int  # minutes since midnight, as `leave`
    leave: int
    tight: bool = False


def order_visits(stops: list[Stop], travels: dict[Pair, Travel], start: time) -> list[Visit]:
    """The stops in the order to visit them, and when (rules at the top). The day begins at
    `start`."""
    here, now = ORIGIN, _minute(start)
    flexible = [stop for stop in stops if not stop.appointments]
    fixed = sorted((s for s in stops if s.appointments), key=lambda s: s.appointments[0])
    visits: list[Visit] = []

    # Only a day with no known origin has a way missing. It then starts at its first stop,
    # wherever that is, and `min` below takes the first one given.
    def metres_to(stop: Stop) -> float:
        travel = travels.get((here, stop.venue_id))
        return travel.metres if travel is not None else 0.0

    def arrival(stop: Stop) -> int:
        travel = travels.get((here, stop.venue_id))
        return now + (travel.minutes if travel is not None else 0)

    def fits_before(stop: Stop, event: Stop) -> bool:
        onward = travels[stop.venue_id, event.venue_id].minutes
        return arrival(stop) + VISIT_MINUTES + onward <= event.be_there()

    def visit(stop: Stop, *, arrive: int, leave: int, tight: bool = False) -> None:
        nonlocal here, now
        travel = travels.get((here, stop.venue_id))
        visits.append(Visit(stop, travel, arrive, leave, tight))
        here, now = stop.venue_id, leave

    def visit_nearest(candidates: list[Stop]) -> None:
        nearest = min(candidates, key=metres_to)
        flexible.remove(nearest)
        visit(nearest, arrive=arrival(nearest), leave=arrival(nearest) + VISIT_MINUTES)

    for event in fixed:
        while fitting := [stop for stop in flexible if fits_before(stop, event)]:
            visit_nearest(fitting)
        first, last = _minute(event.appointments[0]), _minute(event.appointments[-1])
        there = arrival(event)
        # Two events at one venue are one stop, so the person stays from the first to the last. What
        # there was no time to see before them is seen after.
        see_after = event.untimed and there > event.be_there()
        visit(
            event,
            arrive=max(there, event.be_there()),
            leave=max(there, last) + VISIT_MINUTES * (2 if see_after else 1),
            tight=there > first or _clash(event.appointments),
        )
    while flexible:
        visit_nearest(flexible)
    return visits


def _clash(appointments: list[time]) -> bool:
    """Whether two events at one venue start too close together to see both."""
    minutes = [_minute(clock) for clock in appointments]
    return any(
        later - earlier < VISIT_MINUTES
        for earlier, later in zip(minutes, minutes[1:], strict=False)
    )


def maps_name(name: str, address: str | None, city: str | None, country: str | None) -> str | None:
    """What Maps looks a venue up by: "Sala Parés, Petritxol, 5, Barcelona". None without an
    address: a name alone can match another place."""

    def clean(part: str | None) -> str:
        # `|` separates the stops of a Maps link. A link that ended in punctuation would lose it
        # to the sentence around it.
        return " ".join((part or "").replace("|", " ").split()).strip(" .,;:_")

    if not clean(address):
        return None
    parts = [clean(part) for part in (name, address, city, country)]
    # Once each: some addresses are only the venue's name again.
    return ", ".join(dict.fromkeys(part for part in parts if part))


def directions_url(start: MapPoint | None, end: MapPoint) -> str:
    """Google Maps directions from `start` to `end` by public transport (Maps URLs, `api=1`).
    Without `start`, Maps starts from where the phone is. Both places go by name when they have
    one, or by coordinates when names make the link too long."""

    def link(origin: str | None, destination: str) -> str:
        params = {"api": "1"}
        if origin is not None:
            params["origin"] = origin
        params |= {"destination": destination, "travelmode": "transit"}
        return f"{MAPS_URL}?{urlencode(params)}"

    named = link(start and (start.name or start.coordinates()), end.name or end.coordinates())
    if len(named) <= MAPS_URL_MAX_CHARS:
        return named
    return link(start and start.coordinates(), end.coordinates())


# --- the tool ------------------------------------------------------------------------------------


async def build_itinerary(
    session: AsyncSession,
    *,
    ids: Collection[str],
    day: date,
    start_time: time,
    near: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    travel_times: TravelTimes = estimated,
) -> Itinerary:
    """The occurrences `ids` name (from `search_events`), as one visit on `day` from `start_time`:
    at most MAX_STOPS venues, in the order to go, with when to be at each and the way there.

    The day starts from `near`, a place or a venue by name, or from the point `lat`/`lon`, which
    is where the person is: it orders the stops, but neither it nor any coordinate of it is in
    the result, and the link leaves its origin out. With neither, it starts at the first stop.

    `travel_times` is where the time between two places comes from. Raises ItineraryRefused for
    ids that cannot make the visit, and UnresolvedPlace for `near`, as `search_events` does.
    """
    wanted = list(dict.fromkeys(map(parse_event_id, ids)))  # e:012 is e:12
    if not 1 <= len(wanted) <= MAX_IDS:
        raise ItineraryRefused(f"{len(wanted)} ids; an itinerary takes 1 to {MAX_IDS}.")
    place = await resolve_origin(session, near=near, lat=lat, lon=lon)

    chosen = await _chosen(session, wanted, day)
    problems = [
        f"{event_id(n)} {problem}."
        for n in wanted
        if (problem := _problem(chosen.get(n), day)) is not None
    ]
    placed = [chosen[n] for n in wanted if _problem(chosen.get(n), day) is None]
    stops = _stops(placed)
    if len(stops) > MAX_STOPS:
        problems.append(_too_many(stops))
    problems += _missed(placed, start_time)
    if problems:
        raise ItineraryRefused(" ".join(problems))

    start_point = (lat, lon) if lat is not None and lon is not None else None
    link_origin = None  # a point the person shared never goes in the link
    if place is not None:
        start_point = (place.latitude, place.longitude)
        link_origin = await _origin_point(session, place)
    places = {stop.venue_id: (stop.point.latitude, stop.point.longitude) for stop in stops}
    metres = await _distances(session, list(places), start_point)
    if start_point is not None:
        places[ORIGIN] = start_point
    visits = order_visits(stops, await travel_times(metres, places), start_time)
    starts = [link_origin, *(visit.stop.point for visit in visits)]
    return Itinerary(
        near=place.qualified() if place is not None else None,
        stops=[
            _itinerary_stop(visit, came_from)
            for visit, came_from in zip(visits, starts, strict=False)
        ],
    )


def _itinerary_stop(visit: Visit, came_from: MapPoint | None) -> ItineraryStop:
    travel, appointments = visit.travel, visit.stop.appointments
    already_there = travel is not None and travel.same_place
    return ItineraryStop(
        venue=visit.stop.venue,
        ids=visit.stop.ids,
        arrive=_clock(visit.arrive),
        stay_minutes=visit.leave - visit.arrive,
        fixed_at=appointments[0] if appointments else None,
        tight=visit.tight,
        leg=None
        if travel is None
        else Leg(travel.walk_km, travel.walk_minutes, travel.transit_minutes, travel.by),
        directions_url=None if already_there else directions_url(came_from, visit.stop.point),
    )


def _stops(rows: list[Any]) -> list[Stop]:
    """One stop per venue, in the order its first item was given."""
    stops: dict[int, Stop] = {}
    for row in rows:
        name = maps_name(row.venue, row.address, row.city, row.country)
        map_point = MapPoint(row.latitude, row.longitude, name)
        stop = stops.setdefault(row.venue_id, Stop(row.venue_id, row.venue, map_point))
        stop.ids.append(event_id(row.id))
        if row.appointment is None:
            stop.untimed = True
        else:
            stop.appointments.append(row.appointment)
            stop.appointments.sort()
    return list(stops.values())


def _too_many(stops: list[Stop]) -> str:
    """Which ids are at which venue, or whoever asked drops a show and keeps its venue: two shows
    at one gallery cost a turn its itinerary (eval-curation, 2026-12-26)."""
    listed = "; ".join(f"{stop.venue} ({', '.join(stop.ids)})" for stop in stops)
    return (
        f"{len(stops)} venues; an itinerary has at most {MAX_STOPS}. Leave out every id of "
        f"{len(stops) - MAX_STOPS} of them: {listed}."
    )


def _missed(rows: list[Any], start_time: time) -> list[str]:
    """The events that began before the day does."""
    return [
        f"{event_id(row.id)} starts at {row.appointment:%H:%M}, before start_time "
        f"{start_time:%H:%M}."
        for row in rows
        if row.appointment is not None and _minute(row.appointment) < _minute(start_time)
    ]
