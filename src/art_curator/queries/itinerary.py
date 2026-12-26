"""One day's visit, put in order: `build_itinerary` takes the ids the curator chose and returns the
stops one after another, the distance between them and a Google Maps link (docs/phases/p6.md).

Like `queries/events.py`, whose rules for days and places it shares, it only reads, names no
source and knows nothing of who asks. It works for any tenant whose venues have points.

- **SQL finds the facts, Python the order.** What is on that day, where it is, and every distance
  come from Postgres/PostGIS (CLAUDE.md § 8). Ordering the stops and writing the link are pure
  functions over them. Distances are straight lines, never walking routes.
- **One stop per venue.** Several items at one venue are one stop.
- **Order is nearest neighbour**, from the place asked about. Without one, the day starts at the
  first id given that is not tied to a time, if it fits before the first that is.
- **An event with a start time is an appointment** (`contract.Occurrence`), and appointments keep
  their time order. Before each one go the nearest stops there is still time for, at the paces
  below. What fits before none of them goes after the last. The paces are estimates: they decide
  the order and `tight`, and are never returned.
- **The link names each venue**, by its name and address: Maps labels a pair of coordinates with
  whatever it knows nearby. A venue with no address on record goes by its coordinates.
- **Nothing is dropped silently.** Whatever cannot be placed refuses the whole call, and the
  refusal names every problem at once, so one more call can mend them all.
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any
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

MAX_IDS = 8
# Google Maps promises 3 waypoints and a destination in a mobile browser.
MAX_STOPS = 4

# Estimates, to tell which stops fit before an appointment. Never shown to anyone.
VISIT_MINUTES = 45
WALK_MAX_METRES = 3000  # a longer leg is ridden
WALK_KMH = 4
RIDE_KMH = 20

MAPS_URL = "https://www.google.com/maps/dir/"
MAPS_URL_MAX_CHARS = 2048  # what Google takes


class ItineraryRefused(ValueError):
    """The ids cannot make one day's visit. The message says why, for whoever asked to act on."""


@dataclass(frozen=True)
class ItineraryStop:
    venue: str
    ids: list[str]  # what to see there, as e: ids, in the order given
    fixed_at: LocalTime | None  # when its (first) event starts; NULL: any time
    leg_km: float | None  # straight line from the stop before; NULL: the day starts here
    tight: bool  # little time to make its event: hard to reach, or it clashes with another there


@dataclass(frozen=True)
class Itinerary:
    near: str | None  # the place the day starts from, as `near` was understood
    stops: list[ItineraryStop]  # in the order to visit them
    total_km: float  # the legs added up
    maps_url: str


# --- facts, from the database --------------------------------------------------------------------


@dataclass(frozen=True)
class MapPoint:
    """Where the link sends Maps."""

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


# Metres between two venues, by their ids. ORIGIN is where the day starts, when that is known.
Distances = dict[tuple[int, int], float]
ORIGIN = 0  # no venue's id: identity columns count from 1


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
) -> Distances:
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


def _travel_minutes(metres: float) -> float:
    kmh = WALK_KMH if metres <= WALK_MAX_METRES else RIDE_KMH
    return metres / 1000 / kmh * 60


@dataclass(frozen=True)
class Visit:
    """A stop in its place in the order."""

    stop: Stop
    metres: float | None  # from the one before; None: nothing is before it
    tight: bool


def order_visits(stops: list[Stop], distances: Distances, start: time | None) -> list[Visit]:
    """The stops in the order to visit them (rules at the top). `start` is when the day begins,
    and may be None only when no stop has an appointment."""
    here, now = ORIGIN, float(_minute(start)) if start is not None else 0.0
    flexible = [stop for stop in stops if not stop.appointments]
    fixed = sorted((s for s in stops if s.appointments), key=lambda s: s.appointments[0])
    visits: list[Visit] = []

    def metres_to(stop: Stop, start_id: int) -> float:
        # Only a day with no known origin has a distance missing. It then starts at its first
        # stop, wherever that is, and `min` below takes the first one given.
        return distances.get((start_id, stop.venue_id), 0.0)

    def arrival(stop: Stop) -> float:
        return now + _travel_minutes(metres_to(stop, here))

    def fits_before(stop: Stop, event: Stop) -> bool:
        onward = _travel_minutes(metres_to(event, stop.venue_id))
        return arrival(stop) + VISIT_MINUTES + onward <= _minute(event.appointments[0])

    def visit(stop: Stop, *, leave: float, tight: bool = False) -> None:
        nonlocal here, now
        visits.append(Visit(stop, distances.get((here, stop.venue_id)), tight))
        here, now = stop.venue_id, leave

    def visit_nearest(candidates: list[Stop]) -> None:
        nearest = min(candidates, key=lambda stop: metres_to(stop, here))
        flexible.remove(nearest)
        visit(nearest, leave=arrival(nearest) + VISIT_MINUTES)

    for event in fixed:
        while fitting := [stop for stop in flexible if fits_before(stop, event)]:
            visit_nearest(fitting)
        first, last = _minute(event.appointments[0]), _minute(event.appointments[-1])
        tight = arrival(event) > first or _clash(event.appointments)
        # Two events at one venue are one stop, so the person stays from the first to the last.
        visit(event, leave=max(arrival(event), last) + VISIT_MINUTES, tight=tight)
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
        # `|` separates the link's stops. A link that ended in punctuation would lose it to the
        # sentence around it.
        return " ".join((part or "").replace("|", " ").split()).strip(" .,;:_")

    if not clean(address):
        return None
    parts = [clean(part) for part in (name, address, city, country)]
    # Once each: some addresses are only the venue's name again.
    return ", ".join(dict.fromkeys(part for part in parts if part))


def maps_url(visits: list[Visit], origin: MapPoint | None) -> str:
    """Google Maps directions through the stops in order (Maps URLs, `api=1`). Without `origin`,
    Maps starts from where the phone is. Walking when every leg can be walked, else Maps picks.
    Every place goes by its name when it has one, or by coordinates when names make the link too
    long."""

    def link(place: Callable[[MapPoint], str]) -> str:
        *waypoints, destination = [place(visit.stop.point) for visit in visits]
        params = {"api": "1"}
        if origin is not None:
            params["origin"] = place(origin)
        params["destination"] = destination
        if waypoints:
            params["waypoints"] = "|".join(waypoints)
        if all(v.metres is None or v.metres <= WALK_MAX_METRES for v in visits):
            params["travelmode"] = "walking"
        return f"{MAPS_URL}?{urlencode(params)}"

    named = link(lambda point_: point_.name or point_.coordinates())
    return named if len(named) <= MAPS_URL_MAX_CHARS else link(MapPoint.coordinates)


# --- the tool ------------------------------------------------------------------------------------


async def build_itinerary(
    session: AsyncSession,
    *,
    ids: Collection[str],
    day: date,
    near: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    start_time: time | None = None,
) -> Itinerary:
    """The occurrences `ids` name (from `search_events`), as one visit on `day`: at most MAX_STOPS
    venues, in the order to go.

    The day starts from `near`, a place or a venue by name, or from the point `lat`/`lon`, which
    is where the person is: it orders the stops, but neither it nor any coordinate of it is in
    the result, and the link leaves its origin out. With neither, it starts at the first stop.

    `start_time` is when they set out, needed as soon as one of the items is an event with a
    start time of its own. Raises ItineraryRefused for ids that cannot make the visit, and
    UnresolvedPlace for `near`, as `search_events` does.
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
        problems.append(f"{len(stops)} venues; an itinerary has at most {MAX_STOPS}.")
    problems += _missed(placed, start_time)
    if problems:
        raise ItineraryRefused(" ".join(problems))

    start_point = (lat, lon) if lat is not None and lon is not None else None
    link_origin = None  # a point the person shared never goes in the link
    if place is not None:
        start_point = (place.latitude, place.longitude)
        link_origin = await _origin_point(session, place)
    distances = await _distances(session, [stop.venue_id for stop in stops], start_point)
    visits = order_visits(stops, distances, start_time)
    itinerary_stops = [
        ItineraryStop(
            venue=visit.stop.venue,
            ids=visit.stop.ids,
            fixed_at=visit.stop.appointments[0] if visit.stop.appointments else None,
            leg_km=None if visit.metres is None else round(visit.metres / 1000, 1),
            tight=visit.tight,
        )
        for visit in visits
    ]
    return Itinerary(
        near=place.qualified() if place is not None else None,
        stops=itinerary_stops,
        # Of the legs as they are shown, so a reader who adds them up gets the same.
        total_km=round(sum(stop.leg_km or 0 for stop in itinerary_stops), 1),
        maps_url=maps_url(visits, link_origin),
    )


def _stops(rows: list[Any]) -> list[Stop]:
    """One stop per venue, in the order its first item was given."""
    stops: dict[int, Stop] = {}
    for row in rows:
        name = maps_name(row.venue, row.address, row.city, row.country)
        map_point = MapPoint(row.latitude, row.longitude, name)
        stop = stops.setdefault(row.venue_id, Stop(row.venue_id, row.venue, map_point))
        stop.ids.append(event_id(row.id))
        if row.appointment is not None:
            stop.appointments.append(row.appointment)
            stop.appointments.sort()
    return list(stops.values())


def _missed(rows: list[Any], start_time: time | None) -> list[str]:
    """What `start_time` makes impossible: an event with none given, or one that began before."""
    timed = [row for row in rows if row.appointment is not None]
    if start_time is None:
        return [
            f"{event_id(row.id)} starts at {row.appointment:%H:%M}: pass start_time, when the day "
            "begins."
            for row in timed
        ]
    return [
        f"{event_id(row.id)} starts at {row.appointment:%H:%M}, before start_time "
        f"{start_time:%H:%M}."
        for row in timed
        if _minute(row.appointment) < _minute(start_time)
    ]
