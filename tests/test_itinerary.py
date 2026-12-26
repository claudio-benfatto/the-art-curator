"""`queries/itinerary.py`: which stops one day's visit has, in what order, and the link.

The database tests run on the example tenant (`examples/batch.json`) in a core-only database, since
the tool has to work for a tenant with no pipeline of ours. `EXTRA` adds what the example has none
of: a venue with no point, a show away from its venue, and a fifth venue. Everything is invented.

The example's venues, in Quillhaven: the Rope Works by the Old Harbour, the Lamp Room 1.8 km north
of it, Chapel Street 2.3 km west of it, and the Glasshouse 4.7 km south-west, past walking."""

import asyncio
import json
from collections.abc import Iterator
from datetime import date, time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from art_curator.contract import Batch
from art_curator.eval import curation
from art_curator.ingest.load import LoadPolicy, load
from art_curator.queries import events as q
from art_curator.queries import itinerary as it
from tests.corpus import call_tools
from tests.db import alembic_config, run_sql

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "batch.json"
POLICY = LoadPolicy(owner_descriptions=True, currency="GBP")

SATURDAY = date(2027, 1, 16)  # the 14:00 walk at the Rope Works, the 19:30 choir at the Lamp Room
SUNDAY = date(2027, 1, 17)  # 09:30 at the Rope Works; 10:30 and 11:00 at Chapel Street

RUN = {"external_id": "run", "starts_on": "2027-01-01", "ends_on": "2027-03-01"}
EXTRA = {
    "contract_version": 1,
    "source": "extra",
    "mode": "upsert",
    "venues": [
        {"external_id": "no-point", "name": "The Unmapped Room"},
        {"external_id": "fifth", "name": "The Fifth Room", "latitude": 54.46, "longitude": -0.31},
    ],
    "items": [
        {"external_id": "unmapped", "venue": "no-point", "kind": "exhibition",
         "title": "Unmapped", "occurrences": [RUN]},
        {"external_id": "away", "venue": "fifth", "kind": "exhibition", "at_venue": False,
         "title": "Away", "occurrences": [RUN]},
        {"external_id": "fifth", "venue": "fifth", "kind": "exhibition", "title": "Fifth",
         "occurrences": [RUN]},
        # A start time on an exhibition, and on an event already under way: neither is an
        # appointment on SATURDAY.
        {"external_id": "timed-show", "venue": "fifth", "kind": "exhibition",
         "title": "Timed show", "occurrences": [{**RUN, "start_time": "10:00"}]},
        {"external_id": "fair", "venue": "fifth", "kind": "fair", "title": "Fair",
         "occurrences": [{"external_id": "run", "starts_on": "2027-01-15",
                          "ends_on": "2027-01-17", "start_time": "10:00"}]},
    ],
}  # fmt: skip


@pytest.fixture(scope="module")
def example_db(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "core@head")

        async def main(session: AsyncSession) -> None:
            for batch in (json.loads(EXAMPLE.read_text("utf-8")), EXTRA):
                report = await load(session, Batch.model_validate(batch), POLICY)
                assert not report.errors
            await session.commit()

        _with_session(url, main)
        yield url


def _with_session(url: URL, run: Any) -> Any:
    async def main() -> Any:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                return await run(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _id(url: URL, external_id: str, day: date = SATURDAY) -> str:
    """The e: id of an item's occurrence: the one that starts on `day`, else its first."""
    [rows] = run_sql(
        url,
        "SELECT o.id FROM occurrences o JOIN items i ON i.id = o.item_id "
        f"WHERE i.external_id = '{external_id}' "
        f"ORDER BY (o.starts_on = '{day}') DESC NULLS LAST, o.starts_on, o.id LIMIT 1",
    )
    return q.event_id(rows[0][0])


def _build(url: URL, *items: str, day: date = SATURDAY, **kwargs: Any) -> it.Itinerary:
    ids = [_id(url, item, day) for item in items]
    return _with_session(url, lambda s: it.build_itinerary(s, ids=ids, day=day, **kwargs))


def _venues(itinerary: it.Itinerary) -> list[str]:
    return [stop.venue for stop in itinerary.stops]


def _link(itinerary: it.Itinerary) -> dict[str, str]:
    return {k: v for k, [v] in parse_qs(urlsplit(itinerary.maps_url).query).items()}


# --- order ---------------------------------------------------------------------------------------


def test_stops_come_nearest_first_from_the_place_asked_about(example_db):
    built = _build(
        example_db, "standing-garden", "small-kilns", "night-signals", "salt-memory",
        near="old harbour",
    )  # fmt: skip

    # From the Lamp Room, Chapel Street is nearer than the Glasshouse.
    assert _venues(built) == [
        "The Rope Works", "The Lamp Room", "Chapel Street Studios", "The Glasshouse Garden",
    ]  # fmt: skip
    assert built.near == "Old Harbour, Quillhaven"
    legs = [stop.leg_km for stop in built.stops]
    assert legs == pytest.approx([0.1, 1.8, 3.7, 2.6], abs=0.1)
    assert built.total_km == pytest.approx(sum(legs))
    assert not any(stop.fixed_at or stop.tight for stop in built.stops)


def test_with_no_place_the_day_starts_at_the_first_id_given(example_db):
    built = _build(example_db, "small-kilns", "standing-garden", "night-signals")

    assert _venues(built)[0] == "Chapel Street Studios"
    assert built.stops[0].leg_km is None
    assert built.near is None
    assert "origin" not in _link(built)


def test_items_at_one_venue_are_one_stop(example_db):
    shows = ["salt-memory", "night-signals", "rope-rust-rain"]
    built = _build(example_db, *shows, near="the Rope Works")

    salt, night, rope = (_id(example_db, show) for show in shows)
    assert [(s.venue, s.ids) for s in built.stops] == [
        ("The Rope Works", [salt, rope]),
        ("The Lamp Room", [night]),
    ]


# --- events with a start time --------------------------------------------------------------------


def test_a_gallery_goes_between_the_afternoon_walk_and_the_evening_concert(example_db):
    """From 13:00 there is no time for Chapel Street before the 14:00 walk."""
    built = _build(
        example_db, "foghorn-choir", "small-kilns", "salt-memory-walk",
        near="Old Harbour", start_time=time(13),
    )  # fmt: skip

    assert [(s.venue, s.fixed_at) for s in built.stops] == [
        ("The Rope Works", time(14)),
        ("Chapel Street Studios", None),
        ("The Lamp Room", time(19, 30)),
    ]
    assert not any(stop.tight for stop in built.stops)


def test_a_gallery_goes_before_the_event_when_there_is_time(example_db):
    built = _build(
        example_db, "salt-memory-walk", "small-kilns", near="Old Harbour", start_time=time(11)
    )

    assert _venues(built) == ["Chapel Street Studios", "The Rope Works"]


def test_an_event_that_is_hard_to_reach_is_tight(example_db):
    """09:30 at the Rope Works, 45 minutes, then 2.3 km on foot: not by 10:30."""
    built = _build(example_db, "make-and-mend", "raking-the-salt", day=SUNDAY, start_time=time(9))

    assert [(s.venue, s.fixed_at, s.tight) for s in built.stops] == [
        ("The Rope Works", time(9, 30), False),
        ("Chapel Street Studios", time(10, 30), True),
    ]


def test_two_events_at_one_venue_that_clash_are_tight(example_db):
    built = _build(example_db, "first-bowl", "make-and-mend", day=SUNDAY, start_time=time(9))

    [stop] = built.stops
    assert (len(stop.ids), stop.fixed_at, stop.tight) == (2, time(10, 30), True)


@pytest.mark.parametrize("item", ["timed-show", "fair"])
def test_an_exhibition_or_an_event_past_its_first_day_is_no_appointment(example_db, item):
    built = _build(example_db, item)  # no start_time, and none is asked for

    assert built.stops[0].fixed_at is None


# --- refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("items", "kwargs", "reason"),
    [
        (["drawing-the-tide"], {}, "is not on 2027-01-16"),
        (["ask-a-conservator"], {"day": date(2027, 1, 20)}, "is online"),
        (["away"], {}, "is shown away from its venue"),
        (["unmapped"], {}, "at a venue whose location is not on record"),
        (["salt-memory-walk"], {}, "starts at 14:00: pass start_time"),
        (["salt-memory-walk"], {"start_time": time(15)}, "starts at 14:00, before start_time 15"),
        (
            ["salt-memory", "night-signals", "small-kilns", "standing-garden", "fifth"],
            {},
            "5 venues; an itinerary has at most 4",
        ),
    ],
)
def test_what_cannot_be_visited_is_refused(example_db, items, kwargs, reason):
    with pytest.raises(it.ItineraryRefused, match=reason):
        _build(example_db, *items, **kwargs)


def test_a_refusal_names_every_problem_at_once(example_db):
    day_ids = [_id(example_db, item) for item in ("unmapped", "salt-memory-walk", "night-signals")]
    with pytest.raises(it.ItineraryRefused) as refused:
        _with_session(
            example_db,
            lambda s: it.build_itinerary(s, ids=[*day_ids, "e:999999"], day=SATURDAY),
        )

    unmapped, walk, fine = day_ids
    message = str(refused.value)
    assert all(problem in message for problem in (unmapped, walk, "e:999999 is not on record"))
    assert fine not in message


def test_an_item_its_source_withdrew_is_refused(fresh_database):
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "core@head")

        async def main(session: AsyncSession) -> None:
            await load(session, Batch.model_validate(EXTRA), POLICY)
            await session.commit()

        _with_session(url, main)
        run_sql(url, "UPDATE items SET withdrawn_at = now() WHERE external_id = 'fifth'")
        with pytest.raises(it.ItineraryRefused, match="is not on record"):
            _build(url, "fifth")


@pytest.mark.parametrize("ids", [[], [f"e:{n}" for n in range(1, 10)]])
def test_too_few_or_too_many_ids_are_refused_before_any_query(ids):
    with pytest.raises(it.ItineraryRefused, match="takes 1 to 8"):
        asyncio.run(it.build_itinerary(None, ids=ids, day=SATURDAY))  # type: ignore[arg-type]


def test_a_place_that_is_unknown_is_refused_as_in_search(example_db):
    with pytest.raises(q.UnresolvedPlace, match="Atlantis"):
        _build(example_db, "salt-memory", near="Atlantis")


# --- the link ------------------------------------------------------------------------------------


def test_the_link_names_the_stops_in_order_from_the_place(example_db):
    built = _build(example_db, "night-signals", "salt-memory", near="Old Harbour")

    # The Old Harbour is no venue, so it has no address and goes by its coordinates.
    assert built.maps_url == (
        "https://www.google.com/maps/dir/?api=1&origin=54.45000%2C-0.30000"
        "&destination=The+Lamp+Room%2C+North+Pier%2C+Quillhaven%2C+United+Kingdom"
        "&waypoints=The+Rope+Works%2C+4+Ropewalk+Lane%2C+Quillhaven%2C+United+Kingdom"
        "&travelmode=walking"
    )


def test_a_day_that_starts_from_a_venue_names_it_too(example_db):
    built = _build(example_db, "night-signals", near="The Rope Works")

    assert _link(built)["origin"] == "The Rope Works, 4 Ropewalk Lane, Quillhaven, United Kingdom"


def test_a_venue_with_no_address_goes_by_its_coordinates(example_db):
    built = _build(example_db, "salt-memory", "fifth", near="The Fifth Room")

    assert _link(built)["origin"] == "54.46000,-0.31000"
    assert "54.46000,-0.31000" in (_link(built)["destination"], _link(built)["waypoints"])
    assert "The Rope Works" in str(_link(built))


@pytest.mark.parametrize(
    ("venue", "name"),
    [
        (("Sala Parés", "Petritxol, 5", "Barcelona", None), "Sala Parés, Petritxol, 5, Barcelona"),
        # The city stays when the venue or its street only sounds like it.
        (("àngels barcelona", "Pintor Fortuny, 27", "Barcelona", None),
         "àngels barcelona, Pintor Fortuny, 27, Barcelona"),
        (("Sala", "Carrer Vicenç, 2", "Vic", None), "Sala, Carrer Vicenç, 2, Vic"),
        # An address that is only the venue's name.
        (("Platja de Gavà", "Platja de Gavà", "Gavà", None), "Platja de Gavà, Gavà"),
        # What would split the stops, or be taken for the end of a sentence.
        (("A|B", "Main  St.\n3", None, "U.K."), "A B, Main St. 3, U.K"),
        (("Moià", None, "Moià", None), None),
        (("Moià", " , ", "Moià", None), None),
    ],
)  # fmt: skip
def test_a_venue_is_looked_up_by_name_and_address(venue, name):
    assert it.maps_name(*venue) == name


def test_names_too_long_for_a_link_leave_the_coordinates():
    def visits(name: str) -> list[it.Visit]:
        point = it.MapPoint(54.46, -0.31, name)
        return [it.Visit(it.Stop(n, name, point), 100.0, False) for n in range(4)]

    long = it.maps_url(visits("Ñ" * 200), None)

    assert "destination=54.46000%2C-0.31000" in long and len(long) < it.MAPS_URL_MAX_CHARS
    assert "%C3%91" in it.maps_url(visits("Ñ" * 20), None)


def test_the_eval_reads_the_whole_link_out_of_a_reply(example_db):
    built = _build(example_db, "standing-garden", "salt-memory", near="Old Harbour")

    assert "travelmode" not in _link(built)  # so it ends with a venue
    for reply in (f"Route: {built.maps_url}.", f"[Open in Maps]({built.maps_url})"):
        assert curation.maps_links(reply) == [built.maps_url]


def test_a_leg_too_long_to_walk_leaves_the_way_of_travel_to_maps(example_db):
    built = _build(example_db, "standing-garden", "salt-memory", near="Old Harbour")

    assert max(stop.leg_km for stop in built.stops) > 3
    assert "travelmode" not in _link(built)


def test_a_link_of_four_stops_is_within_googles_limit(example_db):
    built = _build(
        example_db, "standing-garden", "small-kilns", "night-signals", "salt-memory",
        near="old harbour",
    )  # fmt: skip

    assert len(_link(built)["waypoints"].split("|")) == 3
    assert _link(built)["destination"].startswith("The Glasshouse Garden, ")
    assert len(built.maps_url) < 2048


def test_a_shared_point_orders_the_stops_and_is_not_in_the_result(example_db):
    """Beside the Lamp Room, so that comes first, and its leg is measured from the point."""
    lat, lon = 54.46123, -0.29312
    built = _build(example_db, "salt-memory", "night-signals", lat=lat, lon=lon)

    assert _venues(built) == ["The Lamp Room", "The Rope Works"]
    assert built.stops[0].leg_km == pytest.approx(0.6, abs=0.1)
    assert "origin" not in _link(built)
    assert built.near is None
    assert "54.461" not in str(built) and "0.293" not in str(built)


# --- over MCP ------------------------------------------------------------------------------------


def test_build_itinerary_over_mcp(example_db):
    walk = {"ids": [_id(example_db, "salt-memory-walk")], "day": SATURDAY.isoformat()}
    built, refused, lost = call_tools(
        example_db,
        [
            ("build_itinerary", {**walk, "start_time": "13:00", "near": "Hilltop"}),
            ("build_itinerary", walk),
            ("build_itinerary", {**walk, "start_time": "13:00", "near": "Atlantis"}),
        ],
    )

    assert not built.is_error, built.content
    [stop] = built.structured_content["stops"]
    assert (stop["venue"], stop["fixed_at"]) == ("The Rope Works", "14:00:00")
    assert refused.is_error and "pass start_time" in refused.content[0].text
    assert lost.is_error and "Atlantis" in lost.content[0].text
