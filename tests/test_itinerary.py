"""`queries/itinerary.py`: which stops one day's visit has, in what order, when, and the way there.

The database tests run on the example tenant (`examples/batch.json`) in a core-only database, since
the tool has to work for a tenant with no pipeline of ours. `EXTRA` adds what the example has none
of: a venue with no point, a show away from its venue, and a fifth venue. Everything is invented.

The example's venues, in Quillhaven: the Rope Works by the Old Harbour, the Lamp Room 1.8 km north
of it, Chapel Street 2.3 km west of it, and the Glasshouse 4.7 km south-west, past walking."""

import asyncio
import html
import json
from collections.abc import Iterator
from datetime import date, time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from art_curator.agent.location import Point
from art_curator.agent.loop import MAX_TOOL_ROUNDS, Turn, curator_for
from art_curator.agent.prompt import git_prompt
from art_curator.agent.store import ConversationStore
from art_curator.clients.telegram_format import to_telegram_html
from art_curator.contract import Batch
from art_curator.eval import curation
from art_curator.ingest.load import LoadPolicy, load
from art_curator.queries import events as q
from art_curator.queries import itinerary as it
from art_curator.queries import travel
from art_curator.tenant import load_tenant
from tests.corpus import call_tools
from tests.db import alembic_config, run_sql
from tests.llm_stub import ChatStub
from tests.test_agent import CHAT_SPEC, text, thinking, tool_use

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "batch.json"
TENANT = load_tenant(EXAMPLE.with_name("tenant.yaml"))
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
    arguments = {"start_time": time(10), **kwargs}
    return _with_session(url, lambda s: it.build_itinerary(s, ids=ids, day=day, **arguments))


def _venues(itinerary: it.Itinerary) -> list[str]:
    return [stop.venue for stop in itinerary.stops]


def _link(url: str | None) -> dict[str, str]:
    assert url is not None
    return {k: v for k, [v] in parse_qs(urlsplit(url).query).items()}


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
    # The straight lines are 0.1, 1.8, 3.7 and 2.6 km.
    legs = [stop.leg.walk_km for stop in built.stops]
    assert legs == pytest.approx([0.1, 2.2, 4.4, 3.1], abs=0.15)
    assert not any(stop.fixed_at or stop.tight for stop in built.stops)


def test_with_no_place_the_day_starts_at_the_first_id_given(example_db):
    built = _build(example_db, "small-kilns", "standing-garden", "night-signals")

    assert _venues(built)[0] == "Chapel Street Studios"
    assert (built.stops[0].leg, built.stops[0].arrive) == (None, time(10))
    assert built.near is None
    # From wherever the phone is.
    assert "origin" not in _link(built.stops[0].directions_url)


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
    built = _build(example_db, item, start_time=time(12))  # after the 10:00 on its record

    assert (built.stops[0].fixed_at, built.stops[0].arrive) == (None, time(12))


# --- when, and how long the way takes ------------------------------------------------------------


def test_each_stop_has_a_time_that_allows_for_the_way_there(example_db):
    built = _build(
        example_db, "salt-memory", "night-signals", "small-kilns", near="Old Harbour",
        start_time=time(11),
    )  # fmt: skip

    legs = [(s.leg.walk_minutes, s.leg.planned_by) for s in built.stops]
    assert legs == [(5, "walk"), (30, "walk"), (60, "transit")]
    # 45 minutes at each. The last way is too long to walk, so a ride of about 25 is allowed for,
    # and nobody is told that figure as if it were a timetable's.
    assert [s.arrive for s in built.stops] == [time(11, 5), time(12, 20), time(13, 30)]
    assert {s.stay_minutes for s in built.stops} == {it.VISIT_MINUTES}
    assert {s.leg.transit_minutes for s in built.stops} == {None}


def test_an_event_is_reached_by_its_start(example_db):
    built = _build(example_db, "salt-memory-walk", near="Old Harbour", start_time=time(13))

    [walk] = built.stops
    assert (walk.arrive, walk.fixed_at, walk.tight) == (time(14), time(14), False)


@pytest.mark.parametrize(
    ("start", "arrive", "stay"),
    [
        (time(11), time(13, 15), 90),  # the show, then the 14:00 walk through it
        (time(13, 40), time(13, 45), 105),  # no time for the show before, so it is seen after
    ],
)
def test_a_show_where_an_event_is_gets_its_own_time(example_db, start, arrive, stay):
    built = _build(
        example_db, "salt-memory", "salt-memory-walk", near="Old Harbour", start_time=start
    )

    [stop] = built.stops
    assert (stop.arrive, stop.stay_minutes, stop.fixed_at) == (arrive, stay, time(14))
    assert not stop.tight


def test_a_stop_past_midnight_has_no_time(example_db):
    built = _build(
        example_db, "salt-memory", "night-signals", near="Old Harbour", start_time=time(23, 30)
    )

    assert [s.arrive for s in built.stops] == [time(23, 35), None]


def test_a_venue_the_day_starts_from_needs_no_directions(example_db):
    built = _build(example_db, "salt-memory", "night-signals", near="The Rope Works")

    here, onward = built.stops
    assert (here.venue, here.leg.walk_minutes, here.directions_url) == ("The Rope Works", 0, None)
    assert here.arrive == time(10)
    assert _link(onward.directions_url)["origin"].startswith("The Rope Works, ")


def test_a_tenants_own_router_gives_the_times_and_the_plan_follows(example_db):
    """What a tenant plugs in: every way takes 20 minutes by public transport, 90 on foot."""
    asked: list[dict[int, travel.Coordinates]] = []

    async def router(metres, places):
        asked.append(dict(places))
        return {pair: travel.Travel(line, 6.0, 90, 20) for pair, line in metres.items()}

    built = _build(
        example_db, "salt-memory", "night-signals", near="Old Harbour", travel_times=router
    )

    assert [s.leg for s in built.stops] == [it.Leg(6.0, 90, 20, "transit")] * 2
    assert [s.arrive for s in built.stops] == [time(10, 20), time(11, 25)]
    [places] = asked  # one call for the whole day
    assert places[it.ORIGIN] == pytest.approx((54.45, -0.30)) and len(places) == 3


@pytest.mark.parametrize(
    ("metres", "walk_km", "walk_minutes", "by", "minutes"),
    [
        (30, 0.0, 0, "walk", 0),  # the same building
        (100, 0.1, 5, "walk", 5),
        (1000, 1.2, 15, "walk", 15),
        (1800, 2.2, 30, "walk", 30),
        (3000, 3.6, 50, "transit", 20),
        (7000, 8.4, 115, "transit", 40),
    ],
)
def test_the_estimate(metres, walk_km, walk_minutes, by, minutes):
    way = travel.estimate(metres)

    assert (way.walk_km, way.walk_minutes, way.by, way.minutes) == (
        walk_km, walk_minutes, by, minutes,
    )  # fmt: skip
    assert way.transit_minutes is None


# --- refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("items", "kwargs", "reason"),
    [
        (["drawing-the-tide"], {}, "is not on 2027-01-16"),
        (["ask-a-conservator"], {"day": date(2027, 1, 20)}, "is online"),
        (["away"], {}, "is shown away from its venue"),
        (["unmapped"], {}, "at a venue whose location is not on record"),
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
            lambda s: it.build_itinerary(
                s, ids=[*day_ids, "e:999999"], day=SATURDAY, start_time=time(15)
            ),
        )

    unmapped, walk, fine = day_ids
    message = str(refused.value)
    assert all(problem in message for problem in (unmapped, walk, "e:999999 is not on record"))
    assert fine not in message


def test_too_many_venues_are_listed_with_their_ids(example_db):
    """Two shows at the Rope Works: leaving out one of them would still be five venues."""
    shows = ["salt-memory", "rope-rust-rain", "night-signals", "small-kilns", "standing-garden"]
    with pytest.raises(it.ItineraryRefused) as refused:
        _build(example_db, *shows, "fifth")

    salt, rope = (_id(example_db, show) for show in shows[:2])
    message = str(refused.value)
    assert "Leave out every id of 1 of them: The Rope Works" in message
    assert f"The Rope Works ({salt}, {rope}); The Lamp Room (" in message
    assert f"The Fifth Room ({_id(example_db, 'fifth')})." in message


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
        asyncio.run(
            it.build_itinerary(None, ids=ids, day=SATURDAY, start_time=time(10))  # type: ignore[arg-type]
        )


def test_a_place_that_is_unknown_is_refused_as_in_search(example_db):
    with pytest.raises(q.UnresolvedPlace, match="Atlantis"):
        _build(example_db, "salt-memory", near="Atlantis")


# --- the links -----------------------------------------------------------------------------------


def test_each_link_goes_from_one_stop_to_the_next(example_db):
    built = _build(example_db, "night-signals", "salt-memory", near="Old Harbour")

    first, second = (stop.directions_url for stop in built.stops)
    # The Old Harbour is no venue, so it has no address and goes by its coordinates.
    assert first == (
        "https://www.google.com/maps/dir/?api=1&origin=54.45000%2C-0.30000"
        "&destination=The+Rope+Works%2C+4+Ropewalk+Lane%2C+Quillhaven%2C+United+Kingdom"
        "&travelmode=transit"
    )
    assert second == (
        "https://www.google.com/maps/dir/?api=1"
        "&origin=The+Rope+Works%2C+4+Ropewalk+Lane%2C+Quillhaven%2C+United+Kingdom"
        "&destination=The+Lamp+Room%2C+North+Pier%2C+Quillhaven%2C+United+Kingdom"
        "&travelmode=transit"
    )


def test_a_venue_with_no_address_goes_by_its_coordinates(example_db):
    built = _build(example_db, "salt-memory", near="The Fifth Room")

    link = _link(built.stops[0].directions_url)
    assert link["origin"] == "54.46000,-0.31000"
    assert link["destination"].startswith("The Rope Works, ")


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
    def link(name: str) -> str:
        return it.directions_url(it.MapPoint(54.45, -0.30, name), it.MapPoint(54.46, -0.31, name))

    long = link("Ñ" * 200)
    assert "origin=54.45000%2C-0.30000&destination=54.46000%2C-0.31000" in long
    assert "%C3%91" in link("Ñ" * 20)


def test_the_eval_reads_the_whole_link_out_of_a_reply(example_db):
    built = _build(example_db, "standing-garden", "salt-memory", near="Old Harbour")

    for link in (stop.directions_url for stop in built.stops):
        for reply in (f"Route: {link}.", f"[Directions from A to B]({link})"):
            assert curation.maps_links(reply) == [link]


def test_a_shared_point_orders_the_stops_and_is_not_in_the_result(example_db):
    """Beside the Lamp Room, so that comes first, and its leg is measured from the point."""
    lat, lon = 54.46123, -0.29312
    built = _build(example_db, "salt-memory", "night-signals", lat=lat, lon=lon)

    assert _venues(built) == ["The Lamp Room", "The Rope Works"]
    assert built.stops[0].leg.walk_km == pytest.approx(0.75, abs=0.1)
    assert "origin" not in _link(built.stops[0].directions_url)
    assert built.near is None
    assert "54.461" not in str(built) and "0.293" not in str(built)


# --- over MCP ------------------------------------------------------------------------------------


def test_build_itinerary_over_mcp(example_db):
    walk = {"ids": [_id(example_db, "salt-memory-walk")], "day": SATURDAY.isoformat()}
    built, refused, lost = call_tools(
        example_db,
        [
            ("build_itinerary", {**walk, "start_time": "13:00", "near": "Hilltop"}),
            ("build_itinerary", {**walk, "start_time": "15:00"}),
            ("build_itinerary", {**walk, "start_time": "13:00", "near": "Atlantis"}),
        ],
    )

    assert not built.is_error, built.content
    [stop] = built.structured_content["stops"]
    assert (stop["venue"], stop["fixed_at"]) == ("The Rope Works", "14:00:00")
    assert stop["leg"]["planned_by"] in ("walk", "transit") and stop["directions_url"]
    assert refused.is_error and "before start_time 15:00" in refused.content[0].text
    assert lost.is_error and "Atlantis" in lost.content[0].text


# --- the curator's tool --------------------------------------------------------------------------

# Beside the Lamp Room, to more places than the tool rounds a distance to.
HERE = Point(54.46123, -0.29312)


def _ask(url: URL, stub: ChatStub, user: str, *, share: Point | None = None) -> Turn:
    """One turn of the example tenant's curator, over its own tools and `url`."""

    async def main() -> Turn:
        engine = create_async_engine(url)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            store = ConversationStore(sessions, timezone=TENANT.timezone)
            user_id = await store.user("test", user)
            if share is not None:
                await store.share_location(user_id, SATURDAY, share)
            opened = await store.current(user_id, SATURDAY)
            curator = curator_for(
                stub.client,
                sessions,
                user_id,
                tenant=TENANT,
                prompt=git_prompt(),
                model=CHAT_SPEC,
                effort="medium",
                embed_model=None,
                record_trace=None,
            )
            return await curator.turn(opened.conversation, "Today, near me?", notes=opened.notes)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _results(stub: ChatStub) -> list[dict[str, Any]]:
    """Every tool result the model had been sent by its last call, in order."""
    return [
        block
        for message in stub.requests[-1]["messages"]
        for block in message["content"]
        if block["type"] == "tool_result"
    ]


def _calls(stub: ChatStub, *rounds: list[dict[str, Any]]) -> None:
    for blocks in rounds:
        stub.reply(content=[thinking(), *blocks], stop_reason="tool_use")
    stub.reply(content=[text("Two stops today.")])


def test_search_hydrate_build_and_answer_fit_the_cap_and_never_show_the_shared_point(example_db):
    ids = [_id(example_db, show) for show in ("salt-memory", "night-signals")]
    day = SATURDAY.isoformat()
    stub = ChatStub()
    _calls(
        stub,
        [tool_use("a", date_from=day, date_to=day, near_me=True)],
        [tool_use("b", "get_events", ids=ids)],
        [tool_use("c", "build_itinerary", ids=ids, day=day, start_time="10:00", near_me=True)],
    )

    turn = _ask(example_db, stub, "near-me", share=HERE)

    assert (turn.iteration_count, turn.reply) == (3, "Two stops today.")
    assert turn.iteration_count < MAX_TOOL_ROUNDS  # a round to spare for a refused call
    assert [(c.name, c.is_error) for c in turn.tool_calls] == [
        ("search_events", False), ("get_events", False), ("build_itinerary", False),
    ]  # fmt: skip
    built = json.loads(_results(stub)[-1]["content"][0]["text"])
    # Measured from the point: the Lamp Room comes first, though it was given second.
    assert [stop["venue"] for stop in built["stops"]] == ["The Lamp Room", "The Rope Works"]
    assert built["stops"][0]["leg"]["walk_km"] == pytest.approx(0.75, abs=0.1)
    assert built["near"] is None and "origin=" not in built["stops"][0]["directions_url"]
    for request in stub.requests:
        sent = json.dumps(request)
        assert "54.461" not in sent and "0.293" not in sent


def test_a_refused_itinerary_can_be_put_right_within_the_cap(example_db):
    walk = {"ids": [_id(example_db, "salt-memory-walk")], "day": SATURDAY.isoformat()}
    day = SATURDAY.isoformat()
    stub = ChatStub()
    _calls(
        stub,
        [tool_use("a", date_from=day, date_to=day)],
        [tool_use("b", "get_events", ids=walk["ids"])],
        [tool_use("c", "build_itinerary", **walk, start_time="15:00")],
        [tool_use("d", "build_itinerary", **walk, start_time="11:00", near="Old Harbour")],
    )

    turn = _ask(example_db, stub, "refused")

    assert [c.is_error for c in turn.tool_calls] == [False, False, True, False]
    assert turn.iteration_count == MAX_TOOL_ROUNDS and turn.reply == "Two stops today."
    refused, built = _results(stub)[-2:]
    assert refused["is_error"] and "before start_time" in refused["content"][0]["text"]
    [stop] = json.loads(built["content"][0]["text"])["stops"]
    assert (stop["venue"], stop["fixed_at"]) == ("The Rope Works", "14:00:00")


def test_the_link_survives_the_bots_html(example_db):
    """Telegram opens the tool's link, character for character, however the reply sets it."""
    built = _build(
        example_db, "standing-garden", "small-kilns", "night-signals", "salt-memory",
        near="old harbour",
    )  # fmt: skip

    link = built.stops[-1].directions_url
    for reply in (
        f"[Directions from C to D]({link})",
        f"**[Directions from C to D]({link})**",
        f"Directions: {link}",
    ):
        sent = html.unescape(to_telegram_html(reply))
        assert link in sent
        assert ("<a href=" in sent) == ("](" in reply)
