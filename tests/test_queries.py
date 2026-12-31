"""`queries/events.py` and the core's dev MCP server over it: what each query returns and filters
on, and that the server only reads.

Every row is invented: the corpus is `tests/corpus.py`'s GRAF tables, loaded into the canonical
ones by the GRAF pipeline, as Catalunya's are. Which GRAF occurrences the pipeline carries (the
live window, the twin rule) is `tests/pipelines/graf/test_batch.py`'s. That no tool returns page
text is checked in `tests/test_no_verbatim.py`, with the other copyright rules.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import date, time
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from art_curator import mcp_server
from art_curator.contract import CONTRACT_VERSION, Batch, Item, Occurrence, VenueRef
from art_curator.ingest.load import LoadPolicy, load
from art_curator.queries import events as q
from tests.corpus import DETAIL_URL, EMBEDDED_BY, call_tools, event_id, list_tools, vector
from tests.db import run_sql
from tests.tenants import TIMEZONE

# Thursday 5 to Sunday 8 November 2026, and the point of Galeria Exemple.
WEEKEND = {"date_from": date(2026, 11, 5), "date_to": date(2026, 11, 8)}
AT_GALLERY = {"lat": 41.38, "lon": 2.17}


def _query(url: URL, run: Callable[..., Awaitable[Any]], **kwargs: Any) -> Any:
    """`run(session, **kwargs)` on the database at `url`. Not called `query`: search_events takes
    a `query` of its own, which would collide."""

    async def main() -> Any:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                return await run(session, **kwargs)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _search(url: URL, **kwargs: Any) -> q.SearchResult:
    return _query(url, q.search_events, **kwargs)


def _titles(result: q.SearchResult) -> list[str]:
    return [row.title for row in result.events]


# --- venues --------------------------------------------------------------------------------------


def test_venues_carry_their_source_and_what_is_at_them(corpus_db):
    rows = {v.name: v for v in _query(corpus_db, q.venues)}

    assert list(rows) == ["Annex Exemple", "Galeria Exemple", "Sala 100% Lluny"]
    gallery = rows["Galeria Exemple"]
    assert (gallery.source, gallery.external_id, gallery.city) == ("graf", "101", "Barcelona")
    assert (gallery.latitude, gallery.longitude) == pytest.approx((41.38, 2.17))
    # Seven extracted items and GRAF's Arxiu. Prova U's GRAF twin was never loaded.
    assert gallery.items == 8
    assert (rows["Sala 100% Lluny"].latitude, rows["Sala 100% Lluny"].items) == (None, 0)


def test_a_venue_name_is_matched_literally_and_a_source_filters(corpus_db):
    """`%` is a character in a name, not a wildcard."""
    assert [v.name for v in _query(corpus_db, q.venues, name="%")] == ["Sala 100% Lluny"]
    assert _query(corpus_db, q.venues, source="venue-sites") == []


# --- search --------------------------------------------------------------------------------------


def test_search_lists_every_source_soonest_to_end_first(corpus_db):
    result = _search(corpus_db, **WEEKEND)

    assert [(row.title, row.ends_in_days) for row in result.events] == [
        ("Visita", 0),  # ends on date_from
        ("Nit Oberta", 2),
        ("Stand a la fira", 3),
        ("Arxiu", 15),  # GRAF's: extraction's Arxiu closed in September
        ("Prova U", 25),
        ("Col·lecció", None),  # open-ended, so last
    ]
    assert result.total == 6
    assert [row.kind for row in result.events] == [
        "guided_tour", "opening", "exhibition", "exhibition", "exhibition", "exhibition",
    ]  # fmt: skip
    assert all(re.fullmatch(q.EVENT_ID_PATTERN, row.id) for row in result.events)


def test_search_rows_carry_facts_and_no_description(corpus_db):
    rows = {row.title: row for row in _search(corpus_db, **WEEKEND).events}

    show = rows["Prova U"]
    assert (show.id, show.venue, show.start, show.end, show.artists) == (
        event_id(corpus_db, "Prova U"),
        "Galeria Exemple",
        date(2026, 9, 12),
        date(2026, 11, 30),
        ["Artista Inventada"],
    )
    assert (show.distance_km, show.is_free, show.at_venue, show.category) == (
        None,
        None,
        True,
        None,
    )
    assert not hasattr(show, "description")
    opening = rows["Nit Oberta"]
    assert (opening.venue, opening.is_free, opening.artists) == ("Annex Exemple", True, [])
    assert (opening.kind, opening.category) == ("opening", "inauguracio")


def test_an_item_matches_when_its_run_overlaps_the_dates(corpus_db):
    # Visita is on the 5th only; the stand opens on the 6th.
    later = _search(corpus_db, date_from=date(2026, 11, 6), date_to=date(2026, 11, 8))
    earlier = _search(corpus_db, date_from=date(2026, 11, 1), date_to=date(2026, 11, 5))

    assert "Visita" not in _titles(later)
    assert "Stand a la fira" not in _titles(earlier)


def test_an_open_ended_exhibition_is_on_whatever_the_dates(corpus_db):
    result = _search(corpus_db, date_from=date(2027, 3, 1), date_to=date(2027, 3, 2))

    assert (_titles(result), result.total) == (["Col·lecció"], 1)


def test_an_item_with_no_date_is_never_searched(corpus_db):
    """Taller has no date at all, so it has no occurrence for a window to hold."""
    year = _search(corpus_db, date_from=date(2026, 1, 1), date_to=date(2026, 12, 31), limit=100)

    assert "Taller" not in _titles(year)
    assert "Xerrada" in _titles(year)


def test_nothing_on_is_an_empty_result(corpus_db):
    result = _search(corpus_db, date_from=date(2025, 1, 1), date_to=date(2025, 1, 2))

    assert (result.events, result.total) == ([], 0)


def test_a_withdrawn_item_is_in_no_search_and_hydrates_nothing(writable_corpus_db):
    opening = event_id(writable_corpus_db, "Nit Oberta")
    run_sql(writable_corpus_db, "UPDATE items SET withdrawn_at = now() WHERE title = 'Nit Oberta'")

    assert "Nit Oberta" not in _titles(_search(writable_corpus_db, **WEEKEND))
    assert _query(writable_corpus_db, q.get_events, ids=[opening]) == []


# A second source, which knows the GRAF venues by reference (ADR 0004): a talk at Annex Exemple on
# two evenings, in the tenant's own words, at a price in pounds.
MUSEUM = Batch(
    contract_version=CONTRACT_VERSION,
    source="museu",
    mode="upsert",
    items=[
        Item(
            external_id="m-1",
            venue=VenueRef(source="graf", external_id="103"),
            kind="talk",
            category="conversa",
            title="Conversa a l'Annex",
            description="Una conversa amb l'artista sobre el seu taller.",
            description_origin="owner",
            price_min=Decimal("5"),
            price_max=Decimal("8"),
            currency="GBP",
            occurrences=[
                Occurrence(external_id="dj", starts_on=date(2026, 11, 5), start_time=time(18, 30)),
                Occurrence(external_id="ds", starts_on=date(2026, 11, 7), start_time=time(12, 0)),
            ],
        )
    ],
)


def _load_museum(url: URL) -> None:
    async def main() -> None:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                await load(session, MUSEUM, LoadPolicy(owner_descriptions=True, currency="EUR"))
                await session.commit()
        finally:
            await engine.dispose()

    asyncio.run(main())


def test_another_sources_item_is_searched_beside_grafs_once_per_date(writable_corpus_db):
    _load_museum(writable_corpus_db)

    result = _search(writable_corpus_db, **WEEKEND, near="Annex Exemple", radius_km=0.5)
    talks = [row for row in result.events if row.title == "Conversa a l'Annex"]

    assert [(row.start, row.distance_km, row.category) for row in talks] == [
        (date(2026, 11, 5), 0.0, "conversa"),
        (date(2026, 11, 7), 0.0, "conversa"),
    ]
    assert len({row.id for row in talks}) == 2
    assert "Nit Oberta" in _titles(result)  # GRAF's opening, at the same venue


def test_get_events_returns_an_owners_description_whole_with_its_price(writable_corpus_db):
    _load_museum(writable_corpus_db)
    first, _ = [
        row.id
        for row in _search(writable_corpus_db, **WEEKEND).events
        if row.title == "Conversa a l'Annex"
    ]

    [talk] = _query(writable_corpus_db, q.get_events, ids=[first])

    assert (talk.description, talk.description_origin) == (
        "Una conversa amb l'artista sobre el seu taller.",
        "owner",
    )
    assert (talk.price_min, talk.price_max, talk.currency) == (Decimal(5), Decimal(8), "GBP")
    assert (talk.start, talk.end, talk.start_time) == (
        date(2026, 11, 5),
        date(2026, 11, 5),  # an event with no end lasts its day
        time(18, 30),
    )
    assert (talk.venue, talk.venue_id is not None) == ("Annex Exemple", True)


def test_a_radius_keeps_what_is_near_and_nothing_without_a_place(corpus_db):
    near = _search(corpus_db, **WEEKEND, **AT_GALLERY, radius_km=1)
    farther = _search(corpus_db, **WEEKEND, **AT_GALLERY, radius_km=5)

    assert _titles(near) == ["Visita", "Arxiu", "Prova U", "Col·lecció"]
    assert {row.distance_km for row in near.events} == {0.0}
    assert _titles(farther) == ["Visita", "Arxiu", "Prova U", "Col·lecció", "Nit Oberta"]
    assert farther.events[-1].distance_km == pytest.approx(3.35, abs=0.1)
    # The stand is at a fair, not the gallery: no distance, so never inside a radius.
    assert "Stand a la fira" not in _titles(farther)


def test_a_point_without_a_radius_puts_the_nearest_first(corpus_db):
    result = _search(corpus_db, **WEEKEND, **AT_GALLERY)

    assert _titles(result) == [
        "Visita", "Arxiu", "Prova U", "Col·lecció", "Nit Oberta", "Stand a la fira",
    ]  # fmt: skip
    assert result.events[-1].distance_km is None


def test_near_measures_from_the_place_it_names(corpus_db):
    result = _search(corpus_db, **WEEKEND, near="poblenou", radius_km=1)

    assert (result.near.name, result.near.kind, result.near.within) == (
        "el Poblenou",
        "barri",
        "Sant Martí",
    )
    assert _titles(result) == ["Nit Oberta"]  # Annex Exemple's opening
    assert result.events[0].distance_km == pytest.approx(0.2, abs=0.05)


def test_near_a_venue_measures_from_its_point(corpus_db):
    by_name = _search(corpus_db, **WEEKEND, near="GALERIA EXEMPLE", radius_km=1)
    by_point = _search(corpus_db, **WEEKEND, **AT_GALLERY, radius_km=1)

    assert (by_name.near.name, by_name.near.kind) == ("Galeria Exemple", q.VENUE_KIND)
    assert by_name.events == by_point.events
    assert by_point.near is None


def test_a_place_is_preferred_to_a_venue_and_the_lowest_rank_first(writable_corpus_db):
    """A district and a venue named like the barri, all within 1.5 km: the barri, the most
    specific, is what the name means."""
    run_sql(
        writable_corpus_db,
        "INSERT INTO places (source, external_id, name, kind, rank, geom) VALUES "
        "('open-data', 'district:10', 'Poblenou', 'district', 1, "
        "ST_GeogFromText('POINT(2.2030 41.4010)'))",
        "UPDATE venues SET name = 'Poblenou' WHERE external_id = '103'",
    )

    match = _query(writable_corpus_db, q.resolve_place, name="Poblenou")

    assert (match.place.name, match.place.kind, match.candidates) == ("el Poblenou", "barri", [])


def test_near_a_name_that_is_nowhere_says_so(corpus_db):
    """Sala 100% Lluny is a venue, but it has no point to measure from."""
    for name in ("Atlantis", "Sala 100% Lluny"):
        with pytest.raises(q.UnresolvedPlace, match="No place or venue is called") as raised:
            _search(corpus_db, **WEEKEND, near=name)
        assert raised.value.candidates == []


def test_search_by_kind_means_the_same_on_every_source(corpus_db):
    exhibitions = _search(corpus_db, **WEEKEND, kinds=["exhibition"])
    openings = _search(corpus_db, **WEEKEND, kinds=["opening"])
    # Fira has no GRAF category, which made it `other`.
    other = _search(
        corpus_db, date_from=date(2026, 10, 1), date_to=date(2026, 10, 1), kinds=["other"]
    )

    assert _titles(exhibitions) == ["Stand a la fira", "Arxiu", "Prova U", "Col·lecció"]
    assert _titles(openings) == ["Nit Oberta"]
    assert [(row.title, row.category) for row in other.events] == [("Fira", None)]


def test_free_only_drops_what_is_known_to_cost_money(corpus_db):
    """GRAF's Arxiu is not free. Extracted items have no price, so they stay."""
    result = _search(corpus_db, **WEEKEND, free_only=True)

    assert _titles(result) == ["Visita", "Nit Oberta", "Stand a la fira", "Prova U", "Col·lecció"]


def test_closes_by_keeps_only_the_exhibitions_that_close_by_that_day(corpus_db):
    """The day counts. Col·lecció, which has no end date, may still be on after any day. Visita and
    Nit Oberta end that weekend too, but an event does not close: on 2026-12-30 the curator took
    the last day of a show's tours for the show's own."""
    by_sunday = _search(corpus_db, **WEEKEND, closes_by=date(2026, 11, 8))
    by_saturday = _search(corpus_db, **WEEKEND, closes_by=date(2026, 11, 7))
    ever = _search(corpus_db, **WEEKEND, closes_by=date(2999, 12, 31))

    assert (_titles(by_sunday), by_sunday.total) == (["Stand a la fira"], 1)
    assert by_saturday.events == []
    assert _titles(ever) == ["Stand a la fira", "Arxiu", "Prova U"]


def test_total_counts_what_a_limit_cut(corpus_db):
    result = _search(corpus_db, **WEEKEND, limit=2)

    assert (_titles(result), result.total) == (["Visita", "Nit Oberta"], 6)


# Along the first axis: Col·lecció's direction, by the model that embedded the corpus.
QUERY = q.QueryVector(EMBEDDED_BY, vector(1.0))


def test_a_query_keeps_the_closest_rows_when_the_limit_cuts(corpus_db):
    """Col·lecció and Visita are closest to the query; they are kept over Visita's neighbours in
    the date order, and still listed soonest to end first."""
    result = _search(corpus_db, **WEEKEND, query=QUERY, limit=2)

    assert (_titles(result), result.total) == (["Visita", "Col·lecció"], 6)


def test_a_query_ranks_only_vectors_of_its_own_model(corpus_db):
    """The stand's vector points exactly at the query, but another model made it: it ranks with
    the unembedded rows, after Prova U, the furthest of the query model's."""
    result = _search(corpus_db, **WEEKEND, query=QUERY, limit=3)

    assert _titles(result) == ["Visita", "Prova U", "Col·lecció"]


def test_a_query_changes_nothing_when_everything_fits(corpus_db):
    assert _search(corpus_db, **WEEKEND, query=QUERY).events == _search(corpus_db, **WEEKEND).events


@pytest.mark.parametrize(
    "kwargs",
    [
        {"date_from": date(2026, 11, 8), "date_to": date(2026, 11, 5)},
        {**WEEKEND, "closes_by": date(2026, 11, 4)},
        {**WEEKEND, "lat": 41.38},
        {**WEEKEND, "radius_km": 2},
        {**WEEKEND, "near": "Poblenou", **AT_GALLERY},
        {**WEEKEND, "kinds": ["exposicio"]},
    ],
    ids=[
        "dates-backwards",
        "closes-before-the-visit",
        "lat-without-lon",
        "radius-without-point",
        "near-and-point",
        "unknown-kind",
    ],
)
def test_search_refuses_what_it_cannot_answer(kwargs):
    """Refused before any SQL, so no database is needed."""
    with pytest.raises(ValueError):
        asyncio.run(q.search_events(None, **kwargs))  # type: ignore[arg-type]


# --- hydrate -------------------------------------------------------------------------------------


def test_get_events_hydrates_in_the_order_asked(corpus_db):
    show_id, tour_id, opening_id = (
        event_id(corpus_db, title) for title in ("Prova U", "Visita", "Nit Oberta")
    )
    number = q.parse_event_id(show_id)
    # e:999999 names nothing; e:0<n> is the show again.
    opening, show, tour = _query(
        corpus_db, q.get_events, ids=[opening_id, show_id, tour_id, "e:999999", f"e:0{number}"]
    )

    assert (show.id, show.description, show.description_origin, show.url) == (
        show_id,
        "Drawings on paper, made for this show.",
        "generated",
        DETAIL_URL,
    )
    assert (show.venue, show.address, show.website) == (
        "Galeria Exemple",
        "Carrer Inventat 1",
        "https://galeria-exemple.test/",
    )
    assert (tour.id, tour.end, tour.start_time, tour.part_of) == (
        tour_id,
        date(2026, 11, 5),  # no end date: it lasts its start day
        time(19, 0),
        show_id,
    )
    assert (opening.id, opening.kind, opening.category, opening.start, opening.start_time) == (
        opening_id,
        "opening",
        "inauguracio",
        date(2026, 11, 7),
        time(19, 0),  # 18:00 UTC, which the pipeline put on the venue's clock
    )
    assert (opening.is_free, opening.description, opening.url, opening.source_url) == (
        True,
        None,
        "https://annex-exemple.test/nit",
        "https://graf.test/e/9004",
    )


@pytest.mark.parametrize("ids", [["12"], ["x:1"], ["g:301"], ["e:"], [f"e:{n}" for n in range(11)]])
def test_get_events_refuses_what_is_not_an_id_or_too_many(ids):
    with pytest.raises(ValueError):
        asyncio.run(q.get_events(None, ids))  # type: ignore[arg-type]


# --- the MCP server ------------------------------------------------------------------------------


def test_the_server_has_a_tool_per_query():
    assert [tool.name for tool in list_tools()] == [
        "venues", "search_events", "resolve_place", "get_events", "build_itinerary", "llm_costs",
    ]  # fmt: skip


def test_search_events_over_mcp_returns_the_result_and_its_total(corpus_db):
    [result] = call_tools(
        corpus_db,
        [("search_events", {"date_from": "2026-11-05", "date_to": "2026-11-08", "limit": 2})],
    )

    assert not result.is_error
    assert result.structured_content["total"] == 6
    assert [row["title"] for row in result.structured_content["events"]] == [
        "Visita",
        "Nit Oberta",
    ]


def test_search_events_over_mcp_says_where_near_was_taken_to_be(corpus_db):
    weekend = {"date_from": "2026-11-05", "date_to": "2026-11-08"}
    found, unknown = call_tools(
        corpus_db,
        [
            ("search_events", {**weekend, "near": "Poblenou", "radius_km": 1}),
            ("search_events", {**weekend, "near": "Atlantis"}),
        ],
    )

    assert found.structured_content["near"]["name"] == "el Poblenou"
    assert unknown.is_error
    assert "Atlantis" in unknown.content[0].text


def test_search_events_over_mcp_takes_closes_by_and_says_what_is_wrong_with_it(corpus_db):
    weekend = {"date_from": "2026-11-05", "date_to": "2026-11-08"}
    closing, too_early = call_tools(
        corpus_db,
        [
            ("search_events", {**weekend, "closes_by": "2026-11-08"}),
            ("search_events", {**weekend, "closes_by": "2026-11-04"}),
        ],
    )

    titles = [row["title"] for row in closing.structured_content["events"]]
    assert titles == ["Stand a la fira"]
    assert too_early.is_error and "before date_from" in too_early.content[0].text


def test_resolve_place_over_mcp(corpus_db):
    [result] = call_tools(corpus_db, [("resolve_place", {"name": "el poblenou"})])

    assert result.structured_content["place"]["name"] == "el Poblenou"
    assert result.structured_content["candidates"] == []


def test_get_events_over_mcp_refuses_an_id_of_the_old_kind():
    """Refused by the tool's schema, so the database here is never reached."""
    [result] = call_tools(
        make_url("postgresql+asyncpg://nobody@localhost/none"), [("get_events", {"ids": ["x:1"]})]
    )

    assert result.is_error


def test_no_output_schema_asks_for_a_time_with_an_offset():
    """`format: time` is RFC 3339's full-time, offset included: Claude Code refused every item
    `get_events` returned with a start time ("19:00:00"). A start time is a pattern."""
    for tool in list_tools():
        assert '"format": "time"' not in json.dumps(tool.output_schema), tool.name

    get_events = next(tool for tool in list_tools() if tool.name == "get_events")
    pattern = get_events.output_schema["$defs"]["EventDetail"]["properties"]["start_time"]
    assert re.fullmatch(pattern["anyOf"][0]["pattern"], "19:00:00")


def test_importing_the_server_leaves_logging_at_the_default_level():
    """`MCPServer` configures the root logger when it is built, so at INFO an import alone made
    `sync-graf` print httpx's request lines into its report."""
    assert mcp_server.mcp.settings.log_level == "WARNING"
    assert logging.getLogger().getEffectiveLevel() >= logging.WARNING


def test_the_server_reads_in_a_read_only_transaction(corpus_db):
    async def write(session: AsyncSession) -> None:
        await session.execute(text("UPDATE venues SET name = 'x'"))

    async def main() -> None:
        engine = create_async_engine(corpus_db)
        try:
            with patch.object(mcp_server, "get_sessionmaker", lambda: async_sessionmaker(engine)):
                await mcp_server._read(write)
        finally:
            await engine.dispose()

    with pytest.raises(DBAPIError, match="read-only transaction"):
        asyncio.run(main())


# --- cost ----------------------------------------------------------------------------------------


def test_costs_are_added_up_by_purpose_and_model(corpus_db):
    extract, discover = _query(corpus_db, q.llm_costs, timezone=TIMEZONE)

    assert (extract.purpose, extract.calls, extract.errors) == ("extract", 2, 1)
    assert (extract.input_tokens, extract.output_tokens) == (9100, 3000)
    assert extract.cost_usd == Decimal("0.024100")
    assert (discover.purpose, discover.calls, discover.cost_usd) == (
        "discover",
        1,
        Decimal("0.006"),
    )


def test_costs_since_a_day_and_for_a_purpose(corpus_db):
    def purposes(**kwargs: Any) -> list[str]:
        return [row.purpose for row in _query(corpus_db, q.llm_costs, **kwargs)]

    assert purposes(timezone=TIMEZONE, since=date(2026, 10, 8)) == ["extract"]
    assert purposes(timezone=TIMEZONE, purpose="discover") == ["discover"]
    # The day is the tenant's: discovery ran at 10:00 UTC on 7 October, which is already the 8th
    # in Kiritimati (UTC+14).
    assert purposes(timezone="Pacific/Kiritimati", since=date(2026, 10, 8)) == [
        "extract",
        "discover",
    ]
