"""`pipelines/graf/batch.py` and `pipeline graf load`: the canonical rows the GRAF pipeline builds
from its tables, and their load.

The corpus is `tests/corpus.py`, the one `test_queries.py` searches. The GRAF batch is checked
against what `search_events` lists from those tables today, so the live window and the twin rule,
moved out of `queries/`, keep meaning what they meant. That no batch carries page text is
`test_no_verbatim.py`'s.
"""

import asyncio
from collections.abc import Callable, Iterator
from datetime import date, time
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from typer.testing import CliRunner

from art_curator import cli
from art_curator.config import get_settings
from art_curator.contract import Item, VenueRef
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.pipelines.graf import batch
from art_curator.pipelines.graf import cli as pipeline_cli
from art_curator.queries import events as q
from tests.db import run_sql


def _build(url: URL) -> batch.Batches:
    async def main() -> batch.Batches:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                return await batch.build(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _search(url: URL, **kwargs: Any) -> q.SearchResult:
    async def main() -> q.SearchResult:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                return await q.search_events(session, **kwargs)
        finally:
            await engine.dispose()

    return asyncio.run(main())


@pytest.fixture(scope="module")
def built(corpus_db) -> batch.Batches:
    return _build(corpus_db)


def _items(b) -> dict[str, Item]:
    return {item.external_id: item for item in b.items}


# --- GRAF: the live window and the twin rule -----------------------------------------------------


def test_the_graf_batch_carries_what_search_lists_today(corpus_db, built):
    """Every GRAF occurrence `search_events` lists over any dates, and no other."""
    listed = _search(
        corpus_db, date_from=date(2020, 1, 1), date_to=date(2030, 12, 31), limit=100
    ).events
    searched_ids = [int(row.id.removeprefix("g:")) for row in listed if row.id.startswith("g:")]
    [rows] = run_sql(
        corpus_db,
        "SELECT source_occurrence_id FROM graf.event_occurrences "
        f"WHERE id IN ({', '.join(map(str, searched_ids))})",
    )
    carried = {o.external_id for item in built.graf.items for o in item.occurrences}

    assert carried == {str(occurrence_id) for (occurrence_id,) in rows}


def test_the_window_and_the_twins_leave_out_what_they_left_out_before(built):
    """Fira, Nit Oberta and Arxiu are carried. Prova U and Assaig U are twins of the extracted
    Prova U; Retirat left the window, and Nit Oberta's earlier occurrence was superseded. GRAF's
    Arxiu is no twin of the extracted one: their dates do not overlap."""
    items = _items(built.graf)

    assert set(items) == {"9002", "9004", "9006"}
    assert [o.external_id for o in items["9004"].occurrences] == ["4"]
    assert built.twins == 2
    assert built.graf.mode == "snapshot"


def test_a_graf_event_maps_onto_the_contract(built):
    items = _items(built.graf)
    fira, nit = items["9002"], items["9004"]

    assert (fira.venue, fira.kind, fira.category, fira.is_free) == (None, "other", None, False)
    assert fira.price_min == Decimal("12.50")
    # No end: it lasts its day, as it did in search.
    [day] = fira.occurrences
    assert (day.starts_on, day.ends_on) == (date(2026, 10, 1), date(2026, 10, 1))

    assert (nit.venue, nit.kind, nit.url) == ("103", "opening", "https://annex-exemple.test/nit")
    [evening] = nit.occurrences
    # 18:00 UTC in November is 19:00 in Barcelona.
    assert (evening.starts_on, evening.ends_on, evening.start_time) == (
        date(2026, 11, 7),
        date(2026, 11, 7),
        time(19, 0),
    )
    assert (nit.at_venue, nit.is_online, nit.description) == (True, False, None)


@pytest.mark.parametrize(
    ("candidates", "chosen"),
    [
        (("https://e.test/en", "https://e.test/es", None), "https://e.test/en"),
        (("www.e.test/en", None, "http://e.test/ca"), "http://e.test/ca"),
        ((None, "mailto:sala@e.test", None), None),
    ],
)
def test_an_event_page_that_is_no_web_address_is_passed_over(candidates, chosen):
    assert batch._web_url(*candidates) == chosen


def test_every_graf_venue_is_carried_with_its_facts(built):
    venues = {venue.external_id: venue for venue in built.graf.venues}

    assert set(venues) == {"101", "102", "103"}
    gallery = venues["101"]
    assert (gallery.name, gallery.city, gallery.website_url) == (
        "Galeria Exemple",
        "Barcelona",
        "https://galeria-exemple.test/",
    )
    assert (gallery.latitude, gallery.longitude) == pytest.approx((41.38, 2.17))
    assert gallery.attributes == {"profile_id": 501}
    assert venues["102"].latitude is None and venues["102"].attributes == {}


# --- venue sites: what extraction found ----------------------------------------------------------


def test_extracted_shows_hang_off_grafs_venues(built):
    items = _items(built.venue_sites)

    assert set(items) == {f"exhibition-{n}" for n in (1, 2, 3, 4)} | {
        f"event-{n}" for n in (1, 2, 3)
    }
    assert {item.venue for item in items.values()} == {VenueRef(source="graf", external_id="101")}
    assert built.venue_sites.mode == "snapshot" and not built.venue_sites.venues


def test_our_summary_is_the_description_and_nothing_else_is(built):
    items = _items(built.venue_sites)

    assert items["exhibition-1"].description == "Drawings on paper, made for this show."
    assert items["exhibition-1"].description_origin == "generated"
    assert items["exhibition-2"].description is None
    assert items["exhibition-2"].description_origin is None


def test_a_missing_date_is_carried_as_missing(built):
    """Col·lecció has no end, so it may still be on; Taller has no date at all, so it has no
    occurrence; Visita starts at 19:00 and belongs to Prova U."""
    items = _items(built.venue_sites)

    [run] = items["exhibition-3"].occurrences
    assert (run.starts_on, run.ends_on) == (date(2026, 1, 1), None)
    assert items["event-3"].occurrences == []
    [visit] = items["event-2"].occurrences
    assert (visit.starts_on, visit.ends_on, visit.start_time) == (
        date(2026, 11, 5),
        None,
        time(19, 0),
    )
    assert items["event-2"].parent == "exhibition-1"
    assert items["exhibition-4"].at_venue is False


def test_places_carry_their_rank(built):
    [poblenou] = built.places.places

    assert (poblenou.external_id, poblenou.kind, poblenou.rank) == ("barri:68", "barri", 0)
    assert poblenou.aliases == ["Poblenou"] and poblenou.within == "Sant Martí"
    assert built.places.mode == "upsert"


def test_the_batches_load_in_an_order_every_reference_resolves_in(built):
    assert [b.source for b in built.in_load_order()] == ["open-data", "graf", "venue-sites"]


# --- pipeline graf load --------------------------------------------------------------------------


@pytest.fixture
def run(writable_corpus_db, monkeypatch) -> Iterator[Callable[..., Any]]:
    """`run(*args)` invokes `pipeline graf load` through the core CLI, against the corpus. The
    model client is refused: a load calls no model."""
    monkeypatch.setenv("DATABASE_URL", writable_corpus_db.render_as_string(hide_password=False))
    monkeypatch.setattr(pipeline_cli, "get_llm_client", _no_model)
    _clear_caches()

    def _run(*args: str):
        return CliRunner().invoke(cli.app, ["pipeline", "graf", "load", *args])

    yield _run
    _clear_caches()


def _no_model():
    raise AssertionError("pipeline graf load called a model")


def _clear_caches() -> None:
    for cached in (get_settings, get_engine, get_sessionmaker):
        cached.cache_clear()


CANONICAL = (
    "SELECT (SELECT count(*) FROM venues), (SELECT count(*) FROM items), "
    "(SELECT count(*) FROM items WHERE withdrawn_at IS NOT NULL), "
    "(SELECT count(*) FROM occurrences), (SELECT count(*) FROM places), "
    "(SELECT max(updated_at) FROM items), (SELECT count(*) FROM llm_calls)"
)


def test_load_fills_the_canonical_tables_and_a_second_run_changes_nothing(run, writable_corpus_db):
    first = run()
    assert first.exit_code == 0, first.output
    assert "twins       2 GRAF occurrences left out" in first.output
    assert "items: 3 new, 0 changed, 0 restored, 0 withdrawn, 0 unchanged" in first.output
    assert "items: 7 new, 0 changed, 0 restored, 0 withdrawn, 0 unchanged" in first.output
    [[after_first]] = run_sql(writable_corpus_db, CANONICAL)
    # 3 venues; 3 GRAF items and 7 extracted; 3 + 6 occurrences (Taller has none); one place.
    assert after_first[:5] == (3, 10, 0, 9, 1)

    second = run()
    assert second.exit_code == 0, second.output
    # Venues, places and items, in each of the three batches.
    assert second.output.count("0 new, 0 changed") == 9
    assert second.output.count("0 restored, 0 withdrawn") == 3
    assert second.output.count("occurrences: 0 written, 0 deleted") == 3
    [[after_second]] = run_sql(writable_corpus_db, CANONICAL)
    assert after_second == after_first  # no row, no timestamp, no model call


def test_an_event_that_leaves_the_window_is_withdrawn(run, writable_corpus_db):
    run()
    # A later sync that no longer saw Nit Oberta.
    run_sql(
        writable_corpus_db,
        "UPDATE graf.event_snapshots SET last_seen_at = '2026-10-31 03:00+00' WHERE id <> 4",
        "UPDATE graf.event_occurrences SET last_seen_at = '2026-10-31 03:00+00' "
        "WHERE event_id <> 4 AND last_seen_at = '2026-10-30 03:00+00'",
    )

    result = run()

    assert result.exit_code == 0, result.output
    assert "items: 0 new, 0 changed, 0 restored, 1 withdrawn, 2 unchanged" in result.output
    [[withdrawn]] = run_sql(
        writable_corpus_db,
        "SELECT external_id FROM items WHERE withdrawn_at IS NOT NULL",
    )
    assert withdrawn == ("9004",)


def test_a_dry_run_writes_nothing(run, writable_corpus_db):
    result = run("--dry-run")

    assert result.exit_code == 0, result.output
    assert "(dry run, rolled back)" in result.output
    [[counts]] = run_sql(writable_corpus_db, CANONICAL)
    assert counts[:5] == (0, 0, 0, 0, 0)


def test_an_empty_pipeline_has_nothing_to_load(run, writable_corpus_db):
    run_sql(
        writable_corpus_db,
        "TRUNCATE graf.places, graf.exhibitions, graf.art_events, graf.event_occurrences, "
        "graf.event_snapshots CASCADE",
    )

    result = run()

    assert result.exit_code == 1
    assert "hold nothing to load" in result.output
