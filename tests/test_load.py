"""The loader (`ingest/load.py`, ADR 0004) on a real database: synthetic batches, written by us.

The database is the core baseline alone, as a new tenant's is: the loader needs no GRAF table.
"""

import asyncio
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from typer.testing import CliRunner

from art_curator import cli
from art_curator.config import get_settings
from art_curator.contract import CONTRACT_VERSION, Batch
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.ingest.load import (
    LONG_DESCRIPTION_WORDS,
    ContentPolicyError,
    LoadPolicy,
    LoadReport,
    load,
    report_lines,
)
from tests.db import alembic_config, run_sql
from tests.tenants import HARBOUR_FILE

POLICY = LoadPolicy(owner_descriptions=False, currency="EUR")
OWNER_POLICY = LoadPolicy(owner_descriptions=True, currency="EUR")


@pytest.fixture(scope="module")
def core_db(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "core@head")
        yield url


@pytest.fixture
def db(core_db) -> URL:
    run_sql(core_db, "TRUNCATE venues, items, occurrences, places RESTART IDENTITY CASCADE")
    return core_db


def _load(url: URL, batch: dict, policy: LoadPolicy = POLICY, *, commit: bool = True) -> LoadReport:
    async def main() -> LoadReport:
        engine = create_async_engine(url)
        try:
            async with AsyncSession(engine) as session:
                result = await load(session, Batch.model_validate(batch), policy)
                await (session.commit() if commit else session.rollback())
                return result
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _venue(external_id: str = "v1", **fields: Any) -> dict:
    return {
        "external_id": external_id,
        "name": "Sala Exemple",
        "city": "Barcelona",
        "latitude": 41.38,
        "longitude": 2.17,
        **fields,
    }


def _item(external_id: str = "i1", **fields: Any) -> dict:
    return {
        "external_id": external_id,
        "venue": "v1",
        "kind": "exhibition",
        "title": f"Prova {external_id}",
        "media": ["painting"],
        "occurrences": [{"external_id": "o1", "starts_on": "2027-01-10", "ends_on": "2027-03-01"}],
        **fields,
    }


def _batch(items: list[dict] | None = None, **fields: Any) -> dict:
    return {
        "contract_version": CONTRACT_VERSION,
        "source": "crm",
        "mode": "upsert",
        "venues": [_venue()],
        "items": [_item("i1"), _item("i2", kind="talk", parent="i1")] if items is None else items,
        "places": [
            {
                "external_id": "gracia",
                "name": "Gràcia",
                "kind": "district",
                "rank": 1,
                "latitude": 41.40,
                "longitude": 2.15,
            }
        ],
        **fields,
    }


def _rows(url: URL, sql: str) -> list[tuple]:
    return run_sql(url, sql)[0]


ITEMS = (
    "SELECT i.source, i.external_id, v.external_id, p.external_id, i.withdrawn_at IS NOT NULL "
    "FROM items i LEFT JOIN venues v ON v.id = i.venue_id "
    "LEFT JOIN items p ON p.id = i.parent_item_id ORDER BY i.source, i.external_id"
)


def test_a_batch_loads_into_the_canonical_tables(db):
    result = _load(db, _batch())

    assert (result.venues_new, result.places_new, result.items_new) == (1, 1, 2)
    assert result.occurrences_written == 2
    assert _rows(db, ITEMS) == [("crm", "i1", "v1", None, False), ("crm", "i2", "v1", "i1", False)]
    [(point,)] = _rows(db, "SELECT ST_AsText(geom) FROM venues")
    assert point == "POINT(2.17 41.38)"  # longitude first
    [occurrence] = _rows(
        db, "SELECT starts_on::text, ends_on::text, start_time FROM occurrences ORDER BY id LIMIT 1"
    )
    assert occurrence == ("2027-01-10", "2027-03-01", None)


def test_a_second_load_changes_0_rows(db):
    """The P5 done-when: the same batch again writes nothing, and says so."""
    _load(db, _batch())
    before = _rows(
        db, "SELECT id, updated_at FROM items UNION ALL SELECT id, updated_at FROM venues"
    )

    again = _load(db, _batch())

    assert again.rows_changed == 0
    assert (again.items_unchanged, again.items_new, again.items_changed) == (2, 0, 0)
    assert (
        _rows(db, "SELECT id, updated_at FROM items UNION ALL SELECT id, updated_at FROM venues")
        == before
    )
    assert "items: 0 new, 0 changed, 0 restored, 0 withdrawn, 2 unchanged" in report_lines(again)


def test_a_change_writes_that_row_and_keeps_occurrence_ids(db):
    """The model sees an item by its occurrence's id, so an edit must not renumber them."""
    _load(db, _batch())
    [(kept_id,)] = _rows(
        db,
        "SELECT o.id FROM occurrences o JOIN items i ON i.id = o.item_id "
        "WHERE i.external_id = 'i1'",
    )
    moved = _item(
        "i1",
        occurrences=[
            {"external_id": "o1", "starts_on": "2027-01-12", "ends_on": "2027-03-01"},
            {"external_id": "o2", "starts_on": "2027-04-01"},
        ],
    )

    result = _load(
        db,
        _batch(
            [moved, _item("i2", kind="talk", parent="i1")],
            venues=[_venue(name="Sala Exemple Nova")],
        ),
    )

    assert (result.items_changed, result.items_unchanged, result.venues_changed) == (1, 1, 1)
    assert (result.occurrences_written, result.occurrences_deleted) == (2, 0)
    [o1, o2] = _rows(
        db,
        "SELECT o.id, o.external_id, o.starts_on::text FROM occurrences o "
        "JOIN items i ON i.id = o.item_id WHERE i.external_id = 'i1' ORDER BY o.id",
    )
    assert o1 == (kept_id, "o1", "2027-01-12")  # moved, under the same id
    assert o2[1:] == ("o2", "2027-04-01") and o2[0] > kept_id

    dropped = _load(
        db,
        _batch(
            [
                _item("i1", occurrences=[{"external_id": "o2", "starts_on": "2027-04-01"}]),
                _item("i2", kind="talk", parent="i1"),
            ]
        ),
    )
    assert (dropped.occurrences_written, dropped.occurrences_deleted) == (0, 1)


def test_an_occurrence_without_a_start_loads_and_a_reload_changes_nothing(db):
    """`core_0002`: a run whose start may have passed keeps its missing day."""
    batch = _batch([_item("i1", occurrences=[{"external_id": "o1", "ends_on": "2027-02-01"}])])
    _load(db, batch)

    again = _load(db, batch)

    assert again.rows_changed == 0
    assert _rows(db, "SELECT starts_on, ends_on::text FROM occurrences") == [(None, "2027-02-01")]


def test_the_database_refuses_an_occurrence_with_no_day(db):
    """The CHECK behind the contract, for a write that does not come through it."""
    _load(db, _batch())
    with pytest.raises(Exception, match="ck_occurrences_a_day"):
        run_sql(db, "UPDATE occurrences SET starts_on = NULL, ends_on = NULL")


def test_a_snapshot_withdraws_only_its_own_sources_missing_items(db):
    _load(db, _batch())
    _load(
        db,
        _batch(
            source="tickets",
            venues=[],
            places=[],
            items=[_item("t1", venue={"source": "crm", "external_id": "v1"})],
        ),
    )

    result = _load(db, _batch([_item("i1")], mode="snapshot"))

    assert result.items_withdrawn == 1
    assert _rows(db, ITEMS) == [
        ("crm", "i1", "v1", None, False),
        ("crm", "i2", "v1", "i1", True),  # withdrawn, not deleted: it keeps its rows
        ("tickets", "t1", "v1", None, False),  # another source's: untouched
    ]

    back = _load(db, _batch(mode="snapshot"))
    assert (back.items_restored, back.items_withdrawn, back.items_changed) == (1, 0, 0)
    assert [row[4] for row in _rows(db, ITEMS)] == [False, False, False]


def test_an_upsert_withdraws_nothing(db):
    _load(db, _batch())
    result = _load(db, _batch([_item("i3")]))
    assert result.items_withdrawn == 0
    assert [row[4] for row in _rows(db, ITEMS)] == [False, False, False]


def test_a_cross_source_venue_resolves_and_a_dangling_one_is_reported(db):
    _load(db, _batch())
    tickets = _batch(
        source="tickets",
        venues=[],
        places=[],
        items=[
            _item("t1", venue={"source": "crm", "external_id": "v1"}),
            _item("t2", venue={"source": "crm", "external_id": "v9"}),
            _item("t3", venue="v1"),  # the batch's own source has no v1
            _item("t4", venue=None, kind="talk", parent="t2"),  # its parent was left out
        ],
    )

    result = _load(db, tickets)

    assert result.items_new == 1
    assert result.errors == (
        "item t2: venue crm/v9 is not loaded",
        "item t3: venue tickets/v1 is not loaded",
        "item t4: parent t2 is not loaded",
    )
    assert ("tickets", "t1", "v1", None, False) in _rows(db, ITEMS)
    assert "NOT LOADED: item t2: venue crm/v9 is not loaded" in report_lines(result)


def test_owner_text_is_refused_when_the_deployment_takes_none(db):
    """ADR 0005: the loader is the second line of defence behind the pipeline. Nothing of the
    batch is written, not even its venues."""
    owned = _batch(
        [_item("i1", description="Our own words about our show.", description_origin="owner")]
    )

    with pytest.raises(ContentPolicyError, match="owner_descriptions is false"):
        _load(db, owned)
    assert _rows(db, "SELECT count(*) FROM venues") == [(0,)]

    _load(db, owned, OWNER_POLICY)
    assert _rows(db, "SELECT description, description_origin FROM items") == [
        ("Our own words about our show.", "owner")
    ]


def test_a_generated_description_needs_no_permission(db):
    summary = _item("i1", description="A summary we wrote.", description_origin="generated")
    assert _load(db, _batch([summary])).items_new == 1


def test_a_long_owner_description_is_loaded_and_reported(db):
    long = " ".join(["paraula"] * (LONG_DESCRIPTION_WORDS + 1))
    result = _load(
        db, _batch([_item("i1", description=long, description_origin="owner")]), OWNER_POLICY
    )
    assert (result.items_new, result.long_descriptions) == (1, ("i1",))


def test_unknown_vocabulary_is_loaded_as_other_and_reported(db):
    result = _load(
        db,
        _batch(
            [_item("i1", kind="lecture", category="Conferència", media=["oil", "painting", "oil"])]
        ),
    )

    assert result.unknown_vocabulary == {"kind": {"lecture": 1}, "media": {"oil": 2}}
    assert _rows(db, "SELECT kind, category, media FROM items") == [
        ("other", "Conferència", ["other", "painting"])
    ]
    assert "media outside the vocabulary, loaded as other: oil (2)" in report_lines(result)


def test_a_price_without_a_currency_is_in_the_deployments(db):
    _load(
        db,
        _batch(
            [
                _item("i1", price_min="5"),
                _item("i2", price_min="7", currency="GBP"),
                _item("i3", is_free=True),
            ]
        ),
    )
    assert _rows(db, "SELECT external_id, currency FROM items ORDER BY external_id") == [
        ("i1", "EUR"),
        ("i2", "GBP"),
        ("i3", None),
    ]


def test_what_is_worth_a_look_is_reported(db):
    result = _load(
        db,
        _batch(
            [_item("i1"), _item("i2", occurrences=[])],
            venues=[_venue(), _venue("v2", latitude=None, longitude=None)],
        ),
    )
    assert (result.venues_without_point, result.items_without_occurrences) == (("v2",), ("i2",))


def test_a_rolled_back_load_writes_nothing(db):
    result = _load(db, _batch(), commit=False)
    assert result.items_new == 2  # counted from the real statements
    assert _rows(db, "SELECT count(*) FROM items") == [(0,)]


# --- cli load ------------------------------------------------------------------------------------


def test_a_load_waits_for_the_one_before_it_to_end(db):
    """The API can be sent two batches at once. These two share no row, so only `LOAD_LOCK` can
    hold the second back until the first's transaction ends."""

    async def main() -> LoadReport:
        engine = create_async_engine(db)
        try:
            async with AsyncSession(engine) as first, AsyncSession(engine) as second:
                await load(first, Batch.model_validate(_batch()), POLICY)
                other = Batch.model_validate(_batch(source="ticketing"))
                waiting = asyncio.create_task(load(second, other, POLICY))
                done, _ = await asyncio.wait([waiting], timeout=0.3)
                assert not done
                await first.commit()
                return await asyncio.wait_for(waiting, timeout=5)
        finally:
            await engine.dispose()

    assert asyncio.run(main()).items_new == 2


@pytest.fixture
def run(db, monkeypatch, tmp_path) -> Iterator[Callable[..., Any]]:
    """`run(batch, *args)` writes `batch` to a file and invokes `load` on it against `db`."""
    monkeypatch.setenv("DATABASE_URL", db.render_as_string(hide_password=False))
    _clear_caches()

    def _run(batch: dict | str, *args: str):
        path = Path(tmp_path) / "batch.json"
        path.write_text(batch if isinstance(batch, str) else json.dumps(batch))
        return CliRunner().invoke(cli.app, ["load", str(path), *args])

    yield _run
    _clear_caches()


def _clear_caches() -> None:
    for cached in (get_settings, get_engine, get_sessionmaker):
        cached.cache_clear()


def test_cli_load_writes_and_reports(run, db):
    result = run(_batch())

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:4] == [
        "Load batch.json",
        "  source crm (upsert)",
        "  venues: 1 new, 0 changed",
        "  places: 1 new, 0 changed",
    ]
    assert _rows(db, "SELECT count(*) FROM items") == [(2,)]


def test_cli_load_dry_run_writes_nothing(run, db):
    result = run(_batch(), "--dry-run")
    assert result.exit_code == 0, result.output
    assert result.output.startswith("Load batch.json (dry run, rolled back)\n")
    assert "items: 2 new" in result.output
    assert _rows(db, "SELECT count(*) FROM items") == [(0,)]


def test_cli_load_exits_1_after_committing_what_resolved(run, db):
    result = run(_batch([_item("i1"), _item("i2", venue="v9")]))
    assert result.exit_code == 1
    assert "NOT LOADED: item i2: venue crm/v9 is not loaded" in result.output
    assert _rows(db, "SELECT external_id FROM items") == [("i1",)]


@pytest.mark.parametrize("content", ["{not json", json.dumps(_batch(contract_version=9))])
def test_cli_load_refuses_a_batch_that_does_not_parse(run, db, content):
    result = run(content)
    assert result.exit_code == 1
    assert result.output.startswith("FAIL: ")
    assert "Nothing written." in result.output


def test_cli_load_refuses_owner_text_under_the_catalunya_tenant(run, db):
    """conftest's TENANT_CONFIG is Catalunya's, which takes no owner text."""
    result = run(_batch([_item("i1", description="Ours.", description_origin="owner")]))
    assert result.exit_code == 1
    assert "Nothing was loaded." in result.output
    assert _rows(db, "SELECT count(*) FROM venues") == [(0,)]


def test_cli_load_takes_owner_text_under_a_tenant_that_owns_its_texts(run, db, monkeypatch):
    monkeypatch.setenv("TENANT_CONFIG", str(HARBOUR_FILE))
    _clear_caches()
    result = run(_batch([_item("i1", description="Ours.", description_origin="owner")]))
    assert result.exit_code == 0, result.output
    assert _rows(db, "SELECT description, description_origin FROM items") == [("Ours.", "owner")]


def test_cli_load_refuses_to_guess_the_tenant(run, db, monkeypatch):
    monkeypatch.setenv("TENANT_CONFIG", "")
    _clear_caches()
    result = run(_batch())
    assert result.exit_code == 1
    assert result.output.startswith("FAIL: TENANT_CONFIG is not set")
    assert "Nothing written." in result.output
    assert _rows(db, "SELECT count(*) FROM venues") == [(0,)]
