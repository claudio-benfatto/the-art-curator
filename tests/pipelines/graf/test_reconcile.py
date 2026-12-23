"""`pipelines/graf/reconcile.sql`: the check that the canonical tables hold what the GRAF
pipeline's tables say they should (P5 PR 48).

It runs on `tests/corpus.py` after the pipeline's own load, where everything reconciles. Then each
kind of damage is done in a transaction that is rolled back, and the check that should see it does.
"""

import asyncio
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from art_curator.pipelines import graf

RECONCILE = (Path(graf.__file__).parent / "reconcile.sql").read_text(encoding="utf-8")


def _reconcile(url: URL, *damage: str) -> dict[str, dict]:
    """Each check's row by its name, after `damage`, which is rolled back."""

    async def main() -> dict[str, dict]:
        engine = create_async_engine(url)
        try:
            async with engine.connect() as connection:
                for statement in damage:
                    await connection.execute(text(statement))
                # A colon in the file is a cast or a character class, never a parameter.
                rows = await connection.execute(text(RECONCILE.replace(":", r"\:")))
                found = {row["check"]: dict(row) for row in rows.mappings()}
                await connection.rollback()
                return found
        finally:
            await engine.dispose()

    return asyncio.run(main())


def test_a_loaded_corpus_reconciles(corpus_db):
    checks = _reconcile(corpus_db)

    assert all(check["ok"] for check in checks.values()), checks
    counts = {name: (check["working"], check["canonical"]) for name, check in checks.items()}
    assert counts == {
        "places": (1, 1),
        "venues": (3, 3),
        "graf events": (3, 3),
        "graf occurrences": (3, 3),
        "venue-site shows": (7, 7),
        "venue-site occurrences": (6, 6),  # Taller has no date
        "owner descriptions": (0, 0),
        "other sources": (0, 0),
        # Prova U and Assaig U, GRAF's listings of the extracted Prova U: neither is loaded.
        "twins listed twice": (2, 0),
    }


def test_nothing_loaded_is_missing_and_not_ok(graf_corpus_db):
    checks = _reconcile(graf_corpus_db)

    assert checks["venue-site shows"]["missing"] == 7
    # With no extracted show listed there is no twin, so all five live occurrences are missing.
    assert checks["graf occurrences"]["missing"] == 5
    assert not checks["graf occurrences"]["ok"]


# GRAF's Prova U, a twin, loaded all the same.
LIST_THE_TWIN = (
    "INSERT INTO items (source, external_id, venue_id, kind, title, content_hash) "
    "SELECT 'graf', '9001', id, 'exhibition', 'Prova U', 'h' FROM venues WHERE external_id = '101'",
    "INSERT INTO occurrences (item_id, external_id, starts_on, ends_on) "
    "SELECT id, '1', '2026-09-12', '2026-11-01' FROM items WHERE external_id = '9001'",
)


@pytest.mark.parametrize(
    ("damage", "check", "column"),
    [
        (("DELETE FROM places",), "places", "missing"),
        (("UPDATE venues SET geom = NULL",), "venues", "different"),
        (
            ("UPDATE items SET withdrawn_at = now() WHERE external_id = '9004'",),
            "graf events",
            "missing",
        ),
        (
            ("UPDATE occurrences SET ends_on = NULL WHERE external_id = '4'",),
            "graf occurrences",
            "different",
        ),
        (
            ("UPDATE items SET description = 'Altered.' WHERE external_id = 'exhibition-1'",),
            "venue-site shows",
            "different",
        ),
        (
            ("UPDATE items SET parent_item_id = NULL WHERE external_id = 'event-2'",),
            "venue-site shows",
            "different",
        ),
        (
            (
                "DELETE FROM occurrences WHERE item_id = "
                "(SELECT id FROM items WHERE external_id = 'exhibition-4')",
            ),
            "venue-site occurrences",
            "missing",
        ),
        (
            ("UPDATE items SET description_origin = 'owner' WHERE external_id = 'exhibition-1'",),
            "owner descriptions",
            "unexpected",
        ),
        (
            ("INSERT INTO venues (source, external_id, name) VALUES ('crm', '1', 'Altra')",),
            "other sources",
            "unexpected",
        ),
        (LIST_THE_TWIN, "twins listed twice", "unexpected"),
    ],
)
def test_each_check_sees_its_own_damage(corpus_db, damage, check, column):
    found = _reconcile(corpus_db, *damage)[check]

    assert found[column] >= 1, found
    assert not found["ok"]
    assert found["examples"]


def test_a_withdrawn_owner_description_still_counts(corpus_db):
    """It is stored, whether or not search lists it."""
    found = _reconcile(
        corpus_db,
        "UPDATE items SET description_origin = 'owner', withdrawn_at = now() "
        "WHERE external_id = 'exhibition-1'",
    )

    assert not found["owner descriptions"]["ok"]
