"""The example tenant (`examples/`, P5 PR 49), which README's "A new tenant" starts from: its files
are valid, its batch loads over HTTP into a database with no GRAF table, a second load changes
nothing, and every scenario asks for something the batch can answer on the day it is written for.
Everything in it is invented (ADR 0005). No model is called: a scored run is `eval-curation`'s."""

import asyncio
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from art_curator.agent.prompt import system_prompt
from art_curator.api.auth import key_hash
from art_curator.contract import ITEM_KINDS, MEDIA, Batch
from art_curator.eval import curation, curation_runner
from art_curator.ingest.load import LONG_DESCRIPTION_WORDS
from art_curator.queries import events as q
from art_curator.tenant import load_tenant
from tests.db import alembic_config, run_sql
from tests.test_agent import _clear_caches
from tests.test_api import raw
from tests.test_tenant import CATALUNYA_WORDS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TENANT = load_tenant(EXAMPLES / "tenant.yaml")
BATCH = (EXAMPLES / "batch.json").read_text("utf-8")
SCENARIOS = curation.load_scenarios((EXAMPLES / "curation.yaml").read_text("utf-8")).scenarios
TODAY = date(2027, 1, 13)  # the day examples/curation.yaml says to run as
KEY = {"Authorization": "Bearer pipeline-key"}


def test_the_tenant_renders_its_own_curator_and_owns_its_texts():
    prompt = system_prompt(TENANT)
    assert prompt.startswith("You are The Quillhaven Guide, a guide to the Quillhaven Arts Trust")
    assert not [word for word in CATALUNYA_WORDS if word in prompt]
    assert TENANT.owner_descriptions is True


def test_the_batch_shows_what_the_contract_takes():
    """An example to copy: every value in the vocabulary, and each optional thing used once."""
    batch = Batch.model_validate_json(BATCH)
    assert batch.mode == "snapshot"
    assert {i.kind for i in batch.items} <= set(ITEM_KINDS)
    assert {m for i in batch.items for m in i.media} <= set(MEDIA)
    described = [i for i in batch.items if i.description]
    assert {i.description_origin for i in described} == {"owner"}
    assert len(described) < len(batch.items)  # a description is optional
    assert all(len(i.description.split()) <= LONG_DESCRIPTION_WORDS for i in described)
    assert any(i.parent for i in batch.items) and any(i.is_online for i in batch.items)
    # Invented, and reaching nobody: `.example` is reserved (RFC 2606).
    urls = [i.url for i in batch.items] + [v.website_url for v in batch.venues]
    assert all(url.startswith("https://quillhaven-arts.example/") for url in urls)


@pytest.fixture(scope="module")
def loaded(fresh_database) -> Iterator[tuple[URL, list[dict]]]:
    """A new tenant's database after the example batch was sent twice, and the two answers."""
    with fresh_database() as url, pytest.MonkeyPatch.context() as env:
        command.upgrade(alembic_config(url), "core@head")
        env.setenv("DATABASE_URL", url.render_as_string(hide_password=False))
        env.setenv("TENANT_CONFIG", str(EXAMPLES / "tenant.yaml"))
        env.setenv("API_CLIENT_KEYS", f"crm:{key_hash('pipeline-key')}")
        env.setenv("INGEST_CLIENTS", "crm")
        env.setenv("EMBED_MODEL", "")
        _clear_caches()
        sent = [raw("POST", "/ingest/batches", content=BATCH, headers=KEY) for _ in range(2)]
        assert [r.status_code for r in sent] == [200, 200], sent[0].text
        yield url, [r.json() for r in sent]
    _clear_caches()


def test_the_batch_loads_over_http_and_a_second_load_changes_0_rows(loaded):
    url, (first, second) = loaded
    report = first["report"]
    assert report["items_new"] == len(json.loads(BATCH)["items"])
    for worth_a_look in (
        "errors", "venues_without_point", "items_without_occurrences", "long_descriptions",
        "unknown_vocabulary",
    ):  # fmt: skip
        assert not report[worth_a_look], worth_a_look
    assert second["rows_changed"] == 0
    schemas = "SELECT 1 FROM information_schema.schemata WHERE schema_name = 'graf'"
    assert run_sql(url, schemas) == [[]]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
def test_every_scenario_has_an_answer_on_its_day(loaded, scenario):
    """Its places resolve, and something on record meets every constraint of each turn at once."""

    async def main() -> list[set[str]]:
        engine = create_async_engine(loaded[0])
        try:
            async with async_sessionmaker(engine)() as session:
                places = curation.scenario_places([scenario])
                assert await curation_runner.unresolved_places(session, places) == []
                return [
                    set.intersection(
                        *[
                            {
                                row.title
                                for row in (await q.search_events(session, **c.arguments)).events
                                if c.meets(row.end)
                            }
                            for c in constraints.checks()
                        ]
                    )
                    for constraints in scenario.constraints(TODAY)
                ]
        finally:
            await engine.dispose()

    assert all(asyncio.run(main())), scenario.id
