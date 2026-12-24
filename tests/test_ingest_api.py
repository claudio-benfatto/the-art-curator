"""`POST /ingest/batches` (ADR 0004, P5 PR 49): one batch over HTTP, by a client listed in
INGEST_CLIENTS and no other. The example tenant's own load is `test_examples.py`'s.

The database is the core baseline alone, as a new tenant's is.
"""

import asyncio
import json
from collections.abc import Iterator

import httpx2
import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from art_curator.api.auth import Principal, key_hash, principal
from art_curator.api.main import app, get_pacer
from art_curator.contract import Batch
from art_curator.db.session import get_sessionmaker
from art_curator.ingest.load import load
from art_curator.llm.client import RequestPacer, db_recorder, get_llm_client
from tests.corpus import EMBEDDED_BY, vector
from tests.db import alembic_config, run_sql
from tests.llm_stub import StubLlm
from tests.tenants import HARBOUR_FILE
from tests.test_agent import NoDatabase, _clear_caches
from tests.test_api import raw
from tests.test_load import POLICY, _batch, _item

PIPELINE = {"Authorization": "Bearer pipeline-key"}  # listed as "crm", an ingest client
CHAT = {"Authorization": "Bearer chat-key"}  # listed as "chat", which is not one
COUNTS = "SELECT (SELECT count(*) FROM venues), (SELECT count(*) FROM items)"


@pytest.fixture
def api(monkeypatch) -> Iterator[None]:
    monkeypatch.setenv(
        "API_CLIENT_KEYS", f"crm:{key_hash('pipeline-key')},chat:{key_hash('chat-key')}"
    )
    monkeypatch.setenv("INGEST_CLIENTS", "crm")
    monkeypatch.setenv("EMBED_MODEL", "")
    _clear_caches()
    stub = StubLlm()
    app.dependency_overrides[get_llm_client] = lambda: stub.client
    app.dependency_overrides[get_pacer] = lambda: RequestPacer(1000)
    yield
    app.dependency_overrides.clear()
    _clear_caches()


@pytest.fixture(scope="module")
def core_db(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "core@head")
        yield url


@pytest.fixture
def db(api, core_db, monkeypatch) -> URL:
    run_sql(
        core_db, "TRUNCATE venues, items, occurrences, places, llm_calls RESTART IDENTITY CASCADE"
    )
    monkeypatch.setenv("DATABASE_URL", core_db.render_as_string(hide_password=False))
    _clear_caches()
    return core_db


def post(batch: dict | str, headers: dict[str, str] = PIPELINE, query: str = "") -> httpx2.Response:
    content = batch if isinstance(batch, str) else json.dumps(batch)
    return raw("POST", f"/ingest/batches{query}", content=content, headers=headers)


def _counts(url: URL) -> tuple[int, int]:
    [[counts]] = run_sql(url, COUNTS)
    return counts


# --- who may load --------------------------------------------------------------------------------


def test_a_chat_client_cannot_load(api):
    """Refused by its key, before the body is read: this one is not even JSON."""
    app.dependency_overrides[get_sessionmaker] = NoDatabase
    response = post("{not json", headers=CHAT)
    assert (response.status_code, response.json()) == (403, {"detail": "not_an_ingest_client"})


def test_without_ingest_clients_nobody_loads(api, monkeypatch):
    monkeypatch.setenv("INGEST_CLIENTS", "")
    _clear_caches()
    app.dependency_overrides[get_sessionmaker] = NoDatabase
    assert post(_batch()).status_code == 403


def test_a_person_loads_nothing_whatever_their_client(api):
    app.dependency_overrides[get_sessionmaker] = NoDatabase
    app.dependency_overrides[principal] = lambda: Principal("crm", user="someone")
    assert post(_batch()).status_code == 403


# --- what a load answers -------------------------------------------------------------------------


def test_a_batch_loads_and_a_second_load_changes_0_rows(db):
    first, second = post(_batch()), post(_batch())

    assert first.status_code == 200, first.text
    assert first.json()["rows_changed"] == 6  # a venue, a place, 2 items and their occurrences
    assert first.json()["dry_run"] is False
    assert first.json()["report"]["items_new"] == 2
    assert second.json()["rows_changed"] == 0
    assert second.json()["report"]["items_unchanged"] == 2
    assert _counts(db) == (1, 2)


def test_a_batch_already_loaded_from_a_file_is_unchanged_over_http(db):
    """`cli load` and the API read one batch as the same rows, prices and times included."""
    occurrence = {"external_id": "o1", "starts_on": "2027-01-10", "start_time": "18:30"}
    batch = _batch([_item("i1", price_min=12.50, price_max=20, occurrences=[occurrence])])

    async def from_a_file() -> None:
        engine = create_async_engine(db)
        try:
            async with AsyncSession(engine) as session:
                await load(session, Batch.model_validate_json(json.dumps(batch)), POLICY)
                await session.commit()
        finally:
            await engine.dispose()

    asyncio.run(from_a_file())
    assert post(batch).json()["rows_changed"] == 0


def test_a_dry_run_reports_and_writes_nothing(db):
    response = post(_batch(), query="?dry_run=true").json()
    assert (response["dry_run"], response["rows_changed"]) == (True, 6)
    assert _counts(db) == (0, 0)


def test_an_unresolved_reference_is_reported_and_the_rest_loads(db):
    response = post(_batch([_item("i1"), _item("i2", venue="v9")]))
    assert response.status_code == 200
    assert response.json()["report"]["errors"] == ["item i2: venue crm/v9 is not loaded"]
    assert _counts(db) == (1, 1)


@pytest.mark.parametrize(
    ("batch", "where"),
    [
        ("{not json", []),
        (_batch(contract_version=9), ["contract_version"]),
        (_batch([_item("i1", descripton="A private sentence.")]), ["items", 0, "descripton"]),
    ],
)
def test_a_batch_that_does_not_parse_says_where_and_writes_nothing(db, batch, where):
    response = post(batch)
    assert response.status_code == 422
    assert [problem["loc"] for problem in response.json()["detail"]] == [where]
    assert "A private sentence." not in response.text  # the tenant's text is not sent back
    assert _counts(db) == (0, 0)


def test_owner_text_loads_only_where_the_tenant_owns_its_texts(db, monkeypatch):
    batch = _batch([_item("i1", description="Ours.", description_origin="owner")])

    refused = post(batch)  # Catalunya's deployment, which takes none
    assert refused.status_code == 422
    assert "owner_descriptions is false" in refused.json()["detail"]
    assert _counts(db) == (0, 0)

    monkeypatch.setenv("TENANT_CONFIG", str(HARBOUR_FILE))
    _clear_caches()
    assert post(batch).status_code == 200
    assert run_sql(db, "SELECT description, description_origin FROM items") == [
        [("Ours.", "owner")]
    ]


# --- embedding what changed ----------------------------------------------------------------------


@pytest.fixture
def embedder(db, monkeypatch) -> StubLlm:
    """The app with EMBED_MODEL set and the model stubbed, recording to the database."""
    monkeypatch.setenv("EMBED_MODEL", f"bedrock-embed:{EMBEDDED_BY}")
    _clear_caches()
    stub = StubLlm(record=db_recorder(get_sessionmaker()))
    app.dependency_overrides[get_llm_client] = lambda: stub.client
    return stub


DESCRIBED = _batch([_item("i1", description="Our summary.", description_origin="generated")])
EMBEDDED = "SELECT embed_model FROM items"


def test_what_a_load_changed_is_embedded_once_after_it(embedder, db):
    embedder.embed_reply({"embeddings": [vector(1.0)]}, input_tokens=4)

    assert post(DESCRIBED, query="?dry_run=true").status_code == 200
    assert embedder.embed_requests == []
    assert post(DESCRIBED).status_code == 200
    assert post(DESCRIBED).status_code == 200  # nothing changed, so nothing is sent

    assert [r["texts"] for r in embedder.embed_requests] == [["Our summary.\nMedia: painting."]]
    assert run_sql(db, EMBEDDED) == [[(EMBEDDED_BY,)]]


def test_a_refused_embedding_call_does_not_fail_the_load(embedder, db):
    embedder.converse_stub.add_client_error(
        "invoke_model", service_error_code="ThrottlingException"
    )
    assert post(DESCRIBED).status_code == 200
    assert _counts(db) == (1, 1)
    assert run_sql(db, EMBEDDED) == [[(None,)]]  # the next load, or `cli embed`, embeds it
