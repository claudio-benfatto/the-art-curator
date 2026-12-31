"""Database fixtures. Tests never touch the database DATABASE_URL names: they create throwaway
databases on the same server and drop them afterwards.

No reachable server → DB tests skip, so `uv run pytest` works without Compose. CI sets
REQUIRE_DB=1, which turns that skip into a failure — the schema must never go untested there.

Tests never export to Langfuse either, whatever the local `.env` says.
"""

import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
from alembic import command
from sqlalchemy.engine import URL, make_url

from art_curator.config import Settings
from tests.corpus import CORPUS, fill
from tests.db import alembic_config, run_sql
from tests.tenants import CATALUNYA_FILE

# Set, not deleted: with the variable gone, settings read `LANGFUSE` from the local `.env`, and
# the code under test sends its spans to that Langfuse. So no test may delete it either.
os.environ["LANGFUSE"] = "off"
# The copy in git, whatever the local `.env` labels: a label needs Langfuse, and no test reaches
# one. A test of the store hands it a label and a stub (`tests/langfuse_stub.py`).
os.environ["PROMPT_LABEL"] = ""
# Every test runs as the Catalunya deployment, whatever the local `.env` names. A test of another
# tenant passes its `Tenant` itself, or sets the variable for its own run.
os.environ["TENANT_CONFIG"] = str(CATALUNYA_FILE)


@pytest.fixture(scope="session")
def server_url() -> URL:
    url = make_url(Settings().database_url)
    try:
        run_sql(url, "SELECT 1")
    except Exception as exc:  # any connection failure means "no database here"
        if os.environ.get("REQUIRE_DB") == "1":
            pytest.fail(f"REQUIRE_DB=1 but the database is unreachable: {exc}")
        pytest.skip(f"database unreachable ({type(exc).__name__}); start it with Compose")
    return url


@pytest.fixture(scope="session")
def fresh_database(server_url: URL) -> Callable:
    """Context manager yielding the URL of a new, empty database, dropped on exit."""

    @contextmanager
    def _fresh() -> Iterator[URL]:
        name = f"art_curator_test_{uuid.uuid4().hex[:8]}"
        run_sql(server_url, f'CREATE DATABASE "{name}"', autocommit=True)
        try:
            yield server_url.set(database=name)
        finally:
            run_sql(server_url, f'DROP DATABASE "{name}" WITH (FORCE)', autocommit=True)

    return _fresh


@pytest.fixture(scope="session")
def migrated_db(fresh_database: Callable) -> Iterator[URL]:
    """A database at `alembic upgrade heads`, shared by read-only schema tests."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        yield url


@pytest.fixture(scope="session")
def corpus_db(fresh_database: Callable) -> Iterator[URL]:
    """A migrated database holding `tests/corpus.py`: the GRAF tables and the canonical rows the
    pipeline loads from them. Shared by read-only query tests."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        fill(url)
        yield url


@pytest.fixture
def writable_corpus_db(fresh_database: Callable) -> Iterator[URL]:
    """`corpus_db`, but the test's own: for a test that writes to it."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        fill(url)
        yield url


@pytest.fixture(scope="session")
def graf_corpus_db(fresh_database: Callable) -> Iterator[URL]:
    """The GRAF pipeline's tables of `tests/corpus.py` and nothing loaded from them yet: for the
    pipeline's own read-only tests."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        run_sql(url, *CORPUS)
        yield url


@pytest.fixture
def writable_graf_corpus_db(fresh_database: Callable) -> Iterator[URL]:
    """`graf_corpus_db`, but the test's own."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        run_sql(url, *CORPUS)
        yield url
