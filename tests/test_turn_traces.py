"""Recording each turn's Langfuse trace, and deleting a forgotten user's (`obs/turn_traces.py`).

`/forget` end to end is in `test_api.py` and `test_agent.py`. Here: a trace is recorded before the
model is called; each is sent twice, a quarter of an hour apart, and then its row goes; only the
instance `LANGFUSE` names is asked; and a refusal or a broken database loses nothing.
"""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from art_curator.agent.loop import Conversation, Curator
from art_curator.agent.prompt import conversation_context
from art_curator.config import Settings
from art_curator.obs import telemetry, turn_traces
from art_curator.obs.turn_traces import (
    erase_forgotten,
    erase_forgotten_periodically,
    trace_recorder,
)
from tests.db import alembic_config, run_sql
from tests.langfuse_stub import LangfuseStub, exporting_to
from tests.llm_stub import ChatStub
from tests.tenants import CATALUNYA_CURATOR, TIMEZONE
from tests.test_agent import CHAT_SPEC, TODAY, FakeTools

SETTINGS = exporting_to(Settings(_env_file=None))
ROWS = "SELECT trace_id, submitted_at IS NOT NULL FROM turn_traces ORDER BY trace_id"
A_QUARTER_OF_AN_HOUR_PASSES = (
    "UPDATE turn_traces SET submitted_at = submitted_at - interval '15 minutes'"
)


@pytest.fixture(scope="module")
def migrated(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        yield url


@pytest.fixture
def db(migrated) -> URL:
    run_sql(migrated, "DELETE FROM turn_traces", "DELETE FROM users")
    return migrated


@pytest.fixture
def langfuse(monkeypatch) -> LangfuseStub:
    return LangfuseStub(monkeypatch)


def with_sessions(
    url: URL, main: Callable[[async_sessionmaker[AsyncSession]], Awaitable[Any]]
) -> Any:
    async def run() -> Any:
        engine = create_async_engine(url)
        try:
            return await main(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    return asyncio.run(run())


def erase(url: URL, settings: Settings = SETTINGS) -> None:
    with_sessions(url, lambda sessions: erase_forgotten(sessions, settings))


def forgotten(url: URL, *trace_ids: str, instance: str = "local") -> None:
    """Rows as deleting their user leaves them."""
    values = ", ".join(f"('{trace_id}', '{instance}')" for trace_id in trace_ids)
    run_sql(url, f"INSERT INTO turn_traces (trace_id, instance) VALUES {values}")


def test_a_trace_is_recorded_before_the_model_is_called():
    stub = ChatStub()
    stub.reply("Hola!")
    requests_sent = []

    async def record(trace_id: str) -> None:
        requests_sent.append((trace_id, len(stub.requests)))

    curator = Curator(
        stub.client,
        FakeTools(),
        model=CHAT_SPEC,
        effort="medium",
        record_trace=record,
        **CATALUNYA_CURATOR,
    )
    turn = asyncio.run(curator.turn(Conversation(conversation_context(TODAY, TIMEZONE)), "Hola"))

    assert requests_sent == [(turn.trace_id, 0)]


def test_a_trace_that_cannot_be_recorded_never_reaches_the_model(db):
    """A user forgotten as their turn begins: the row has nobody to point at."""
    stub = ChatStub()

    async def main(sessions: async_sessionmaker[AsyncSession]) -> None:
        record = trace_recorder(sessions, 10**9, SETTINGS)
        curator = Curator(
            stub.client,
            FakeTools(),
            model=CHAT_SPEC,
            effort="medium",
            record_trace=record,
            **CATALUNYA_CURATOR,
        )
        await curator.turn(Conversation(conversation_context(TODAY, TIMEZONE)), "Hola")

    with pytest.raises(IntegrityError):
        with_sessions(db, main)
    assert stub.requests == []


def test_a_trace_is_sent_twice_a_quarter_of_an_hour_apart_then_its_row_goes(db, langfuse):
    forgotten(db, "t1")

    erase(db)
    erase(db)  # too soon: nothing is due
    assert langfuse.sent == [["t1"]]
    assert run_sql(db, ROWS) == [[("t1", True)]]

    run_sql(db, A_QUARTER_OF_AN_HOUR_PASSES)
    erase(db)
    assert langfuse.sent == [["t1"], ["t1"]]
    assert run_sql(db, ROWS) == [[]]


def test_only_the_traces_of_forgotten_users_are_sent(db, langfuse):
    run_sql(
        db,
        "INSERT INTO users (client, external_id) VALUES ('test', 'kept'), ('test', 'gone')",
        "INSERT INTO turn_traces (trace_id, instance, user_id) "
        "SELECT external_id, 'local', id FROM users",
        "DELETE FROM users WHERE external_id = 'gone'",
    )

    erase(db)

    assert langfuse.sent == [["gone"]]


def test_the_other_instances_traces_wait_until_langfuse_names_it(db, langfuse):
    forgotten(db, "in-local")
    cloud = exporting_to(
        Settings(
            _env_file=None,
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
        ),
        "cloud",
    )
    forgotten(db, "in-cloud", instance="cloud")

    erase(db, cloud)
    assert langfuse.sent == [["in-cloud"]]
    erase(db)
    assert langfuse.sent == [["in-cloud"], ["in-local"]]


def test_off_sends_nothing_and_keeps_what_is_waiting(db, langfuse):
    forgotten(db, "t1")

    erase(db, Settings(_env_file=None, langfuse="off"))

    assert langfuse.attempts == 0 and run_sql(db, ROWS) == [[("t1", False)]]


def test_more_traces_than_one_request_takes_go_in_several(db, langfuse, monkeypatch):
    monkeypatch.setattr(turn_traces, "BATCH", 2)
    forgotten(db, "t1", "t2", "t3")

    erase(db)

    assert [len(batch) for batch in langfuse.sent] == [2, 1]
    assert sorted(sum(langfuse.sent, [])) == ["t1", "t2", "t3"]


@pytest.mark.parametrize(
    ("status", "reason"), [(403, "403, the project's API key may not delete traces"), (500, "500")]
)
def test_a_refused_deletion_is_still_waiting(db, langfuse, caplog, status, reason):
    forgotten(db, "t1")
    langfuse.status = status

    erase(db)

    assert langfuse.attempts == 1 and run_sql(db, ROWS) == [[("t1", False)]]
    assert f"will be sent again: {reason}" in caplog.text


def test_spans_waiting_in_this_process_are_exported_before_the_delete(db, langfuse, monkeypatch):
    forgotten(db, "t1")
    sent_at_flush = []
    provider = SimpleNamespace(force_flush=lambda: sent_at_flush.append(list(langfuse.sent)))
    monkeypatch.setattr(telemetry, "setup_telemetry", lambda: provider)

    erase(db)

    assert sent_at_flush == [[]] and langfuse.sent == [["t1"]]


def test_the_periodic_run_survives_a_failure(monkeypatch, caplog):
    runs = []

    async def fails_once(*_: Any) -> None:
        runs.append(len(runs))
        if len(runs) == 1:
            raise RuntimeError("no database")

    async def main() -> None:
        task = asyncio.create_task(erase_forgotten_periodically(None, SETTINGS))
        async with asyncio.timeout(5):
            while len(runs) < 2:
                await asyncio.sleep(0)
        task.cancel()

    monkeypatch.setattr(turn_traces, "erase_forgotten", fails_once)
    monkeypatch.setattr(turn_traces, "RETRY_EVERY", turn_traces.RETRY_EVERY * 0)
    asyncio.run(main())

    assert "could not delete forgotten traces" in caplog.text
