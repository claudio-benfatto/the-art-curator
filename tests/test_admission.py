"""Admission on the database (`agent/admission.py`, ADR 0003 step 3), and the commands that manage
it. One code admits one person, whatever arrives at once; someone already in uses none up; a code
that is unknown, used or expired is refused; and a revoked person is refused but can be forgotten.

Over HTTP, with no database: `test_api.py`.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable, Iterator
from datetime import timedelta
from typing import Any

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from typer.testing import CliRunner, Result

from art_curator import cli
from art_curator.agent import admission
from art_curator.agent.store import ConversationStore
from art_curator.clients.api import CuratorApi, NotAdmitted
from tests.db import alembic_config, run_sql
from tests.tenants import TIMEZONE
from tests.test_agent import TODAY, USER_ROWS, _clear_caches, rows_of, text
from tests.test_api import api, over_http  # noqa: F401  (`api` is a fixture)

WEEK = timedelta(days=7)
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
def url(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        yield url


def on_database[T](url: URL, main: Callable[[Sessions], Awaitable[T]]) -> T:
    async def run() -> T:
        engine = create_async_engine(url)
        try:
            return await main(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    return asyncio.run(run())


async def invite(sessions: Sessions, expires_in: timedelta = WEEK) -> str:
    async with sessions() as session, session.begin():
        return await admission.create_invite(session, expires_in, note=None)


def users(url: URL) -> list[tuple]:
    return run_sql(
        url, "SELECT external_id, revoked_at IS NOT NULL FROM users ORDER BY external_id"
    )[0]


def used_invites(url: URL) -> list[tuple]:
    """Who used each invite, in the order they were made; None for an unused one."""
    return run_sql(
        url,
        "SELECT u.external_id FROM invites i LEFT JOIN users u ON u.id = i.user_id ORDER BY i.id",
    )[0]


def test_one_code_redeemed_by_many_at_once_admits_one(url):
    async def main(sessions: Sessions) -> list[bool]:
        code = await invite(sessions)
        store = ConversationStore(sessions, timezone=TIMEZONE)
        people = [f"person-{i}" for i in range(8)]
        return await asyncio.gather(*(store.redeem("test", person, code) for person in people))

    admitted = on_database(url, main)

    assert sorted(admitted) == [False] * 7 + [True]
    winner = f"person-{admitted.index(True)}"
    assert users(url) == [(winner, False)] and used_invites(url) == [(winner,)]


def test_the_same_link_opened_twice_at_once_admits_its_person_both_times(url):
    async def main(sessions: Sessions) -> list[bool]:
        code = await invite(sessions)
        store = ConversationStore(sessions, timezone=TIMEZONE)
        return await asyncio.gather(*(store.redeem("test", "eager", code) for _ in range(8)))

    assert on_database(url, main) == [True] * 8  # not refused by their own first tap
    assert users(url) == [("eager", False)]


def test_one_person_with_two_codes_at_once_uses_one(url):
    async def main(sessions: Sessions) -> list[bool]:
        codes = [await invite(sessions) for _ in range(6)]
        store = ConversationStore(sessions, timezone=TIMEZONE)
        return await asyncio.gather(*(store.redeem("test", "greedy", code) for code in codes))

    assert on_database(url, main) == [True] * 6
    assert sorted(used_invites(url), key=str) == [("greedy",)] + [(None,)] * 5


def test_unknown_used_and_expired_codes_admit_nobody(url):
    async def main(sessions: Sessions) -> list[bool]:
        store = ConversationStore(sessions, timezone=TIMEZONE)
        used = await invite(sessions)
        assert await store.redeem("test", "first", used)
        expired = await invite(sessions, timedelta(seconds=-1))
        return [await store.redeem("test", "late", code) for code in ("", "no-such", used, expired)]

    assert on_database(url, main) == [False] * 4
    assert users(url) == [("first", False)]


def test_someone_already_admitted_leaves_the_code_for_another(url):
    async def main(sessions: Sessions) -> None:
        store = ConversationStore(sessions, timezone=TIMEZONE)
        assert await store.redeem("test", "in", await invite(sessions))
        second = await invite(sessions)
        assert await store.redeem("test", "in", second)
        assert await store.redeem("test", "in", "no-such")  # in, whatever the code
        assert await store.redeem("test", "friend", second)

    on_database(url, main)
    assert used_invites(url) == [("in",), ("friend",)]


def test_a_code_admits_under_the_client_that_redeems_it_only(url):
    async def main(sessions: Sessions) -> list[int | None]:
        store = ConversationStore(sessions, timezone=TIMEZONE)
        assert await store.redeem("one", "same-id", await invite(sessions))
        return [await store.find_admitted(client, "same-id") for client in ("one", "two")]

    [one, two] = on_database(url, main)
    assert one is not None and two is None


def test_a_revoked_person_is_out_until_a_new_code(url):
    async def main(sessions: Sessions) -> None:
        store = ConversationStore(sessions, timezone=TIMEZONE)
        code = await invite(sessions)
        assert await store.redeem("test", "back", code)
        before = await store.find_admitted("test", "back")
        async with sessions() as session, session.begin():
            assert await admission.revoke(session, "test", "back")
            assert await admission.revoke(session, "test", "back")  # twice is once
            assert not await admission.revoke(session, "test", "nobody")
        assert await store.find_admitted("test", "back") is None
        assert not await store.redeem("test", "back", "")
        assert not await store.redeem("test", "back", code)  # their own, used

        assert await store.redeem("test", "back", await invite(sessions))
        assert await store.find_admitted("test", "back") == before  # with all that was kept

    on_database(url, main)
    assert users(url) == [("back", False)]


def test_forgetting_takes_the_invite_and_leaves_its_code_dead(url):
    async def main(sessions: Sessions) -> bool:
        store = ConversationStore(sessions, timezone=TIMEZONE)
        code = await invite(sessions)
        assert await store.redeem("test", "gone", code)
        await store.forget(await store.find_user("test", "gone"))
        return await store.redeem("test", "gone", code)

    assert on_database(url, main) is False
    assert users(url) == [] and used_invites(url) == []


# --- the commands, and the API on the same database ----------------------------------------------


@pytest.fixture
def cli_run(url, monkeypatch) -> Iterator[Callable[..., Result]]:
    monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))

    def run(*args: str) -> Result:
        _clear_caches()  # each run is a new process, with its own engine
        return CliRunner().invoke(cli.app, list(args))

    yield run
    _clear_caches()


def test_an_invite_is_made_redeemed_revoked_and_forgotten(api, url, cli_run):  # noqa: F811
    """The life of one admission, as Claudio and a client would run it."""
    made = cli_run("invite", "create", "--expires", "12h", "--note", "A.")
    assert made.exit_code == 0, made.output
    code = made.stdout.splitlines()[-1].strip()
    # What a Telegram deep link takes: this alphabet, at most 64 characters.
    assert re.fullmatch(r"[A-Za-z0-9_-]{22}", code)
    [kept] = run_sql(url, "SELECT code_sha256, note, expires_at - created_at FROM invites")
    assert kept == [(admission.code_hash(code), "A.", timedelta(hours=12))]

    api.stream_reply(content=[text("Two picks.")])

    async def join(client: CuratorApi) -> None:
        with pytest.raises(NotAdmitted):
            _ = [e async for e in client.chat("guest", "Saturday?", today=TODAY)]
        await client.redeem_invite("guest", code)
        _ = [e async for e in client.chat("guest", "Saturday?", today=TODAY)]

    over_http(join)
    assert len(api.requests) == len(api.calls) == 1  # the refused message called no model
    [[(user_id,)]] = run_sql(url, "SELECT id FROM users WHERE external_id = 'guest'")

    revoked = cli_run("user", "revoke", "test", "guest")
    assert (revoked.exit_code, revoked.stdout) == (0, "test guest: revoked\n")

    async def leave(client: CuratorApi) -> None:
        with pytest.raises(NotAdmitted):
            _ = [e async for e in client.chat("guest", "Sunday?", today=TODAY)]
        await client.forget("guest")

    kept_after_revoking = rows_of(url, user_id)
    over_http(leave)
    assert kept_after_revoking["messages"] == 2  # revoking deleted nothing
    assert rows_of(url, user_id) == dict.fromkeys(USER_ROWS, 0) and used_invites(url) == []
    assert len(api.requests) == 1


def test_user_admit_lets_someone_in_without_a_code(url, cli_run):
    def said(*args: str) -> tuple[int, str]:
        result = cli_run("user", *args)
        return result.exit_code, result.output

    assert said("admit", "test", "42") == (0, "test 42: admitted\n")
    assert said("admit", "test", "42") == (0, "test 42: was already admitted\n")
    assert said("revoke", "test", "42") == (0, "test 42: revoked\n")
    assert users(url) == [("42", True)]
    assert said("admit", "test", "42") == (0, "test 42: admitted\n")
    assert users(url) == [("42", False)]
    assert said("revoke", "test", "43") == (1, "test has no user 43\n")


@pytest.mark.parametrize(
    "args",
    [
        ("invite", "create", "--expires", "7"),
        ("invite", "create", "--expires", "0d"),
        ("invite", "create", "--expires", "-1d"),
        ("user", "admit", "Test:", "42"),
    ],
)
def test_commands_refuse_what_they_cannot_mean(args: Any):
    assert CliRunner().invoke(cli.app, list(args)).exit_code == 2
