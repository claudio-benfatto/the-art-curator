"""The daily limits on the database (`agent/limits.py`, ADR 0003 step 4): a person's turns, and
what everyone's chat may cost. Turns begun at once cannot pass the cap, the default or a person's
own; a turn the budget refuses is not counted; the day is the tenant's, and starts again at its
midnight; the eval's calls cost the budget nothing.

Over HTTP, with no database: `test_api.py`.
"""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator
from decimal import Decimal

import pytest
from alembic import command
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from art_curator.agent.limits import Refused
from art_curator.agent.store import ConversationStore
from tests.db import alembic_config, run_sql
from tests.tenants import TIMEZONE
from tests.test_admission import cli_run  # noqa: F401  (a fixture, on this module's `url`)

Sessions = async_sessionmaker[AsyncSession]
CAP = 3
BUDGET = Decimal("3.00")
A_DAY_S = 25 * 3600  # the longest a day can be, on the night the clocks go back


@pytest.fixture
def url(fresh_database) -> Iterator[URL]:
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        run_sql(url, "INSERT INTO users (client, external_id) VALUES ('test', 'u')")
        yield url


def on_database[T](
    url: URL, main: Callable[[ConversationStore], Awaitable[T]], *, timezone: str = TIMEZONE
) -> T:
    async def run() -> T:
        engine = create_async_engine(url)
        try:
            return await main(ConversationStore(async_sessionmaker(engine), timezone=timezone))
        finally:
            await engine.dispose()

    return asyncio.run(run())


def begin(
    url: URL,
    times: int = 1,
    *,
    cap: int = CAP,
    budget: Decimal = BUDGET,
    timezone: str = TIMEZONE,
) -> list:
    """`times` turns of the user's begun one after another, by a store in `timezone`: what each
    was told."""

    me = user_id(url)

    async def main(store: ConversationStore) -> list[Refused | None]:
        return [
            await store.begin_turn(me, default_turns_per_day=cap, budget_usd=budget)
            for _ in range(times)
        ]

    return on_database(url, main, timezone=timezone)


def user_id(url: URL) -> int:
    [[(found,)]] = run_sql(url, "SELECT id FROM users WHERE external_id = 'u'")
    return found


def turns(url: URL) -> tuple:
    """The user's count, and whether its day is today's at the venues."""
    [[row]] = run_sql(
        url,
        f"SELECT turns_today, turns_day = (now() AT TIME ZONE '{TIMEZONE}')::date FROM users",
    )
    return row


def spend(url: URL, cost: str, *, purpose: str = "chat", at: str = "now()") -> None:
    run_sql(
        url,
        "INSERT INTO llm_calls (created_at, provider, model, purpose, cost_usd, latency_ms) "
        f"VALUES ({at}, 'p', 'm', '{purpose}', {cost}, 1000)",
    )


def reasons(told: list[Refused | None]) -> list[str | None]:
    return [None if refused is None else refused.reason for refused in told]


def own_cap(url: URL, turns_per_day: int | None) -> None:
    cap = "NULL" if turns_per_day is None else int(turns_per_day)
    run_sql(url, f"UPDATE users SET turns_per_day = {cap}")


@pytest.mark.parametrize("own", [None, 1, CAP + 2], ids=["default", "own-lower", "own-higher"])
def test_turns_begun_at_once_cannot_pass_the_cap(url, own):
    own_cap(url, own)
    cap = CAP if own is None else own
    me = user_id(url)

    async def main(store: ConversationStore) -> list[Refused | None]:
        return await asyncio.gather(
            *(store.begin_turn(me, default_turns_per_day=CAP, budget_usd=BUDGET) for _ in range(8))
        )

    told = on_database(url, main)

    assert Counter(reasons(told)) == {None: cap, "daily_limit": 8 - cap}
    assert turns(url) == (cap, True)


def test_past_the_cap_the_person_waits_for_the_venues_midnight(url):
    told = begin(url, CAP + 1)

    assert reasons(told) == [None] * CAP + ["daily_limit"]
    assert 0 < told[-1].retry_after_s <= A_DAY_S
    assert turns(url) == (CAP, True)  # the refused turn is not counted


def test_turns_from_another_day_do_not_count(url):
    run_sql(url, "UPDATE users SET turns_day = DATE '2026-01-01', turns_today = 99")

    assert begin(url) == [None]
    assert turns(url) == (1, True)


def test_once_the_budget_is_spent_nobody_begins_and_no_turn_is_used(url):
    spend(url, "1.50")
    spend(url, "1.50")

    told = begin(url)

    assert reasons(told) == ["budget_exhausted"]
    assert 0 < told[0].retry_after_s <= A_DAY_S
    assert turns(url) == (0, None)  # the cap is untouched: no turn of theirs was counted


def test_the_budget_counts_only_todays_chat(url):
    spend(url, "100", purpose="eval_chat")  # a run of the eval
    spend(url, "100", purpose="extract")  # ingestion, started by hand
    spend(url, "100", purpose="judge")
    # Yesterday's, a second before the venues' midnight.
    spend(
        url,
        "100",
        at="((now() AT TIME ZONE 'Europe/Madrid')::date::timestamp - interval '1 second') "
        "AT TIME ZONE 'Europe/Madrid'",
    )
    spend(url, "2.99")

    assert begin(url) == [None]
    spend(url, "0.01")
    assert reasons(begin(url)) == ["budget_exhausted"]


def test_a_cap_or_a_budget_of_zero_turns_the_chat_off(url):
    assert reasons(begin(url, cap=0)) == ["daily_limit"]
    assert reasons(begin(url, budget=Decimal(0))) == ["budget_exhausted"]
    assert turns(url) == (0, None)


def test_eval_chat_is_a_purpose_the_schema_takes(url):
    spend(url, "0.10", purpose="eval_chat")  # no CHECK violation

    [[(purpose,)]] = run_sql(url, "SELECT purpose FROM llm_calls")
    assert purpose == "eval_chat"


def test_a_persons_own_cap_holds_from_their_next_turn_and_default_takes_it_away(url):
    assert begin(url, 2) == [None, None]
    own_cap(url, 2)  # lowered to what they have had: no more today
    assert reasons(begin(url)) == ["daily_limit"]
    own_cap(url, CAP + 1)
    assert reasons(begin(url, 3)) == [None, None, "daily_limit"]
    own_cap(url, None)  # back to the default, which they are past now
    assert reasons(begin(url)) == ["daily_limit"]
    assert turns(url) == (CAP + 1, True)


def test_an_own_cap_of_zero_turns_the_chat_off_for_that_person(url):
    own_cap(url, 0)

    assert reasons(begin(url)) == ["daily_limit"]
    assert turns(url) == (0, None)


def test_an_own_cap_above_the_default_is_still_held_to_the_budget(url):
    own_cap(url, 100)
    spend(url, "3.00")

    assert reasons(begin(url)) == ["budget_exhausted"]
    assert turns(url) == (0, None)


def test_a_cap_below_zero_is_refused_by_the_schema(url):
    with pytest.raises(IntegrityError):
        own_cap(url, -1)


def test_user_limit_sets_and_clears_a_persons_own_cap(url, cli_run):  # noqa: F811
    def said(*args: str) -> tuple[int, str]:
        result = cli_run("user", "limit", *args)
        return result.exit_code, result.output

    def kept() -> int | None:
        [[(cap,)]] = run_sql(url, "SELECT turns_per_day FROM users")
        return cap

    assert said("test", "u", "50") == (0, "test u: 50 turns a day\n") and kept() == 50
    assert said("test", "u", "0") == (0, "test u: 0 turns a day\n") and kept() == 0
    assert said("test", "u", "default") == (0, "test u: the default\n") and kept() is None
    assert said("test", "nobody", "50") == (1, "test has no user nobody\n")
    assert said("other", "u", "50") == (1, "other has no user u\n")
    for bad in ("-1", "1.5", "1000000", "fifty", "Default"):
        assert said("test", "u", bad)[0] == 2, bad
    assert said("Test:", "u", "50")[0] == 2
    assert kept() is None


def test_the_day_a_turn_counts_on_is_the_tenants(url):
    """Kiritimati (UTC+14) and Honolulu (UTC-10) are always a calendar day apart: a turn begun
    there counts on the day of the tenant's timezone, not the server's."""
    begin(url, timezone="Pacific/Kiritimati")
    [[(ahead,)]] = run_sql(url, "SELECT turns_day FROM users")
    run_sql(url, "UPDATE users SET turns_day = NULL, turns_today = 0")
    begin(url, timezone="Pacific/Honolulu")
    [[(behind,)]] = run_sql(url, "SELECT turns_day FROM users")
    assert (ahead - behind).days == 1
