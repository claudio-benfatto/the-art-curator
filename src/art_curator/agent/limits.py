"""How much the curator may be used through the API in a day (ADR 0003, Cost control). Admission
(`agent/admission.py`) limits who; these limit how much, before any model is called.

- **The chat budget**, for everyone together: what the day's `chat` calls have cost, from
  `llm_calls`. Only finished calls have a cost, so the turns already running when it is reached
  can still go over it. In-process `cli chat` is recorded as `chat` too, so it spends the budget
  without being stopped by it; evals are `eval_chat` and do not.
- **The daily cap**, for each person: the turns they have begun, in `users.turns_day` and
  `turns_today`. A turn counts as it begins, so one that fails counts too: it spent model calls.
  The cap is USER_TURNS_PER_DAY, unless the person has one of their own in `users.turns_per_day`
  (`set_turns_per_day`, `cli user limit`). Theirs may be higher or lower, but the budget still
  holds for them.

The day is the database's, in the tenant's timezone (`tenant.py`), and never the `today` a request
may carry: a client could move that.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import Date, DateTime, case, cast, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.db.models import LlmCall, User


def _today(timezone: str) -> Any:
    """Today's date in `timezone`, by the database's clock."""
    return cast(func.timezone(timezone, func.now()), Date)


# Local midnights as instants. The next one is the midnight of tomorrow's date, not 24 hours after
# this one: a day on which the clocks change is 23 or 25 hours long.
def _last_midnight(timezone: str) -> Any:
    return func.timezone(timezone, cast(_today(timezone), DateTime))


def _next_midnight(timezone: str) -> Any:
    return func.timezone(timezone, cast(_today(timezone) + 1, DateTime))


@dataclass(frozen=True)
class Refused:
    """Why a turn may not begin, and how long until the day is over and it may."""

    reason: Literal["daily_limit", "budget_exhausted"]
    retry_after_s: int


async def begin_turn(
    session: AsyncSession,
    user_id: int,
    *,
    timezone: str,
    default_turns_per_day: int,
    budget_usd: Decimal,
) -> Refused | None:
    """Count a turn of the user's as begun, in the caller's transaction, and return None; or say
    why it may not begin. The budget is asked first, so a turn it refuses is not counted. The day
    is the one in `timezone`, the tenant's. `default_turns_per_day` is the cap for a user with
    none of their own."""
    if await _spent_today(session, timezone) >= budget_usd:
        return Refused("budget_exhausted", await _seconds_to_midnight(session, timezone))
    if not await _count_turn(session, user_id, timezone, default_turns_per_day):
        return Refused("daily_limit", await _seconds_to_midnight(session, timezone))
    return None


async def _spent_today(session: AsyncSession, timezone: str) -> Decimal:
    return await session.scalar(
        select(func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
            LlmCall.purpose == "chat", LlmCall.created_at >= _last_midnight(timezone)
        )
    )


async def set_turns_per_day(
    session: AsyncSession, client: str, external_id: str, turns_per_day: int | None
) -> bool:
    """Give the person a cap of their own, or with None take it away, so USER_TURNS_PER_DAY applies
    to them again. It holds from their next turn, counting the turns they have had today. False if
    there is no such user."""
    found = await session.scalar(
        update(User)
        .where(User.client == client, User.external_id == external_id)
        .values(turns_per_day=turns_per_day)
        .returning(User.id)
    )
    return found is not None


async def _count_turn(
    session: AsyncSession, user_id: int, timezone: str, default_turns_per_day: int
) -> bool:
    """Add one to the user's turns today, unless they have had as many as their cap. One
    statement, so turns begun at once cannot pass the cap together."""
    today = _today(timezone)
    turns_so_far = case((User.turns_day == today, User.turns_today), else_=0)
    cap = func.coalesce(User.turns_per_day, default_turns_per_day)
    counted = await session.scalar(
        update(User)
        .where(User.id == user_id, turns_so_far < cap)
        .values(turns_day=today, turns_today=turns_so_far + 1)
        .returning(User.id)
    )
    return counted is not None


async def _seconds_to_midnight(session: AsyncSession, timezone: str) -> int:
    """Until the next local midnight, rounded up: at least 1."""
    seconds = func.extract("epoch", _next_midnight(timezone) - func.now())
    return int(await session.scalar(select(func.ceil(seconds))))
