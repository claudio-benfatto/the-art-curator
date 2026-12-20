"""How much the curator may be used through the API in a day (ADR 0003, Cost control). Admission
(`agent/admission.py`) limits who; these limit how much, before any model is called.

- **The chat budget**, for everyone together: what the day's `chat` calls have cost, from
  `llm_calls`. Only finished calls have a cost, so the turns already running when it is reached
  can still go over it. In-process `cli chat` is recorded as `chat` too, so it spends the budget
  without being stopped by it; evals are `eval_chat` and do not.
- **The daily cap**, for each person: the turns they have begun, in `users.turns_day` and
  `turns_today`. A turn counts as it begins, so one that fails counts too: it spent model calls.

The day is the database's, in SITE_TIMEZONE, and never the `today` a request may carry: a client
could move that.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from sqlalchemy import Date, DateTime, case, cast, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.db.models import LlmCall, User
from art_curator.ingest.extraction import SITE_TIMEZONE

TODAY = cast(func.timezone(SITE_TIMEZONE, func.now()), Date)
# Local midnights as instants. The next one is the midnight of tomorrow's date, not 24 hours after
# this one: a day on which the clocks change is 23 or 25 hours long.
LAST_MIDNIGHT = func.timezone(SITE_TIMEZONE, cast(TODAY, DateTime))
NEXT_MIDNIGHT = func.timezone(SITE_TIMEZONE, cast(TODAY + 1, DateTime))


@dataclass(frozen=True)
class Refused:
    """Why a turn may not begin, and how long until the day is over and it may."""

    reason: Literal["daily_limit", "budget_exhausted"]
    retry_after_s: int


async def begin_turn(
    session: AsyncSession, user_id: int, *, turns_per_day: int, budget_usd: Decimal
) -> Refused | None:
    """Count a turn of the user's as begun, in the caller's transaction, and return None; or say
    why it may not begin. The budget is asked first, so a turn it refuses is not counted."""
    if await _spent_today(session) >= budget_usd:
        return Refused("budget_exhausted", await _seconds_to_midnight(session))
    if not await _count_turn(session, user_id, turns_per_day):
        return Refused("daily_limit", await _seconds_to_midnight(session))
    return None


async def _spent_today(session: AsyncSession) -> Decimal:
    return await session.scalar(
        select(func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
            LlmCall.purpose == "chat", LlmCall.created_at >= LAST_MIDNIGHT
        )
    )


async def _count_turn(session: AsyncSession, user_id: int, turns_per_day: int) -> bool:
    """Add one to the user's turns today, unless they have had `turns_per_day`. One statement, so
    turns begun at once cannot pass the cap together."""
    turns_so_far = case((User.turns_day == TODAY, User.turns_today), else_=0)
    counted = await session.scalar(
        update(User)
        .where(User.id == user_id, turns_so_far < turns_per_day)
        .values(turns_day=TODAY, turns_today=turns_so_far + 1)
        .returning(User.id)
    )
    return counted is not None


async def _seconds_to_midnight(session: AsyncSession) -> int:
    """Until the next local midnight, rounded up: at least 1."""
    seconds = func.extract("epoch", NEXT_MIDNIGHT - func.now())
    return int(await session.scalar(select(func.ceil(seconds))))
