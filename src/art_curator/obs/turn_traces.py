"""The Langfuse traces of chat turns: recorded as each turn starts, deleted once its user is
forgotten.

A chat trace holds what the person typed and the replies (`telemetry.BODY_PURPOSES`), so forgetting
them has to reach Langfuse too. `trace_recorder` writes a turn's trace id to `turn_traces` before
its first model call, so a turn that fails, and saves no message, is covered as well. Deleting the
user (`agent/profile.py`) sets `user_id` to NULL on their rows: ids tied to nobody, still to be
deleted. `erase_forgotten` sends those to Langfuse. The database delete never waits for it, and
what it cannot send stays for its next run.

Traces are named by id, never looked up by `user-<id>` or `conversation-<id>`: those are unique in
one database, and another may write to the same Langfuse project. A lookup would miss turns too,
since Langfuse Cloud's read API goes back only 30 days on its free plan.

Langfuse deletes in the background, usually within 15 minutes, and confirms nothing. Spans can
also arrive after their trace was deleted: from the queue, or from a turn that was still running.
So each trace is sent twice, at least `RESUBMIT_AFTER` apart, and only then is its row dropped.

A row names the instance (`LANGFUSE`) its trace went to, and only the current one is asked. Rows
for the other wait until LANGFUSE names it again. Off, nothing is recorded and no request is made.

The evals record nothing: their conversations are nobody's, and their traces are kept.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta

import httpx2
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.config import Settings
from art_curator.db.models import TurnTrace
from art_curator.obs import telemetry
from art_curator.obs.telemetry import LangfuseTarget, langfuse_target

log = logging.getLogger(__name__)

# How long Langfuse usually takes to delete a trace: after this, sending it again also catches the
# spans that came late.
RESUBMIT_AFTER = timedelta(minutes=15)
RETRY_EVERY = timedelta(minutes=15)
BATCH = 1000  # trace ids a request, as in Langfuse's own example

RecordTrace = Callable[[str], Awaitable[None]]


def trace_recorder(
    sessions: async_sessionmaker[AsyncSession], user_id: int, settings: Settings
) -> RecordTrace | None:
    """What a turn of this user calls with its trace id before its first model call, or None when
    Langfuse is off. If it fails, so does the turn: a trace we could not delete later is not
    sent."""
    if settings.langfuse == "off":
        return None

    async def record(trace_id: str) -> None:
        async with sessions() as session, session.begin():
            session.add(TurnTrace(trace_id=trace_id, instance=settings.langfuse, user_id=user_id))

    return record


async def erase_forgotten(sessions: async_sessionmaker[AsyncSession], settings: Settings) -> None:
    """Ask Langfuse to delete every forgotten user's trace that is due: never sent, or sent once
    and at least `RESUBMIT_AFTER` ago. If Langfuse refuses or cannot be reached, the rest stays
    for the next run."""
    target = langfuse_target(settings)
    if target is None or not (due := await _due(sessions, settings.langfuse)):
        return
    # This process may still hold spans of these traces. Exported after the delete, they would
    # bring a trace back. `force_flush` blocks, so it runs off the event loop.
    await asyncio.to_thread(telemetry.setup_telemetry().force_flush)
    async with langfuse_client(target) as client:
        while due:
            try:
                response = await client.request(
                    "DELETE", "/api/public/traces", json={"traceIds": list(due)}
                )
                response.raise_for_status()
            except httpx2.HTTPError as exc:
                log.warning(
                    "Langfuse (%s) did not take the deletion of %d forgotten traces, "
                    "which will be sent again: %s",
                    settings.langfuse,
                    len(due),
                    _reason(exc),
                )
                return
            await _mark_sent(sessions, settings.langfuse, due)
            due = await _due(sessions, settings.langfuse)


async def erase_forgotten_periodically(
    sessions: async_sessionmaker[AsyncSession], settings: Settings
) -> None:
    """`erase_forgotten` now and every `RETRY_EVERY`, until cancelled: the API's background task."""
    while True:
        try:
            await erase_forgotten(sessions, settings)
        except Exception:  # the database, say: the next run may do better
            log.exception("could not delete forgotten traces from Langfuse")
        await asyncio.sleep(RETRY_EVERY.total_seconds())


def langfuse_client(target: LangfuseTarget) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        base_url=target.host, auth=(target.public_key, target.secret_key), timeout=30.0
    )


def _reason(exc: httpx2.HTTPError) -> str:
    """Why a deletion failed, for the log. A 403 will not pass by itself: it needs another key."""
    if not isinstance(exc, httpx2.HTTPStatusError):
        return type(exc).__name__
    status = exc.response.status_code
    if status == httpx2.codes.FORBIDDEN:
        return "403, the project's API key may not delete traces (.env.example)"
    return str(status)


async def _due(sessions: async_sessionmaker[AsyncSession], instance: str) -> dict[str, bool]:
    """Up to `BATCH` trace ids to send to `instance`, each with whether it was sent before."""
    async with sessions() as session:
        rows = await session.execute(
            select(TurnTrace.trace_id, TurnTrace.submitted_at.is_not(None))
            .where(
                TurnTrace.instance == instance,
                TurnTrace.user_id.is_(None),
                or_(
                    TurnTrace.submitted_at.is_(None),
                    TurnTrace.submitted_at <= func.now() - RESUBMIT_AFTER,
                ),
            )
            .limit(BATCH)
        )
        return {trace_id: sent_before for trace_id, sent_before in rows}


async def _mark_sent(
    sessions: async_sessionmaker[AsyncSession], instance: str, sent: dict[str, bool]
) -> None:
    """Date the traces sent for the first time, and drop the rows of those sent again."""
    first = [trace_id for trace_id, sent_before in sent.items() if not sent_before]
    again = [trace_id for trace_id, sent_before in sent.items() if sent_before]
    async with sessions() as session, session.begin():
        await session.execute(
            update(TurnTrace)
            .where(TurnTrace.instance == instance, TurnTrace.trace_id.in_(first))
            .values(submitted_at=func.now())
        )
        await session.execute(
            delete(TurnTrace).where(TurnTrace.instance == instance, TurnTrace.trace_id.in_(again))
        )
