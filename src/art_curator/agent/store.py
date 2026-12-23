"""Conversations kept in Postgres and replayed from it, so any process can serve the next turn.

A turn is: `current` loads the user's open conversation (or opens one), `Curator.turn` answers on
it, and `save` appends what the turn added. The history comes back exactly as it was stored, so
turn n+1's request starts with turn n's, byte for byte, and the cache holds (CLAUDE.md § 6).

Each row holds one Pydantic AI `ModelMessage`, serialised with `ModelMessagesTypeAdapter`, and
says so in `format` (ADR 0002). Rows written before, in the Messages API's own shape, say
`anthropic`: migration 0013 ended every conversation that held them, and `current` refuses to
replay one, since the loop cannot send them.

A conversation ends after `IDLE` without a turn, or once its day is over in the tenant's timezone,
which the store is made with: its context block holds a calendar, and a calendar cannot outlive its
day (PLAN.md § 8, Dates). The next turn then opens a new one, and what carries over is the profile:
the facts `remember` kept, rendered into the new context block (`agent/profile.py`). The daily
limits count days in the same timezone.

A client may share where the person is (`share_location`): the point is kept on the open
conversation, and goes when that conversation ends or the next share replaces it
(`agent/location.py`). The first turn that begins after a share opens with `LOCATION_SHARED`
ahead of the user's text: `current` hands it over as the turn's `notes`. "After" is measured
against `last_turn_at`, which `save` sets to when the saved turn *began*, so a point shared while
a turn runs is announced on the next one.

Two turns on one conversation at once are not serialised: the second to save collides with the
first on `(conversation_id, position)` and fails, leaving the first's.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent import admission, limits, profile
from art_curator.agent.location import Point, as_geography
from art_curator.agent.loop import Conversation, Turn
from art_curator.agent.prompt import LOCATION_SHARED, conversation_context
from art_curator.db.models import Conversation as ConversationRow
from art_curator.db.models import Feedback, Message, User

IDLE = timedelta(hours=6)
# How `messages.content` is written now: one serialised Pydantic AI message a row.
FORMAT = "pydantic-ai"
# What ending a conversation leaves of its point: nothing.
NO_LOCATION = {"location": None, "located_at": None}

Rating = Literal["good", "bad"]


@dataclass
class StoredConversation:
    id: int
    conversation: Conversation
    saved: int  # how many of `conversation.messages` are rows already
    started_at: datetime  # when this turn began, by the database's clock: `save` records it
    notes: tuple[str, ...] = ()  # what the turn opens with ahead of the user's text


class ConversationStore:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], *, timezone: str) -> None:
        """`timezone` is the tenant's: a conversation's calendar is in it, and the day a turn
        counts against."""
        self._sessions = sessions
        self._timezone = timezone

    async def user(self, client: str, external_id: str) -> int:
        """The id of the user `client` knows as `external_id`, created on first sight: for callers
        that decide for themselves who may talk, as `cli chat` in-process and the evals do. The
        API admits people instead (`find_admitted`, `redeem`)."""
        async with self._sessions() as session, session.begin():
            await session.execute(
                insert(User)
                .values(client=client, external_id=external_id)
                .on_conflict_do_nothing(index_elements=["client", "external_id"])
            )
            found = await session.execute(
                select(User.id).where(User.client == client, User.external_id == external_id)
            )
            return found.scalar_one()

    async def find_user(self, client: str, external_id: str) -> int | None:
        """The id of the user `client` knows as `external_id`, admitted or revoked, or None if
        there is none: for forgetting them, which a revoked person may still ask for."""
        async with self._sessions() as session:
            return await session.scalar(
                select(User.id).where(User.client == client, User.external_id == external_id)
            )

    async def find_admitted(self, client: str, external_id: str) -> int | None:
        """The id of the user `client` knows as `external_id`, or None if they are not admitted."""
        async with self._sessions() as session:
            return await admission.find_admitted(session, client, external_id)

    async def redeem(self, client: str, external_id: str, code: str) -> bool:
        """Admit the person with an invite `code`. Whether they are admitted now: someone who was
        already is, whatever the code, and does not use it up."""
        async with self._sessions() as session, session.begin():
            return await admission.redeem(session, client, external_id, code)

    async def begin_turn(
        self, user_id: int, *, default_turns_per_day: int, budget_usd: Decimal
    ) -> limits.Refused | None:
        """Count a turn of the user's as begun, or say why it may not begin: the day's chat budget
        is spent, or their own turns for the day are."""
        async with self._sessions() as session, session.begin():
            return await limits.begin_turn(
                session,
                user_id,
                timezone=self._timezone,
                default_turns_per_day=default_turns_per_day,
                budget_usd=budget_usd,
            )

    async def current(self, user_id: int, today: date) -> StoredConversation:
        """The user's open conversation, replayed from its messages; or, if it has expired or
        there is none, a new one whose calendar starts at `today`, with the profile as it is
        now. Call it as a turn begins: its `notes` say whether a point was shared since the last
        turn began."""
        async with self._sessions() as session, session.begin():
            row = await _open(session, user_id, today, self._timezone)
            return await _replay(session, row)

    async def share_location(self, user_id: int, today: date, point: Point) -> None:
        """Keep `point` as where the user is, on their open conversation (opening one, as
        `current` would, if there is none), replacing any point shared before. No model call:
        the next turn is told a point was shared, and `near_me` measures from it."""
        async with self._sessions() as session, session.begin():
            row = await _open(session, user_id, today, self._timezone)
            await session.execute(
                update(ConversationRow)
                .where(ConversationRow.id == row.id)
                .values(location=as_geography(point), located_at=func.now())
            )

    async def close(self, user_id: int) -> None:
        """End the user's open conversation, if any, and drop its point: the next turn starts a
        new one."""
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(ConversationRow)
                .where(ConversationRow.user_id == user_id, ConversationRow.ended_at.is_(None))
                .values(ended_at=func.now(), **NO_LOCATION)
            )

    async def remembered(self, user_id: int) -> list[profile.Fact]:
        """The user's live profile, as the next conversation will open with it."""
        async with self._sessions() as session:
            return await profile.snapshot(session, user_id)

    async def forget(self, user_id: int) -> None:
        """Delete the user and everything kept about them: profile, conversations, messages,
        feedback, and their admission. `user_id` is gone with them. Their Langfuse traces are
        left for `obs.turn_traces.erase_forgotten`, which the caller runs next."""
        async with self._sessions() as session, session.begin():
            await profile.forget(session, user_id)

    async def save(self, stored: StoredConversation, turn: Turn) -> int:
        """Append the messages `turn` added to `stored.conversation`, each with the turn's trace,
        and its iteration count on the last reply. Returns that reply's message id: what feedback
        names it by."""
        messages = stored.conversation.messages
        new = messages[stored.saved :]
        last_reply = max(i for i, message in enumerate(new) if message.kind == "response")
        async with self._sessions() as session, session.begin():
            if stored.saved and isinstance(messages[stored.saved - 1], ModelRequest):
                # The last turn was cut off after its tool results, and this turn's text joined
                # that request (`Conversation.with_user_text`): it grew by parts at its end.
                await session.execute(
                    update(Message)
                    .where(
                        Message.conversation_id == stored.id,
                        Message.position == stored.saved - 1,
                    )
                    .values(content=_serialised(messages[stored.saved - 1]))
                )
            rows = [
                Message(
                    conversation_id=stored.id,
                    position=stored.saved + i,
                    role=_role(message),
                    format=FORMAT,
                    content=_serialised(message),
                    trace_id=turn.trace_id,
                    iteration_count=turn.iteration_count if i == last_reply else None,
                )
                for i, message in enumerate(new)
            ]
            session.add_all(rows)
            await session.flush()  # assigns the ids
            reply_id = rows[last_reply].id
            await session.execute(
                update(ConversationRow)
                .where(ConversationRow.id == stored.id)
                .values(last_turn_at=stored.started_at)
            )
        stored.saved = len(messages)
        return reply_id

    async def rate(self, conversation_id: int, rating: Rating) -> bool:
        """Record `rating` on the conversation's last reply, replacing any earlier verdict on it.
        False when there is no reply yet."""
        async with self._sessions() as session, session.begin():
            reply = await session.scalar(
                select(Message.id)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.iteration_count.is_not(None),
                )
                .order_by(Message.position.desc())
                .limit(1)
            )
            if reply is None:
                return False
            await _rate(session, reply, rating)
            return True

    async def rate_reply(self, user_id: int, message_id: int, rating: Rating) -> bool:
        """Record `rating` on the reply `save` returned as `message_id`, replacing any earlier
        verdict on it. False when that is not a reply in one of the user's conversations."""
        async with self._sessions() as session, session.begin():
            reply = await session.scalar(
                select(Message.id)
                .join(ConversationRow, ConversationRow.id == Message.conversation_id)
                .where(
                    Message.id == message_id,
                    Message.iteration_count.is_not(None),
                    ConversationRow.user_id == user_id,
                )
            )
            if reply is None:
                return False
            await _rate(session, reply, rating)
            return True


async def _rate(session: AsyncSession, message_id: int, rating: Rating) -> None:
    """Upsert the verdict on one reply: a second replaces the first."""
    stmt = insert(Feedback).values(message_id=message_id, rating=rating)
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=["message_id"],
            set_={"rating": stmt.excluded.rating, "created_at": func.now()},
        )
    )


async def _open(session: AsyncSession, user_id: int, today: date, timezone: str) -> ConversationRow:
    """The user's open conversation, locked for this transaction; or, if it has expired or there
    is none, a new one whose calendar starts at `today`, with the profile as it is now. An
    expired one is ended here, and its point dropped."""
    found = (
        await session.execute(
            select(ConversationRow, ConversationRow.last_turn_at < func.now() - IDLE)
            .where(ConversationRow.user_id == user_id, ConversationRow.ended_at.is_(None))
            .with_for_update()
        )
    ).one_or_none()
    if found is not None:
        row, idle = found
        if not idle and row.day == today:
            return row
        await session.execute(
            update(ConversationRow)
            .where(ConversationRow.id == row.id)
            .values(ended_at=func.now(), **NO_LOCATION)
        )  # before the insert: the open-conversation index allows one at a time
    context = conversation_context(today, timezone, await profile.snapshot(session, user_id))
    row = ConversationRow(user_id=user_id, context=context, day=today)
    session.add(row)
    await session.flush()
    await session.refresh(row)  # its server defaults: `last_turn_at`
    return row


async def _replay(session: AsyncSession, row: ConversationRow) -> StoredConversation:
    """`row` as the loop holds a conversation: its context and every message, in order, as
    stored; and, as the turn's notes, `LOCATION_SHARED` if a point was shared since the last
    saved turn began, or before any."""
    stored = (
        await session.scalars(
            select(Message).where(Message.conversation_id == row.id).order_by(Message.position)
        )
    ).all()
    if other := {message.format for message in stored} - {FORMAT}:
        raise ValueError(
            f"conversation {row.id} holds {', '.join(sorted(other))} messages, which the loop "
            f"cannot replay; migration 0013 ends such conversations"
        )
    messages = ModelMessagesTypeAdapter.validate_python([message.content for message in stored])
    shared_since = row.located_at is not None and (
        not messages or row.located_at > row.last_turn_at
    )
    return StoredConversation(
        row.id,
        Conversation(row.context, messages),
        saved=len(messages),
        started_at=await session.scalar(select(func.now())),
        notes=(LOCATION_SHARED,) if shared_since else (),
    )


def _role(message: ModelMessage) -> str:
    """`user` for what we send (a `ModelRequest`), `assistant` for what the model returned."""
    return "user" if isinstance(message, ModelRequest) else "assistant"


def _serialised(message: ModelMessage) -> dict[str, Any]:
    """`message` as JSON-ready data, every part kept, in the order the model wrote it."""
    [data] = ModelMessagesTypeAdapter.dump_python([message], mode="json")
    return data
