"""Who may talk to the curator through the API (ADR 0003).

Admitted means a `users` row with no `revoked_at`. `redeem` makes one for a person who brings a
valid invite code, and `admit` makes one without a code; nothing else on the API's path does, so a
stranger leaves nothing in the database.

An invite code works once and expires. The database holds only its hash, and whose `users` row it
became. A code belongs to no client until it is redeemed: it admits a person of whichever client
brings it.

Forgetting someone deletes their row (`agent/profile.py`), and with it their admission and the
invite they used: to come back, they need a new one. `cli chat` in-process and the evals do not go
through the API, and make their users with `ConversationStore.user`.
"""

import secrets
from datetime import timedelta
from hashlib import sha256

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.db.models import Invite, User

CODE_BYTES = 16  # 22 characters of base64url: short enough to travel in a link


def code_hash(code: str) -> str:
    """What `invites` keeps of `code`. No slow hash: a random code cannot be guessed."""
    return sha256(code.encode()).hexdigest()


async def create_invite(session: AsyncSession, expires_in: timedelta, note: str | None) -> str:
    """Store a new invite and return its code, which is not kept and cannot be shown again."""
    code = secrets.token_urlsafe(CODE_BYTES)
    session.add(Invite(code_sha256=code_hash(code), note=note, expires_at=func.now() + expires_in))
    await session.flush()
    return code


async def find_admitted(session: AsyncSession, client: str, external_id: str) -> int | None:
    """The id of the user `client` knows as `external_id`, or None if they are not admitted:
    never seen, forgotten or revoked."""
    return await session.scalar(
        select(User.id).where(
            User.client == client, User.external_id == external_id, User.revoked_at.is_(None)
        )
    )


async def admit(session: AsyncSession, client: str, external_id: str) -> int | None:
    """Admit the person, clearing an earlier revocation. Returns their user id, or None if they
    were admitted already. One statement, so two at once cannot both admit them."""
    admitting = insert(User).values(client=client, external_id=external_id)
    return await session.scalar(
        admitting.on_conflict_do_update(
            index_elements=["client", "external_id"],
            set_={"revoked_at": None},
            where=User.revoked_at.is_not(None),
        ).returning(User.id)
    )


async def redeem(session: AsyncSession, client: str, external_id: str, code: str) -> bool:
    """Admit the person with `code`, in the caller's transaction. Returns whether they are
    admitted now: False for a code that is unknown, used or expired, without saying which. For
    someone admitted already the answer is True whatever the code, and the code stays unused."""
    # Locked: a second redemption of the same code waits here, and then finds it used.
    invite_id = await session.scalar(
        select(Invite.id)
        .where(
            Invite.code_sha256 == code_hash(code),
            Invite.redeemed_at.is_(None),
            Invite.expires_at > func.now(),
        )
        .with_for_update()
    )
    if invite_id is None:
        # Also where the second of one person's two requests lands: the first has admitted them.
        return await find_admitted(session, client, external_id) is not None
    user_id = await admit(session, client, external_id)
    if user_id is not None:
        await session.execute(
            update(Invite)
            .where(Invite.id == invite_id)
            .values(redeemed_at=func.now(), user_id=user_id)
        )
    return True


async def revoke(session: AsyncSession, client: str, external_id: str) -> bool:
    """Refuse the person from their next request on, keeping what is stored about them: only they
    can have that forgotten. False if there is no such user."""
    revoked = await session.scalar(
        update(User)
        .where(User.client == client, User.external_id == external_id)
        .values(revoked_at=func.coalesce(User.revoked_at, func.now()))
        .returning(User.id)
    )
    return revoked is not None
