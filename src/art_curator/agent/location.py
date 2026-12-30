"""Where the person is, when their client has shared it: a point kept on their open conversation
(`conversations.location`, migration 0012).

The point never reaches the model. A client shares it (`PUT /users/{user}/location`,
`ConversationStore.share_location`), the next turn opens with a fixed sentence saying it was
shared (`prompt.LOCATION_SHARED`), and `search_events` or `build_itinerary` with `near_me=true`
reads it here, inside the tool's own transaction, and hands it to `queries/` as `lat`/`lon`, where
every distance is worked out in SQL (CLAUDE.md § 8). Measuring from the point itself, not the
nearest barri's centre, is the point of the exercise: P3 found a barri centre can be ~1 km off.
"""

from dataclasses import dataclass
from typing import Any

from geoalchemy2 import Geography, Geometry
from sqlalchemy import cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.db.models import Conversation as ConversationRow


@dataclass(frozen=True)
class Point:
    lat: float
    lon: float


class NoLocation(ValueError):
    """`near_me` with no point shared in this conversation. A ValueError, so the tool hands it
    back to the model as an error it can read."""

    def __init__(self) -> None:
        super().__init__(
            "No location has been shared in this conversation, so near_me has nothing to measure "
            "from. Ask the person where they are, and use `near`."
        )


def as_geography(point: Point) -> Any:
    """`point` as the column stores it."""
    return cast(
        func.ST_SetSRID(func.ST_MakePoint(point.lon, point.lat), 4326),
        Geography("POINT", srid=4326),
    )


async def shared_point(session: AsyncSession, user_id: int) -> Point | None:
    """The point shared in the user's open conversation, or None if there is none. Read live, so
    a point shared while a turn runs is what that turn's next search measures from."""
    point = cast(ConversationRow.location, Geometry("POINT", srid=4326))
    found = (
        await session.execute(
            select(func.ST_Y(point), func.ST_X(point)).where(
                ConversationRow.user_id == user_id,
                ConversationRow.ended_at.is_(None),
                ConversationRow.location.is_not(None),
            )
        )
    ).one_or_none()
    return Point(*found) if found is not None else None
