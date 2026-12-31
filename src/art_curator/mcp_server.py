"""Dev-time MCP server over `queries/`, for interrogating the corpus from Claude Code
while building gold sets (PLAN.md § 8). **Not on the serving path**, and `mcp` is a dev
dependency only.

    uv run python -m art_curator.mcp_server        # stdio; `.mcp.json` registers it

It reads the canonical tables of the database `DATABASE_URL` names, as the curator does, and
every tool runs in a read-only transaction. A pipeline's own tables are its own server's: GRAF's
is `pipelines/graf/mcp_server.py`. No tool returns third-party text: what a conversation sees is
facts and descriptions we may keep (CLAUDE.md § 1). `tests/test_no_verbatim.py` checks every tool
for it.
"""

from collections.abc import Awaitable, Callable
from datetime import date
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from art_curator.db.session import get_sessionmaker
from art_curator.queries import events as q
from art_curator.queries import itinerary
from art_curator.queries.travel import TRAVEL_TIMES
from art_curator.tenant import get_tenant

INSTRUCTIONS = """\
Read-only views of The Art Curator's canonical tables, what the curator itself searches: venues,
search_events and get_events (the curator's own tools: every source as one list, then the details
of a shortlist by its e: ids), build_itinerary (chosen ids as one day's visit, in order, with
suggested times and directions), resolve_place (what `near` takes a name to mean) and model cost.
A description is the venue's own text (description_origin `owner`) or a summary our extraction
model wrote (`generated`), never copied from a page. Dates are local days in Europe/Madrid. A
pipeline's working tables are on its own server, not here."""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Limit = Annotated[int, Field(ge=1, le=500, description="Most rows to return.")]
Kind = Literal[q.KINDS]
EventId = Annotated[str, Field(pattern=q.EVENT_ID_PATTERN)]

# Constructing the server calls `logging.basicConfig` at this level, on the root logger. At INFO,
# merely importing this module would route every library's INFO lines (httpx's requests among
# them) to stderr for the whole process, CLI output included. WARNING is Python's default.
mcp = MCPServer("art-curator", instructions=INSTRUCTIONS, log_level="WARNING")


async def _read[T](query: Callable[..., Awaitable[T]], **kwargs: Any) -> T:
    """Run one query in its own read-only transaction, which closes (rolls back) on exit."""
    session: AsyncSession
    async with get_sessionmaker()() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        return await query(session, **kwargs)


@mcp.tool(annotations=READ_ONLY)
async def venues(
    name: Annotated[str | None, Field(description="Part of the name, any case.")] = None,
    source: Annotated[
        str | None, Field(description="Only this source's venues (graf, open-data…).")
    ] = None,
    limit: Limit = 100,
) -> list[q.VenueRow]:
    """Venues with their source and the source's id for them, website, coordinates and how many
    items not withdrawn are at each."""
    return await _read(q.venues, name=name, source=source, limit=limit)


@mcp.tool(annotations=READ_ONLY)
async def search_events(
    date_from: Annotated[date, Field(description="First day of the visit (YYYY-MM-DD).")],
    date_to: Annotated[date, Field(description="Last day; date_from again for a single day.")],
    near: Annotated[
        str | None,
        Field(
            description="Measure from this place or venue, by name (see resolve_place). "
            "Instead of lat/lon."
        ),
    ] = None,
    lat: Annotated[
        float | None, Field(ge=-90, le=90, description="Latitude to measure from.")
    ] = None,
    lon: Annotated[
        float | None, Field(ge=-180, le=180, description="Longitude to measure from.")
    ] = None,
    radius_km: Annotated[
        float | None, Field(gt=0, le=200, description="Only within this distance of lat/lon.")
    ] = None,
    closes_by: Annotated[
        date | None,
        Field(description="Only exhibitions that close on or before this day (YYYY-MM-DD)."),
    ] = None,
    kinds: Annotated[list[Kind] | None, Field(description="Only these kinds.")] = None,
    free_only: Annotated[
        bool, Field(description="Drop what is known to cost money; unknown prices stay.")
    ] = False,
    limit: Annotated[int, Field(ge=1, le=100, description="Most rows to return.")] = 40,
) -> q.SearchResult:
    """Everything on at some point in the dates, from every source, one row per occurrence: its
    e: id, kind (and the source's own category), title, venue, start/end, ends_in_days,
    distance_km, artists, media, themes, and `total` matched. Withdrawn items are left out. With
    `near`, `near` in the result says which place the name was taken to mean."""
    try:
        return await _read(
            q.search_events,
            date_from=date_from,
            date_to=date_to,
            near=near,
            lat=lat,
            lon=lon,
            radius_km=radius_km,
            closes_by=closes_by,
            kinds=kinds,
            free_only=free_only,
            limit=limit,
        )
    except ValueError as exc:
        # The SDK hides an unexpected exception's message; these say what to put right, and an
        # UnresolvedPlace carries the candidates.
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=READ_ONLY)
async def resolve_place(
    name: Annotated[
        str,
        Field(
            min_length=1,
            description="A place (a barri, district, municipality…) or a venue. Case and "
            "accents do not matter; 'name, within' picks one of two of a name ('Canyelles, "
            "Garraf').",
        ),
    ],
) -> q.PlaceMatch:
    """The point search_events would measure `near` from, or the candidates when the name could
    mean several places far apart. Neither when it means nothing."""
    return await _read(q.resolve_place, name=name)


@mcp.tool(annotations=READ_ONLY)
async def get_events(
    ids: Annotated[
        list[EventId],
        Field(
            min_length=1,
            max_length=q.MAX_HYDRATE,
            description="Ids from search_events, such as e:12.",
        ),
    ],
) -> list[q.EventDetail]:
    """Everything held on each id: its description and whose it is, all facts, price, the item's
    own page, the exhibition an event is part of, and the venue's name, address and website.
    Unknown ids and withdrawn items are left out."""
    return await _read(q.get_events, ids=ids)


@mcp.tool(annotations=READ_ONLY)
async def build_itinerary(
    ids: Annotated[
        list[EventId],
        Field(
            min_length=1,
            max_length=itinerary.MAX_IDS,
            description="What to see, as ids from search_events: at most "
            f"{itinerary.MAX_STOPS} venues between them.",
        ),
    ],
    day: Annotated[date, Field(description="The day of the visit (YYYY-MM-DD).")],
    start_time: Annotated[q.LocalTime, Field(description="When they set out, HH:MM.")],
    near: Annotated[
        str | None,
        Field(description="Start from this place or venue, by name. Instead of lat/lon."),
    ] = None,
    lat: Annotated[
        float | None,
        Field(ge=-90, le=90, description="Latitude of where the person is; never in the link."),
    ] = None,
    lon: Annotated[
        float | None, Field(ge=-180, le=180, description="Longitude of where the person is.")
    ] = None,
) -> itinerary.Itinerary:
    """The ids as one day's visit: a stop per venue, in the order to go (nearest first, timed
    events kept to their time), with a suggested time to arrive and stay, fixed_at for a timed
    event, `tight` when there is little time to make it, and the leg from the stop before: its
    walking distance and time, estimated unless the tenant has a router, and directions_url.
    Refuses, saying why, what cannot be visited that day."""
    try:
        return await _read(
            itinerary.build_itinerary,
            ids=ids,
            day=day,
            near=near,
            lat=lat,
            lon=lon,
            start_time=start_time,
            travel_times=TRAVEL_TIMES[get_tenant().travel_times],
        )
    except (itinerary.ItineraryRefused, q.UnresolvedPlace) as exc:
        raise ToolError(str(exc)) from exc  # as in search_events: the reason is the answer


@mcp.tool(annotations=READ_ONLY)
async def llm_costs(
    since: Annotated[date | None, Field(description="Only calls on or after this day.")] = None,
    purpose: Annotated[
        str | None,
        Field(description="chat, eval_chat, discover, extract, embed, judge or smoke."),
    ] = None,
) -> list[q.CostRow]:
    """Recorded model calls by purpose and model: calls, errors, tokens (cache included) and
    cost in USD, costliest first."""
    return await _read(q.llm_costs, timezone=get_tenant().timezone, since=since, purpose=purpose)


if __name__ == "__main__":
    mcp.run()
