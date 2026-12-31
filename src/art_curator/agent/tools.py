"""The curator's tools: their definitions as the model sees them, the pydantic models every input
is validated against, and `CuratorTools`, which runs one call against the database.

Bedrock's Messages endpoint has no `strict: true` (CLAUDE.md § 5), so the schema is advice to the
model, not a guarantee. An input that fails validation, names no tool, or that the query refuses
(dates the wrong way round, a place it cannot pin down) comes back as an `is_error` result the
model can read and correct, never as an exception out of the loop.

`search_events` and `get_events` are thin wrappers over `queries/events.py`, which does every date
and distance in SQL (CLAUDE.md § 8), and `build_itinerary` over `queries/itinerary.py`, which puts
the chosen stops in order, with when to be at each and a Google Maps link for the way there.
Results are compact JSON of the query's own rows: facts, titles and our summaries, never a page's
text (CLAUDE.md § 1). `remember` is the one tool that writes: a fact about the user it is bound to
(`agent/profile.py`).

The model never gives a tool a point: one it made up would be the distance arithmetic § 8 forbids.
`near_me`, on `search_events` and `build_itinerary`, asks the tool to measure from the point the
person's client shared, which the tool reads server-side (`agent/location.py`) and passes to the
query as `lat`/`lon`; the model never sees the coordinates. It is always offered, shared point or
not, so the tool schemas stay fixed for the whole conversation and the cache holds (CLAUDE.md § 6).

`query` on `search_events` is semantic ranking (PLAN.md § 8, P3), offered only when the tools are
given a `QueryEmbedder`: the deployment set `EMBED_MODEL`, or an eval arm asked for it. Without one
the model is sent the same tools as before, byte for byte.

What the model is sent is rendered from the tenant (`tool_definitions`): `near` is described with
the kinds of place its people name. Everything else is the same for every tenant.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import date, time
from decimal import Decimal
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.tools import ToolDefinition
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent import location, profile
from art_curator.db.models import PROFILE_TOPICS
from art_curator.llm.client import LlmClient
from art_curator.llm.spec import ModelSpec
from art_curator.llm.tools import flat_schema, validation_feedback
from art_curator.queries import events as q
from art_curator.queries import itinerary
from art_curator.queries.travel import TRAVEL_TIMES, TravelTimes
from art_curator.tenant import Tenant

EventId = Annotated[str, Field(pattern=q.EVENT_ID_PATTERN)]


class SearchEventsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date_from: date = Field(description="First day of the visit, YYYY-MM-DD, from the calendar.")
    date_to: date = Field(description="Last day, YYYY-MM-DD; date_from again for a single day.")
    near: str | None = Field(
        default=None,
        min_length=1,
        # What the model is sent is `near_description(tenant)`, in place of this.
        description="Where the user will be, as they named it.",
    )
    near_me: bool = Field(
        default=False,
        description="Measure from where the person is, the location they shared in this "
        "conversation, instead of from a named place: the nearest come first. Not with `near`.",
    )
    radius_km: float | None = Field(
        default=None,
        gt=0,
        le=200,
        description="Only items within this distance of `near`, or of the shared location.",
    )
    closes_by: date | None = Field(
        default=None,
        description="Only exhibitions that close on or before this day, YYYY-MM-DD: for what is "
        "about to close. Leave out otherwise.",
    )
    kinds: list[Literal[q.KINDS]] | None = Field(
        default=None, description="Only these kinds. Leave out for everything."
    )
    free_only: bool = Field(
        default=False, description="Drop what is known to cost money; unknown prices stay."
    )
    limit: int = Field(default=40, ge=1, le=100, description="Most rows to return.")


class RankedSearchEventsInput(SearchEventsInput):
    """`search_events` with semantic ranking: what the curator is sent when there is an embedder."""

    query: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="What this person is after, in a few English words ('video art about "
        "migration', 'abstract painting'). When more items match than `limit`, the ones closest "
        "to it in meaning are kept rather than the soonest to end; rows still come nearest first.",
    )


class GetEventsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[EventId] = Field(
        min_length=1,
        max_length=q.MAX_HYDRATE,
        description=f"Up to {q.MAX_HYDRATE} ids from search_events, such as e:12.",
    )


class BuildItineraryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[EventId] = Field(
        min_length=1,
        max_length=itinerary.MAX_IDS,
        description=f"What to see that day, as ids from search_events: up to {itinerary.MAX_IDS}, "
        f"at no more than {itinerary.MAX_STOPS} venues between them.",
    )
    day: date = Field(description="The day of the visit, YYYY-MM-DD, from the calendar.")
    near: str | None = Field(
        default=None,
        min_length=1,
        # As in SearchEventsInput: the model is sent `near_description(tenant)`.
        description="Where the user will be, as they named it.",
    )
    near_me: bool = Field(
        default=False,
        description="Start from where the person is, the location they shared in this "
        "conversation, instead of from a named place. Not with `near`.",
    )
    start_time: q.LocalTime = Field(description="When they set out, HH:MM.")


class RememberInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: Literal[PROFILE_TOPICS] = Field(description="What the fact is about.")
    fact: str = Field(
        min_length=1,
        max_length=200,
        description="One short sentence in English: 'Likes video art; finds painting dull.'",
    )
    replaces: int | None = Field(
        default=None,
        description="The id of a remembered fact this one corrects or updates; it is dropped.",
    )


class RankingUnavailable(ValueError):
    """The query could not be embedded: the model is told to search without it."""


@dataclass(frozen=True)
class QueryEmbedder:
    """Turns a search's `query` into a vector, with the model `cli embed` embedded items with.
    The vector is matched to the stored ones by the bare ID, which is what they are marked with."""

    llm: LlmClient
    model: ModelSpec

    async def __call__(self, text: str) -> q.QueryVector:
        try:
            vector = await self.llm.embed(
                purpose="embed", model=self.model, text=text, input_type="query"
            )
        except ModelAPIError as exc:
            raise RankingUnavailable(
                f"Ranking by query is unavailable ({type(exc).__name__}); search again without "
                "`query`."
            ) from exc
        return q.QueryVector(self.model.model_id, vector)


def query_embedder(llm: LlmClient, embed_model: ModelSpec | None) -> QueryEmbedder | None:
    """The embedder for `EMBED_MODEL`, or None when it is unset: no semantic ranking."""
    return QueryEmbedder(llm, embed_model) if embed_model is not None else None


@dataclass(frozen=True)
class ToolContext:
    """What a tool runs for: the user it is bound to, where their tenant's travel times come
    from, and the embedder, if there is one."""

    user_id: int
    travel_times: TravelTimes
    embedder: QueryEmbedder | None = None


async def _shared_point(
    session: AsyncSession, context: ToolContext, args: SearchEventsInput | BuildItineraryInput
) -> dict[str, float]:
    """The `lat` and `lon` a call with `near_me` measures from; nothing for any other call."""
    if not args.near_me:
        return {}
    if args.near is not None:
        raise ValueError("Pass `near` or near_me, not both.")
    point = await location.shared_point(session, context.user_id)
    if point is None:
        raise location.NoLocation()
    return {"lat": point.lat, "lon": point.lon}


async def _search_events(
    session: AsyncSession, context: ToolContext, args: SearchEventsInput
) -> dict[str, Any]:
    arguments = args.model_dump(exclude={"near_me"})
    arguments |= await _shared_point(session, context, args)
    text = arguments.pop("query", None)
    if text is not None and context.embedder is not None:
        arguments["query"] = await context.embedder(text)
    result = await q.search_events(session, **arguments)
    return {**asdict(result), "truncated": result.total > len(result.events)}


async def _get_events(
    session: AsyncSession, _context: ToolContext, args: GetEventsInput
) -> dict[str, Any]:
    found = await q.get_events(session, args.ids)
    returned = {detail.id for detail in found}
    asked = [q.event_id(q.parse_event_id(i)) for i in args.ids]  # e:012 is e:12
    return {
        "events": [asdict(detail) for detail in found],
        "not_found": [i for i in dict.fromkeys(asked) if i not in returned],
    }


async def _build_itinerary(
    session: AsyncSession, context: ToolContext, args: BuildItineraryInput
) -> dict[str, Any]:
    arguments = args.model_dump(exclude={"near_me"})
    arguments |= await _shared_point(session, context, args)
    built = await itinerary.build_itinerary(session, **arguments, travel_times=context.travel_times)
    return asdict(built)


async def _remember(
    session: AsyncSession, context: ToolContext, args: RememberInput
) -> dict[str, Any]:
    fact_id = await profile.remember(session, context.user_id, **args.model_dump())
    return {"id": fact_id, "replaced": args.replaces}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input: type[BaseModel]
    run: Callable[[AsyncSession, ToolContext, Any], Awaitable[dict[str, Any]]]
    writes: bool = False

    def definition(self, tenant: Tenant) -> ToolDefinition:
        """The tool as `tenant`'s curator is sent it. `strict` is left unset, so it is not sent:
        Bedrock's Messages endpoint has none (CLAUDE.md § 5), and the input is validated here
        instead."""
        schema = flat_schema(self.input)
        near = schema["properties"].get("near")
        if near is not None:
            near["description"] = near_description(tenant)  # in place: the key keeps its order
        return ToolDefinition(
            name=self.name, description=self.description, parameters_json_schema=schema
        )


def near_description(tenant: Tenant) -> str:
    """How a tool's `near` is described to the model: in the words the tenant's people use for a
    place."""
    within = tenant.places.within_example
    example = f" ('{within}')" if within is not None else ""
    return (
        f"Where the user will be, as they named it: {tenant.places.kinds}. Distances are measured "
        "from it and the nearest come first. 'name, within' picks one of two places of a "
        f"name{example}."
    )


SEARCH_DESCRIPTION = (
    "Exhibitions and events on at some point between two dates, as one list: an event on "
    "several dates is a row for each. Each row: id (e:12), kind, the source's own category, "
    "title, venue, start and end (no end: an exhibition that may still be on), ends_in_days "
    "(from date_from), distance_km (with `near` or near_me; null for items shown elsewhere "
    "or online), at_venue, is_free (null: unknown, not free), artists, media, themes. No "
    "descriptions: get_events has those. `total` is how many matched; `truncated` means the "
    "list was cut. `near` in the result is the place the name was taken to mean. A name that "
    "matches nothing, or several places far apart, is an error listing the candidates."
)
SEARCH = Tool("search_events", SEARCH_DESCRIPTION, SearchEventsInput, _search_events)
RANKED_SEARCH = Tool("search_events", SEARCH_DESCRIPTION, RankedSearchEventsInput, _search_events)

TOOLS = (
    SEARCH,
    Tool(
        "get_events",
        "Everything held on up to 10 ids from search_events: its description, if it has one "
        "(description_origin `generated`: our English summary of the venue's page; `owner`: "
        "the venue's own words), dates, start time, price, the item's own page, the exhibition "
        "an event is part_of, and the venue's name, address and website. Ids that name nothing "
        "are listed in `not_found`.",
        GetEventsInput,
        _get_events,
    ),
    Tool(
        "build_itinerary",
        "One day's visit from the ids you chose: a stop per venue, in the order to go (nearest "
        "first, each timed event kept to its time). Each stop: venue, ids, arrive and stay_minutes "
        "(suggested; arrive is null past midnight), fixed_at (when its event starts; null: any "
        "time that day), tight (true: little time to make its event), leg (the way from the stop "
        "before, or from where the day starts; null: the day starts here) and directions_url "
        "(that way in Google Maps, with live public transport times; null: they are already "
        "there). A leg: walk_km and walk_minutes, both estimates, transit_minutes (null: not "
        "known) and planned_by (`walk` or `transit`: which one arrive allows for). `near` in the "
        "result is the place the name was taken to mean; without `near` or near_me the day starts "
        "at one of the stops. An id that cannot be visited that day is an error that says why, "
        "for every such id at once.",
        BuildItineraryInput,
        _build_itinerary,
    ),
    Tool(
        "remember",
        "Keep one fact about this person for future conversations, under a topic. Returns its "
        "id. With `replaces`, the fact of that id (from the context block or an earlier "
        "remember) is dropped from the profile in favour of this one.",
        RememberInput,
        _remember,
        writes=True,
    ),
)
# With semantic ranking: the same tools, `search_events` taking a `query`.
RANKED_TOOLS = (RANKED_SEARCH, *TOOLS[1:])


@lru_cache
def tool_definitions(tenant: Tenant, *, ranked: bool = False) -> tuple[ToolDefinition, ...]:
    """What `tenant`'s curator is sent, in a fixed order: tools render first, so they head the
    cached prefix. `ranked`: `search_events` takes a `query`."""
    return tuple(tool.definition(tenant) for tool in (RANKED_TOOLS if ranked else TOOLS))


@dataclass(frozen=True)
class ToolResult:
    content: str  # JSON on success, a sentence the model can act on when `is_error`
    is_error: bool = False

    def part(self, call: ToolCallPart) -> ToolReturnPart:
        """The part that answers `call`. An error is `outcome='retried'`, as the forced-tool
        retries send theirs (`llm/tools.py`): Pydantic AI sends it as a `tool_result` with
        `is_error: true` and our sentence unchanged (ADR 0002, Q8). `RetryFeedbackPart` cannot
        stand in: it answers no tool call, and the Messages API refuses a `tool_use` left
        without its `tool_result`."""
        return ToolReturnPart(
            tool_name=call.tool_name,
            content=self.content,
            tool_call_id=call.tool_call_id,
            outcome="retried" if self.is_error else "success",
        )


def to_json(value: Any) -> str:
    """Compact JSON: these results are paid for as input tokens on every later call."""
    return json.dumps(value, default=_json_default, ensure_ascii=False, separators=(",", ":"))


def _json_default(value: Any) -> Any:
    if isinstance(value, date | time):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


class CuratorTools:
    """Runs one tool call for one user, each in its own transaction: read-only, except for a tool
    that writes, and that one only ever about this user. With an `embedder`, `search_events`
    takes a `query`; `definitions` is what `tenant`'s model must be sent to match."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        user_id: int,
        tenant: Tenant,
        embedder: QueryEmbedder | None = None,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._context = ToolContext(user_id, TRAVEL_TIMES[tenant.travel_times], embedder)
        tools = TOOLS if embedder is None else RANKED_TOOLS
        self._tools = {tool.name: tool for tool in tools}
        self.definitions = tool_definitions(tenant, ranked=embedder is not None)

    async def __call__(self, name: str, tool_input: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"No tool is called {name!r}; use {', '.join(self._tools)}.", True)
        try:
            args = tool.input.model_validate(tool_input)
        except ValidationError as exc:
            return ToolResult(f"Invalid input: {validation_feedback(exc)}", True)
        try:
            # A refusal raised inside rolls the transaction back, so it leaves nothing written.
            async with self._sessionmaker() as session, session.begin():
                if not tool.writes:
                    await session.execute(text("SET TRANSACTION READ ONLY"))
                return ToolResult(to_json(await tool.run(session, self._context, args)))
        except ValueError as exc:  # refusals: UnresolvedPlace, ItineraryRefused, UnknownFact…
            return ToolResult(str(exc), True)
