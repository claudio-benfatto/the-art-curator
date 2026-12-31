"""Everything `cli eval-curation` does around the scorer (PLAN.md § 8, P3), scenario by scenario:

1. A throwaway user (`users.client = "eval"`) with the scenario's profile remembered for it, so the
   context block lists those facts and `remember` has someone to write about.
2. The scenario's `location`, if it has one, shared through `ConversationStore.share_location` as
   `PUT …/location` does. The conversation is then opened by `ConversationStore.current`, as for
   `/chat`: its context block, and the `LOCATION_SHARED` note the first turn opens with.
3. The conversation, in memory from there on, through `Curator.turn` with the curator's own tools
   over the live database: what a person on `cli chat` would get the same day. Each turn is its
   own trace, as in `cli chat`. Its row stays open and unsaved, so `near_me` reads the point off
   it every turn.
4. After each turn: what the tools returned (read off the turn's messages), the items the reply
   names (with a location, their distances from it, in SQL), their constraints checked in SQL,
   and the turn's model calls from `llm_calls`, where they are `eval_chat`.
5. With `judge_model`, one call over the whole conversation (`llm/curation_judge.py`), in a trace
   of its own.
6. The user is deleted, and its profile and conversation with it (`ON DELETE CASCADE`).

**The eval leaves nothing behind but `llm_calls`.** A call the endpoint refuses stops the run
there: what ran is reported, and the user is deleted all the same.
"""

import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import date

from pydantic_ai.exceptions import ModelAPIError
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent import profile
from art_curator.agent.location import Point
from art_curator.agent.loop import curator_for
from art_curator.agent.prompt import SystemPrompt
from art_curator.agent.store import ConversationStore
from art_curator.db.models import LlmCall, User
from art_curator.eval import curation
from art_curator.eval.curation import CallUsage, Constraints, Named, OffConstraint, ScenarioRun
from art_curator.llm import curation_judge
from art_curator.llm.client import LlmClient
from art_curator.llm.spec import ModelSpec
from art_curator.obs import telemetry
from art_curator.queries import events as q
from art_curator.tenant import Tenant

EVAL_CLIENT = "eval"  # what `users.client` says for the eval's throwaway users


async def unresolved_places(session: AsyncSession, names: Sequence[str]) -> list[str]:
    """Why each of the area constraints' places cannot be checked: a name that matches nothing,
    or several places far apart. Asked before any model is called."""
    problems = []
    for name in names:
        match = await q.resolve_place(session, name)
        if match.place is None:
            problems.append(str(q.UnresolvedPlace(name, match.candidates)))
    return problems


async def run_scenario(
    llm: LlmClient,
    sessions: async_sessionmaker[AsyncSession],
    scenario: curation.Scenario,
    *,
    tenant: Tenant,
    prompt: SystemPrompt,
    today: date,
    model: ModelSpec,
    effort: str,
    embed_model: ModelSpec | None,
    judge_model: ModelSpec | None,
) -> ScenarioRun:
    """Run `scenario` with `tenant`'s curator, given `prompt`, as a new user whose calendar starts
    on `today`, check every exchange, and judge the conversation if `judge_model` is given. With
    `embed_model`, the curator's searches may rank by a `query` (semantic ranking); without, it
    has the filters alone."""
    external_id = f"{scenario.id}-{uuid.uuid4().hex[:8]}"
    store = ConversationStore(sessions, timezone=tenant.timezone)
    user_id = await store.user(EVAL_CLIENT, external_id)
    waited_before = _quota_waits(llm)
    # The turns and the judge in one Langfuse session, named for the run of this scenario.
    session = telemetry.trace_attributes(session_id=f"eval-curation-{external_id}")
    try:
        with session:
            run = await _converse(
                llm,
                sessions,
                store,
                tenant,
                prompt,
                scenario,
                user_id,
                today,
                model,
                effort,
                embed_model,
            )
            if judge_model is not None and not run.stopped and run.exchanges:
                run = await _judge(llm, sessions, judge_model, tenant, run)
        return replace(run, waited_seconds=_quota_waits(llm) - waited_before)
    finally:
        async with sessions() as session, session.begin():
            await session.execute(delete(User).where(User.id == user_id))


async def _converse(
    llm: LlmClient,
    sessions: async_sessionmaker[AsyncSession],
    store: ConversationStore,
    tenant: Tenant,
    prompt: SystemPrompt,
    scenario: curation.Scenario,
    user_id: int,
    today: date,
    model: ModelSpec,
    effort: str,
    embed_model: ModelSpec | None,
) -> ScenarioRun:
    async with sessions() as session, session.begin():
        for fact in scenario.profile:
            await profile.remember(session, user_id, fact.topic, fact.fact)
    location = scenario.location
    if location is not None:
        await store.share_location(user_id, today, Point(location.lat, location.lon))
    opened = await store.current(user_id, today)
    conversation, context = opened.conversation, opened.conversation.context
    notes = opened.notes  # the first turn's: LOCATION_SHARED after a share, as the API sends it
    curator = curator_for(
        llm,
        sessions,
        user_id,
        tenant=tenant,
        prompt=prompt,
        model=model,
        effort=effort,
        embed_model=embed_model,
        record_trace=None,  # nobody's conversation: deleting its user keeps its traces
        purpose="eval_chat",  # not `chat`: a run must not use up the day's chat budget
    )

    exchanges = []
    stopped = ""
    for turn, constraints in zip(scenario.turns, scenario.constraints(today), strict=True):
        before = len(conversation.messages)
        started = time.perf_counter()
        waited_before = _quota_waits(llm)
        try:
            done = await curator.turn(conversation, turn.user, notes=notes)
        except ModelAPIError as exc:
            stopped = f"{type(exc).__name__}: {exc}"
            break
        notes = ()
        # What a person would wait: the turn without our own waits for the quota.
        seconds = time.perf_counter() - started - (_quota_waits(llm) - waited_before)

        uses = curation.tool_uses(conversation.messages[before:])
        uses_so_far = curation.tool_uses(conversation.messages)
        named = curation.named_items(done.reply, curation.seen_items(uses_so_far))
        itineraries = curation.current_itineraries(uses, uses_so_far)
        async with sessions() as session, session.begin():
            await session.execute(text("SET TRANSACTION READ ONLY"))
            if location is not None:
                named = await from_location(session, named, location)
            off = await off_constraint(session, named, constraints)
            hosts = curation.only_as_host(done.reply, named, uses_so_far)
            failures = curation.check_failures(turn.expect, uses, done.reply)
            failures += await near_failures(session, turn.expect, uses)
            calls = await usage(session, done.trace_id)
        exchanges.append(
            curation.Exchange(
                user=turn.user,
                constraints=constraints,
                expect=turn.expect,
                reply=done.reply,
                stop_reason=done.stop_reason,
                iteration_count=done.iteration_count,
                uses=tuple(uses),
                calls=tuple(calls),
                seconds=seconds,
                named=tuple(named),
                off=tuple(o for o in off if o.title not in hosts),
                off_as_host=tuple(o for o in off if o.title in hosts),
                itineraries=tuple(curation.presented_itineraries(done.reply, uses, itineraries)),
                wrong_links=tuple(curation.wrong_links(done.reply, itineraries)),
                failures=tuple(failures),
            )
        )

    async with sessions() as session:
        remembered = [f"{f.topic}: {f.fact}" for f in await profile.snapshot(session, user_id)]
    return ScenarioRun(scenario, context, tuple(exchanges), tuple(remembered), stopped=stopped)


def _quota_waits(llm: LlmClient) -> float:
    """Seconds the client's pacer has waited so far, in all; 0 with no pacer."""
    return llm.pacer.waited_seconds if llm.pacer is not None else 0.0


async def _judge(
    llm: LlmClient,
    sessions: async_sessionmaker[AsyncSession],
    model: ModelSpec,
    tenant: Tenant,
    run: ScenarioRun,
) -> ScenarioRun:
    with llm.tracer.start_as_current_span("eval-curation.judge") as span:
        trace_id, _ = telemetry.span_ids(span)
        try:
            verdicts = await curation_judge.judge_conversation(
                llm,
                model,
                tenant=tenant,
                persona=run.scenario.persona,
                context=run.context,
                exchanges=[curation_judge.Exchange(e.user, e.uses, e.reply) for e in run.exchanges],
            )
        except curation_judge.CurationJudgeError as exc:
            judged = replace(run, judge_error=str(exc))
        except ModelAPIError as exc:
            judged = replace(run, stopped=f"{type(exc).__name__}: {exc}")
        else:
            judged = replace(run, verdicts=tuple(verdicts))
    async with sessions() as session:
        return replace(judged, judge_calls=tuple(await usage(session, trace_id)))


async def off_constraint(
    session: AsyncSession, named: Sequence[Named], constraints: Constraints
) -> list[OffConstraint]:
    """Each named item that breaks one of `constraints`, once per constraint it breaks. Decided
    by `search_events` itself (CLAUDE.md § 8): an item meets a constraint if the search for that
    constraint returns any item under its title. That is the SQL the tool runs, so this checks
    that the curator kept to what was asked, not the SQL, which `tests/test_queries.py` does."""
    if not named:
        return []
    off = []
    for check in constraints.checks():
        rows = (await q.search_events(session, **check.arguments)).events
        meets = {row.id for row in rows if check.meets(row.end)}
        off += [
            OffConstraint(item.title, check.constraint)
            for item in named
            if not meets & set(item.ids)
        ]
    return off


async def from_location(
    session: AsyncSession, named: Sequence[Named], location: curation.Location
) -> list[Named]:
    """`named`, each at the distance of its nearest item from `location`, as `search_events`
    measures it from a shared point (CLAUDE.md § 8). The person is there, so the order check
    measures from there, whichever place the curator's searches measured from. An item with no
    venue on the map has no distance, as in a search."""
    if not named:
        return []
    rows = await q.search_events(
        session,
        date_from=curation.ANY_DAY_FROM,
        date_to=curation.ANY_DAY_TO,
        lat=location.lat,
        lon=location.lon,
        limit=curation.CHECK_LIMIT,
    )
    distance = {row.id: row.distance_km for row in rows.events if row.distance_km is not None}
    measured = []
    for item in named:
        found = [distance[id_] for id_ in item.ids if id_ in distance]
        measured.append(replace(item, distance_km=min(found) if found else None))
    return measured


# The resolver takes two places this close for one spot, so a search from either is a search
# from there: "Poblenou" the barri, or a venue in it.
SAME_SPOT_KM = q.MERGE_RADIUS_KM

_WITHIN = text(
    "SELECT ST_DWithin("
    "ST_SetSRID(ST_MakePoint(:lon_a, :lat_a), 4326)::geography, "
    "ST_SetSRID(ST_MakePoint(:lon_b, :lat_b), 4326)::geography, "
    ":metres)"
)


async def near_failures(
    session: AsyncSession, expect: curation.Expect, uses: Sequence[curation.ToolUse]
) -> list[str]:
    """The `searches_near` check: whether some successful search of the turn measured from
    within SAME_SPOT_KM of the place the scenario names. Distances in PostGIS, as everywhere
    (CLAUDE.md § 8). [] when the turn has no such check, or meets it."""
    if expect.searches_near is None:
        return []
    wanted = (await q.resolve_place(session, expect.searches_near)).place
    if wanted is None:  # `unresolved_places` refuses the scenarios before any run
        raise ValueError(f"searches_near {expect.searches_near!r} names no single place")
    origins = curation.search_origins(uses)
    for origin in origins:
        same_spot = await session.scalar(
            _WITHIN,
            {
                "lon_a": wanted.longitude,
                "lat_a": wanted.latitude,
                "lon_b": origin["longitude"],
                "lat_b": origin["latitude"],
                "metres": SAME_SPOT_KM * 1000,
            },
        )
        if same_spot:
            return []
    searched_from = ", ".join(origin["name"] for origin in origins) or "no place"
    return [f"did not search near {expect.searches_near} (searched near: {searched_from})"]


async def usage(session: AsyncSession, trace_id: str | None) -> list[CallUsage]:
    """The model calls recorded under `trace_id`, in the order they were made."""
    rows = await session.execute(
        select(
            LlmCall.input_tokens,
            LlmCall.cache_read_input_tokens,
            LlmCall.cache_creation_input_tokens,
            LlmCall.output_tokens,
            LlmCall.cost_usd,
            LlmCall.latency_ms,
            LlmCall.stop_reason,
        )
        .where(LlmCall.trace_id == trace_id)
        .order_by(LlmCall.id)
    )
    return [CallUsage(*row) for row in rows]
