"""The curator over HTTP: what every client talks to (PLAN.md § 8, PR 34).

    uv run uvicorn art_curator.api.main:app    # 127.0.0.1:8000

The backend never learns what a client is (CLAUDE.md § 3): a user is `(client, user)`, two opaque
strings, and the API holds no client types. Every route wants a client's key, and the key decides
`client`; a request names only the user, by that client's id for them (`api/auth.py`). The API is
bound to localhost until P8.

A person is admitted before the API does anything for them: `POST /users/{user}/admission` with an
invite code makes them a user, and every other route that names someone answers 403 `not_admitted`
until it has, or once they are revoked (`agent/admission.py`). Only forgetting wants no admission.

Two limits hold until the next midnight in the tenant's timezone (`agent/limits.py`). `POST /chat`
answers 429 `daily_limit` to someone who has had `USER_TURNS_PER_DAY` turns, and 503
`budget_exhausted` to everyone once the day's chat has cost `CHAT_BUDGET_USD_PER_DAY`, each with a
`Retry-After`.

`POST /chat` answers one message as Server-Sent Events, each a JSON object:

    status  {"tool": "search_events"}      a tool is about to run
    text    {"text": "Two shows"}          the next piece of the reply, as the model writes it
    done    {"message_id": 41, "iteration_count": 1, "stop_reason": "end_turn"}
    error   {"error": "ModelAPIError", "message": "..."}

`done` or `error` is always the last event. The turn is saved just before `done`, and
`message_id` is the reply `POST /feedback` rates. A turn that fails, or whose client disconnects
before `done`, saves nothing and leaves the conversation as it was; its model calls are recorded
all the same (`Curator.events`). Thinking is never sent. The stream sends a keep-alive comment
every 15 s of silence, so a long think does not look like a dead connection.

Every model call the API makes waits its turn under `REQUESTS_PER_MINUTE` (`get_pacer`), so a
turn that would be one call too many in a minute takes longer instead of failing.

`PUT /users/{user}/location` keeps where the person is on their open conversation, with
no model call. The next turn is told a location was shared, and `search_events(near_me=true)`
measures from it; the coordinates never reach the model (`agent/location.py`).

`GET /about` says whose deployment this is: the tenant's name, region and languages, and the
branding a client shows (`tenant.py`). A chat client sets its own profile and greetings from it,
so it names no tenant itself.

`POST /ingest/batches` loads one batch (`contract.py`, ADR 0004) as `cli load` does, for a client
listed in `INGEST_CLIENTS` and no other. It answers with the loader's report once the load is
committed. A batch that does not parse, or that carries text the tenant takes none of, is a 422 and
writes nothing. An item whose venue or parent is not loaded is left out and named in the report's
`errors`, and the rest is committed: a 200, so a pipeline must read `errors`. With `EMBED_MODEL`
set, what changed is embedded after the response.

The curator's system prompt is the version `PROMPT_LABEL` names in Langfuse, or the copy in git
(`obs/prompt_store.py`, ADR 0006). It is read once before the API serves and every minute after, by
a task that runs for as long as the API does, and Langfuse being down changes nothing but the log.
A turn keeps the version it began with. `GET /health` names the version served now.

`DELETE /users/{user}/profile` forgets the person: the database at once, then their
Langfuse traces, after the response. What Langfuse does not take then is sent again by a task that
runs for as long as the API does (`obs/turn_traces.py`).
"""

import asyncio
import logging
from collections.abc import AsyncIterable, AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Request,
    Response,
    status,
)
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.telemetry import TelemetryConfig
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent.location import Point
from art_curator.agent.loop import TextDelta, ToolRunning, TurnDone, curator_for
from art_curator.agent.prompt import local_today
from art_curator.agent.store import ConversationStore
from art_curator.api.auth import Caller, NamedUser, ingest_caller, named_user, principal
from art_curator.config import Settings, get_settings
from art_curator.contract import Batch
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.ingest import embedding
from art_curator.ingest.load import (
    ContentPolicyError,
    LoadPolicy,
    LoadReport,
    load,
    tenant_policy,
)
from art_curator.llm.client import LlmClient, RequestPacer, db_history, get_llm_client
from art_curator.llm.spec import ModelSpec
from art_curator.obs import telemetry
from art_curator.obs.prompt_store import PromptStore, get_prompt_store
from art_curator.obs.turn_traces import (
    erase_forgotten,
    erase_forgotten_periodically,
    trace_recorder,
)
from art_curator.tenant import Branding, Tenant, get_tenant

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if not settings.api_client_keys:
        raise RuntimeError(
            "API_CLIENT_KEYS is not set: the API has no unauthenticated mode. "
            "`art_curator.cli api-key NAME` makes a client's key and its entry"
        )
    get_tenant()  # refuses to start without TENANT_CONFIG, or with a file that is not one
    prompts = get_prompt_store()
    await prompts.refresh()  # at most FETCH_TIMEOUT_S; failing, the API starts on the git copy
    tasks = [asyncio.create_task(erase_forgotten_periodically(get_sessionmaker(), settings))]
    if prompts.label is not None:
        tasks.append(asyncio.create_task(prompts.refresh_periodically()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


def _is_health_check(scope: MutableMapping[str, Any]) -> bool:
    return scope.get("path") == "/health"


# FastAPI traces every request itself. Compose's health check asks GET /health every 10 s: traced,
# its 8,600 traces a day would bury the chats in Langfuse and spend a cloud project's quota.
API_TELEMETRY: TelemetryConfig = {"exclude": _is_health_check}

# No /docs or /openapi.json: FastAPI serves them outside the app's dependencies, so they would be
# the only routes no key guards.
app = FastAPI(
    title="The Art Curator",
    lifespan=lifespan,
    dependencies=[Depends(principal)],
    openapi_url=None,
    telemetry=API_TELEMETRY,
)

Sessions = Annotated[async_sessionmaker[AsyncSession], Depends(get_sessionmaker)]
TenantDep = Annotated[Tenant, Depends(get_tenant)]
Prompts = Annotated[PromptStore, Depends(get_prompt_store)]


def get_store(sessions: Sessions, tenant: TenantDep) -> ConversationStore:
    return ConversationStore(sessions, timezone=tenant.timezone)


Store = Annotated[ConversationStore, Depends(get_store)]
# A client's id for a person, in a body and in a path. 255: as long as an OIDC `sub` may be.
MAX_USER_LENGTH = 255
UserId = Annotated[str, Field(min_length=1, max_length=MAX_USER_LENGTH)]
PathUserId = Annotated[str, Path(min_length=1, max_length=MAX_USER_LENGTH)]


@lru_cache
def get_pacer() -> RequestPacer:
    """The API's one pacer, shared by every turn it runs. Bedrock's quota is per model per minute
    (Opus 4.6: 5 on this account, CLAUDE.md, Current state), not per turn, and the API is the
    first caller that can run two turns at once.

    Its first call to a model also counts the calls other processes (an eval run, `cli chat`)
    made in the minute before, from `llm_calls`. After that it counts only its own."""
    settings = get_settings()
    return RequestPacer(settings.requests_per_minute, history=db_history(get_sessionmaker()))


def get_paced_llm(
    llm: Annotated[LlmClient, Depends(get_llm_client)],
    pacer: Annotated[RequestPacer, Depends(get_pacer)],
) -> LlmClient:
    """The model client a turn uses. A call over the quota waits for the minute to make room,
    and the stream's keep-alives hold the connection open meanwhile."""
    llm.pacer = pacer  # the same client and pacer on every request: set once, then unchanged
    return llm


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: UserId  # the client's id for the person
    text: str = Field(min_length=1, max_length=4000)
    # Talk as if today were this day, as `cli chat --today`: for tests and replays. A conversation
    # opened on another day ends, and the new one's calendar starts here.
    today: date | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: UserId
    message_id: int  # from the reply's `done` event
    rating: Literal["good", "bad"]


class LocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lat: float = Field(ge=-90, le=90, allow_inf_nan=False)
    lon: float = Field(ge=-180, le=180, allow_inf_nan=False)
    # As on `ChatRequest`: the day the conversation that keeps the point is on.
    today: date | None = None


class AdmissionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # No limits on its shape: a code that cannot be right is refused like any wrong one.
    code: str


class ProfileFact(BaseModel):
    id: int
    topic: str
    fact: str


class About(BaseModel):
    name: str
    region: str
    languages: list[str]  # most used first
    timezone: str  # where the day a limit resets on begins and ends
    branding: Branding


class IngestResult(BaseModel):
    dry_run: bool  # true: every write ran, and was rolled back
    rows_changed: int  # 0 for a batch that says nothing new
    report: LoadReport


class Health(BaseModel):
    status: Literal["ok"]
    # The migrations the database is at, one a branch (`core`, and `graf` where the GRAF pipeline
    # runs), sorted and joined by commas. Migrations run from the host, not the image, so a
    # database left behind the code shows here first.
    database_revision: str
    chat_model: str  # provider:model_id, as CHAT_MODEL names it
    requests_per_minute: int  # what the API paces its model calls to
    # The system prompt a turn begun now is given: `curator-system@12` from Langfuse, or
    # `curator-system@git-1a2b3c4d`, the copy in git. Only what is served: an outage shows in the
    # log, not here, since the API serves through it.
    prompt: str


@app.get("/health")
async def health(
    sessions: Sessions, settings: Annotated[Settings, Depends(get_settings)], prompts: Prompts
) -> Health:
    """Whether the API can serve a turn: it is up, the key is listed and the database is
    migrated. 503 if the database is unreachable or not migrated. Guarded like every route."""
    try:
        async with sessions() as session:
            revision = await session.scalar(
                sql("SELECT string_agg(version_num, ',' ORDER BY version_num) FROM alembic_version")
            )
    except Exception as exc:
        log.exception("health check could not read the database")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            f"Database unreachable or not migrated ({type(exc).__name__})",
        ) from exc
    if revision is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Database not migrated")
    return Health(
        status="ok",
        database_revision=revision,
        chat_model=str(settings.chat_model),
        requests_per_minute=settings.requests_per_minute,
        prompt=str(prompts.current.ref),
    )


@app.get("/about")
async def about(tenant: TenantDep) -> About:
    """Whose deployment this is, and what a client shows of it. Guarded like every route."""
    return About(
        name=tenant.name,
        region=tenant.region,
        languages=list(tenant.languages),
        timezone=tenant.timezone,
        branding=tenant.branding,
    )


# The `detail` of the 403 for someone with no admission: clients tell it from other refusals by it.
NOT_ADMITTED = "not_admitted"
# The status for each reason `/chat` may not begin a turn today; the reason is the `detail`.
LIMIT_STATUS = {
    "daily_limit": status.HTTP_429_TOO_MANY_REQUESTS,
    "budget_exhausted": status.HTTP_503_SERVICE_UNAVAILABLE,
}


async def admitted(store: ConversationStore, named: NamedUser) -> int:
    """The user's id, or a 403 if they are not admitted."""
    user_id = await store.find_admitted(named.client, named.external_id)
    if user_id is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, NOT_ADMITTED)
    return user_id


# Who each request acts as. Dependencies, so a refusal comes before `/chat`'s stream starts, while
# it can still be a status code.
async def chat_user(
    request: ChatRequest,
    caller: Caller,
    store: Store,
    settings: Annotated[Settings, Depends(get_settings)],
) -> int:
    """The user whose turn this is, with the turn counted. Refused, in this order: someone not
    admitted, then anyone once the day's budget is spent, then someone who has had their turns."""
    user_id = await admitted(store, named_user(caller, request.user))
    refused = await store.begin_turn(
        user_id,
        default_turns_per_day=settings.user_turns_per_day,
        budget_usd=settings.chat_budget_usd_per_day,
    )
    if refused is not None:
        raise HTTPException(
            LIMIT_STATUS[refused.reason],
            refused.reason,
            {"Retry-After": str(refused.retry_after_s)},
        )
    return user_id


async def feedback_user(request: FeedbackRequest, caller: Caller, store: Store) -> int:
    return await admitted(store, named_user(caller, request.user))


def path_user(user: PathUserId, caller: Caller) -> NamedUser:
    return named_user(caller, user)


PathUser = Annotated[NamedUser, Depends(path_user)]


async def admitted_path_user(named: PathUser, store: Store) -> int:
    return await admitted(store, named)


AdmittedPathUser = Annotated[int, Depends(admitted_path_user)]


@app.post("/users/{user}/admission", status_code=status.HTTP_204_NO_CONTENT)
async def redeem_invite(named: PathUser, request: AdmissionRequest, store: Store) -> Response:
    """Admit the person with an invite code. 403 `not_admitted` if it is unknown, used or expired,
    without saying which. Someone already admitted gets a 204 whatever the code, and does not use
    it up: so an empty code only asks whether they are."""
    if not await store.redeem(named.client, named.external_id, request.code):
        raise HTTPException(status.HTTP_403_FORBIDDEN, NOT_ADMITTED)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/chat", response_class=EventSourceResponse)
async def chat(
    request: ChatRequest,
    user_id: Annotated[int, Depends(chat_user)],
    store: Store,
    sessions: Sessions,
    llm: Annotated[LlmClient, Depends(get_paced_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
    tenant: TenantDep,
    prompts: Prompts,
) -> AsyncIterable[ServerSentEvent]:
    """Answer `text` in the user's open conversation (a new one if it expired), as events, with
    the prompt served as it begins."""
    try:
        stored = await store.current(user_id, request.today or local_today(tenant.timezone))
        curator = curator_for(
            llm,
            sessions,
            user_id,
            tenant=tenant,
            prompt=prompts.current,
            model=settings.chat_model,
            effort=settings.chat_effort,
            embed_model=settings.embed_model,
            record_trace=trace_recorder(sessions, user_id, settings),
        )
        events = curator.events(stored.conversation, request.text, notes=stored.notes)
        with telemetry.conversation_attributes(stored.id, user_id):
            async for event in events:
                match event:
                    case ToolRunning(name):
                        yield ServerSentEvent(event="status", data={"tool": name})
                    case TextDelta(text):
                        yield ServerSentEvent(event="text", data={"text": text})
                    case TurnDone(turn):
                        message_id = await store.save(stored, turn)
                        done = {
                            "message_id": message_id,
                            "iteration_count": turn.iteration_count,
                            "stop_reason": turn.stop_reason,
                        }
                        yield ServerSentEvent(event="done", data=done)
    except Exception as exc:  # the stream has begun: the status code is already 200
        log.exception("chat turn failed")
        error = {"error": type(exc).__name__, "message": str(exc)}
        yield ServerSentEvent(event="error", data=error)


@app.post("/feedback", status_code=status.HTTP_204_NO_CONTENT)
async def feedback(
    request: FeedbackRequest,
    user_id: Annotated[int, Depends(feedback_user)],
    store: Store,
) -> Response:
    """Rate one reply; a second verdict on it replaces the first."""
    if not await store.rate_reply(user_id, request.message_id, request.rating):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such reply in this user's conversations")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.put("/users/{user}/location", status_code=status.HTTP_204_NO_CONTENT)
async def share_location(
    user_id: AdmittedPathUser, request: LocationRequest, store: Store, tenant: TenantDep
) -> Response:
    """Keep where the user is on their open conversation (a new one if it expired), replacing
    any location shared before; it goes when the conversation ends. No model call."""
    point = Point(lat=request.lat, lon=request.lon)
    await store.share_location(user_id, request.today or local_today(tenant.timezone), point)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/users/{user}/profile")
async def profile(user_id: AdmittedPathUser, store: Store) -> list[ProfileFact]:
    """What is remembered about the user, as their next conversation will open with it."""
    facts = await store.remembered(user_id)
    return [ProfileFact(id=f.id, topic=f.topic, fact=f.fact) for f in facts]


@app.delete("/users/{user}/profile", status_code=status.HTTP_204_NO_CONTENT)
async def forget(
    named: PathUser,
    store: Store,
    sessions: Sessions,
    settings: Annotated[Settings, Depends(get_settings)],
    background: BackgroundTasks,
) -> Response:
    """Delete the user and everything kept about them: profile, conversations, messages,
    feedback and their admission; then, after the response, their Langfuse traces. Wants no
    admission: a revoked person may still be forgotten."""
    user_id = await store.find_user(named.client, named.external_id)
    if user_id is not None:
        await store.forget(user_id)
        background.add_task(erase_forgotten, sessions, settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.delete("/users/{user}/conversation", status_code=status.HTTP_204_NO_CONTENT)
async def close_conversation(user_id: AdmittedPathUser, store: Store) -> Response:
    """End the user's open conversation: their next message starts a new one."""
    await store.close(user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- loading data (ADR 0004) ---------------------------------------------------------------------


async def sent_batch(request: Request) -> Batch:
    """The request's body as a batch, parsed as `cli load` parses a file, so one batch has one
    `content_hash` whichever way it came. Read here and not declared as the route's body: FastAPI
    reads a declared body before it checks the key, and a batch can be large. The 422 says where
    each problem is, and does not send the tenant's own text back."""
    try:
        return Batch.model_validate_json(await request.body())
    except ValidationError as exc:
        problems = exc.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problems) from exc


# One embedding run at a time: a second, started by the next batch, would find the first's items
# not embedded yet and pay for them again.
_embedding_run = asyncio.Lock()


async def embed_loaded(
    sessions: async_sessionmaker[AsyncSession], llm: LlmClient, model: ModelSpec
) -> None:
    """Embed what a load changed, after its response is sent. Paced with the API's other calls,
    so it can take minutes. A failure is logged and loses nothing: the next load, or `cli embed`,
    embeds whatever is still missing."""
    async with _embedding_run:
        try:
            outcome = await embedding.embed_changed(sessions, llm, model)
        except Exception:
            log.exception("embedding after a load failed")
            return
    if outcome.run.stopped:
        log.error("embedding after a load stopped: %s", outcome.run.stopped)


@app.post("/ingest/batches", dependencies=[Depends(ingest_caller)])
async def ingest_batch(
    batch: Annotated[Batch, Depends(sent_batch)],
    policy: Annotated[LoadPolicy, Depends(tenant_policy)],
    sessions: Sessions,
    llm: Annotated[LlmClient, Depends(get_paced_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
    background: BackgroundTasks,
    dry_run: bool = False,
) -> IngestResult:
    """Load one batch and say what changed. `?dry_run=true` runs every write and rolls it back."""
    async with sessions() as session:
        try:
            report = await load(session, batch, policy)
        except ContentPolicyError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        await (session.rollback() if dry_run else session.commit())
    if settings.embed_model is not None and not dry_run:
        background.add_task(embed_loaded, sessions, llm, settings.embed_model)
    return IngestResult(dry_run=dry_run, rows_changed=report.rows_changed, report=report)
