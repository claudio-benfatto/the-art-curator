"""The curator over HTTP: what every client talks to (PLAN.md § 8, PR 34).

    uv run uvicorn art_curator.api.main:app    # 127.0.0.1:8000

The backend never learns what a client is (CLAUDE.md § 3): a user is `(client, user)`, two opaque
strings the client picks, and the API holds no client types. One bearer token per deployment,
`API_TOKEN`, guards every route; the API is bound to localhost until P7.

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

`PUT /users/{client}/{user}/location` keeps where the person is on their open conversation, with
no model call. The next turn is told a location was shared, and `search_events(near_me=true)`
measures from it; the coordinates never reach the model (`agent/location.py`).

`DELETE /users/{client}/{user}/profile` forgets the person: the database at once, then their
Langfuse traces, after the response. What Langfuse does not take then is sent again by a task that
runs for as long as the API does (`obs/turn_traces.py`).
"""

import asyncio
import logging
import secrets
from collections.abc import AsyncIterable, AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Path, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.telemetry import TelemetryConfig
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent.location import Point
from art_curator.agent.loop import TextDelta, ToolRunning, TurnDone, curator_for
from art_curator.agent.prompt import local_today
from art_curator.agent.store import ConversationStore
from art_curator.config import Settings, get_settings
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.llm.client import LlmClient, RequestPacer, db_history, get_llm_client
from art_curator.obs import telemetry
from art_curator.obs.turn_traces import (
    erase_forgotten,
    erase_forgotten_periodically,
    trace_recorder,
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.api_token is None:
        raise RuntimeError("API_TOKEN is not set: the API has no unauthenticated mode")
    erasing = asyncio.create_task(erase_forgotten_periodically(get_sessionmaker(), settings))
    try:
        yield
    finally:
        erasing.cancel()
        await asyncio.gather(erasing, return_exceptions=True)
        telemetry.setup_telemetry().force_flush()
        await get_engine().dispose()


_bearer = HTTPBearer(auto_error=False)


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Every route's guard: the request carries `Authorization: Bearer <API_TOKEN>`."""
    if settings.api_token is None:  # lifespan refuses to start; this covers an app run without it
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_TOKEN is not set")
    expected = settings.api_token.get_secret_value().encode()
    sent = credentials.credentials.encode() if credentials else b""
    if not secrets.compare_digest(sent, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Bad or missing token", {"WWW-Authenticate": "Bearer"}
        )


def _is_health_check(scope: MutableMapping[str, Any]) -> bool:
    return scope.get("path") == "/health"


# FastAPI traces every request itself. Compose's health check asks GET /health every 10 s: traced,
# its 8,600 traces a day would bury the chats in Langfuse and spend a cloud project's quota.
API_TELEMETRY: TelemetryConfig = {"exclude": _is_health_check}

# No /docs or /openapi.json: FastAPI serves them outside the app's dependencies, so they would be
# the only routes the token does not guard.
app = FastAPI(
    title="The Art Curator",
    lifespan=lifespan,
    dependencies=[Depends(require_token)],
    openapi_url=None,
    telemetry=API_TELEMETRY,
)

Sessions = Annotated[async_sessionmaker[AsyncSession], Depends(get_sessionmaker)]


def get_store(sessions: Sessions) -> ConversationStore:
    return ConversationStore(sessions)


Store = Annotated[ConversationStore, Depends(get_store)]
Name = Annotated[str, Field(min_length=1, max_length=200)]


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

    client: Name  # opaque: "cli", say
    user: Name  # the client's id for the person
    text: str = Field(min_length=1, max_length=4000)
    # Talk as if today were this day, as `cli chat --today`: for tests and replays. A conversation
    # opened on another day ends, and the new one's calendar starts here.
    today: date | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client: Name
    user: Name
    message_id: int  # from the reply's `done` event
    rating: Literal["good", "bad"]


class LocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lat: float = Field(ge=-90, le=90, allow_inf_nan=False)
    lon: float = Field(ge=-180, le=180, allow_inf_nan=False)
    # As on `ChatRequest`: the day the conversation that keeps the point is on.
    today: date | None = None


class ProfileFact(BaseModel):
    id: int
    topic: str
    fact: str


class Health(BaseModel):
    status: Literal["ok"]
    # The migration the database is at. Migrations run from the host, not the image, so a
    # database left behind the code shows here first.
    database_revision: str
    chat_model: str  # provider:model_id, as CHAT_MODEL names it
    requests_per_minute: int  # what the API paces its model calls to


@app.get("/health")
async def health(
    sessions: Sessions, settings: Annotated[Settings, Depends(get_settings)]
) -> Health:
    """Whether the API can serve a turn: it is up, the token is right and the database is
    migrated. 503 if the database is unreachable or not migrated. Guarded like every route."""
    try:
        async with sessions() as session:
            revision = await session.scalar(sql("SELECT version_num FROM alembic_version"))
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
    )


@app.post("/chat", response_class=EventSourceResponse)
async def chat(
    request: ChatRequest,
    store: Store,
    sessions: Sessions,
    llm: Annotated[LlmClient, Depends(get_paced_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterable[ServerSentEvent]:
    """Answer `text` in the user's open conversation (a new one if it expired), as events."""
    try:
        user_id = await store.user(request.client, request.user)
        stored = await store.current(user_id, request.today or local_today())
        curator = curator_for(
            llm,
            sessions,
            user_id,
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
async def feedback(request: FeedbackRequest, store: Store) -> Response:
    """Rate one reply; a second verdict on it replaces the first."""
    user_id = await store.find_user(request.client, request.user)
    if user_id is None or not await store.rate_reply(user_id, request.message_id, request.rating):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such reply in this user's conversations")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# A route that creates the user takes the names as `ChatRequest` does.
PathName = Annotated[str, Path(min_length=1, max_length=200)]


@app.put("/users/{client}/{user}/location", status_code=status.HTTP_204_NO_CONTENT)
async def share_location(
    client: PathName, user: PathName, request: LocationRequest, store: Store
) -> Response:
    """Keep where the user is on their open conversation (a new one if it expired), replacing
    any location shared before; it goes when the conversation ends. No model call."""
    user_id = await store.user(client, user)
    point = Point(lat=request.lat, lon=request.lon)
    await store.share_location(user_id, request.today or local_today(), point)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/users/{client}/{user}/profile")
async def profile(client: str, user: str, store: Store) -> list[ProfileFact]:
    """What is remembered about the user, as their next conversation will open with it."""
    user_id = await store.find_user(client, user)
    facts = await store.remembered(user_id) if user_id is not None else []
    return [ProfileFact(id=f.id, topic=f.topic, fact=f.fact) for f in facts]


@app.delete("/users/{client}/{user}/profile", status_code=status.HTTP_204_NO_CONTENT)
async def forget(
    client: str,
    user: str,
    store: Store,
    sessions: Sessions,
    settings: Annotated[Settings, Depends(get_settings)],
    background: BackgroundTasks,
) -> Response:
    """Delete the user and everything kept about them: profile, conversations, messages and
    feedback; then, after the response, their Langfuse traces."""
    user_id = await store.find_user(client, user)
    if user_id is not None:
        await store.forget(user_id)
        background.add_task(erase_forgotten, sessions, settings)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.delete("/users/{client}/{user}/conversation", status_code=status.HTTP_204_NO_CONTENT)
async def close_conversation(client: str, user: str, store: Store) -> Response:
    """End the user's open conversation: their next message starts a new one."""
    user_id = await store.find_user(client, user)
    if user_id is not None:
        await store.close(user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
