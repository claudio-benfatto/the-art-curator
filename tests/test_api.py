"""The HTTP API (PLAN.md § 8, PR 34) and `cli chat --api`, over a stubbed model.

PR 34 must show the same conversation in-process and over HTTP: a turn begun by `cli chat` and
carried on by `cli chat --api` sends what two in-process turns would, byte for byte. Requests go
to the app in-process (`httpx2.ASGITransport`), so nothing listens on a port.

The tests without a database swap the conversation store for one in memory: the keys, request
validation, the event stream and a failed turn. The rest run on a migrated database (CI).

P4, PR 38: a location shared over HTTP is on the user's conversation exactly, the next turn is
told of it, `near_me` searches from it, and no request to the model contains it.

ADR 0003, step 2: each client has its own key, and the key decides whose users a request can
reach; a caller bound to one user can name no other. Step 3: nobody is answered before an invite
code has admitted them, and one code admits one person. Step 4: past a daily limit `/chat` answers
with a status and calls no model, and no request can move the day it counts in.

With Langfuse on, forgetting someone also deletes the traces of all their turns, failed ones
included, and nobody else's; Langfuse being down delays that and nothing else.
"""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from alembic import command
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.engine import URL
from typer.testing import CliRunner

from art_curator import cli
from art_curator.agent import loop
from art_curator.agent.limits import Refused
from art_curator.agent.location import Point
from art_curator.agent.loop import Conversation, Turn
from art_curator.agent.prompt import LOCATION_SHARED, conversation_context, git_prompt
from art_curator.agent.store import StoredConversation
from art_curator.agent.tools import CuratorTools
from art_curator.api import main
from art_curator.api.auth import Principal, key_hash, principal
from art_curator.api.main import API_TELEMETRY, app, get_pacer, get_store, lifespan
from art_curator.clients.api import (
    BudgetExhausted,
    ChatFailed,
    CuratorApi,
    DailyLimitReached,
    NotAdmitted,
    ReplyDone,
    TextChunk,
    ToolStatus,
    _server_sent_events,
)
from art_curator.config import get_settings
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.llm.client import RequestPacer, get_llm_client
from art_curator.obs.prompt_store import PromptStore, get_prompt_store
from art_curator.obs.telemetry import LangfuseTarget
from art_curator.obs.turn_traces import erase_forgotten
from art_curator.tenant import TenantConfigError
from tests.db import alembic_config, run_sql
from tests.langfuse_stub import LangfuseStub, PromptStub, exporting_to
from tests.llm_stub import ChatStub, StubLlm
from tests.tenants import CATALUNYA, HARBOUR, HARBOUR_FILE, TIMEZONE, system_prompt
from tests.test_agent import (
    ANSWER,
    CHAT,
    HERE,
    LOOKING,
    POINTS,
    TODAY,
    USER_ROWS,
    WEEKEND,
    FakeTools,
    NoDatabase,
    _clear_caches,
    coordinates_in,
    rows_of,
    serialized,
    text,
    thinking,
    tool_use,
    user_texts,
)
from tests.test_llm_client import FakeTime

KEY = "test-key"  # the client most tests are, listed as "test"
OTHER_KEY = "other-key"  # another client, listed as "other"
OPS_KEY = "ops-key"
CLIENT_KEYS = ",".join(
    f"{client}:{key_hash(key)}"
    for client, key in (("test", KEY), ("other", OTHER_KEY), ("ops", OPS_KEY))
)
BASE = "http://curator.test"


class MemoryStore:
    """The part of `ConversationStore` that `/chat` uses, in memory: one conversation a user,
    `codes` the invite codes not yet used, and every turn begun in `begun`, unless `refuse` says
    why not."""

    def __init__(self) -> None:
        self.users: dict[tuple[str, str], int] = {}  # the admitted
        self.codes: set[str] = set()
        self.refuse: Refused | None = None
        self.begun: list[int] = []  # whose turns were counted
        self.conversations: dict[int, StoredConversation] = {}
        self.saved: list[Turn] = []
        self.points: list[tuple[int, date, Point]] = []

    def admit(self, external_id: str, client: str = "test") -> None:
        self.users.setdefault((client, external_id), len(self.users) + 1)

    async def find_admitted(self, client: str, external_id: str) -> int | None:
        return self.users.get((client, external_id))

    async def redeem(self, client: str, external_id: str, code: str) -> bool:
        if (client, external_id) not in self.users and code in self.codes:
            self.codes.remove(code)
            self.admit(external_id, client)
        return (client, external_id) in self.users

    async def begin_turn(
        self, user_id: int, *, default_turns_per_day: int, budget_usd: Decimal
    ) -> Refused | None:
        if self.refuse is None:
            self.begun.append(user_id)
        return self.refuse

    async def current(self, user_id: int, today: date) -> StoredConversation:
        if user_id not in self.conversations:
            conversation = Conversation(conversation_context(today, TIMEZONE))
            self.conversations[user_id] = StoredConversation(
                user_id, conversation, saved=0, started_at=datetime.now(UTC)
            )
        return self.conversations[user_id]

    async def share_location(self, user_id: int, today: date, point: Point) -> None:
        self.points.append((user_id, today, point))

    async def save(self, stored: StoredConversation, turn: Turn) -> int:
        stored.saved = len(stored.conversation.messages)
        self.saved.append(turn)
        return 100 + len(self.saved)


@pytest.fixture
def api(monkeypatch) -> Iterator[StubLlm]:
    """The app with its clients' keys listed, the model stubbed and the tools faked; yields the
    stub."""
    monkeypatch.setenv("API_CLIENT_KEYS", CLIENT_KEYS)
    monkeypatch.setenv("CLI_API_KEY", KEY)
    _clear_caches()
    stub = ChatStub()
    app.dependency_overrides[get_llm_client] = lambda: stub.client
    # A quota no test reaches, and no `llm_calls` history to read; the pacing tests set their own.
    app.dependency_overrides[get_pacer] = lambda: RequestPacer(1000)
    monkeypatch.setattr(loop, "CuratorTools", lambda *_: FakeTools())
    yield stub
    app.dependency_overrides.clear()
    _clear_caches()


@pytest.fixture
def memory(api) -> MemoryStore:
    """No database: conversations in memory, and a test fails if anything reaches Postgres."""
    store = MemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_sessionmaker] = NoDatabase
    return store


def over_http[T](main: Callable[[CuratorApi], Awaitable[T]], *, key: str = KEY) -> T:
    """Run `main` with a client of the app holding `key`, in one event loop, then drop the loop's
    engine."""

    async def run() -> T:
        transport = httpx2.ASGITransport(app=app)
        try:
            async with CuratorApi(BASE, key, transport=transport) as client:
                return await main(client)
        finally:
            if get_sessionmaker not in app.dependency_overrides:
                await get_engine().dispose()
            _clear_caches()

    return asyncio.run(run())


def chat_events(user: str, *texts: str, key: str = KEY) -> list[list[Any]]:
    """Each text as `user`'s next message over HTTP: the events of each reply."""

    async def main(client: CuratorApi) -> list[list[Any]]:
        return [[e async for e in client.chat(user, t, today=TODAY)] for t in texts]

    return over_http(main, key=key)


def raw(method: str, path: str, **kwargs: Any) -> httpx2.Response:
    """One request to the app as it comes back, for what `CuratorApi` would raise on; then drop
    the loop's engine, as `over_http` does."""

    async def main() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app)
        try:
            async with httpx2.AsyncClient(transport=transport, base_url=BASE) as c:
                return await c.request(method, path, **kwargs)
        finally:
            if get_sessionmaker not in app.dependency_overrides:
                await get_engine().dispose()
            _clear_caches()

    return asyncio.run(main())


class InProcessApi(CuratorApi):
    """What `cli chat --api` talks to in these tests: the app in-process, whose engine belongs to
    the command's event loop and is dropped with it, as a server's would be at shutdown."""

    def __init__(self, base_url: str, key: str) -> None:
        super().__init__(base_url, key, transport=httpx2.ASGITransport(app=app))

    async def aclose(self) -> None:
        await super().aclose()
        await get_engine().dispose()


BEARER = {"Authorization": f"Bearer {KEY}"}
ROUTES = [
    ("GET", "/health"),
    ("POST", "/chat"),
    ("POST", "/feedback"),
    ("GET", "/users/someone/profile"),
    ("DELETE", "/users/someone/profile"),
    ("DELETE", "/users/someone/conversation"),
    ("PUT", "/users/someone/location"),
    ("POST", "/users/someone/admission"),
    ("POST", "/ingest/batches"),
]
# A request to each route that names someone, with `{}` where they go.
NAMING_SOMEONE = [
    ("POST", "/chat", {"user": "{}", "text": "Hola"}),
    ("POST", "/feedback", {"user": "{}", "message_id": 1, "rating": "good"}),
    ("PUT", "/users/{}/location", {"lat": 41, "lon": 2}),
    ("GET", "/users/{}/profile", None),
    ("DELETE", "/users/{}/conversation", None),
    ("POST", "/users/{}/admission", {"code": "no-such-code"}),
    ("DELETE", "/users/{}/profile", None),  # the only one that wants no admission
]
WANTING_ADMISSION = NAMING_SOMEONE[:-1]


def ask(method: str, path: str, body: dict[str, Any] | None, user: str) -> httpx2.Response:
    """One of `NAMING_SOMEONE`, naming `user`."""
    named = {k: user if v == "{}" else v for k, v in body.items()} if body else None
    return raw(method, path.format(user), json=named, headers=BEARER)


# --- client keys (ADR 0003) ----------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_every_route_refuses_a_request_without_a_listed_key(memory, method, path):
    bad = ("Bearer wrong", KEY, f"Bearer {key_hash(KEY)}")  # the hash in the env is not the key
    for headers in ({}, *({"Authorization": value} for value in bad)):
        response = raw(method, path, headers=headers)
        assert response.status_code == 401, (headers, response.text)
        assert response.headers["www-authenticate"] == "Bearer"


def test_there_are_no_unguarded_docs(memory):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert raw("GET", path).status_code in (401, 404), path


def test_without_client_keys_the_api_will_not_start_or_answer(memory, monkeypatch):
    monkeypatch.setenv("API_CLIENT_KEYS", "")
    _clear_caches()

    async def start() -> None:
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="API_CLIENT_KEYS"):
        asyncio.run(start())
    assert raw("GET", "/users/someone/profile", headers=BEARER).status_code == 503


def test_without_a_tenant_the_api_will_not_start(memory, monkeypatch):
    monkeypatch.setenv("TENANT_CONFIG", "")
    _clear_caches()

    async def start() -> None:
        async with lifespan(app):
            pass

    with pytest.raises(TenantConfigError, match="TENANT_CONFIG is not set"):
        asyncio.run(start())


def test_about_is_the_tenant_and_its_branding_for_any_client(memory):
    """A client names no tenant: it reads whose deployment this is, and what to show of it."""
    about = over_http(lambda client: client.about())

    branding = CATALUNYA.branding
    assert (about.name, about.region, about.timezone) == ("The Art Curator", "Catalunya", TIMEZONE)
    assert about.languages == ["ca", "es", "en"]
    assert about.branding.welcome == branding.welcome
    assert about.branding.help == branding.help
    assert about.branding.short_description == branding.short_description
    assert about.branding.description == branding.description
    assert about.branding.commands == {
        "new": "Start a new conversation",
        "profile": "What I remember about you",
        "forget": "Delete what I remember and every conversation",
    }
    assert raw("GET", "/about").status_code == 401  # guarded like every route


def test_about_is_another_tenants_in_its_deployment(memory, monkeypatch):
    monkeypatch.setenv("TENANT_CONFIG", str(HARBOUR_FILE))
    _clear_caches()
    about = over_http(lambda client: client.about())
    assert (about.name, about.timezone) == (HARBOUR.name, HARBOUR.timezone)
    assert about.branding.welcome == HARBOUR.branding.welcome
    assert about.branding.commands["new"] == "Begin again"


def test_the_key_decides_whose_users_a_request_reaches(api, memory):
    for client in ("test", "other"):
        memory.admit("same-id", client)
    for key in (KEY, OTHER_KEY):
        api.stream_reply(ANSWER, model=CHAT)
        chat_events("same-id", "Hola", key=key)

    assert list(memory.conversations) == [1, 2]  # a user each


def test_a_request_cannot_name_a_client(api, memory):
    body = {"client": "other", "user": "u", "text": "Hola"}

    assert raw("POST", "/chat", headers=BEARER, json=body).status_code == 422
    assert raw("GET", "/users/other/u/profile", headers=BEARER).status_code == 404
    assert memory.users == {} and api.requests == []


def test_a_caller_bound_to_one_user_can_name_no_other(api, memory):
    # What an end-user token would make (ADR 0003, stage 3). No client key does today.
    app.dependency_overrides[principal] = lambda: Principal("web", user="alice")
    # Every route but the two that name nobody: /health and /ingest/batches.
    assert len(NAMING_SOMEONE) == len(ROUTES) - 2
    for user in ("alice", "bob"):
        memory.admit(user, "web")

    for request in NAMING_SOMEONE:
        refusal = ask(*request, user="bob")
        assert refusal.status_code == 403, request
        assert refusal.json() == {"detail": "Not this caller's user"}
    assert memory.points == [] and memory.conversations == {} and api.requests == []

    api.stream_reply(ANSWER, model=CHAT)
    assert ask(*NAMING_SOMEONE[0], user="alice").status_code == 200


def test_a_user_id_may_be_as_long_as_an_oidc_subject(api, memory):
    api.stream_reply(ANSWER, model=CHAT)
    longest = "u" * 255
    memory.admit(longest)

    chat_events(longest, "Hola")

    for method, path, body in [
        ("POST", "/chat", {"user": longest + "u", "text": "Hola"}),
        ("GET", f"/users/{longest}u/profile", None),
    ]:
        assert raw(method, path, headers=BEARER, json=body).status_code == 422


# --- admission (ADR 0003, step 3) ----------------------------------------------------------------


def test_a_stranger_is_refused_everywhere_and_leaves_nothing(api, memory):
    for request in WANTING_ADMISSION:
        refusal = ask(*request, user="stranger")
        # A status, for /chat too: not an `error` event in a 200.
        assert (refusal.status_code, refusal.json()) == (403, {"detail": "not_admitted"}), request

    assert memory.users == {} and memory.conversations == {} and memory.points == []
    assert memory.begun == [] and api.requests == [] and api.calls == []


def test_the_client_tells_a_refusal_from_other_errors(api, memory):
    async def main(client: CuratorApi) -> None:
        with pytest.raises(NotAdmitted):
            await client.redeem_invite("u", "wrong")
        with pytest.raises(NotAdmitted):
            _ = [event async for event in client.chat("u", "Hola")]
        with pytest.raises(NotAdmitted):
            await client.share_location("u", HERE.lat, HERE.lon)

    over_http(main)

    app.dependency_overrides[principal] = lambda: Principal("web", user="alice")
    with pytest.raises(httpx2.HTTPStatusError, match="403"):  # another 403: not about admission
        over_http(lambda client: client.profile("bob"))


def test_a_code_admits_and_the_person_can_chat(api, memory):
    memory.codes = {"the-code"}
    api.stream_reply(ANSWER, model=CHAT)

    async def main(client: CuratorApi) -> list[Any]:
        await client.redeem_invite("invited", "the-code")
        await client.redeem_invite("invited", "")  # already in: any code will do
        return [event async for event in client.chat("invited", "Hola", today=TODAY)]

    assert isinstance(over_http(main)[-1], ReplyDone)


@pytest.mark.parametrize(
    "body",
    [
        {"user": "u"},  # no text
        {"user": "u", "text": ""},
        {"user": "", "text": "Hola"},
        {"user": "u", "text": "Hola", "model": "other"},  # unknown field
        {"user": "u", "text": "Hola", "today": "Saturday"},
    ],
)
def test_a_malformed_message_is_refused_before_any_model_call(api, memory, body):
    response = raw("POST", "/chat", headers=BEARER, json=body)

    assert response.status_code == 422
    assert api.requests == [] and memory.users == {} and memory.begun == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/users/u/location", {"lat": 91, "lon": 2}),
        ("/users/u/location", {"lat": 41, "lon": -181}),
        ("/users/u/location", {"lat": 41}),
        ("/users/u/location", {"lat": "here", "lon": 2}),
        ("/users/u/location", {"lat": 41, "lon": 2, "accuracy": 10}),  # unknown field
        (f"/users/{'u' * 256}/location", {"lat": 41, "lon": 2}),
    ],
)
def test_a_malformed_location_is_refused_and_keeps_nothing(api, memory, path, body):
    memory.admit("u")

    response = raw("PUT", path, headers=BEARER, json=body)

    assert response.status_code == 422
    assert memory.points == []


def test_a_location_is_shared_for_the_day_asked(api, memory):
    memory.admit("u")

    async def main(client: CuratorApi) -> None:
        await client.share_location("u", HERE.lat, HERE.lon, today=TODAY)

    over_http(main)

    assert memory.points == [(1, TODAY, HERE)] and api.requests == []  # no model call


# --- daily limits (ADR 0003, step 4) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "status", "error"),
    [("daily_limit", 429, DailyLimitReached), ("budget_exhausted", 503, BudgetExhausted)],
)
def test_a_turn_past_a_limit_is_a_status_and_calls_no_model(api, memory, reason, status, error):
    memory.admit("u")
    memory.refuse = Refused(reason, retry_after_s=3600)

    refusal = ask(*NAMING_SOMEONE[0], user="u")

    # A status, as the admission refusal is: not an `error` event in a 200.
    assert (refusal.status_code, refusal.json()) == (status, {"detail": reason})
    assert refusal.headers["retry-after"] == "3600"
    with pytest.raises(error):
        chat_events("u", "Hola")
    assert api.requests == [] and memory.conversations == {}


def test_sharing_a_location_counts_no_turn_and_works_past_the_limits(api, memory):
    memory.admit("u")
    memory.refuse = Refused("budget_exhausted", retry_after_s=60)

    assert ask("PUT", "/users/{}/location", {"lat": 41, "lon": 2}, user="u").status_code == 204
    assert memory.begun == [] and len(memory.points) == 1


def test_cli_chat_over_the_api_says_when_a_limit_is_reached(api, memory, monkeypatch):
    memory.admit("u")
    memory.refuse = Refused("daily_limit", retry_after_s=60)
    monkeypatch.setattr(cli, "CuratorApi", InProcessApi)

    result = CliRunner().invoke(cli.app, ["chat", "--api", BASE, "--user", "u"], input="Hola\n")

    assert result.exit_code == 0, result.output
    assert "The API has answered 'u' as often as it may today." in result.output


# --- the event stream ----------------------------------------------------------------------------


def test_a_turn_streams_its_tools_and_text_then_done(api, memory):
    api.stream_reply(content=LOOKING, stop_reason="tool_use", model=CHAT)
    api.stream_reply(ANSWER, model=CHAT)
    memory.admit("streamer")

    [events] = chat_events("streamer", "Saturday near Poblenou?")

    running = events.index(ToolStatus("search_events"))
    before, after, done = events[:running], events[running + 1 : -1], events[-1]
    assert "".join(e.text for e in before) == "Let me look."
    assert "".join(e.text for e in after) == ANSWER
    assert all(isinstance(e, TextChunk) for e in before + after) and len(after) > 1
    assert done == ReplyDone(message_id=101, iteration_count=1, stop_reason="end_turn")
    # Streamed from the model, never thinking, and saved just before `done`.
    assert all(p.endswith("/invoke-with-response-stream") for p in api.paths)
    assert "Weighing" not in repr(events)
    [turn] = memory.saved
    assert turn.reply == f"Let me look.\n\n{ANSWER}" and turn.iteration_count == 1  # as streamed
    [stored] = memory.conversations.values()
    assert stored.saved == len(stored.conversation.messages) == 4


def test_every_span_of_a_turn_is_in_the_conversations_langfuse_session(api, memory):
    api.stream_reply(content=LOOKING, stop_reason="tool_use", model=CHAT)
    api.stream_reply(ANSWER, model=CHAT)
    memory.admit("in-a-session")

    chat_events("in-a-session", "Saturday near Poblenou?")

    user_id = memory.users[("test", "in-a-session")]
    [stored] = memory.conversations.values()
    assert {"chat.turn", "llm.chat", "tool.search_events"} <= {s.name for s in api.spans}
    for span in api.spans:
        assert span.attributes["langfuse.session.id"] == f"conversation-{stored.id}"
        # Our own id: the client's (a Telegram user id) never leaves the database.
        assert span.attributes["langfuse.user.id"] == f"user-{user_id}"


def test_a_failed_turn_ends_in_an_error_event_and_saves_nothing(api, memory):
    api.stream_reply(ANSWER, model=CHAT, break_after=3)
    memory.admit("broken")

    with pytest.raises(ChatFailed, match="ModelAPIError"):
        chat_events("broken", "Saturday?")
    assert memory.saved == []
    [stored] = memory.conversations.values()
    assert stored.conversation.messages == []
    [row] = api.calls  # recorded all the same
    assert row.error_type is not None
    assert memory.begun == [1]  # and the turn counts: it spent a model call


def test_the_reader_skips_keep_alives_and_joins_split_data():
    body = (
        b": ping\n\n"
        b'event: text\ndata: {"text":\ndata:  "Hola"}\n\n'
        b"event: status\r\n"
        b'data: {"tool": "get_events"}\r\n\r\n'
        b": ping\n\n"
    )

    async def main() -> list[tuple[str, Any]]:
        response = httpx2.Response(200, content=body)
        return [event async for event in _server_sent_events(response)]

    assert asyncio.run(main()) == [("text", {"text": "Hola"}), ("status", {"tool": "get_events"})]


def test_cli_chat_over_the_api_prints_the_reply_as_it_streams(api, memory, monkeypatch):
    api.stream_reply(content=LOOKING, stop_reason="tool_use", model=CHAT)
    api.stream_reply(ANSWER, model=CHAT)
    api.stream_reply(ANSWER, model=CHAT, break_after=3)
    memory.admit("u")
    monkeypatch.setattr(cli, "CuratorApi", InProcessApi)

    result = CliRunner().invoke(
        cli.app, ["chat", "--api", BASE, "--user", "u"], input="Saturday?\nAgain?\n"
    )

    assert result.exit_code == 0, result.output
    assert f"Let me look.\n  · search_events\n{ANSWER}\n\n  [1 tool rounds · message 101]" in (
        result.output
    )
    assert "error: ChatFailed: ModelAPIError" in result.output
    assert len(memory.saved) == 1


@pytest.mark.parametrize("args", [[], ["--at", f"{HERE.lat},{HERE.lon}"]])
def test_cli_chat_over_the_api_says_how_to_be_admitted(memory, monkeypatch, args):
    monkeypatch.setattr(cli, "CuratorApi", InProcessApi)

    result = CliRunner().invoke(
        cli.app, ["chat", "--api", BASE, "--user", "new", *args], input="Hola\n"
    )

    assert result.exit_code == 1 and "user admit cli new" in result.output, result.output


def test_cli_chat_over_the_api_wants_its_key(memory, monkeypatch):
    monkeypatch.setenv("CLI_API_KEY", "")
    _clear_caches()

    result = CliRunner().invoke(cli.app, ["chat", "--api", BASE], input="Hola\n")

    assert result.exit_code == 2 and "CLI_API_KEY is not set" in result.output


# --- pacing (PR 37) ------------------------------------------------------------------------------


def test_a_sixth_call_inside_a_minute_waits_instead_of_failing(api, memory):
    time = FakeTime()  # stands still until the pacer sleeps: six calls at once
    waits: list[tuple[int, float]] = []  # (calls sent before the wait, seconds waited)

    async def sleep(seconds: float) -> None:
        waits.append((len(api.requests), seconds))
        await time.sleep(seconds)

    pacer = RequestPacer(5, clock=time.clock, sleep=sleep)
    app.dependency_overrides[get_pacer] = lambda: pacer
    for _ in range(3):  # three turns of two calls: a search, then its answer
        api.stream_reply(content=LOOKING, stop_reason="tool_use", model=CHAT)
        api.stream_reply(ANSWER, model=CHAT)
    memory.admit("busy")

    replies = chat_events("busy", "Saturday?", "And Sunday?", "And Monday?")

    assert [events[-1] for events in replies] == [
        ReplyDone(message_id=m, iteration_count=1, stop_reason="end_turn") for m in (101, 102, 103)
    ]
    assert len(api.requests) == 6
    # Only the sixth waited, until the first left the minute; the turns shared one quota.
    assert waits == [(5, RequestPacer.WINDOW_SECONDS)]


def test_the_api_has_one_pacer_at_requests_per_minute(monkeypatch):
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "7")
    _clear_caches()
    get_pacer.cache_clear()
    try:
        assert get_pacer() is get_pacer()  # every turn, every request
        assert get_pacer().per_minute == 7
    finally:
        get_pacer.cache_clear()
        _clear_caches()


# --- health (PR 37) ------------------------------------------------------------------------------


def test_health_is_503_when_the_database_is_unreachable(api, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://nobody:nothing@127.0.0.1:9/none")

    response = raw("GET", "/health", headers=BEARER)

    assert response.status_code == 503
    assert "unreachable or not migrated" in response.json()["detail"]


def test_health_checks_are_not_traced_and_other_requests_are(api):
    # Compose asks GET /health every 10 s: traced, it would bury the chats in Langfuse. The app's
    # own telemetry settings and routes, on a private provider instead of the global one.
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    traced = FastAPI(telemetry={**API_TELEMETRY, "tracer_provider": provider})
    traced.router.routes.extend(app.router.routes)

    async def main() -> None:
        transport = httpx2.ASGITransport(app=traced)
        async with httpx2.AsyncClient(transport=transport, base_url=BASE) as c:
            assert (await c.get("/health")).status_code == 401
            assert (await c.get("/users/someone/profile")).status_code == 401

    asyncio.run(main())

    names = {span.name for span in exporter.get_finished_spans()}
    assert "GET /users/{user}/profile" in names
    assert not any("/health" in name for name in names)


def test_health_is_503_until_the_database_is_migrated(api, fresh_database, monkeypatch):
    with fresh_database() as url:
        monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))
        _clear_caches()
        empty = raw("GET", "/health", headers=BEARER)
        command.upgrade(alembic_config(url), "heads")
        migrated = raw("GET", "/health", headers={"Authorization": f"Bearer {OPS_KEY}"})
        settings = get_settings()

    assert empty.status_code == 503
    assert migrated.status_code == 200, migrated.text

    assert migrated.json() == {
        "status": "ok",
        # Both heads. `graf_0001` depends on `core_0001`, not on the core revisions after it.
        "database_revision": "core_0004,graf_0002",
        "chat_model": str(settings.chat_model),  # provider:model_id
        "requests_per_minute": settings.requests_per_minute,
        "prompt": str(git_prompt().ref),  # PROMPT_LABEL is blank in tests
    }


# --- the prompt served (ADR 0006) ----------------------------------------------------------------


@pytest.fixture
def labelled(memory, monkeypatch) -> tuple[PromptStub, PromptStore]:
    """The API serving the label `production` from a stubbed Langfuse, which holds one version
    under it: the store the lifespan refreshes and the routes read."""
    langfuse = PromptStub(monkeypatch)
    langfuse.save(SAVED_PROMPT, "production")
    store = PromptStore("production", PROMPT_TARGET)
    monkeypatch.setattr(main, "get_prompt_store", lambda: store)  # what the lifespan calls
    app.dependency_overrides[get_prompt_store] = lambda: store
    return langfuse, store


PROMPT_TARGET = LangfuseTarget("https://langfuse.test", "pk-lf-test", "sk-lf-test")
SAVED_PROMPT = git_prompt().template + "\n\nPrefer what closes soon."


def started(main_: Callable[[CuratorApi], Awaitable[Any]]) -> Any:
    """`main_` run against the app once its lifespan has started, as a server runs it."""

    async def run() -> Any:
        transport = httpx2.ASGITransport(app=app)
        async with lifespan(app), CuratorApi(BASE, KEY, transport=transport) as client:
            return await main_(client)

    try:
        return asyncio.run(run())
    finally:
        _clear_caches()


def test_a_turn_is_given_the_version_the_store_serves(api, memory, labelled):
    langfuse, store = labelled
    api.stream_reply(ANSWER, model=CHAT)
    memory.admit("labelled")

    events = started(lambda client: _reply(client, "labelled"))

    assert isinstance(events[-1], ReplyDone)
    [request] = api.requests
    assert "".join(b["text"] for b in request["system"]) == store.current.render(CATALUNYA)
    assert [row.prompt for row in api.calls] == ["curator-system@1"]


def test_with_langfuse_down_the_api_starts_and_answers_on_the_git_copy(api, memory, labelled):
    langfuse, _ = labelled
    langfuse.down = True
    api.stream_reply(ANSWER, model=CHAT)
    memory.admit("in-an-outage")

    events = started(lambda client: _reply(client, "in-an-outage"))

    assert isinstance(events[-1], ReplyDone)
    assert len(langfuse.requests) == 1  # the refresh before serving, which failed
    assert [row.prompt for row in api.calls] == [str(git_prompt().ref)]


def test_with_prompt_label_blank_nothing_asks_langfuse_for_a_prompt(api, memory, monkeypatch):
    langfuse = PromptStub(monkeypatch)
    api.stream_reply(ANSWER, model=CHAT)
    memory.admit("unlabelled")

    events = started(lambda client: _reply(client, "unlabelled"))

    assert isinstance(events[-1], ReplyDone)
    assert langfuse.requests == []
    assert [row.prompt for row in api.calls] == [str(git_prompt().ref)]
    [request] = api.requests
    assert "".join(b["text"] for b in request["system"]) == system_prompt(CATALUNYA)


def test_health_names_the_version_served(api, labelled):
    _, store = labelled
    asyncio.run(store.refresh())
    app.dependency_overrides[get_sessionmaker] = MigratedDatabase

    health = raw("GET", "/health", headers=BEARER)

    assert health.status_code == 200, health.text
    assert health.json()["prompt"] == "curator-system@1"


async def _reply(client: CuratorApi, user: str) -> list[Any]:
    return [event async for event in client.chat(user, "Saturday?", today=TODAY)]


class MigratedDatabase:
    """A sessionmaker whose one query, `/health`'s, finds the database migrated."""

    def __call__(self) -> "MigratedDatabase":
        return self

    async def __aenter__(self) -> "MigratedDatabase":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def scalar(self, statement: Any) -> str:
        return "core_0004,graf_0002"


# --- on the database (CI) ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def conversations_db(fresh_database) -> Iterator[URL]:
    """A migrated database the tests below share, each as its own users."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        yield url


@pytest.fixture
def db_api(api, conversations_db, monkeypatch) -> Iterator[StubLlm]:
    """The app on the conversations database; yields the model stub, `.url` the database."""
    monkeypatch.setenv("DATABASE_URL", conversations_db.render_as_string(hide_password=False))
    _clear_caches()
    api.url = conversations_db
    yield api


def admit(db_api: StubLlm, *users: str, client: str = "test") -> None:
    """Make `users` of `client`, admitted, as `cli user admit` does."""
    for user in users:
        run_sql(
            db_api.url, f"INSERT INTO users (client, external_id) VALUES ('{client}', '{user}')"
        )


def queue_two_turns(stub: StubLlm, *, second_streamed: bool) -> None:
    """A search, its answer, and a reply to a second question (`tests.test_agent.two_turns`),
    the first turn unstreamed as `cli chat` calls the model, the second as `/chat` does if
    `second_streamed`."""
    stub.reply(content=[thinking(), tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[thinking("Two fit.", "sig-2"), text("Two picks.")])
    second = stub.stream_reply if second_streamed else stub.reply
    second(content=[text("The second one.")])


def test_the_same_conversation_in_process_and_over_http(db_api, monkeypatch):
    monkeypatch.setattr(cli, "get_llm_client", lambda: db_api.client)
    monkeypatch.setattr(loop, "CuratorTools", lambda *_: FakeTools())
    monkeypatch.setattr(cli, "_turn_summary", _summary)
    monkeypatch.setattr(cli, "CuratorApi", InProcessApi)
    monkeypatch.setenv("API_CLIENT_KEYS", f"{cli.CLI_CLIENT}:{key_hash(KEY)}")  # the same users

    def run_cli(user: str, input: str, *api: str) -> Any:
        _clear_caches()  # each run is a new process, with its own engine
        args = ["chat", "--today", TODAY.isoformat(), "--user", user, *api]
        return CliRunner().invoke(cli.app, args, input=input)

    queue_two_turns(db_api, second_streamed=True)
    local = run_cli("both", "Saturday?\n")
    remote = run_cli("both", "Which is closer?\n", "--api", BASE)
    queue_two_turns(db_api, second_streamed=False)
    run_cli("memory", "Saturday?\nWhich is closer?\n")

    assert local.exit_code == remote.exit_code == 0, remote.output
    assert "Two picks." in local.output
    assert "The second one." in remote.output and "[0 tool rounds · message " in remote.output
    over_api, in_process = db_api.requests[:3], db_api.requests[3:]
    # The HTTP turn carried on the conversation `cli chat` began, byte for byte...
    assert serialized(over_api[2]).startswith(serialized(over_api[1])[:-1])
    # ...and sent what a second in-process turn sends.
    assert [serialized(r) for r in over_api] == [serialized(r) for r in in_process]
    assert db_api.paths[2].endswith("/invoke-with-response-stream")


async def _summary(turn: Turn) -> str:  # its rows went to the stub, not the database
    return f"[{turn.iteration_count} tool rounds]"


def test_feedback_rates_the_users_own_replies_only(db_api):
    for _ in range(2):
        db_api.stream_reply(content=[text("Two picks.")])
    admit(db_api, "rater", "other")
    mine = chat_events("rater", "Saturday?")[0][-1]
    theirs = chat_events("other", "Hi")[0][-1]

    async def main(client: CuratorApi) -> list[int]:
        await client.feedback("rater", mine.message_id, "good")
        await client.feedback("rater", mine.message_id, "bad")  # replaces the first
        refused = []
        for user, message_id in [
            ("other", mine.message_id),  # someone else's reply
            ("rater", theirs.message_id),
            ("rater", mine.message_id - 1),  # the user's own message, not a reply
        ]:
            with pytest.raises(httpx2.HTTPStatusError) as refusal:
                await client.feedback(user, message_id, "good")
            refused.append(refusal.value.response.status_code)
        return refused

    assert over_http(main) == [404] * 3
    [rows] = run_sql(
        db_api.url,
        "SELECT u.external_id, f.rating FROM feedback f JOIN messages m ON m.id = f.message_id "
        "JOIN conversations c ON c.id = m.conversation_id JOIN users u ON u.id = c.user_id",
    )
    assert rows == [("rater", "bad")]


def test_the_profile_is_read_and_forgotten_over_http(db_api):
    db_api.stream_reply(content=[text("Video, then.")])
    admit(db_api, "forget")
    chat_events("forget", "Saturday?")
    run_sql(
        db_api.url,
        "INSERT INTO profile_facts (user_id, topic, fact) SELECT id, 'media', 'Likes video art.' "
        "FROM users WHERE external_id = 'forget'",
    )
    [[(user_id,)]] = run_sql(db_api.url, "SELECT id FROM users WHERE external_id = 'forget'")

    async def main(client: CuratorApi) -> list[Any]:
        before = await client.profile("forget")
        await client.forget("forget")
        await client.forget("stranger")  # unknown: nothing to do, and no user made
        with pytest.raises(NotAdmitted):  # their admission went with them
            await client.profile("forget")
        return before

    before = over_http(main)

    assert [(f.topic, f.fact) for f in before] == [("media", "Likes video art.")]
    [users] = run_sql(
        db_api.url, "SELECT id FROM users WHERE external_id IN ('forget', 'stranger')"
    )
    assert rows_of(db_api.url, user_id) == dict.fromkeys(USER_ROWS, 0) and users == []


def test_one_clients_key_cannot_reach_anothers_users(db_api):
    db_api.stream_reply(content=[text("Two picks.")])
    admit(db_api, "shared-id")
    admit(db_api, "shared-id", client="other")  # the same id, someone else's
    reply = chat_events("shared-id", "Saturday?")[0][-1]
    run_sql(
        db_api.url,
        "INSERT INTO profile_facts (user_id, topic, fact) SELECT id, 'media', 'Likes video art.' "
        "FROM users WHERE external_id = 'shared-id' AND client = 'test'",
    )

    async def as_the_other_client(client: CuratorApi) -> list[Any]:
        with pytest.raises(httpx2.HTTPStatusError, match="404"):
            await client.feedback("shared-id", reply.message_id, "bad")
        await client.new_conversation("shared-id")
        facts = await client.profile("shared-id")
        await client.forget("shared-id")
        return facts

    assert over_http(as_the_other_client, key=OTHER_KEY) == []

    async def profile(client: CuratorApi) -> list[Any]:
        return await client.profile("shared-id")

    assert [f.fact for f in over_http(profile)] == ["Likes video art."]
    [rows] = run_sql(
        db_api.url,
        "SELECT u.client, c.ended_at IS NULL, count(f.*) FROM users u "
        "JOIN conversations c ON c.user_id = u.id JOIN messages m ON m.conversation_id = c.id "
        "LEFT JOIN feedback f ON f.message_id = m.id WHERE u.external_id = 'shared-id' "
        "GROUP BY 1, 2",
    )
    assert rows == [("test", True, 0)]


def test_no_request_moves_the_day_its_turns_count_in(db_api, monkeypatch):
    monkeypatch.setenv("USER_TURNS_PER_DAY", "1")
    _clear_caches()
    db_api.stream_reply(content=[text("Two picks.")])
    admit(db_api, "capped")

    async def main(client: CuratorApi) -> None:
        _ = [e async for e in client.chat("capped", "Saturday?", today=TODAY)]
        with pytest.raises(DailyLimitReached):  # tomorrow, says the client: not to the API
            _ = [e async for e in client.chat("capped", "Sunday?", today=TODAY + timedelta(1))]

    over_http(main)
    assert len(db_api.requests) == 1
    [[(counted,)]] = run_sql(
        db_api.url, "SELECT turns_today FROM users WHERE external_id = 'capped'"
    )
    assert counted == 1


def test_turns_sent_at_once_over_http_cannot_pass_the_cap(db_api, monkeypatch):
    monkeypatch.setenv("USER_TURNS_PER_DAY", "2")
    _clear_caches()
    for _ in range(2):
        db_api.stream_reply(content=[text("Two picks.")])
    admit(db_api, "eager")

    async def one(client: CuratorApi) -> str:
        try:
            _ = [e async for e in client.chat("eager", "Saturday?", today=TODAY)]
        except DailyLimitReached:
            return "refused"
        except ChatFailed:
            # Counted, then lost to another of the person's turns: two turns at once on one
            # conversation are not serialised (`agent/store.py`).
            return "counted"
        return "counted"

    async def main(client: CuratorApi) -> list[str]:
        return list(await asyncio.gather(*(one(client) for _ in range(5))))

    assert sorted(over_http(main)) == ["counted"] * 2 + ["refused"] * 3
    assert len(db_api.requests) <= 2
    [[(counted,)]] = run_sql(
        db_api.url, "SELECT turns_today FROM users WHERE external_id = 'eager'"
    )
    assert counted == 2


@pytest.fixture
def langfuse(db_api, monkeypatch) -> LangfuseStub:
    """Langfuse on for the routes, and a stub in its place."""
    settings = exporting_to(get_settings())
    app.dependency_overrides[get_settings] = lambda: settings
    return LangfuseStub(monkeypatch)


def forget(user: str) -> None:
    async def main(client: CuratorApi) -> None:
        await client.forget(user)

    over_http(main)


def traced_turns(db_api: StubLlm, user: str) -> set[str | None]:
    """One answered turn and one that fails, as `user`, admitted here: their trace ids."""
    admit(db_api, user)
    before = len(db_api.calls)
    db_api.stream_reply(content=[text("Two picks.")])
    chat_events(user, "Saturday?")
    db_api.stream_reply(ANSWER, model=CHAT, break_after=3)
    with pytest.raises(ChatFailed):
        chat_events(user, "I live on Carrer de Pujades")
    trace_ids = {call.trace_id for call in db_api.calls[before:]}
    assert len(trace_ids) == 2 and None not in trace_ids
    return trace_ids


def test_forget_deletes_every_trace_of_the_user_and_no_others(db_api, langfuse):
    mine = traced_turns(db_api, "traced")
    traced_turns(db_api, "still-here")

    forget("traced")

    [sent] = langfuse.sent
    assert set(sent) == mine and len(sent) == 2  # the failed turn's too


def test_forget_with_langfuse_down_deletes_the_rows_and_sends_the_traces_later(
    db_api, langfuse, caplog
):
    mine = traced_turns(db_api, "offline")
    [[(user_id,)]] = run_sql(db_api.url, "SELECT id FROM users WHERE external_id = 'offline'")
    langfuse.down = True

    forget("offline")  # raises on anything but a success

    assert rows_of(db_api.url, user_id) == dict.fromkeys(USER_ROWS, 0)
    assert langfuse.attempts == 1 and langfuse.sent == []
    assert "will be sent again: ConnectError" in caplog.text

    langfuse.down = False

    async def next_run() -> None:
        await erase_forgotten(get_sessionmaker(), exporting_to(get_settings()))
        await get_engine().dispose()

    asyncio.run(next_run())
    [sent] = langfuse.sent
    assert set(sent) == mine


def test_with_langfuse_off_forget_records_and_requests_nothing(db_api, monkeypatch):
    langfuse = LangfuseStub(monkeypatch)
    trace_ids = traced_turns(db_api, "untraced")

    forget("untraced")

    assert langfuse.attempts == 0
    [recorded] = run_sql(db_api.url, "SELECT trace_id FROM turn_traces")
    assert not trace_ids & {trace_id for (trace_id,) in recorded}


def test_a_new_conversation_over_http_starts_from_its_context_alone(db_api):
    for reply in ("Two picks.", "Hola!"):
        db_api.stream_reply(content=[text(reply)])
    admit(db_api, "renew")
    chat_events("renew", "Saturday?")

    async def main(client: CuratorApi) -> None:
        await client.new_conversation("renew")

    over_http(main)
    chat_events("renew", "Hola")

    assert [len(r["messages"]) for r in db_api.requests] == [1, 1]
    [rows] = run_sql(
        db_api.url,
        "SELECT c.ended_at IS NOT NULL FROM conversations c JOIN users u ON u.id = c.user_id "
        "WHERE u.external_id = 'renew' ORDER BY c.id",
    )
    assert rows == [(True,), (False,)]


# --- a shared location (P4, PR 38) ---------------------------------------------------------------


def test_a_shared_location_reaches_the_search_and_never_the_model(db_api, monkeypatch):
    monkeypatch.setattr(loop, "CuratorTools", CuratorTools)  # the real tools, on an empty corpus
    near_me = tool_use("a", **WEEKEND, near_me=True)
    db_api.stream_reply(content=[thinking(), near_me], stop_reason="tool_use")
    db_api.stream_reply(content=[text("Nothing on near you.")])
    admit(db_api, "located")

    async def main(client: CuratorApi) -> list[Any]:
        await client.share_location("located", HERE.lat, HERE.lon, today=TODAY)
        return [event async for event in client.chat("located", "Near me?", today=TODAY)]

    events = over_http(main)

    assert isinstance(events[-1], ReplyDone)
    asked, answered = db_api.requests
    assert user_texts(asked) == [conversation_context(TODAY, TIMEZONE), LOCATION_SHARED, "Near me?"]
    [result] = answered["messages"][-1]["content"]
    assert result["is_error"] is False  # the point was found
    assert coordinates_in(asked) == coordinates_in(answered) == []
    assert run_sql(db_api.url, POINTS.format(user="located"))[0] == [(False, HERE.lat, HERE.lon)]


def test_cli_chat_at_shares_the_point_over_http(db_api, monkeypatch):
    monkeypatch.setattr(cli, "CuratorApi", InProcessApi)
    db_api.stream_reply(content=[text("Two near you.")])
    admit(db_api, "at-api")
    _clear_caches()

    result = CliRunner().invoke(
        cli.app,
        ["chat", "--api", BASE, "--user", "at-api", "--today", TODAY.isoformat(), "--at",
         f"{HERE.lat},{HERE.lon}"],
        input="Near me?\n",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert "Location shared: 41.403629, 2.194012" in result.output
    [request] = db_api.requests
    assert user_texts(request)[1:] == [LOCATION_SHARED, "Near me?"]
    assert run_sql(db_api.url, POINTS.format(user="at-api"))[0] == [(False, HERE.lat, HERE.lon)]
