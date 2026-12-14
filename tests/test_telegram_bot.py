"""The Telegram bot (`clients/telegram_bot.py`) with PTB's `Bot` replaced by a recorder and
`CuratorApi` by a scripted stream on a fake clock. No network, no model, no database."""

import asyncio
from dataclasses import dataclass, field

import httpx2
import pytest
from telegram import Bot, Update, User
from telegram.ext import ApplicationBuilder

from art_curator.clients.api import ChatFailed, ProfileFact, ReplyDone, TextChunk, ToolStatus
from art_curator.clients.telegram_bot import (
    COMMAND_FAILED,
    DRAFT_INTERVAL_S,
    DRAFT_KEEPALIVE_S,
    ERROR_LINE,
    LOOKING,
    MESSAGE_LIMIT,
    NO_REPLY,
    REFUSAL,
    BotSettings,
    Draft,
    TelegramCurator,
    add_handlers,
    split_reply,
)

ALLOWED = 1001
STRANGER = 2002
CHAT = 1001  # a private chat's id is its user's
DONE = ReplyDone(message_id=7, iteration_count=2, stop_reason="end_turn")


class Clock:
    """Seconds that pass only when a test says so."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Sent:
    at: float
    method: str  # "draft" or "message"
    text: str


@dataclass
class Recorder:
    """Stands in for PTB's `Bot`: records each call and when it happened."""

    clock: Clock
    sent: list[Sent] = field(default_factory=list)

    async def send_message_draft(self, chat_id: int, draft_id: int, text: str | None = None):
        assert chat_id == CHAT and draft_id != 0
        self.sent.append(Sent(self.clock.now, "draft", text or ""))
        return True

    async def send_message(self, chat_id: int, text: str):
        self.sent.append(Sent(self.clock.now, "message", text))

    def drafts(self) -> list[Sent]:
        return [s for s in self.sent if s.method == "draft"]

    def messages(self) -> list[str]:
        return [s.text for s in self.sent if s.method == "message"]


@dataclass
class ScriptedApi:
    """Stands in for `CuratorApi`: `chat` yields `script`'s events, each after its delay on the
    fake clock, then raises `fail` if set. Every call is recorded."""

    clock: Clock
    script: list[tuple[float, object]] = field(default_factory=list)
    fail: Exception | None = None
    facts: list[ProfileFact] = field(default_factory=list)
    calls: list[tuple] = field(default_factory=list)

    async def chat(self, user, text, *, today=None):
        self.calls.append(("chat", user, text))
        for delay, event in self.script:
            self.clock.now += delay
            yield event
        if self.fail is not None:
            raise self.fail

    async def new_conversation(self, user):
        self.calls.append(("new_conversation", user))

    async def profile(self, user):
        self.calls.append(("profile", user))
        return self.facts


def _bot(**api) -> tuple[TelegramCurator, ScriptedApi, Recorder]:
    clock = Clock()
    scripted, recorder = ScriptedApi(clock, **api), Recorder(clock)
    # tick_s of an hour: the keep-up task never fires inside a test; `Draft.tick` is tested alone.
    curator = TelegramCurator(scripted, recorder, frozenset({ALLOWED}), clock=clock, tick_s=3600)
    return curator, scripted, recorder


def _say(curator: TelegramCurator, text: str, user: int = ALLOWED) -> None:
    asyncio.run(curator.on_text(CHAT, user, message_id=42, text=text))


def _chunks(texts: list[str], every_s: float) -> list[tuple[float, object]]:
    script: list[tuple[float, object]] = [(every_s, TextChunk(t)) for t in texts]
    return [*script, (0.0, DONE)]


# --- Streaming ---------------------------------------------------------------------------------


def test_drafts_go_at_most_once_a_second():
    chunks = [f"word{i} " for i in range(30)]
    curator, _, recorder = _bot(script=_chunks(chunks, every_s=0.3))
    _say(curator, "what's on today?")
    times = [d.at for d in recorder.drafts()]
    assert len(times) > 3  # it did stream, not only at the end
    assert all(
        later - earlier >= DRAFT_INTERVAL_S
        for earlier, later in zip(times, times[1:], strict=False)
    )


def test_the_draft_opens_with_thinking_then_status_then_text():
    script = [(0.0, ToolStatus("search_events")), (1.5, TextChunk("Hola")), (0.0, DONE)]
    curator, _, recorder = _bot(script=script)
    _say(curator, "hola")
    # The status arrives in the same instant as the "Thinking…" draft, so it waits; the text
    # that follows replaces it before its turn comes.
    assert [d.text for d in recorder.drafts()] == ["", "Hola"]

    script = [(1.0, ToolStatus("search_events")), (1.5, TextChunk("Hola")), (0.0, DONE)]
    curator, _, recorder = _bot(script=script)
    _say(curator, "hola")
    assert [d.text for d in recorder.drafts()] == ["", LOOKING, "Hola"]


def test_the_final_message_is_the_chunks_joined():
    chunks = ["Avui ", "hi ha ", "tres ", "exposicions ", "a prop."]
    curator, api, recorder = _bot(script=_chunks(chunks, every_s=0.4))
    _say(curator, "what's on?")
    assert recorder.messages() == ["".join(chunks)]
    assert recorder.sent[-1].method == "message"
    assert api.calls == [("chat", str(ALLOWED), "what's on?")]


def test_a_long_reply_arrives_as_two_messages():
    paragraph = "x" * 999
    reply = "\n\n".join([paragraph] * 5)  # 5,003 characters
    assert len(reply) > MESSAGE_LIMIT
    curator, _, recorder = _bot(script=_chunks([reply[:2500], reply[2500:]], every_s=1.0))
    _say(curator, "everything, please")
    messages = recorder.messages()
    assert len(messages) == 2
    assert all(len(m) <= MESSAGE_LIMIT for m in messages)
    assert "\n\n".join(messages) == reply  # cut on a paragraph break, nothing lost
    assert all(len(d.text) <= MESSAGE_LIMIT for d in recorder.drafts())


def test_a_failed_turn_sends_the_error_line_only():
    curator, _, recorder = _bot(script=[(0.5, TextChunk("Avui "))], fail=ChatFailed("boom"))
    _say(curator, "hola")
    assert recorder.messages() == [ERROR_LINE]


def test_an_unreachable_api_sends_the_error_line():
    curator, _, recorder = _bot(fail=httpx2.ConnectError("refused"))
    _say(curator, "hola")
    assert recorder.messages() == [ERROR_LINE]


def test_a_stream_that_ends_before_done_is_a_failure():
    curator, _, recorder = _bot(script=[(0.5, TextChunk("Avui "))])
    _say(curator, "hola")
    assert recorder.messages() == [ERROR_LINE]


def test_a_turn_with_no_text_says_so():
    curator, _, recorder = _bot(script=[(0.5, ToolStatus("search_events")), (0.5, DONE)])
    _say(curator, "hola")
    assert recorder.messages() == [NO_REPLY]


def test_tick_sends_what_show_held_back_and_keeps_the_draft_up():
    clock = Clock()
    recorder = Recorder(clock)
    draft = Draft(recorder, CHAT, 42, clock)

    async def run() -> None:
        await draft.show("A")
        clock.now = 0.4
        await draft.show("AB")  # too soon: held back
        await draft.tick()  # still too soon
        clock.now = 1.0
        await draft.tick()  # due now
        clock.now = 5.0
        await draft.tick()  # unchanged and not old: nothing
        clock.now = 1.0 + DRAFT_KEEPALIVE_S
        await draft.tick()  # unchanged but about to vanish: sent again

    asyncio.run(run())
    assert [(d.at, d.text) for d in recorder.drafts()] == [
        (0.0, "A"),
        (1.0, "AB"),
        (1.0 + DRAFT_KEEPALIVE_S, "AB"),
    ]


# --- Allowlist and commands --------------------------------------------------------------------


def test_an_unlisted_user_makes_zero_api_calls():
    curator, api, recorder = _bot(script=_chunks(["Hola"], every_s=0.1))

    async def run() -> None:
        await curator.on_text(CHAT, STRANGER, 42, "what's on?")
        await curator.on_start(CHAT, STRANGER)
        await curator.on_new(CHAT, STRANGER)
        await curator.on_profile(CHAT, STRANGER)
        await curator.on_help(CHAT, STRANGER)

    asyncio.run(run())
    assert api.calls == []
    assert recorder.drafts() == []
    assert recorder.messages() == [REFUSAL] * 5


def test_new_and_profile_make_one_call_each():
    facts = [ProfileFact(1, "media", "likes photography")]
    curator, api, recorder = _bot(facts=facts)

    async def run() -> None:
        await curator.on_new(CHAT, ALLOWED)
        await curator.on_profile(CHAT, ALLOWED)

    asyncio.run(run())
    assert api.calls == [("new_conversation", str(ALLOWED)), ("profile", str(ALLOWED))]
    assert recorder.messages() == ["New conversation.", "• media: likes photography"]


def test_a_failed_command_says_so():
    curator, api, recorder = _bot()

    async def boom(user):
        raise httpx2.ConnectError("refused")

    api.profile = boom
    asyncio.run(curator.on_profile(CHAT, ALLOWED))
    assert recorder.messages() == [COMMAND_FAILED]


# --- PTB wiring --------------------------------------------------------------------------------


def _update(bot: Bot, chat_type: str, text: str) -> Update:
    user = {"id": ALLOWED, "is_bot": False, "first_name": "A"}
    message = {
        "message_id": 42,
        "date": 0,
        "chat": {"id": CHAT, "type": chat_type},
        "from": user,
        "text": text,
    }
    if text.startswith("/"):
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text)}]
    return Update.de_json({"update_id": 1, "message": message}, bot)


@pytest.fixture
def application():
    application = ApplicationBuilder().token("123:not-a-real-token").build()
    # A command handler matches `/new@<bot username>` too, so it asks the bot its name, which
    # `initialize()` would fetch from Telegram (getMe). Set it instead: no network in tests.
    application.bot._bot_user = User(123, "Curator", is_bot=True, username="curator_bot")
    curator, _, _ = _bot()
    add_handlers(application, curator)
    return application


def _first_handler(application, update: Update) -> str:
    """What PTB would run for `update`: the first handler that matches it, by name."""
    for handler in application.handlers[0]:
        if handler.check_update(update):
            commands = getattr(handler, "commands", None)
            return f"/{next(iter(commands))}" if commands else handler.callback.__name__
    return "nothing"


@pytest.mark.parametrize(
    ("text", "runs"),
    [
        ("hola", "text"),
        ("/start", "/start"),
        ("/new", "/new"),
        ("/profile", "/profile"),
        ("/help", "on_help"),  # the catch-all for commands
        ("/nope", "on_help"),
    ],
)
def test_private_messages_reach_their_handler(application, text, runs):
    assert _first_handler(application, _update(application.bot, "private", text)) == runs


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
@pytest.mark.parametrize("text", ["hola", "/start", "/new"])
def test_group_messages_are_ignored(application, chat_type, text):
    assert _first_handler(application, _update(application.bot, chat_type, text)) == "nothing"


# --- Pieces ------------------------------------------------------------------------------------


def test_split_prefers_a_paragraph_then_a_line_then_a_space():
    assert split_reply("short") == ["short"]
    assert split_reply("aaaa\n\nbb\ncc", limit=8) == ["aaaa", "bb\ncc"]
    assert split_reply("aaaa\nbbbbbb", limit=8) == ["aaaa", "bbbbbb"]
    assert split_reply("aaa bbb ccc", limit=8) == ["aaa bbb", "ccc"]
    assert split_reply("a" * 10, limit=4) == ["aaaa", "aaaa", "aa"]


def test_settings_read_the_allowlist_as_ids(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("API_TOKEN", "secret")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "1001, 2002")
    settings = BotSettings(_env_file=None)
    assert settings.telegram_allowed_users == {1001, 2002}
    assert settings.curator_api_url == "http://127.0.0.1:8000"

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "")
    assert BotSettings(_env_file=None).telegram_allowed_users == frozenset()
