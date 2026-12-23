"""The Telegram bot (`clients/telegram_bot.py`) with PTB's `Bot` replaced by a recorder and
`CuratorApi` by a scripted stream on a fake clock. No network, no model, no database."""

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
import yaml
from pydantic import ValidationError
from telegram import Bot, InlineKeyboardMarkup, Update, User
from telegram.error import BadRequest
from telegram.ext import ApplicationBuilder, ContextTypes

from art_curator.clients import telegram_bot
from art_curator.clients.api import (
    Branding,
    BudgetExhausted,
    ChatFailed,
    DailyLimitReached,
    NotAdmitted,
    ProfileFact,
    ReplyDone,
    TextChunk,
    ToolStatus,
)
from art_curator.clients.telegram_bot import (
    BUDGET_SPENT,
    COMMAND_FAILED,
    DAILY_LIMIT,
    DRAFT_INTERVAL_S,
    DRAFT_KEEPALIVE_S,
    ERROR_LINE,
    FORGET_ASK,
    FORGET_KEPT,
    FORGET_NO,
    FORGET_YES,
    FORGOTTEN,
    INVITE_REFUSED,
    LOCATION_SAVED,
    LOOKING,
    MESSAGE_LIMIT,
    NO_REPLY,
    RATED,
    RATING_GONE,
    REFUSAL,
    BotSettings,
    Draft,
    TelegramCurator,
    add_handlers,
    feedback_keyboard,
    parse_feedback,
    set_profile,
    split_reply,
)
from tests.tenants import CATALUNYA, HARBOUR

PERSON = 1001
CHAT = 1001  # a private chat's id is its user's
DONE = ReplyDone(message_id=7, iteration_count=2, stop_reason="end_turn")
# What `GET /about` would give: made up, so that a test shows the bot says what it was given.
BRANDING = Branding(
    short_description="A test bot.",
    description="A bot the tests talk to.",
    welcome="Welcome to the test bot.",
    help="Ask the test bot anything.",
    commands={"new": "Start over", "profile": "What it knows", "forget": "Delete it all"},
)
WELCOME = f"{BRANDING.welcome}\n\n{BRANDING.help}"
HELP = BRANDING.help


class Clock:
    """Seconds that pass only when a test says so."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Sent:
    at: float
    method: str  # "draft", "message", "edit_text", "edit_markup" or "answer"
    text: str
    markup: InlineKeyboardMarkup | None = None
    message_id: int | None = None  # the message an edit is on
    parse_mode: str | None = None


@dataclass
class Recorder:
    """Stands in for PTB's `Bot`: records each call and when it happened. `refuse_edits` makes
    every edit fail as Telegram's "message is not modified" would; `refuse_html` makes every
    HTML message and draft fail as unparsable HTML would."""

    clock: Clock
    sent: list[Sent] = field(default_factory=list)
    refuse_edits: bool = False
    refuse_html: bool = False

    def _check_parse_mode(self, parse_mode: str | None) -> None:
        if self.refuse_html and parse_mode == "HTML":
            raise BadRequest("Bad Request: can't parse entities: unexpected end tag at byte 9")

    async def send_message_draft(
        self, chat_id: int, draft_id: int, text: str | None = None, parse_mode=None
    ):
        assert chat_id == CHAT and draft_id != 0
        self._check_parse_mode(parse_mode)
        self.sent.append(Sent(self.clock.now, "draft", text or "", parse_mode=parse_mode))
        return True

    async def send_message(self, chat_id: int, text: str, reply_markup=None, parse_mode=None):
        self._check_parse_mode(parse_mode)
        self.sent.append(Sent(self.clock.now, "message", text, reply_markup, parse_mode=parse_mode))

    async def edit_message_text(self, text: str, chat_id: int, message_id: int, reply_markup=None):
        if self.refuse_edits:
            raise BadRequest("Message is not modified")
        self.sent.append(Sent(self.clock.now, "edit_text", text, reply_markup, message_id))

    async def edit_message_reply_markup(self, chat_id: int, message_id: int, reply_markup=None):
        if self.refuse_edits:
            raise BadRequest("Message is not modified")
        self.sent.append(Sent(self.clock.now, "edit_markup", "", reply_markup, message_id))

    async def answer_callback_query(self, callback_query_id: str, text: str | None = None):
        self.sent.append(Sent(self.clock.now, "answer", text or ""))
        return True

    def drafts(self) -> list[Sent]:
        return [s for s in self.sent if s.method == "draft"]

    def messages(self) -> list[str]:
        return [s.text for s in self.sent if s.method == "message"]

    def of(self, method: str) -> list[Sent]:
        return [s for s in self.sent if s.method == method]


@dataclass
class ScriptedApi:
    """Stands in for `CuratorApi`: `chat` yields `script`'s events, each after its delay on the
    fake clock, then raises `fail` if set; with `hold` set, it waits for `hold` before its last
    event. The other calls raise `fail_with` if set. Every call is recorded."""

    clock: Clock
    script: list[tuple[float, object]] = field(default_factory=list)
    fail: Exception | None = None
    fail_with: Exception | None = None
    hold: asyncio.Event | None = None
    facts: list[ProfileFact] = field(default_factory=list)
    calls: list[tuple] = field(default_factory=list)

    async def chat(self, user, text, *, today=None):
        self.calls.append(("chat", user, text))
        for i, (delay, event) in enumerate(self.script):
            if self.hold is not None and i == len(self.script) - 1:
                await self.hold.wait()
            self.clock.now += delay
            yield event
        if self.fail is not None:
            raise self.fail

    async def _call(self, *call):
        self.calls.append(call)
        if self.fail_with is not None:
            raise self.fail_with

    async def redeem_invite(self, user, code):
        await self._call("redeem_invite", user, code)

    async def new_conversation(self, user):
        await self._call("new_conversation", user)

    async def profile(self, user):
        await self._call("profile", user)
        return self.facts

    async def share_location(self, user, lat, lon, *, today=None):
        await self._call("share_location", user, lat, lon)

    async def feedback(self, user, message_id, rating):
        await self._call("feedback", user, message_id, rating)

    async def forget(self, user):
        await self._call("forget", user)


def _status_error(code: int) -> httpx2.HTTPStatusError:
    request = httpx2.Request("POST", "http://api/feedback")
    response = httpx2.Response(code, request=request)
    return httpx2.HTTPStatusError(f"{code}", request=request, response=response)


def _bot(**api) -> tuple[TelegramCurator, ScriptedApi, Recorder]:
    clock = Clock()
    scripted, recorder = ScriptedApi(clock, **api), Recorder(clock)
    # tick_s of an hour: the keep-up task never fires inside a test; `Draft.tick` is tested alone.
    curator = TelegramCurator(scripted, recorder, BRANDING, clock=clock, tick_s=3600)
    return curator, scripted, recorder


def _say(curator: TelegramCurator, text: str, user: int = PERSON) -> None:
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
    assert api.calls == [("chat", str(PERSON), "what's on?")]


def test_each_reply_logs_its_timing(caplog):
    script = [(2.0, ToolStatus("search_events")), (9.5, TextChunk("Hola")), (3.0, DONE)]
    curator, _, _ = _bot(script=script)
    with caplog.at_level("INFO", logger="art_curator.clients.telegram_bot"):
        _say(curator, "hola")
    assert (
        "reply 7 timing: queued 0.0 s, draft 0.0 s, first text 11.5 s, final message 14.5 s"
        in caplog.text
    )


def test_a_message_sent_during_a_reply_logs_its_wait_apart(caplog):
    hold = asyncio.Event()
    script = [(2.0, ToolStatus("search_events")), (9.5, TextChunk("Hola")), (3.0, DONE)]
    curator, _, _ = _bot(script=script, hold=hold)

    async def two_messages() -> None:
        first = asyncio.create_task(curator.on_text(CHAT, PERSON, message_id=42, text="hola"))
        await asyncio.sleep(0)  # the first turn runs until it holds, at 11.5 s
        second = asyncio.create_task(curator.on_text(CHAT, PERSON, message_id=43, text="i més?"))
        await asyncio.sleep(0)  # the second arrives at 11.5 s and waits for the first
        hold.set()  # the first finishes at 14.5 s; the second then runs its own 14.5 s
        await asyncio.gather(first, second)

    with caplog.at_level("INFO", logger="art_curator.clients.telegram_bot"):
        asyncio.run(two_messages())
    timings = [r.getMessage() for r in caplog.records if "timing" in r.getMessage()]
    assert timings == [
        "reply 7 timing: queued 0.0 s, draft 0.0 s, first text 11.5 s, final message 14.5 s",
        "reply 7 timing: queued 3.0 s, draft 0.0 s, first text 11.5 s, final message 14.5 s",
    ]


def test_the_reply_carries_buttons_that_rate_it():
    curator, _, recorder = _bot(script=_chunks(["Hola"], every_s=0.1))
    _say(curator, "hola")
    [reply] = recorder.of("message")
    assert reply.markup == feedback_keyboard(DONE.message_id)
    labels = [b.text for b in reply.markup.inline_keyboard[0]]
    assert labels == ["👍", "👎"]
    data = [b.callback_data for b in reply.markup.inline_keyboard[0]]
    assert [parse_feedback(d) for d in data] == [(DONE.message_id, "good"), (7, "bad")]


def test_the_reply_and_its_draft_go_as_html_from_the_models_markdown():
    chunks = ["**Fundació Miró** ", "& *friends*"]
    curator, _, recorder = _bot(script=_chunks(chunks, every_s=1.5))
    _say(curator, "what's on?")
    html = "<b>Fundació Miró</b> &amp; <i>friends</i>"
    assert recorder.messages() == [html]
    assert recorder.of("message")[0].parse_mode == "HTML"
    # A draft caught between the markers shows them as they are, escaped.
    assert [d.text for d in recorder.drafts()] == ["", "<b>Fundació Miró</b> ", html]
    assert {d.parse_mode for d in recorder.drafts()} == {"HTML"}


def test_html_telegram_cannot_parse_goes_again_as_plain_text(caplog):
    curator, _, recorder = _bot(script=_chunks(["**a *b** c*"], every_s=1.5))
    recorder.refuse_html = True
    with caplog.at_level("WARNING", logger="art_curator.clients.telegram_bot"):
        _say(curator, "what's on?")
    assert recorder.messages() == ["**a *b** c*"]
    assert recorder.of("message")[0].parse_mode is None
    assert recorder.of("message")[0].markup is not None  # the buttons survive the fallback
    assert "reply sent as plain text" in caplog.text


def test_fixed_lines_stay_plain_text():
    curator, _, recorder = _bot(script=[], fail=ChatFailed("boom"))
    _say(curator, "hola")
    assert recorder.messages() == [ERROR_LINE]
    assert recorder.of("message")[0].parse_mode is None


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
    # The buttons rate the reply as a whole: under its last part only.
    assert [m.markup for m in recorder.of("message")] == [None, feedback_keyboard(7)]


def test_a_failed_turn_sends_the_error_line_only():
    curator, _, recorder = _bot(script=[(0.5, TextChunk("Avui "))], fail=ChatFailed("boom"))
    _say(curator, "hola")
    assert recorder.messages() == [ERROR_LINE]
    assert recorder.of("message")[0].markup is None  # nothing was saved to rate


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


# --- Admission and commands --------------------------------------------------------------------


def test_someone_the_api_does_not_admit_is_refused_everywhere(caplog):
    curator, _, recorder = _bot(fail=NotAdmitted(), fail_with=NotAdmitted())

    async def run() -> None:
        await curator.on_text(CHAT, PERSON, 42, "what's on?")
        await curator.on_start(CHAT, PERSON, "")
        await curator.on_new(CHAT, PERSON)
        await curator.on_profile(CHAT, PERSON)
        await curator.on_location(CHAT, PERSON, 41.4, 2.2)
        await curator.on_feedback("q1", CHAT, PERSON, 50, "fb:7:good")
        # Not refused out loud: it comes every few seconds.
        await curator.on_live_location(PERSON, 41.4, 2.2)

    with caplog.at_level("INFO"):
        asyncio.run(run())
    assert recorder.messages() == [REFUSAL] * 5
    assert [a.text for a in recorder.of("answer")] == [REFUSAL]
    assert len(REFUSAL) <= 200  # Telegram's limit for the text over a button press
    assert recorder.of("edit_markup") == []
    assert str(PERSON) not in caplog.text  # a stranger's id is kept nowhere, the log included


@pytest.mark.parametrize(
    ("refusal", "line"), [(DailyLimitReached(), DAILY_LIMIT), (BudgetExhausted(), BUDGET_SPENT)]
)
def test_a_message_past_a_daily_limit_gets_its_line(refusal, line):
    curator, _, recorder = _bot(fail=refusal)
    _say(curator, "hola")
    assert recorder.messages() == [line]
    assert recorder.of("message")[0].markup is None  # no reply to rate


def test_an_invite_link_is_redeemed_once_and_welcomes():
    curator, api, recorder = _bot()
    asyncio.run(curator.on_start(CHAT, PERSON, "the-code"))
    assert api.calls == [("redeem_invite", str(PERSON), "the-code")]
    assert recorder.messages() == [WELCOME]


def test_a_refused_invite_link_says_the_link_is_the_problem():
    # Used, expired or unknown: the API does not say which, so neither does the bot.
    curator, api, recorder = _bot(fail_with=NotAdmitted())
    asyncio.run(curator.on_start(CHAT, PERSON, "a-used-code"))
    assert api.calls == [("redeem_invite", str(PERSON), "a-used-code")]
    assert recorder.messages() == [INVITE_REFUSED]


def test_a_start_that_cannot_reach_the_api_says_so():
    curator, _, recorder = _bot(fail_with=httpx2.ConnectError("refused"))
    asyncio.run(curator.on_start(CHAT, PERSON, "the-code"))
    assert recorder.messages() == [COMMAND_FAILED]  # not a refusal: the link still works


def test_help_and_forget_answer_anyone():
    # So that someone whose access was withdrawn can find /forget, and use it.
    curator, api, recorder = _bot(fail_with=NotAdmitted())

    async def run() -> None:
        await curator.on_help(CHAT, PERSON)
        await curator.on_forget(CHAT, PERSON)

    asyncio.run(run())
    assert api.calls == []
    assert recorder.messages() == [HELP, FORGET_ASK]


class ProfileRecorder:
    """PTB's `Bot`, as far as `set_profile` calls it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def set_my_short_description(self, short_description: str) -> bool:
        self.calls.append(("short_description", short_description))
        return True

    async def set_my_description(self, description: str) -> bool:
        self.calls.append(("description", description))
        return True

    async def set_my_commands(self, commands) -> bool:
        self.calls.append(("commands", [(c.command, c.description) for c in commands]))
        return True


def test_the_bot_profile_is_the_tenants_branding():
    bot = ProfileRecorder()
    asyncio.run(set_profile(bot, BRANDING))
    assert bot.calls == [
        ("short_description", "A test bot."),
        ("description", "A bot the tests talk to."),
        (
            "commands",
            [("new", "Start over"), ("profile", "What it knows"), ("forget", "Delete it all")],
        ),
    ]


@pytest.mark.parametrize("tenant", [CATALUNYA, HARBOUR], ids=["catalunya", "harbour"])
def test_the_bot_holds_no_tenant_text(tenant):
    """One bot for every tenant (ADR 0004): whatever names one comes from `GET /about`."""
    source = Path(telegram_bot.__file__).read_text(encoding="utf-8")
    branding = tenant.branding
    texts = [tenant.name, tenant.region, branding.short_description, branding.description]
    texts += [branding.welcome, branding.help, *branding.commands.model_dump().values()]
    texts += [line for line in branding.help.splitlines() if line]
    assert [text for text in texts if text in source] == []
    assert "Barcelona" not in source


def test_new_and_profile_make_one_call_each():
    facts = [ProfileFact(1, "media", "likes photography")]
    curator, api, recorder = _bot(facts=facts)

    async def run() -> None:
        await curator.on_new(CHAT, PERSON)
        await curator.on_profile(CHAT, PERSON)

    asyncio.run(run())
    assert api.calls == [("new_conversation", str(PERSON)), ("profile", str(PERSON))]
    assert recorder.messages() == ["New conversation.", "• media: likes photography"]


def test_a_failed_command_says_so():
    curator, api, recorder = _bot()

    async def boom(user):
        raise httpx2.ConnectError("refused")

    api.profile = boom
    asyncio.run(curator.on_profile(CHAT, PERSON))
    assert recorder.messages() == [COMMAND_FAILED]


# --- Location ----------------------------------------------------------------------------------


def test_a_shared_location_is_one_call_and_no_turn():
    curator, api, recorder = _bot(script=_chunks(["Hola"], every_s=0.1))
    asyncio.run(curator.on_location(CHAT, PERSON, 41.40371, 2.20412))
    assert api.calls == [("share_location", str(PERSON), 41.40371, 2.20412)]  # as sent
    assert recorder.messages() == [LOCATION_SAVED]
    assert recorder.drafts() == []


def test_a_live_location_update_is_saved_silently():
    curator, api, recorder = _bot()
    asyncio.run(curator.on_live_location(PERSON, 41.40371, 2.20412))
    assert api.calls == [("share_location", str(PERSON), 41.40371, 2.20412)]
    assert recorder.sent == []


def test_a_location_the_api_refuses_says_so():
    curator, _, recorder = _bot(fail_with=httpx2.ConnectError("refused"))
    asyncio.run(curator.on_location(CHAT, PERSON, 41.4, 2.2))
    assert recorder.messages() == [COMMAND_FAILED]

    curator, _, recorder = _bot(fail_with=httpx2.ConnectError("refused"))
    asyncio.run(curator.on_live_location(PERSON, 41.4, 2.2))
    assert recorder.sent == []  # a live update that fails is only logged


# --- 👍/👎 -------------------------------------------------------------------------------------


REPLY_MESSAGE = 50  # the Telegram message the buttons are on


def test_each_press_is_one_feedback_call_and_marks_its_button():
    curator, api, recorder = _bot()

    async def run() -> None:
        await curator.on_feedback("q1", CHAT, PERSON, REPLY_MESSAGE, "fb:7:good")
        await curator.on_feedback("q2", CHAT, PERSON, REPLY_MESSAGE, "fb:7:bad")

    asyncio.run(run())
    # The second press sends its own rating; the API replaces the first (test_api.py).
    assert api.calls == [
        ("feedback", str(PERSON), 7, "good"),
        ("feedback", str(PERSON), 7, "bad"),
    ]
    assert [a.text for a in recorder.of("answer")] == [RATED, RATED]
    edits = recorder.of("edit_markup")
    assert [e.message_id for e in edits] == [REPLY_MESSAGE, REPLY_MESSAGE]
    assert [[b.text for b in e.markup.inline_keyboard[0]] for e in edits] == [
        ["👍 ✓", "👎"],
        ["👍", "👎 ✓"],
    ]
    assert edits[-1].markup == feedback_keyboard(7, "bad")
    assert recorder.messages() == []


def test_the_same_button_twice_is_still_rated():
    curator, api, recorder = _bot()
    recorder.refuse_edits = True  # Telegram: the keyboard is already as asked
    asyncio.run(curator.on_feedback("q1", CHAT, PERSON, REPLY_MESSAGE, "fb:7:good"))
    assert api.calls == [("feedback", str(PERSON), 7, "good")]
    assert [a.text for a in recorder.of("answer")] == [RATED]


@pytest.mark.parametrize(
    ("failure", "says"),
    [
        (_status_error(404), RATING_GONE),  # from before a /forget
        (_status_error(500), COMMAND_FAILED),
        (httpx2.ConnectError("refused"), COMMAND_FAILED),
    ],
)
def test_a_rating_the_api_refuses_leaves_the_buttons(failure, says):
    curator, api, recorder = _bot(fail_with=failure)
    asyncio.run(curator.on_feedback("q1", CHAT, PERSON, REPLY_MESSAGE, "fb:7:good"))
    assert len(api.calls) == 1
    assert [a.text for a in recorder.of("answer")] == [says]
    assert recorder.of("edit_markup") == []


@pytest.mark.parametrize("data", ["fb:", "fb:x:good", "fb:7:meh", "fb:7", "fb:-7:good"])
def test_a_malformed_button_makes_no_call(data):
    curator, api, recorder = _bot()
    asyncio.run(curator.on_feedback("q1", CHAT, PERSON, REPLY_MESSAGE, data))
    assert api.calls == []
    assert [a.text for a in recorder.of("answer")] == [""]


# --- /forget -----------------------------------------------------------------------------------


QUESTION_MESSAGE = 60  # the Telegram message /forget's question is on


def test_forget_asks_first_and_deletes_nothing_until_confirmed():
    curator, api, recorder = _bot()

    async def run() -> None:
        await curator.on_forget(CHAT, PERSON)
        await curator.on_forget_answer("q1", CHAT, PERSON, QUESTION_MESSAGE, FORGET_NO)

    asyncio.run(run())
    assert api.calls == []
    [question] = recorder.of("message")
    assert question.text == FORGET_ASK
    data = [b.callback_data for b in question.markup.inline_keyboard[0]]
    assert data == [FORGET_YES, FORGET_NO]
    [edit] = recorder.of("edit_text")
    assert (edit.message_id, edit.text, edit.markup) == (QUESTION_MESSAGE, FORGET_KEPT, None)


def test_confirmed_forget_is_one_call():
    curator, api, recorder = _bot()
    asyncio.run(curator.on_forget_answer("q1", CHAT, PERSON, QUESTION_MESSAGE, FORGET_YES))
    assert api.calls == [("forget", str(PERSON))]
    assert [a.text for a in recorder.of("answer")] == [""]
    [edit] = recorder.of("edit_text")
    assert (edit.message_id, edit.text, edit.markup) == (QUESTION_MESSAGE, FORGOTTEN, None)


def test_a_failed_forget_says_so():
    curator, _, recorder = _bot(fail_with=httpx2.ConnectError("refused"))
    asyncio.run(curator.on_forget_answer("q1", CHAT, PERSON, QUESTION_MESSAGE, FORGET_YES))
    assert [e.text for e in recorder.of("edit_text")] == [COMMAND_FAILED]


def test_a_question_that_cannot_be_edited_is_answered_anew():
    curator, _, recorder = _bot()
    recorder.refuse_edits = True
    asyncio.run(curator.on_forget_answer("q1", CHAT, PERSON, QUESTION_MESSAGE, FORGET_YES))
    assert recorder.messages() == [FORGOTTEN]


def test_forget_waits_for_the_turn_in_flight():
    hold = asyncio.Event()
    curator, api, recorder = _bot(script=_chunks(["Hola"], every_s=0.1), hold=hold)

    async def run() -> None:
        turn = asyncio.create_task(curator.on_text(CHAT, PERSON, 42, "hola"))
        await asyncio.sleep(0)  # the turn starts and waits before its `done`
        forget = asyncio.create_task(
            curator.on_forget_answer("q1", CHAT, PERSON, QUESTION_MESSAGE, FORGET_YES)
        )
        await asyncio.sleep(0)
        assert [c[0] for c in api.calls] == ["chat"]  # forget is waiting
        hold.set()
        await asyncio.gather(turn, forget)

    asyncio.run(run())
    assert [c[0] for c in api.calls] == ["chat", "forget"]


# --- PTB wiring --------------------------------------------------------------------------------


USER = {"id": PERSON, "is_bot": False, "first_name": "A"}
POINT = {"latitude": 41.40371, "longitude": 2.20412}


def _message(chat_type: str, text: str | None = None, **more) -> dict:
    message = {"message_id": 42, "date": 0, "chat": {"id": CHAT, "type": chat_type}, "from": USER}
    if text is not None:
        message["text"] = text
        if text.startswith("/"):
            command = text.split()[0]
            message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(command)}]
    return message | more


def _update(bot: Bot, chat_type: str, text: str) -> Update:
    return Update.de_json({"update_id": 1, "message": _message(chat_type, text)}, bot)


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
        ("/start kY3_-code", "/start"),  # an invite link, opened
        ("/new", "/new"),
        ("/profile", "/profile"),
        ("/forget", "/forget"),
        ("/help", "on_help"),  # the catch-all for commands
        ("/nope", "on_help"),
    ],
)
def test_private_messages_reach_their_handler(application, text, runs):
    assert _first_handler(application, _update(application.bot, "private", text)) == runs


@pytest.mark.parametrize(("text", "code"), [("/start kY3_-code", "kY3_-code"), ("/start", "")])
def test_start_hands_over_the_links_code(text, code):
    application = ApplicationBuilder().token("123:not-a-real-token").build()
    application.bot._bot_user = User(123, "Curator", is_bot=True, username="curator_bot")
    curator, api, _ = _bot()
    add_handlers(application, curator)
    update = _update(application.bot, "private", text)
    start = application.handlers[0][0]

    async def run() -> None:
        context = ContextTypes.DEFAULT_TYPE(application)
        await start.handle_update(update, application, start.check_update(update), context)

    asyncio.run(run())
    assert api.calls == [("redeem_invite", str(PERSON), code)]


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
@pytest.mark.parametrize("text", ["hola", "/start", "/new", "/forget"])
def test_group_messages_are_ignored(application, chat_type, text):
    assert _first_handler(application, _update(application.bot, chat_type, text)) == "nothing"


@pytest.mark.parametrize(
    ("kind", "chat_type", "message", "runs"),
    [
        ("message", "private", {"location": POINT}, "location"),
        ("message", "private", {"location": POINT | {"live_period": 900}}, "location"),
        ("edited_message", "private", {"location": POINT, "edit_date": 1}, "live_location"),
        ("edited_message", "private", {"text": "hola", "edit_date": 1}, "nothing"),
        ("message", "group", {"location": POINT}, "nothing"),
        ("edited_message", "group", {"location": POINT, "edit_date": 1}, "nothing"),
    ],
)
def test_locations_reach_their_handler(application, kind, chat_type, message, runs):
    update = Update.de_json({"update_id": 1, kind: _message(chat_type) | message}, application.bot)
    assert _first_handler(application, update) == runs


@pytest.mark.parametrize(
    ("data", "runs"),
    [("fb:7:good", "on_feedback"), (FORGET_YES, "on_forget_answer"), ("other", "nothing")],
)
def test_button_presses_reach_their_handler(application, data, runs):
    query = {
        "id": "q1",
        "from": USER,
        "chat_instance": "c",
        "data": data,
        "message": _message("private", "a reply"),
    }
    update = Update.de_json({"update_id": 1, "callback_query": query}, application.bot)
    assert _first_handler(application, update) == runs


# --- Pieces ------------------------------------------------------------------------------------


def test_feedback_data_round_trips_and_fits_telegram():
    for reply_id in (1, 7, 2**63 - 1):
        for button in feedback_keyboard(reply_id).inline_keyboard[0]:
            assert len(button.callback_data.encode()) <= 64  # Telegram's limit
            assert parse_feedback(button.callback_data)[0] == reply_id
    assert parse_feedback(FORGET_YES) is None


def test_split_prefers_a_paragraph_then_a_line_then_a_space():
    assert split_reply("short") == ["short"]
    assert split_reply("aaaa\n\nbb\ncc", limit=8) == ["aaaa", "bb\ncc"]
    assert split_reply("aaaa\nbbbbbb", limit=8) == ["aaaa", "bbbbbb"]
    assert split_reply("aaa bbb ccc", limit=8) == ["aaa bbb", "ccc"]
    assert split_reply("a" * 10, limit=4) == ["aaaa", "aaaa", "aa"]


def test_settings_want_the_bots_own_key(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("CURATOR_API_KEY", "")  # what Compose passes when .env has none
    with pytest.raises(ValidationError, match="curator_api_key"):
        BotSettings(_env_file=None)


def test_compose_gives_the_bot_its_own_settings_and_no_other_clients_key():
    compose = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    services = yaml.safe_load(compose.read_text())["services"]

    bot = services["bot"]
    assert "env_file" not in bot  # .env holds every client's key
    assert set(bot["environment"]) == {name.upper() for name in BotSettings.model_fields}
    # The API has hashes to check keys against: of the keys themselves it gets the health check's.
    blanked = {name for name, value in services["api"]["environment"].items() if value == ""}
    assert blanked == {"CURATOR_API_KEY", "CLI_API_KEY", "TELEGRAM_BOT_TOKEN"}


def test_the_bot_logs_no_request_urls(monkeypatch):
    # One carries the bot's token, the other the person's Telegram id.
    monkeypatch.setattr(
        telegram_bot, "build_application", lambda _: SimpleNamespace(run_polling=list)
    )
    monkeypatch.setattr(telegram_bot, "BotSettings", lambda: None)
    loggers = [logging.getLogger(name) for name in ("httpx", "httpx2")]
    for logger in loggers:
        monkeypatch.setattr(logger, "level", logging.NOTSET)

    telegram_bot.main()

    assert [logger.isEnabledFor(logging.INFO) for logger in loggers] == [False, False]
