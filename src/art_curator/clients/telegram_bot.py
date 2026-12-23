"""The Telegram bot: a client of the curator's HTTP API, for people who were sent an invite.

    uv run python -m art_curator.clients.telegram_bot      # or Compose's `bot` service

Each private-chat message is one `POST /chat` turn (`CuratorApi.chat`) as
`user=<the Telegram user id>`, with the bot's own key (`CURATOR_API_KEY`). The reply streams into
a message draft (`sendMessageDraft`), then lands as one ordinary message, split on a paragraph
when it is longer than Telegram allows.
The reply carries 👍/👎 buttons that rate it (`POST /feedback`). A shared location is kept by the
API for the conversation (`PUT …/location`), with no turn; a live location's later updates replace
it silently. `/new`, `/profile` and `/forget` mirror `cli chat`'s commands; `/forget` asks first.
Group chats are ignored.

Who may talk to it is the API's to say. An invite is a link, `t.me/<bot>?start=<code>`: opening it
makes Telegram send `/start <code>`, and the bot passes the code on
(`CuratorApi.redeem_invite`). Anyone the API does not admit gets one fixed line, and so does a
message past one of the API's daily limits. `/help` and
`/forget` answer everyone, so a person whose access was withdrawn can still have their data
deleted.

The bot names no tenant: one bot per deployment, with its own token and key (ADR 0004). At startup
it reads the deployment's branding from `GET /about`, sets its Telegram profile from it (short
description, description and the commands' descriptions), and greets with its `welcome` and
`help`. Its other lines are fixed and the same for every tenant.

The bot keeps no state of its own and polls Telegram (no inbound port). It reads its settings
from env / `.env`, not from `config.py`: a client never imports the backend (CLAUDE.md § 3).
The model's reply, and its draft, go as HTML converted from its Markdown (`telegram_format`), so
`**bold**` shows bold, not as asterisks; if Telegram cannot parse that HTML, the same reply goes as
plain text (`send_markdown`). The bot's own fixed lines are plain text.
"""

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

import httpx2
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatType, MessageLimit, ParseMode
from telegram.error import BadRequest, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from art_curator.clients.api import (
    Branding,
    BudgetExhausted,
    ChatFailed,
    CuratorApi,
    DailyLimitReached,
    NotAdmitted,
    ReplyDone,
    TextChunk,
    ToolStatus,
)
from art_curator.clients.telegram_format import to_telegram_html

log = logging.getLogger(__name__)

# Telegram's longest message, in characters (4096).
MESSAGE_LIMIT = MessageLimit.MAX_TEXT_LENGTH
# At most one draft update a second: an estimate of what Telegram tolerates, checked live.
DRAFT_INTERVAL_S = 1.0
# A draft lasts ~30 s on screen. A turn waiting on the model's rate limit can be silent longer
# than that, so the draft is sent again after this long without an update.
DRAFT_KEEPALIVE_S = 20.0

# What the person sees. Fixed lines, so they cannot vary with what went wrong.
LOOKING = "Looking through what's on…"
ERROR_LINE = "Something went wrong and nothing was saved. Try again."
COMMAND_FAILED = "Something went wrong. Try again."
NO_REPLY = "I have no answer to that. Try asking another way."
# To anyone the API does not admit, whatever the reason: no invite, one that no longer works, or
# access withdrawn. Also shown over a 👍/👎 press, where Telegram allows 200 characters.
REFUSAL = (
    "Sorry, this is a private bot: you need an invite link to talk to it, and each link works "
    "once, for a limited time. /forget deletes anything I kept about you."
)
# To an invite link the API refuses. The API answers unknown, used and expired codes alike (ADR
# 0003), so this line cannot tell them apart either; it only says the link was the problem.
INVITE_REFUSED = (
    "This invite link doesn't work: it has been used already, or it has expired. "
    "Ask whoever sent it to you for a new one. /forget deletes anything I kept about you."
)
# The API's two daily limits: this person's turns, and what everyone's chat may cost.
DAILY_LIMIT = "That's all the messages I can answer for you today. Write to me again tomorrow."
BUDGET_SPENT = "I've answered all I can for everyone today. Write to me again tomorrow."
# The commands Telegram's menu lists, in order. What each does is the tenant's to say
# (`Branding.commands`); /start and /help are not listed.
COMMANDS = ("new", "profile", "forget")
LOCATION_SAVED = (
    "Got it: I'll look near there until this conversation ends. Ask away, e.g. what's on near me?"
)
RATED = "Thanks, noted."
RATING_GONE = "That reply is no longer kept, so it can't be rated."
FORGET_ASK = (
    "Forget everything? This deletes what I remember about you, every conversation and your "
    "access: to talk to me again you would need a new invite. It cannot be undone."
)
# Sent once the database is empty. Langfuse deletes in its own time, if it holds anything: the API
# does not say (`obs/turn_traces.py`).
FORGOTTEN = (
    "Forgotten: what I remembered about you and every conversation are deleted. "
    "Copies in my technical logs are deleted too, which can take a little longer. "
    "To talk to me again, ask for a new invite."
)
FORGET_KEPT = "Nothing deleted."

Rating = Literal["good", "bad"]
# A button's `callback_data` (at most 64 bytes): `fb:<reply's message_id>:good|bad`, or
# `forget:yes|no`.
FEEDBACK_PREFIX = "fb:"
FORGET_YES, FORGET_NO = "forget:yes", "forget:no"


def feedback_keyboard(reply_id: int, chosen: Rating | None = None) -> InlineKeyboardMarkup:
    """👍/👎 under the reply with the API's `message_id` `reply_id`; `chosen` is marked ✓."""

    def button(rating: Rating, emoji: str) -> InlineKeyboardButton:
        label = f"{emoji} ✓" if rating == chosen else emoji
        return InlineKeyboardButton(label, callback_data=f"{FEEDBACK_PREFIX}{reply_id}:{rating}")

    return InlineKeyboardMarkup([[button("good", "👍"), button("bad", "👎")]])


def parse_feedback(data: str) -> tuple[int, Rating] | None:
    """The reply id and rating in a 👍/👎 button's `callback_data`, or None if it is not one."""
    if not data.startswith(FEEDBACK_PREFIX):
        return None
    reply_id, _, rating = data.removeprefix(FEEDBACK_PREFIX).partition(":")
    if not reply_id.isdigit() or rating not in ("good", "bad"):
        return None
    return int(reply_id), rating


FORGET_KEYBOARD = InlineKeyboardMarkup(
    [
        [
            InlineKeyboardButton("Forget everything", callback_data=FORGET_YES),
            InlineKeyboardButton("Keep", callback_data=FORGET_NO),
        ]
    ]
)


class BotSettings(BaseSettings):
    """The bot's own settings, from env / `.env` (which also holds the backend's: ignored)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: SecretStr
    # Where the API listens: Compose's `bot` service sets http://api:8000.
    curator_api_url: str = "http://127.0.0.1:8000"
    # The bot's own key, listed in the API's API_CLIENT_KEYS: it decides whose users these are.
    curator_api_key: SecretStr = Field(min_length=1)


class Sender(Protocol):
    """The Bot API methods the bot uses: PTB's `Bot`, or a recorder in tests."""

    async def send_message_draft(
        self, chat_id: int, draft_id: int, text: str | None = None, parse_mode: str | None = None
    ) -> bool: ...

    async def send_message(
        self,
        chat_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        parse_mode: str | None = None,
    ) -> object: ...

    async def edit_message_text(
        self,
        text: str,
        chat_id: int,
        message_id: int,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> object: ...

    async def edit_message_reply_markup(
        self, chat_id: int, message_id: int, reply_markup: InlineKeyboardMarkup | None = None
    ) -> object: ...

    async def answer_callback_query(
        self, callback_query_id: str, text: str | None = None
    ) -> bool: ...


async def send_markdown(send: Callable[..., Awaitable[object]], markdown: str, **kwargs) -> None:
    """Call `send` (a `Sender`'s `send_message` or `send_message_draft`) with `markdown` as
    Telegram HTML, and `kwargs`. If Telegram cannot parse the HTML (markers that cross, see
    `telegram_format`), send `markdown` again as plain text: asterisks beat no reply."""
    try:
        await send(text=to_telegram_html(markdown), parse_mode=ParseMode.HTML, **kwargs)
    except BadRequest as exc:
        if "can't parse entities" not in exc.message.lower():
            raise
        log.warning("reply sent as plain text: %s", exc)
        await send(text=markdown, **kwargs)


def split_reply(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """`text` as messages of at most `limit` characters, each cut at the last paragraph break
    that fits, else the last line break, else the last space, else at the limit."""
    parts = []
    while len(text) > limit:
        cut = _cut_point(text[:limit])
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    parts.append(text)
    return parts


def _cut_point(head: str) -> int:
    """Where to end a message that must fit in `head`."""
    for separator in ("\n\n", "\n", " "):
        at = head.rfind(separator)
        if at > 0:
            return at
    return len(head)


class Draft:
    """The draft one reply streams into: `show` the text it should hold now, and it is sent at
    most once every `DRAFT_INTERVAL_S`. `tick`, called every second or so while the turn runs,
    sends what an earlier `show` held back, and sends the draft again before it would vanish."""

    def __init__(
        self, sender: Sender, chat_id: int, draft_id: int, clock: Callable[[], float]
    ) -> None:
        self._sender = sender
        self._chat_id = chat_id
        self._draft_id = draft_id  # non-zero; one per reply
        self._clock = clock
        self._wanted: str | None = None  # what the draft should show
        self._shown: str | None = None  # what it last showed
        self._sent_at: float | None = None
        self._lock = asyncio.Lock()  # `show` and `tick` run in different tasks

    async def show(self, text: str) -> None:
        self._wanted = text
        await self._send_if_due(resend=False)

    async def tick(self) -> None:
        await self._send_if_due(resend=True)

    def _due(self, now: float, *, resend: bool) -> bool:
        if self._wanted is None:
            return False
        if self._sent_at is None:
            return True
        since = now - self._sent_at
        if since < DRAFT_INTERVAL_S:
            return False
        if self._wanted != self._shown:
            return True
        return resend and since >= DRAFT_KEEPALIVE_S

    async def _send_if_due(self, *, resend: bool) -> None:
        async with self._lock:
            now = self._clock()
            if not self._due(now, resend=resend):
                return
            text = self._wanted
            try:
                await send_markdown(
                    self._sender.send_message_draft,
                    text,
                    chat_id=self._chat_id,
                    draft_id=self._draft_id,
                )
            except TelegramError as exc:  # a lost draft costs nothing: the final message follows
                log.warning("draft not sent: %s", exc)
            self._shown, self._sent_at = text, now


class ProfileSetter(Protocol):
    """The Bot API methods that set the bot's own profile: PTB's `Bot`, or a recorder in tests."""

    async def set_my_short_description(self, short_description: str) -> bool: ...

    async def set_my_description(self, description: str) -> bool: ...

    async def set_my_commands(self, commands: list[BotCommand]) -> bool: ...


async def set_profile(bot: ProfileSetter, branding: Branding) -> None:
    """Show the tenant's branding in Telegram: the bot's short description (on its profile and in
    shared links), its description (in an empty chat, before /start) and the command menu."""
    await bot.set_my_short_description(short_description=branding.short_description)
    await bot.set_my_description(description=branding.description)
    await bot.set_my_commands([BotCommand(name, branding.commands[name]) for name in COMMANDS])


class TelegramCurator:
    """What the bot does with each message and command, apart from PTB's `Update` plumbing.
    `branding` is the deployment's, from `GET /about`."""

    def __init__(
        self,
        api: CuratorApi,
        sender: Sender,
        branding: Branding,
        *,
        clock: Callable[[], float] = time.monotonic,
        tick_s: float = 1.0,
    ) -> None:
        self._api = api
        self._sender = sender
        self._branding = branding
        self._clock = clock
        self._tick_s = tick_s
        # One turn at a time per person: a second message waits for the first reply.
        self._turns: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def on_text(self, chat_id: int, user_id: int, message_id: int, text: str) -> None:
        received = self._clock()
        async with self._turns[user_id]:
            await self._turn(chat_id, str(user_id), text, draft_id=message_id, received=received)

    async def on_start(self, chat_id: int, user_id: int, code: str) -> None:
        """`/start`, with the invite code of the link that was opened, or an empty one: the API
        then only says whether the person is admitted already. A refused link gets its own line,
        so that whoever opened it knows the link, not the bot, is what stopped them."""
        try:
            await self._api.redeem_invite(str(user_id), code)
        except NotAdmitted:
            await self._sender.send_message(chat_id, INVITE_REFUSED if code else REFUSAL)
            return
        except httpx2.HTTPError:
            log.exception("/start failed")
            await self._sender.send_message(chat_id, COMMAND_FAILED)
            return
        await self._sender.send_message(
            chat_id, f"{self._branding.welcome}\n\n{self._branding.help}"
        )

    async def on_help(self, chat_id: int, user_id: int) -> None:
        await self._sender.send_message(chat_id, self._branding.help)

    async def on_new(self, chat_id: int, user_id: int) -> None:
        try:
            await self._api.new_conversation(str(user_id))
        except NotAdmitted:
            await self._sender.send_message(chat_id, REFUSAL)
            return
        except httpx2.HTTPError:
            log.exception("/new failed")
            await self._sender.send_message(chat_id, COMMAND_FAILED)
            return
        await self._sender.send_message(chat_id, "New conversation.")

    async def on_profile(self, chat_id: int, user_id: int) -> None:
        try:
            facts = await self._api.profile(str(user_id))
        except NotAdmitted:
            await self._sender.send_message(chat_id, REFUSAL)
            return
        except httpx2.HTTPError:
            log.exception("/profile failed")
            await self._sender.send_message(chat_id, COMMAND_FAILED)
            return
        remembered = "\n".join(f"• {fact.topic}: {fact.fact}" for fact in facts)
        await self._sender.send_message(chat_id, remembered or "Nothing remembered about you yet.")

    async def on_location(self, chat_id: int, user_id: int, lat: float, lon: float) -> None:
        """A shared location: the API keeps it for the conversation. No turn, no model call."""
        try:
            await self._api.share_location(str(user_id), lat, lon)
        except NotAdmitted:
            await self._sender.send_message(chat_id, REFUSAL)
            return
        except httpx2.HTTPError:
            log.exception("location not saved")
            await self._sender.send_message(chat_id, COMMAND_FAILED)
            return
        await self._sender.send_message(chat_id, LOCATION_SAVED)

    async def on_live_location(self, user_id: int, lat: float, lon: float) -> None:
        """A live location moved: replace the point silently. It arrives every few seconds, so
        it is not acknowledged, and a stranger's is not even refused."""
        try:
            await self._api.share_location(str(user_id), lat, lon)
        except NotAdmitted:
            return
        except httpx2.HTTPError:
            log.warning("live location update not saved", exc_info=True)

    async def on_forget(self, chat_id: int, user_id: int) -> None:
        """Ask before deleting: the answer comes back to `on_forget_answer`. Anyone may ask: the
        API forgets a person it no longer admits too."""
        await self._sender.send_message(chat_id, FORGET_ASK, reply_markup=FORGET_KEYBOARD)

    async def on_forget_answer(
        self, query_id: str, chat_id: int, user_id: int, message_id: int, data: str
    ) -> None:
        """A press on `/forget`'s question (message `message_id`): delete everything on
        `FORGET_YES`, nothing on anything else. The question is replaced by the outcome."""
        await self._sender.answer_callback_query(query_id)
        outcome = FORGET_KEPT
        if data == FORGET_YES:
            # After the person's turn in flight, if any: it would save into what is deleted.
            async with self._turns[user_id]:
                try:
                    await self._api.forget(str(user_id))
                    outcome = FORGOTTEN
                except httpx2.HTTPError:
                    log.exception("/forget failed")
                    outcome = COMMAND_FAILED
        await self._edit_text(chat_id, message_id, outcome)

    async def on_feedback(
        self, query_id: str, chat_id: int, user_id: int, message_id: int, data: str
    ) -> None:
        """A 👍/👎 press under a reply (the Telegram message `message_id`): one `POST /feedback`;
        the API replaces an earlier rating of the same reply. The pressed button is marked."""
        parsed = parse_feedback(data)
        if parsed is None:
            await self._sender.answer_callback_query(query_id)
            return
        reply_id, rating = parsed
        try:
            await self._api.feedback(str(user_id), reply_id, rating)
        except NotAdmitted:  # e.g. after /forget
            await self._sender.answer_callback_query(query_id, REFUSAL)
            return
        except httpx2.HTTPStatusError as exc:
            log.warning("feedback not saved: %s", exc)
            # A reply from before /forget, pressed once a new invite let the person back in.
            gone = exc.response.status_code == httpx2.codes.NOT_FOUND
            await self._sender.answer_callback_query(
                query_id, RATING_GONE if gone else COMMAND_FAILED
            )
            return
        except httpx2.HTTPError:
            log.exception("feedback not saved")
            await self._sender.answer_callback_query(query_id, COMMAND_FAILED)
            return
        await self._sender.answer_callback_query(query_id, RATED)
        try:
            await self._sender.edit_message_reply_markup(
                chat_id, message_id, reply_markup=feedback_keyboard(reply_id, rating)
            )
        except TelegramError as exc:  # e.g. the same button again: "message is not modified"
            log.info("keyboard not updated: %s", exc)

    async def _edit_text(self, chat_id: int, message_id: int, text: str) -> None:
        try:
            await self._sender.edit_message_text(text, chat_id=chat_id, message_id=message_id)
        except TelegramError:  # the message was deleted, or is too old to edit: say it anew
            log.warning("message not edited", exc_info=True)
            await self._sender.send_message(chat_id, text)

    async def _turn(
        self, chat_id: int, user: str, text: str, *, draft_id: int, received: float
    ) -> None:
        """Send `text` as the user's next message and stream the reply into a draft, then send
        it as messages. A failed turn sends `ERROR_LINE` instead: the server saved nothing. Someone
        the API does not admit gets `REFUSAL`, and a message past a daily limit `DAILY_LIMIT` or
        `BUDGET_SPENT`: no turn runs.
        `received` is when the message reached the bot, before it waited for the person's
        previous turn."""
        started = self._clock()
        draft = Draft(self._sender, chat_id, draft_id, self._clock)
        await draft.show("")  # Telegram's "Thinking…"
        drafted = self._clock()
        first_text_at: float | None = None
        keeper = asyncio.create_task(self._keep_up(draft))
        reply, done, failure = "", None, ERROR_LINE
        try:
            async for event in self._api.chat(user, text):
                match event:
                    case ToolStatus():
                        if not reply:
                            await draft.show(LOOKING)
                    case TextChunk(chunk):
                        if first_text_at is None:
                            first_text_at = self._clock()
                        reply += chunk
                        # The part still being written: the earlier ones are already full.
                        await draft.show(split_reply(reply)[-1])
                    case ReplyDone():
                        done = event
        except NotAdmitted:
            failure = REFUSAL
        except DailyLimitReached:
            failure = DAILY_LIMIT
        except BudgetExhausted:
            failure = BUDGET_SPENT
        except (ChatFailed, httpx2.HTTPError):
            log.exception("turn failed")
        finally:
            keeper.cancel()
        if done is None:
            await self._sender.send_message(chat_id, failure)
            return
        # Split before converting: HTML is never cut inside a tag, and Telegram's limit counts
        # the text without its tags, which is shorter than the Markdown it came from.
        *parts, last = split_reply(reply.strip() or NO_REPLY)
        for part in parts:
            await send_markdown(self._sender.send_message, part, chat_id=chat_id)
        # The buttons go under the last part only: the reply is rated as a whole.
        await send_markdown(
            self._sender.send_message,
            last,
            chat_id=chat_id,
            reply_markup=feedback_keyboard(done.message_id),
        )
        # The P4 sign-off's latency numbers. `queued` is how long the message waited for the
        # same person's previous turn; the other three count from this turn's start, as P3's
        # in-process latency did.
        first_text = "none" if first_text_at is None else f"{first_text_at - started:.1f} s"
        log.info(
            "reply %s timing: queued %.1f s, draft %.1f s, first text %s, final message %.1f s",
            done.message_id,
            started - received,
            drafted - started,
            first_text,
            self._clock() - started,
        )

    async def _keep_up(self, draft: Draft) -> None:
        while True:
            await asyncio.sleep(self._tick_s)
            await draft.tick()


def build_application(settings: BotSettings) -> Application:
    """PTB's `Application`. Before it polls, it asks the API for the deployment's branding, sets
    the bot's profile from it, and wires every handler to a `TelegramCurator`: a bot whose API
    cannot answer `/about` does not start. The API client opens and closes with the application,
    on its event loop."""
    api = CuratorApi(settings.curator_api_url, settings.curator_api_key.get_secret_value())

    async def post_init(application: Application) -> None:
        branding = (await api.about()).branding
        await set_profile(application.bot, branding)
        add_handlers(application, TelegramCurator(api, application.bot, branding))

    async def post_shutdown(application: Application) -> None:
        await api.aclose()

    application = (
        ApplicationBuilder()
        .token(settings.telegram_bot_token.get_secret_value())
        # Two people's turns run at once; one person's run in order (`TelegramCurator._turns`).
        .concurrent_updates(True)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    return application


def add_handlers(application: Application, curator: TelegramCurator) -> None:
    """Route private-chat updates to `curator`. Anything from a group, a channel or a message
    without a sender matches no handler and is dropped; a button press outside a private chat
    is answered and nothing more."""
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE

    def command(
        handle: Callable[[int, int], Awaitable[None]],
    ) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
        """A PTB callback that hands `handle` the chat and the sender."""

        async def callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            await handle(update.effective_chat.id, update.effective_user.id)

        callback.__name__ = handle.__name__  # in PTB's logs: which command ran
        return callback

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        # `/start <code>` from an invite link; a plain `/start` has no arguments.
        code = context.args[0] if context.args else ""
        await curator.on_start(update.effective_chat.id, update.effective_user.id, code)

    async def text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        await curator.on_text(
            update.effective_chat.id, update.effective_user.id, message.message_id, message.text
        )

    async def location(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        point = update.effective_message.location
        await curator.on_location(
            update.effective_chat.id, update.effective_user.id, point.latitude, point.longitude
        )

    async def live_location(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        point = update.effective_message.location
        await curator.on_live_location(update.effective_user.id, point.latitude, point.longitude)

    def button(
        handle: Callable[[str, int, int, int, str], Awaitable[None]],
    ) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
        """A PTB callback that hands `handle` a button press: the query, the chat, the presser,
        the message the button is on, and its data."""

        async def callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            query = update.callback_query
            message = query.message  # None for an inline message; an old one comes as inaccessible
            if message is None or message.chat.type != ChatType.PRIVATE:
                await query.answer()
                return
            await handle(
                query.id, message.chat.id, query.from_user.id, message.message_id, query.data
            )

        callback.__name__ = handle.__name__
        return callback

    application.add_handlers(
        [
            CommandHandler("start", start, filters=private),
            CommandHandler("new", command(curator.on_new), filters=private),
            CommandHandler("profile", command(curator.on_profile), filters=private),
            CommandHandler("forget", command(curator.on_forget), filters=private),
            MessageHandler(private & filters.TEXT & ~filters.COMMAND, text),
            MessageHandler(private & filters.LOCATION, location),
            # A live location's later positions arrive as edits of its first message.
            MessageHandler(
                filters.ChatType.PRIVATE & filters.UpdateType.EDITED_MESSAGE & filters.LOCATION,
                live_location,
            ),
            # /help and any command the bot does not know.
            MessageHandler(private & filters.COMMAND, command(curator.on_help)),
            CallbackQueryHandler(button(curator.on_feedback), pattern=f"^{FEEDBACK_PREFIX}"),
            CallbackQueryHandler(button(curator.on_forget_answer), pattern="^forget:"),
        ]
    )


def main() -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level="INFO")
    # Both HTTP clients log each request's URL at INFO. A Bot API URL carries the bot's token
    # (httpx, under PTB), and the curator API's carry the person's Telegram id (httpx2), a
    # stranger's included.
    for http_client in ("httpx", "httpx2"):
        logging.getLogger(http_client).setLevel(logging.WARNING)
    build_application(BotSettings()).run_polling()


if __name__ == "__main__":
    main()
