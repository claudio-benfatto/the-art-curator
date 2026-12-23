"""A client of the curator's HTTP API (`api/main.py`), for one client's key and one deployment.

`chat` reads `POST /chat`'s Server-Sent Events as they arrive and yields them as `ToolStatus`,
`TextChunk` and a last `ReplyDone`; an `error` event raises `ChatFailed`. The rest are one request
each. The API answers only for people it has admitted: for anyone else every call but `forget`
raises `NotAdmitted`, until `redeem_invite` admits them. `chat` also raises `DailyLimitReached` or
`BudgetExhausted`, until the next midnight at the venues. `about` is whose deployment it is, and
the branding a client shows.

Nothing here imports the backend: this is what any client over HTTP sees.
"""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date
from types import TracebackType
from typing import Any, Literal, Self
from urllib.parse import quote

import httpx2

# A turn can think for a while before its first word; the server sends a keep-alive comment every
# 15 s of silence, so a read that waits longer than this means the connection is gone.
READ_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class ToolStatus:
    """A tool is about to run."""

    tool: str


@dataclass(frozen=True)
class TextChunk:
    """The next piece of the reply."""

    text: str


@dataclass(frozen=True)
class ReplyDone:
    """The turn is over and saved; `message_id` is what `feedback` rates."""

    message_id: int
    iteration_count: int
    stop_reason: str | None


ChatEvent = ToolStatus | TextChunk | ReplyDone


class ChatFailed(Exception):
    """The server could not finish the turn; nothing of it was saved."""


class NotAdmitted(Exception):
    """The API does not admit this person: they have redeemed no invite, or were revoked or
    forgotten since. From `redeem_invite`, the code admits nobody."""


class DailyLimitReached(Exception):
    """This person has had all their turns for today."""


class BudgetExhausted(Exception):
    """The API has spent what it may on chat today: nobody is answered until tomorrow."""


# The API's refusals that a client can tell a person about, by status and `detail`.
REFUSALS: dict[tuple[int, str], type[Exception]] = {
    (httpx2.codes.FORBIDDEN, "not_admitted"): NotAdmitted,
    (httpx2.codes.TOO_MANY_REQUESTS, "daily_limit"): DailyLimitReached,
    (httpx2.codes.SERVICE_UNAVAILABLE, "budget_exhausted"): BudgetExhausted,
}


@dataclass(frozen=True)
class ProfileFact:
    id: int
    topic: str
    fact: str


@dataclass(frozen=True)
class Branding:
    """What a client shows of the deployment's tenant, in the tenant's words."""

    short_description: str  # a line
    description: str  # a paragraph
    welcome: str  # to someone just admitted, before `help`
    help: str  # what to ask, and the commands
    commands: dict[str, str]  # command name ("new", "profile", "forget") -> what it does


@dataclass(frozen=True)
class About:
    name: str
    region: str
    languages: list[str]
    timezone: str
    branding: Branding


class CuratorApi:
    """`async with CuratorApi(url, key) as api:` and then one call per action. The key is the
    client's own, and decides whose users `user` names."""

    def __init__(
        self,
        base_url: str,
        key: str,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,  # tests: the app in-process
    ) -> None:
        self._http = httpx2.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx2.Timeout(30.0, read=READ_TIMEOUT_S),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def about(self) -> About:
        """Whose deployment this is, and what a client shows of it."""
        response = await self._http.get("/about")
        _raise_for_status(response)
        body = response.json()
        branding = body["branding"]
        return About(
            name=body["name"],
            region=body["region"],
            languages=body["languages"],
            timezone=body["timezone"],
            branding=Branding(
                short_description=branding["short_description"],
                description=branding["description"],
                welcome=branding["welcome"],
                help=branding["help"],
                commands=branding["commands"],
            ),
        )

    async def redeem_invite(self, user: str, code: str) -> None:
        """Admit `user` with an invite code, or raise `NotAdmitted`. Someone admitted already stays
        so whatever the code, and does not use it up: an empty one only asks whether they are."""
        response = await self._http.post(f"{self._user_path(user)}/admission", json={"code": code})
        _raise_for_status(response)

    async def chat(
        self, user: str, text: str, *, today: date | None = None
    ) -> AsyncIterator[ChatEvent]:
        """Send `text` as `user`'s next message and yield the reply as it comes."""
        body: dict[str, Any] = {"user": user, "text": text}
        if today is not None:
            body["today"] = today.isoformat()
        async with self._http.stream("POST", "/chat", json=body) as response:
            if response.is_error:
                await response.aread()
                _raise_for_status(response)
            async for name, data in _server_sent_events(response):
                match name:
                    case "status":
                        yield ToolStatus(data["tool"])
                    case "text":
                        yield TextChunk(data["text"])
                    case "done":
                        yield ReplyDone(
                            data["message_id"], data["iteration_count"], data["stop_reason"]
                        )
                    case "error":
                        raise ChatFailed(f"{data['error']}: {data['message']}")

    async def share_location(
        self, user: str, lat: float, lon: float, *, today: date | None = None
    ) -> None:
        """Tell the curator where `user` is, until their conversation ends. Their next message
        is answered knowing a location was shared; the coordinates stay on the server."""
        body: dict[str, Any] = {"lat": lat, "lon": lon}
        if today is not None:
            body["today"] = today.isoformat()
        response = await self._http.put(f"{self._user_path(user)}/location", json=body)
        _raise_for_status(response)

    async def feedback(self, user: str, message_id: int, rating: Literal["good", "bad"]) -> None:
        response = await self._http.post(
            "/feedback",
            json={"user": user, "message_id": message_id, "rating": rating},
        )
        _raise_for_status(response)

    async def profile(self, user: str) -> list[ProfileFact]:
        response = await self._http.get(f"{self._user_path(user)}/profile")
        _raise_for_status(response)
        return [ProfileFact(**fact) for fact in response.json()]

    async def forget(self, user: str) -> None:
        """Delete the user's profile, every conversation and their admission. Works for someone
        who is not admitted too."""
        response = await self._http.delete(f"{self._user_path(user)}/profile")
        _raise_for_status(response)

    async def new_conversation(self, user: str) -> None:
        """End the user's open conversation: the next message starts a new one."""
        response = await self._http.delete(f"{self._user_path(user)}/conversation")
        _raise_for_status(response)

    def _user_path(self, user: str) -> str:
        return f"/users/{quote(user, safe='')}"


def _raise_for_status(response: httpx2.Response) -> None:
    """Raise on anything but a success: the exception in `REFUSALS` for a refusal listed there,
    httpx's own error for the rest."""
    if response.is_error:
        refusal = REFUSALS.get((response.status_code, _detail(response)))
        if refusal is not None:
            raise refusal
    response.raise_for_status()


def _detail(response: httpx2.Response) -> str:
    """The `detail` of one of the API's refusals, or "" if the body has none that is text."""
    try:
        body = response.json()
    except ValueError:
        return ""
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, str) else ""


async def _server_sent_events(response: httpx2.Response) -> AsyncIterator[tuple[str, Any]]:
    """(event name, JSON data) for each event of a `text/event-stream` body. Comment lines (the
    server's keep-alives) are skipped; a `data` field split over several lines is joined."""
    name, data = "message", []
    async for line in response.aiter_lines():
        if not line:  # a blank line ends the event
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)
