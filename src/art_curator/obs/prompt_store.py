"""Which version of the curator's system prompt is served, read from Langfuse (ADR 0006).

With PROMPT_LABEL blank, the copy in git (`agent/system_prompt.md`) and nothing else: no request
goes to Langfuse for a prompt. With a label, the version Langfuse holds under it, fetched once
before the API serves and then every `REFRESH_EVERY` by a background task. A turn takes the
version in memory as it starts (`PromptStore.current`) and keeps it to its end, so it never waits
on Langfuse, and a promotion reaches each open conversation on its next turn.

When Langfuse cannot serve the label (it is unreachable, no version has the label, or the version
fails the checks in `agent/prompt.py`), nothing changes: the last good version stays, or the git
copy if none came yet, and the failure is logged once. A label moved by mistake cannot stop the
bot.

`fetch` is the strict form, for a command that tries one version (`--prompt-label`): it raises
rather than fall back, since a run that silently scored the git copy would be worse than none.
`save` makes a new version without a label, for `cli prompt push`.
"""

import asyncio
import logging
from datetime import timedelta
from functools import lru_cache
from typing import Any

import httpx2

from art_curator.agent.prompt import PROMPT_NAME, PromptRefused, SystemPrompt, git_prompt
from art_curator.config import get_settings
from art_curator.llm.client import PromptRef
from art_curator.obs.telemetry import LangfuseTarget, langfuse_client, langfuse_target

log = logging.getLogger(__name__)

# The prompts API (v2), read 2026-12-25. The name has no slash, so it needs no folder encoding.
PROMPTS_PATH = "/api/public/v2/prompts"
FETCH_TIMEOUT_S = 5.0
REFRESH_EVERY = timedelta(seconds=60)


class PromptUnavailable(Exception):
    """Langfuse gave no version of the prompt that can be served. The message says why."""


async def fetch(target: LangfuseTarget, label: str) -> SystemPrompt:
    """The version `target` holds under `label`, checked. `latest`, a label Langfuse keeps on the
    newest version, is the one saved last."""
    try:
        async with langfuse_client(target, timeout=FETCH_TIMEOUT_S) as client:
            response = await client.get(f"{PROMPTS_PATH}/{PROMPT_NAME}", params={"label": label})
            response.raise_for_status()
    except httpx2.HTTPError as exc:
        raise PromptUnavailable(_failure(exc, target, label)) from exc
    try:
        body = response.json()
    except ValueError as exc:
        raise PromptUnavailable(f"Langfuse's answer for {label} is not JSON") from exc
    return _served(body, label)


async def save(target: LangfuseTarget, template: str) -> PromptRef:
    """`template` as a new version in `target`, with no label: saving serves nothing until
    someone moves a label to it. Langfuse moves `latest` itself."""
    body = {"name": PROMPT_NAME, "type": "text", "prompt": template, "labels": []}
    try:
        async with langfuse_client(target, timeout=FETCH_TIMEOUT_S) as client:
            response = await client.post(PROMPTS_PATH, json=body)
            response.raise_for_status()
    except httpx2.HTTPError as exc:
        raise PromptUnavailable(_failure(exc, target, label=None)) from exc
    return PromptRef(PROMPT_NAME, response.json()["version"])


def _served(body: Any, label: str) -> SystemPrompt:
    """The version in a response body, or why it cannot be served. Blank space at either end is
    dropped, as it is from the git copy, so the same text renders the same bytes."""
    try:
        kind, version, text = body["type"], body["version"], body["prompt"]
    except (KeyError, TypeError) as exc:
        raise PromptUnavailable(f"Langfuse's answer for {label} is not a prompt") from exc
    if kind != "text" or not isinstance(text, str) or not isinstance(version, int):
        raise PromptUnavailable(f"{PROMPT_NAME}@{version} is a {kind} prompt, and ours is text")
    try:
        return SystemPrompt(PromptRef(PROMPT_NAME, version), text.strip())
    except PromptRefused as exc:
        raise PromptUnavailable(f"refused {exc}") from exc


def _failure(exc: httpx2.HTTPError, target: LangfuseTarget, label: str | None) -> str:
    """Why a request to Langfuse failed, for a log line or a FAIL line."""
    if not isinstance(exc, httpx2.HTTPStatusError):
        return f"Langfuse at {target.host} could not be reached ({type(exc).__name__})"
    status = exc.response.status_code
    if status == httpx2.codes.NOT_FOUND and label is not None:
        return f"Langfuse has no version of {PROMPT_NAME} labelled {label}"
    if status in (httpx2.codes.UNAUTHORIZED, httpx2.codes.FORBIDDEN):
        return f"Langfuse refused the project's keys ({status})"
    return f"Langfuse answered {status}"


class PromptStore:
    """The version the API serves now, `current`, and how it is kept up to date."""

    def __init__(self, label: str | None, target: LangfuseTarget | None) -> None:
        if label is not None and target is None:
            raise ValueError("a prompt label needs a Langfuse to read it from")
        self.label = label
        self._target = target
        self.current: SystemPrompt = git_prompt()
        self._failing: str | None = None  # why the last refresh failed, if it did

    async def refresh(self) -> None:
        """Serve what Langfuse now holds under the label, if it can be served. Never raises."""
        if self.label is None or self._target is None:
            return
        try:
            fetched = await fetch(self._target, self.label)
        except PromptUnavailable as exc:
            # Once for each new reason, not once a minute for as long as Langfuse is down.
            if str(exc) != self._failing:
                log.warning("still serving %s: %s", self.current.ref, exc)
            self._failing = str(exc)
            return
        except Exception:  # not a failure it knows: a bug, which must not stop the API either
            log.exception(
                "could not refresh the curator's prompt; still serving %s", self.current.ref
            )
            return
        if self._failing is not None:
            log.info("Langfuse serves %s again", self.label)
            self._failing = None
        if fetched.ref != self.current.ref:
            log.info("serving %s, labelled %s, after %s", fetched.ref, self.label, self.current.ref)
            self.current = fetched

    async def refresh_periodically(self) -> None:
        """`refresh` every `REFRESH_EVERY`, until cancelled: the API's background task. The first
        refresh is the caller's, before it serves."""
        while True:
            await asyncio.sleep(REFRESH_EVERY.total_seconds())
            await self.refresh()


@lru_cache
def get_prompt_store() -> PromptStore:
    """The API's one store, for PROMPT_LABEL in the Langfuse LANGFUSE names. Settings refuse a
    label with LANGFUSE off."""
    settings = get_settings()
    return PromptStore(settings.prompt_label, langfuse_target(settings))
