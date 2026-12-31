"""Which version of the curator's prompt is served (`obs/prompt_store.py`, ADR 0006): a label read
from Langfuse, kept up to date, and the git copy or the last good version when Langfuse cannot
serve. The API's use of it is `test_api.py`'s; `prompt push` and `pull` are at the end. Langfuse is
`PromptStub`, and no model is called."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from art_curator import cli
from art_curator.agent import loop
from art_curator.agent.loop import Conversation, curator_for
from art_curator.agent.prompt import TEMPLATE_FILE, conversation_context, git_prompt
from art_curator.agent.tools import ToolResult
from art_curator.llm.client import PromptRef
from art_curator.obs.prompt_store import PromptStore, PromptUnavailable, fetch
from art_curator.obs.telemetry import LangfuseTarget
from tests.langfuse_stub import PromptStub, exporting_to
from tests.llm_stub import ChatStub
from tests.tenants import CATALUNYA, TIMEZONE, TOOL_DEFINITIONS
from tests.test_agent import CHAT_SPEC, NO_ROWS, NOBODY, TODAY, NoDatabase, text, tool_use

TARGET = LangfuseTarget("https://langfuse.test", "pk-lf-test", "sk-lf-test")
GIT = git_prompt()
# Two versions an editor might save: each passes the checks, and each says something the other
# does not.
FIRST = GIT.template + "\n\nPrefer what closes soon."
SECOND = GIT.template + "\n\nPrefer what is free."


@pytest.fixture
def langfuse(monkeypatch) -> PromptStub:
    return PromptStub(monkeypatch)


def _store(label: str | None = "production") -> PromptStore:
    return PromptStore(label, TARGET if label is not None else None)


def _refreshed(store: PromptStore) -> PromptRef:
    asyncio.run(store.refresh())
    return store.current.ref


# --- a label, followed -------------------------------------------------------------------------


def test_blank_serves_the_git_copy_and_asks_langfuse_nothing(langfuse):
    langfuse.save(FIRST, "production")
    store = _store(None)

    assert _refreshed(store) == GIT.ref
    assert store.current is GIT and langfuse.requests == []


def test_the_version_under_the_label_is_served(langfuse):
    langfuse.save(FIRST, "production")
    langfuse.save(SECOND)  # saved, not promoted: it serves nothing

    store = _store()
    assert store.current.ref == GIT.ref  # nothing asked yet
    assert _refreshed(store) == PromptRef("curator-system", 1)
    assert store.current.render(CATALUNYA).endswith("Prefer what closes soon.")
    [request] = langfuse.requests
    assert request.url.path == "/api/public/v2/prompts/curator-system"
    assert dict(request.url.params) == {"label": "production"}


def test_a_moved_label_is_served_after_the_next_refresh(langfuse):
    langfuse.save(FIRST, "production")
    store = _store()
    _refreshed(store)
    second = langfuse.save(SECOND)

    langfuse.label("production", second)  # promoted
    assert store.current.ref.version == 1  # until the refresh
    assert _refreshed(store).version == 2
    langfuse.label("production", 1)  # rolled back, the same way
    assert _refreshed(store).version == 1


def test_a_turn_under_way_keeps_its_version(langfuse, monkeypatch):
    """A promotion between two calls of one turn reaches the next turn, never the rest of this
    one: its calls all send one system prompt, and are recorded with it."""
    langfuse.save(FIRST, "production")
    store = _store()
    _refreshed(store)
    began_with = store.current

    async def promote_mid_turn() -> None:
        langfuse.label("production", langfuse.save(SECOND))
        await store.refresh()

    monkeypatch.setattr(loop, "CuratorTools", lambda *_: PromotingTools(promote_mid_turn))
    stub = ChatStub()
    stub.reply(content=[tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[text("Two shows.")])
    stub.reply(content=[text("And a third.")])

    conversation = Conversation(conversation_context(TODAY, TIMEZONE))
    asyncio.run(_curator(stub, store).turn(conversation, "Saturday?"))
    assert store.current.ref.version == 2  # promoted while the turn ran
    asyncio.run(_curator(stub, store).turn(conversation, "More?"))

    systems = [_system(request) for request in stub.requests]
    assert systems == [began_with.render(CATALUNYA)] * 2 + [store.current.render(CATALUNYA)]
    assert [row.prompt for row in stub.calls] == ["curator-system@1"] * 2 + ["curator-system@2"]


class PromotingTools:
    """The curator's tools, as `curator_for` builds them: every call runs `during` first, then
    finds nothing."""

    definitions = TOOL_DEFINITIONS

    def __init__(self, during: Callable[[], Awaitable[None]]) -> None:
        self._during = during

    async def __call__(self, name: str, tool_input: dict[str, Any]) -> ToolResult:
        await self._during()
        return NO_ROWS


def _system(request: dict[str, Any]) -> str:
    """The system prompt a Messages request carried, as one text."""
    return "".join(block["text"] for block in request["system"])


def _curator(stub: ChatStub, store: PromptStore) -> loop.Curator:
    return curator_for(
        stub.client,
        NoDatabase(),
        NOBODY,
        tenant=CATALUNYA,
        prompt=store.current,  # what /chat passes as a turn begins
        model=CHAT_SPEC,
        effort="medium",
        embed_model=None,
        record_trace=None,
    )


# --- when Langfuse cannot serve ------------------------------------------------------------------

# Each way a refresh can fail, done to a stub that served version 1 under `production`.
FAILURES: dict[str, Callable[[PromptStub], None]] = {
    "unreachable": lambda langfuse: setattr(langfuse, "down", True),
    "no such label": lambda langfuse: langfuse.labels.pop("production"),
    "refused": lambda langfuse: langfuse.save(FIRST + " {{guidee}}", "production"),
    "missing a tool": lambda langfuse: langfuse.save(
        FIRST.replace("build_itinerary", "the route tool"), "production"
    ),
    "a chat prompt": lambda langfuse: langfuse.save(
        [{"role": "system", "content": FIRST}], "production", kind="chat"
    ),
}
WHY = {
    "unreachable": "could not be reached (ConnectError)",
    "no such label": "no version of curator-system labelled production",
    "refused": "unknown variable {{guidee}}",
    "missing a tool": "does not name the tool build_itinerary",
    "a chat prompt": "is a chat prompt, and ours is text",
}


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_refresh_keeps_the_last_good_version_and_says_so_once(langfuse, failure, caplog):
    langfuse.save(FIRST, "production")
    store = _store()
    _refreshed(store)

    FAILURES[failure](langfuse)
    with caplog.at_level(logging.WARNING, logger="art_curator.obs.prompt_store"):
        assert _refreshed(store).version == 1
        assert _refreshed(store).version == 1  # a minute later, still failing

    [warning] = caplog.records
    assert warning.getMessage().startswith("still serving curator-system@1: ")
    assert WHY[failure] in warning.getMessage()


@pytest.mark.parametrize("failure", FAILURES)
def test_at_startup_a_failed_refresh_serves_the_git_copy(langfuse, failure):
    langfuse.save(FIRST, "production")
    FAILURES[failure](langfuse)

    assert _refreshed(_store()) == GIT.ref


def test_once_langfuse_serves_again_so_does_the_store(langfuse):
    langfuse.save(FIRST, "production")
    langfuse.down = True
    store = _store()
    assert _refreshed(store) == GIT.ref

    langfuse.down = False
    assert _refreshed(store).version == 1


@pytest.mark.parametrize("failure", FAILURES)
def test_fetch_raises_rather_than_fall_back(langfuse, failure):
    """What `--prompt-label` and `prompt pull` use: a version, or why there is none."""
    langfuse.save(FIRST, "production")
    FAILURES[failure](langfuse)

    with pytest.raises(PromptUnavailable, match=re.escape(WHY[failure])):
        asyncio.run(fetch(TARGET, "production"))


def test_blank_space_around_a_saved_version_is_not_sent(langfuse):
    """The git copy drops it too, so the same text in either place sends the same bytes."""
    langfuse.save(f"\n{GIT.template}\n\n", "production")

    fetched = asyncio.run(fetch(TARGET, "production"))

    assert fetched.render(CATALUNYA) == GIT.render(CATALUNYA)


# --- the CLI: --prompt-label, prompt push and pull ----------------------------------------------


@pytest.fixture
def langfuse_on(langfuse, monkeypatch) -> PromptStub:
    """The CLI with LANGFUSE=local, its prompts answered by the stub. The CLI's own settings
    alone: nothing exports spans."""
    settings = cli.get_settings
    monkeypatch.setattr(cli, "get_settings", lambda: exporting_to(settings()))
    monkeypatch.setattr(cli, "langfuse_target", lambda _: TARGET)
    return langfuse


@pytest.fixture
def template(tmp_path, monkeypatch) -> Iterator[Path]:
    """A copy of agent/system_prompt.md that the commands read and write instead."""
    copy = tmp_path / "system_prompt.md"
    copy.write_bytes(TEMPLATE_FILE.read_bytes())
    monkeypatch.setattr("art_curator.agent.prompt.TEMPLATE_FILE", copy)
    monkeypatch.setattr(cli, "TEMPLATE_FILE", copy)
    git_prompt.cache_clear()
    yield copy
    git_prompt.cache_clear()


def _cli(*args: str) -> Any:
    return CliRunner().invoke(cli.app, list(args))


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("command", [["eval-curation"], ["chat"]])
def test_prompt_label_stops_the_command_rather_than_fall_back(
    langfuse_on, failure, command, monkeypatch
):
    langfuse_on.save(FIRST, "production")
    FAILURES[failure](langfuse_on)
    stub = ChatStub()
    monkeypatch.setattr(cli, "get_llm_client", lambda: stub.client)

    result = _cli(*command, "--prompt-label", "production")

    assert result.exit_code == 1, result.output
    assert result.output.startswith("FAIL: ") and WHY[failure] in result.output
    assert "Nothing was run." in result.output
    assert stub.requests == []


def test_prompt_label_needs_langfuse(langfuse):
    result = _cli("chat", "--prompt-label", "latest")

    assert result.exit_code == 1 and "LANGFUSE is off" in result.output
    assert langfuse.requests == []


def test_prompt_label_is_not_for_chat_over_the_api(langfuse_on):
    result = _cli("chat", "--api", "http://127.0.0.1:8000", "--prompt-label", "latest")

    assert result.exit_code == 2 and "in-process only" in result.output  # Typer's usage error
    assert langfuse_on.requests == []


def test_push_saves_the_git_copy_with_no_label_and_only_once(langfuse_on, template):
    pushed = _cli("prompt", "push")
    again = _cli("prompt", "push")

    assert pushed.exit_code == 0, pushed.output
    assert "as curator-system@1, with no label" in pushed.output
    assert [v["prompt"] for v in langfuse_on.versions] == [git_prompt().template]
    assert langfuse_on.labels == {"latest": 1}  # Langfuse's own; production stays where it was
    assert again.exit_code == 0 and "Unchanged: curator-system@1" in again.output
    assert len(langfuse_on.versions) == 1


def test_push_then_pull_leaves_the_file_unchanged(langfuse_on, template):
    before = template.read_bytes()

    assert _cli("prompt", "push").exit_code == 0
    langfuse_on.label("production", 1)  # promoted in Langfuse
    pulled = _cli("prompt", "pull")

    assert pulled.exit_code == 0, pulled.output
    assert "Unchanged" in pulled.output
    assert template.read_bytes() == before


def test_pull_brings_a_promoted_version_into_git(langfuse_on, template):
    before = git_prompt().ref
    langfuse_on.save(f"{SECOND}\n\n", "production")

    pulled = _cli("prompt", "pull")

    assert pulled.exit_code == 0, pulled.output
    assert template.read_text("utf-8") == SECOND + "\n"  # one newline at the end, as git has it
    assert git_prompt().template == SECOND and git_prompt().ref != before
    assert f"{before} before, {git_prompt().ref} now" in pulled.output
    assert "tests/snapshots/catalunya/system_prompt.txt" in pulled.output
    # And back: what was pulled pushes as no new version.
    assert "Unchanged: curator-system@1" in _cli("prompt", "push").output


@pytest.mark.parametrize("failure", FAILURES)
def test_pull_writes_nothing_it_could_not_serve(langfuse_on, template, failure):
    before = template.read_bytes()
    langfuse_on.save(FIRST, "production")
    FAILURES[failure](langfuse_on)

    pulled = _cli("prompt", "pull")

    assert pulled.exit_code == 1 and WHY[failure] in pulled.output
    assert "Nothing was written." in pulled.output
    assert template.read_bytes() == before


def test_push_and_pull_need_langfuse(langfuse, template):
    for command in ("push", "pull"):
        result = _cli("prompt", command)
        assert result.exit_code == 1 and "LANGFUSE is off" in result.output
    assert langfuse.requests == []


def test_a_refresh_that_breaks_unexpectedly_keeps_serving(langfuse, monkeypatch, caplog):
    """Not a failure the store knows, such as a bug: the API must start and serve all the same."""

    async def broken(target: LangfuseTarget, label: str) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr("art_curator.obs.prompt_store.fetch", broken)
    with caplog.at_level(logging.ERROR, logger="art_curator.obs.prompt_store"):
        assert _refreshed(_store()) == GIT.ref
    assert "still serving" in caplog.text
