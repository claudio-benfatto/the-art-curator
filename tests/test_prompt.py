"""The curator's prompt as a template (`agent/prompt.py`, ADR 0006): what a version must have to be
served, how it is rendered, and which version each call is recorded with. What it says to each
tenant is `test_tenant.py`'s. No model."""

import asyncio
from typing import Any

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from art_curator.agent.loop import Conversation, curator_for
from art_curator.agent.prompt import (
    TEMPLATE_FILE,
    VARIABLES,
    PromptRefused,
    SystemPrompt,
    conversation_context,
    git_prompt,
)
from art_curator.agent.tools import TOOLS
from art_curator.llm.client import PromptRef, db_recorder
from tests.db import run_sql
from tests.llm_stub import ChatStub
from tests.tenants import CATALUNYA, HARBOUR, TIMEZONE
from tests.test_agent import CHAT_SPEC, NOBODY, TODAY, NoDatabase, text, tool_use

GIT = git_prompt()
SAVED = PromptRef("curator-system", 12)  # a version Langfuse holds
TOOL_NAMES = " ".join(tool.name for tool in TOOLS)
# The least a template can say.
SMALLEST = " ".join(f"{{{{{name}}}}}" for name in VARIABLES) + " " + TOOL_NAMES


# --- what a version must have --------------------------------------------------------------------


def test_the_git_copy_can_be_served():
    assert GIT.template == TEMPLATE_FILE.read_text("utf-8").strip()
    assert GIT.ref.name == "curator-system"


def test_the_git_copys_version_is_its_text(monkeypatch, tmp_path):
    """Another text is another version; the newline an editor leaves at the end is not."""

    def version_of(template: str) -> str:
        file = tmp_path / "system_prompt.md"
        file.write_text(template, encoding="utf-8")
        monkeypatch.setattr("art_curator.agent.prompt.TEMPLATE_FILE", file)
        return str(git_prompt.__wrapped__().ref)

    assert version_of(GIT.template) == version_of(GIT.template + "\n") == str(GIT.ref)
    assert version_of(GIT.template + " Be kind.") != str(GIT.ref)


@pytest.mark.parametrize(
    ("template", "problem"),
    [
        (GIT.template + " {{guidee}}", "unknown variable {{guidee}}"),
        (GIT.template + " {{}}", "unknown variable {{}}"),
        (GIT.template.replace("{{guide}}", "a guide"), "missing variable {{guide}}"),
        (GIT.template.replace("{{guide}}", "{guide}"), "missing variable {{guide}}"),
        (GIT.template.replace("build_itinerary", "it"), "does not name the tool build_itinerary"),
        # Part of a longer word is not the tool's name.
        (GIT.template.replace("get_events", "get_events_now"), "does not name the tool get_events"),
        (GIT.template + " {{name", "a {{ or }} without its pair"),
        (GIT.template + " name}}", "a {{ or }} without its pair"),
    ],
)
def test_a_version_the_curator_cannot_be_given_is_refused(template, problem):
    with pytest.raises(PromptRefused) as refused:
        SystemPrompt(SAVED, template)
    assert str(refused.value) == f"curator-system@12: {problem}"


def test_a_refusal_says_everything_that_is_wrong():
    """Its editor mends it in one go."""
    with pytest.raises(PromptRefused) as refused:
        SystemPrompt(SAVED, "You are {{nam}}.")
    for name in VARIABLES:
        assert f"missing variable {{{{{name}}}}}" in str(refused.value)
    for tool in TOOLS:
        assert f"does not name the tool {tool.name}" in str(refused.value)
    assert "unknown variable {{nam}}" in str(refused.value)


# --- rendering -----------------------------------------------------------------------------------


def test_every_variable_is_filled_from_the_tenant():
    rendered = SystemPrompt(SAVED, SMALLEST).render(HARBOUR)
    assert rendered == (
        f"{HARBOUR.name} {HARBOUR.guide} \n\n{HARBOUR.prompt_paragraph} {HARBOUR.coverage.gaps} "
        f"{HARBOUR.coverage.scope} {HARBOUR.places.area_example} {HARBOUR.places.venue_example} "
        f"{TOOL_NAMES}"
    )


def test_a_variable_may_have_spaces_inside_its_braces():
    spaced = SMALLEST.replace("{{guide}}", "{{ guide }}")
    assert SystemPrompt(SAVED, spaced).render(HARBOUR) == (
        SystemPrompt(SAVED, SMALLEST).render(HARBOUR)
    )


def test_what_a_variable_brings_in_is_never_expanded_again():
    """Nor is a backslash in it an escape."""
    guide = r"a guide to {{name}}, {{unknown}} and \1"
    tenant = HARBOUR.model_copy(update={"guide": guide})
    assert guide in GIT.render(tenant)


# --- which version a call is recorded with -------------------------------------------------------


def _chat(stub: ChatStub, **kwargs: Any) -> None:
    asyncio.run(
        stub.client.request(
            purpose="chat",
            model=CHAT_SPEC,
            messages=[ModelRequest(parts=[UserPromptPart("hi")])],
            system="Be brief.",
            settings={"max_tokens": 64},
            **kwargs,
        )
    )


def test_a_version_langfuse_holds_is_linked_from_the_span():
    stub = ChatStub()
    stub.reply(content=[text("Hello.")])
    _chat(stub, prompt=SAVED)

    [row], [span] = stub.calls, stub.spans
    assert row.prompt == "curator-system@12"
    assert span.attributes["art_curator.prompt"] == "curator-system@12"
    assert span.attributes["langfuse.observation.prompt.name"] == "curator-system"
    assert span.attributes["langfuse.observation.prompt.version"] == 12


def test_a_refused_call_is_recorded_with_its_prompt():
    stub = ChatStub()
    stub.fail(400)
    with pytest.raises(Exception, match="400"):
        _chat(stub, prompt=SAVED)
    [row] = stub.calls
    assert (row.prompt, row.error_type is not None) == ("curator-system@12", True)


def test_a_prompt_version_is_recorded_and_never_sent():
    stub = ChatStub()
    for _ in range(2):
        stub.reply(content=[text("Hello.")])
    _chat(stub)
    _chat(stub, prompt=SAVED)

    without, with_prompt = stub.requests
    assert without == with_prompt
    assert [row.prompt for row in stub.calls] == [None, "curator-system@12"]
    assert not [key for key in stub.spans[0].attributes if "prompt" in key]


@pytest.mark.parametrize("stream", [False, True])
def test_every_call_of_a_turn_names_the_git_copy(stream):
    stub = ChatStub()
    reply = stub.stream_reply if stream else stub.reply
    reply(content=[tool_use("a", name="no_such_tool")], stop_reason="tool_use")
    reply(content=[text("Hello.")])

    async def main() -> None:
        async for _ in _curator(stub).events(_conversation(), "Hi", stream=stream):
            pass

    asyncio.run(main())

    assert [row.prompt for row in stub.calls] == [str(GIT.ref)] * 2
    calls = [span.attributes for span in stub.spans if span.name == "llm.chat"]
    assert [attributes["art_curator.prompt"] for attributes in calls] == [str(GIT.ref)] * 2
    # Langfuse has no such version, so nothing asks it to link to one.
    assert not [key for a in calls for key in a if key.startswith("langfuse.observation.prompt")]


def test_the_prompt_is_stored_and_null_for_a_call_without_one(migrated_db):
    async def main() -> None:
        engine = create_async_engine(migrated_db)
        try:
            stub = ChatStub(record=db_recorder(async_sessionmaker(engine)))
            stub.reply(content=[text("Hello.")], request_id="req_prompt_chat")
            stub.reply(content=[text("Hello.")], request_id="req_prompt_smoke")
            await _curator(stub).turn(_conversation(), "Hi")
            await stub.client.request(
                purpose="smoke",
                model=CHAT_SPEC,
                messages=[ModelRequest(parts=[UserPromptPart("hi")])],
                settings={"max_tokens": 8},
            )
        finally:
            await engine.dispose()

    asyncio.run(main())
    [rows] = run_sql(
        migrated_db,
        "SELECT purpose, prompt FROM llm_calls WHERE request_id LIKE 'req_prompt_%' ORDER BY id",
    )
    assert rows == [("chat", str(GIT.ref)), ("smoke", None)]


def _curator(stub: ChatStub):
    return curator_for(
        stub.client,
        NoDatabase(),
        NOBODY,
        tenant=CATALUNYA,
        prompt=GIT,
        model=CHAT_SPEC,
        effort="medium",
        embed_model=None,
        record_trace=None,
    )


def _conversation() -> Conversation:
    return Conversation(conversation_context(TODAY, TIMEZONE))
