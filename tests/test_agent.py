"""The curator's loop, tools and prompt (PLAN.md § 8, PR 28), over a stubbed model, and the
conversations it keeps (PR 29).

What PR 28 must show without calling a model: the cap holds, a bad tool input comes back as
`is_error`, every call carries one cache breakpoint on its last block, and thinking blocks are
replayed exactly as they came. The tools' database half runs against `tests/corpus.py`.

PR 29: a turn replayed from the database starts with the turn before it, byte for byte, and sends
what an in-memory conversation would; a conversation ends when idle or when its day is over; and
`cli chat` resumes, starts over and rates replies.

PR 30: a fact remembered in one conversation is in the next one's context block, a correction
supersedes the fact it names and nothing else, and forget leaves no rows of the user.

PR 35: with an embedder, `search_events` takes a `query`, the model is sent that schema, and a
query the endpoint cannot embed is an error the model can act on; without one, nothing changes.

P4, PR 38: a `near_me` search gets the shared point exactly; no request to the model contains it;
turn n+1 still starts with turn n byte for byte across a share; `near_me` with no point is an
`is_error`; and ending or forgetting a conversation drops its point.
"""

import asyncio
import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

import pydantic_core
import pytest
from alembic import command
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolReturnPart
from sqlalchemy import text as sql_text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from typer.testing import CliRunner

from art_curator import cli
from art_curator.agent import loop
from art_curator.agent.location import Point
from art_curator.agent.loop import (
    CAPPED,
    MAX_TOOL_ROUNDS,
    Conversation,
    Curator,
    TextDelta,
    ToolRunning,
    Turn,
    TurnDone,
    TurnEvent,
    curator_for,
)
from art_curator.agent.profile import Fact
from art_curator.agent.prompt import (
    CALENDAR_DAYS,
    LOCATION_SHARED,
    conversation_context,
    git_prompt,
)
from art_curator.agent.store import IDLE, ConversationStore
from art_curator.agent.tools import (
    CuratorTools,
    QueryEmbedder,
    RankingUnavailable,
    ToolResult,
)
from art_curator.config import get_settings
from art_curator.db.models import PROFILE_TOPICS
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.llm.spec import ModelSpec
from art_curator.obs.prompt_store import get_prompt_store
from art_curator.queries import events as q
from art_curator.queries import itinerary
from tests.corpus import EMBEDDED_BY, event_id, vector
from tests.db import alembic_config, run_sql
from tests.langfuse_stub import LangfuseStub, exporting_to
from tests.llm_stub import ChatStub, StubLlm
from tests.tenants import (
    CATALUNYA,
    CATALUNYA_CURATOR,
    RANKED_TOOL_DEFINITIONS,
    SYSTEM_PROMPT,
    TIMEZONE,
    TOOL_DEFINITIONS,
)

CHAT = "global.anthropic.claude-opus-4-6-v1"
CHAT_SPEC = ModelSpec("bedrock-invoke", CHAT)
TODAY = date(2026, 11, 11)  # a Wednesday
SEARCH = {"date_from": "2026-11-14", "date_to": "2026-11-15", "near": "Poblenou"}
VISIT = {"ids": ["e:1"], "day": "2026-11-14", "start_time": "10:00"}
NOBODY = 0  # the user a read-only tool runs for: it reads nothing of theirs
EMBED_SPEC = ModelSpec("bedrock-embed", EMBEDDED_BY)
NO_ROWS = ToolResult('{"total":0,"events":[],"near":null,"truncated":false}')


def thinking(text: str = "Weighing the weekend.", signature: str = "sig-1") -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": signature}


def tool_use(call_id: str, name: str = "search_events", **tool_input: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input or SEARCH}


def text(reply: str) -> dict[str, Any]:
    return {"type": "text", "text": reply}


class FakeTools:
    """Answers every call with `result` and remembers what it was asked."""

    definitions = TOOL_DEFINITIONS  # what `curator_for` sends the model

    def __init__(self, result: ToolResult = NO_ROWS) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, name: str, tool_input: dict[str, Any]) -> ToolResult:
        self.calls.append((name, tool_input))
        return self.result


class NoDatabase:
    """A sessionmaker that fails the test if a tool reaches the database."""

    def __call__(self) -> Any:
        raise AssertionError("an invalid input reached the database")


def turns(stub: StubLlm, tools: Any, *texts: str) -> tuple[Conversation, list[Turn]]:
    """Run `texts` as consecutive user turns of one conversation, in one event loop."""
    curator = Curator(stub.client, tools, model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR)
    conversation = Conversation(conversation_context(TODAY, TIMEZONE))

    async def main() -> list[Turn]:
        return [await curator.turn(conversation, t) for t in texts]

    return conversation, asyncio.run(main())


def cache_marks(request: dict[str, Any]) -> list[tuple[int, int]]:
    """(message, block) of every cache breakpoint in a request's messages."""
    return [
        (m, b)
        for m, message in enumerate(request["messages"])
        for b, block in enumerate(message["content"])
        if "cache_control" in block
    ]


def without_titles(schema: Any) -> Any:
    """`schema` without pydantic's `title` keywords (no property here is called `title`)."""
    if isinstance(schema, list):
        return [without_titles(item) for item in schema]
    if isinstance(schema, dict):
        return {k: without_titles(v) for k, v in schema.items() if k != "title"}
    return schema


def without_marks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **message,
            "content": [
                {k: v for k, v in block.items() if k != "cache_control"}
                for block in message["content"]
            ],
        }
        for message in messages
    ]


# --- the cap (CLAUDE.md § 7) ---------------------------------------------------------------------


def test_cap_holds_and_the_last_call_may_not_use_tools():
    stub = ChatStub()
    for n in range(MAX_TOOL_ROUNDS):
        stub.reply(content=[tool_use(f"call_{n}")], stop_reason="tool_use")
    stub.reply(content=[text("Here is what I found.")])
    tools = FakeTools()

    _, [turn] = turns(stub, tools, "Saturday near Poblenou?")

    assert len(tools.calls) == MAX_TOOL_ROUNDS == turn.iteration_count
    assert len(stub.requests) == MAX_TOOL_ROUNDS + 1
    assert all(r["tool_choice"] == {"type": "auto"} for r in stub.requests[:-1])
    assert stub.requests[-1]["tool_choice"] == {"type": "none"}
    assert turn.reply == "Here is what I found."


def test_a_call_made_after_the_cap_is_answered_but_not_run():
    stub = ChatStub()
    for n in range(MAX_TOOL_ROUNDS + 1):  # the last one despite tool_choice: none
        stub.reply(content=[tool_use(f"call_{n}")], stop_reason="tool_use")
    tools = FakeTools()

    conversation, [turn] = turns(stub, tools, "Saturday?")

    assert len(tools.calls) == MAX_TOOL_ROUNDS == turn.iteration_count
    [result] = conversation.messages[-1].parts
    assert isinstance(result, ToolReturnPart)
    assert (result.tool_call_id, result.content, result.outcome) == (
        f"call_{MAX_TOOL_ROUNDS}",
        CAPPED,
        "retried",
    )


def test_a_reply_without_tools_is_one_call_and_no_rounds():
    stub = ChatStub()
    stub.reply(content=[thinking(), text("Where will you be on Saturday?")])

    _, [turn] = turns(stub, FakeTools(), "Anything good on?")

    assert (turn.iteration_count, len(stub.requests)) == (0, 1)
    assert turn.reply == "Where will you be on Saturday?"


def test_parallel_calls_are_one_round_answered_in_one_message():
    stub = ChatStub()
    stub.reply(
        content=[tool_use("a"), tool_use("b", "get_events", ids=["e:1"])], stop_reason="tool_use"
    )
    stub.reply(content=[text("Two picks.")])

    conversation, [turn] = turns(stub, FakeTools(), "Saturday?")

    assert turn.iteration_count == 1
    results = conversation.messages[2].parts
    assert [r.tool_call_id for r in results] == ["a", "b"]
    assert [c.name for c in turn.tool_calls] == ["search_events", "get_events"]


def test_a_reply_cut_off_after_its_calls_ends_the_turn_and_the_next_text_joins_it():
    stub = ChatStub()
    stub.reply(content=[tool_use("a")], stop_reason="max_tokens")
    stub.reply(content=[text("Sorry, again:")])

    conversation, [first, _] = turns(stub, FakeTools(), "Saturday?", "Go on")

    assert (first.iteration_count, first.stop_reason) == (1, "max_tokens")
    # The tool result and the next text are one user turn: roles still alternate.
    user = stub.requests[1]["messages"][2]
    assert [b["type"] for b in user["content"]] == ["tool_result", "text"]
    assert [m.kind for m in conversation.messages] == ["request", "response", "request", "response"]


def test_an_answer_given_alongside_a_tool_call_is_the_reply():
    """The model answers and remembers in one response, then ends with nothing more: the user
    was answered, and the reply says so (eval-curation, 2026-11-23)."""
    stub = ChatStub()
    stub.reply(
        content=[thinking(), text("Neither record says."), tool_use("a", "remember")],
        stop_reason="tool_use",
    )
    stub.reply(content=[thinking()])

    _, [turn] = turns(stub, FakeTools(), "Which are step-free?")

    assert turn.reply == "Neither record says."
    assert (turn.iteration_count, turn.stop_reason) == (1, "end_turn")


def test_a_refusal_ends_the_turn_with_no_reply_and_is_kept():
    """A `FunctionModel` behind the real client: what the loop does with a response, whatever
    the wire. The refusal is the turn's stop reason, and its row is still written and priced."""
    stub = StubLlm()
    sent: list[list[str]] = []

    def refuse(messages: list[Any], info: Any) -> ModelResponse:
        sent.append([tool.name for tool in info.function_tools])
        return ModelResponse(parts=[], provider_details={"finish_reason": "refusal"})

    stub.function(refuse)

    conversation, [turn] = turns(stub, FakeTools(), "Something it will not answer")

    assert (turn.reply, turn.iteration_count, turn.stop_reason) == ("", 0, "refusal")
    assert sent == [["search_events", "get_events", "build_itinerary", "remember"]]
    assert [m.kind for m in conversation.messages] == ["request", "response"]
    [row] = stub.calls
    assert (row.purpose, row.model, row.stop_reason, row.error_type) == (
        "chat",
        CHAT,
        "refusal",
        None,
    )


# --- bad input → is_error ------------------------------------------------------------------------


def test_bad_input_goes_back_to_the_model_as_an_error():
    stub = ChatStub()
    stub.reply(
        content=[tool_use("a", date_from="Saturday", date_to="2026-11-15")],
        stop_reason="tool_use",
    )
    stub.reply(content=[text("Which Saturday?")])

    _, [turn] = turns(stub, CuratorTools(NoDatabase(), NOBODY, CATALUNYA), "Saturday?")

    [result] = stub.requests[1]["messages"][2]["content"]
    assert result["is_error"] is True and result["tool_use_id"] == "a"
    [sent] = result["content"]  # our sentence, unwrapped (ADR 0002, Q8)
    assert sent["text"].startswith("Invalid input: date_from")
    assert turn.tool_calls[0].is_error
    assert turn.reply == "Which Saturday?"


@pytest.mark.parametrize(
    ("name", "tool_input", "expected"),
    [
        ("search_events", {"date_from": "2026-11-14"}, "date_to: Field required"),
        ("search_events", {**SEARCH, "lat": 41.4}, "lat: Extra inputs are not permitted"),
        ("search_events", {**SEARCH, "kinds": ["party"]}, "kinds.0"),
        ("search_events", {**SEARCH, "radius_km": -1}, "radius_km"),
        ("search_events", {**SEARCH, "limit": 500}, "limit"),
        ("get_events", {"ids": []}, "ids"),
        ("get_events", {"ids": ["12"]}, "ids.0"),
        ("get_events", {"ids": [f"x:{n}" for n in range(q.MAX_HYDRATE + 1)]}, "ids"),
        ("build_itinerary", {"ids": ["e:1"]}, "day: Field required"),
        ("build_itinerary", {**VISIT, "ids": []}, "ids"),
        ("build_itinerary", {**VISIT, "ids": [f"e:{n}" for n in range(9)]}, "ids"),
        ("build_itinerary", {**VISIT, "lat": 41.4}, "lat: Extra inputs are not permitted"),
        ("build_itinerary", {**VISIT, "start_time": "after lunch"}, "start_time"),
        ("remember", {"fact": "Likes video art."}, "topic: Field required"),
        ("remember", {"topic": "mood", "fact": "Likes video art."}, "topic"),
        ("remember", {"topic": "media", "fact": "x" * 201}, "fact"),
        ("remember", {"topic": "media", "fact": "Likes video.", "replaces": "x"}, "replaces"),
        ("forget", {}, "No tool is called 'forget'"),
    ],
)
def test_invalid_calls_never_reach_the_database(name, tool_input, expected):
    result = asyncio.run(CuratorTools(NoDatabase(), NOBODY, CATALUNYA)(name, tool_input))

    assert result.is_error
    assert expected in result.content


# --- cache layout (CLAUDE.md § 6) ----------------------------------------------------------------


def test_every_call_has_one_breakpoint_on_its_last_block():
    stub = ChatStub()
    stub.reply(content=[thinking(), tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[text("Two picks.")])
    stub.reply(content=[text("The second one is free.")])

    conversation, _ = turns(stub, FakeTools(), "Saturday?", "Which is free?")

    assert len(stub.requests) == 3
    for request in stub.requests:
        last = len(request["messages"]) - 1
        assert cache_marks(request) == [(last, len(request["messages"][last]["content"]) - 1)]
        assert request["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
        assert "cache_control" not in request  # InvokeModel refuses the top-level one
    # The client adds the breakpoint as it sends; the conversation holds no `CachePoint`.
    requests = [m for m in conversation.messages if isinstance(m, ModelRequest)]
    assert all(isinstance(part.content, str) for m in requests for part in m.parts)


def test_each_request_starts_with_the_previous_one():
    """Caching is a prefix match: call n+1 must repeat call n byte for byte, breakpoint aside."""
    stub = ChatStub()
    stub.reply(content=[thinking(), tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[thinking("Two fit.", "sig-2"), text("Two picks.")])
    stub.reply(content=[text("The second one.")])

    turns(stub, FakeTools(), "Saturday?", "Which is closer?")

    for before, after in zip(stub.requests, stub.requests[1:], strict=False):
        sent = without_marks(before["messages"])
        assert without_marks(after["messages"])[: len(sent)] == sent
        assert (after["system"], after["tools"]) == (before["system"], before["tools"])


def test_the_static_prefix_holds_no_date():
    assert TODAY.isoformat() not in SYSTEM_PROMPT
    assert "2026" not in SYSTEM_PROMPT
    assert b"2026" not in pydantic_core.to_json(TOOL_DEFINITIONS)


# --- thinking, effort and history ----------------------------------------------------------------


def test_thinking_blocks_are_replayed_unchanged():
    first = [thinking("Poblenou first, then the Born.", "sig-abc=="), tool_use("a")]
    stub = ChatStub()
    stub.reply(content=first, stop_reason="tool_use")
    stub.reply(content=[text("Two picks.")])

    turns(stub, FakeTools(), "Saturday near Poblenou?")

    replayed = stub.requests[1]["messages"][1]
    assert replayed == {"role": "assistant", "content": first}


def test_every_call_asks_for_adaptive_thinking_and_the_configured_effort():
    stub = ChatStub()
    stub.reply(content=[tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[text("Done.")])

    turns(stub, FakeTools(), "Saturday?")

    for request in stub.requests:
        assert request["thinking"]["type"] == "adaptive"
        assert request["output_config"] == {"effort": "medium"}
        assert "budget_tokens" not in json.dumps(request)


def test_the_conversation_opens_with_its_context_then_the_user_text():
    stub = ChatStub()
    stub.reply(content=[text("Hello.")])

    turns(stub, FakeTools(), "Hola")

    [first] = stub.requests[0]["messages"]
    assert [b["text"] for b in first["content"]] == [conversation_context(TODAY, TIMEZONE), "Hola"]


def test_a_failed_call_leaves_the_conversation_as_it_was():
    stub = ChatStub()
    stub.reply(content=[text("Hello.")])
    stub.fail(500)
    stub.reply(content=[text("Back.")])
    curator = Curator(
        stub.client, FakeTools(), model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR
    )
    conversation = Conversation(conversation_context(TODAY, TIMEZONE))

    async def main() -> Turn:
        await curator.turn(conversation, "Hola")
        before = list(conversation.messages)
        with pytest.raises(Exception, match="500|stub"):
            await curator.turn(conversation, "Saturday?")
        assert conversation.messages == before
        return await curator.turn(conversation, "Saturday?")

    assert asyncio.run(main()).reply == "Back."
    assert [row.error_type is not None for row in stub.calls] == [False, True, False]


def test_a_turn_is_one_trace_with_its_iteration_count():
    stub = ChatStub()
    stub.reply(content=[tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[tool_use("b", "get_events", ids=["e:1"])], stop_reason="tool_use")
    stub.reply(content=[text("Done.")])

    _, [turn] = turns(stub, FakeTools(), "Saturday?")

    assert turn.iteration_count == 2
    assert {row.trace_id for row in stub.calls} == {turn.trace_id}
    [span] = [s for s in stub.spans if s.name == "chat.turn"]
    assert span.attributes["art_curator.iteration_count"] == 2
    assert [s.name for s in stub.spans if s.name.startswith("tool.")] == [
        "tool.search_events",
        "tool.get_events",
    ]


# --- streamed turns (PR 33) ---------------------------------------------------------------------

LOOKING = [thinking(), text("Let me look."), tool_use("a")]
ANSWER = "Two shows near Poblenou on Saturday."


def streamed_turn(stub: StubLlm, *texts: str) -> tuple[Conversation, list[list[TurnEvent]]]:
    """`turns`, streamed: each turn's events, as `/chat` reads them."""
    curator = Curator(
        stub.client, FakeTools(), model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR
    )
    conversation = Conversation(conversation_context(TODAY, TIMEZONE))

    async def main() -> list[list[TurnEvent]]:
        return [[e async for e in curator.events(conversation, t)] for t in texts]

    return conversation, asyncio.run(main())


def test_a_streamed_turn_yields_tools_as_they_run_and_text_as_it_comes():
    streamed, unstreamed = ChatStub(), ChatStub()
    for queue in (streamed.stream_reply, unstreamed.reply):
        queue(content=LOOKING, stop_reason="tool_use", model=CHAT)
        queue(ANSWER, model=CHAT)
        queue("Sunday too.", model=CHAT)

    _, [events, _] = streamed_turn(streamed, "Saturday near Poblenou?", "And Sunday?")
    _, [turn, _] = turns(unstreamed, FakeTools(), "Saturday near Poblenou?", "And Sunday?")

    running = events.index(ToolRunning("search_events"))
    before, after = events[:running], events[running + 1 : -1]
    # The words before the tool call arrive too, and the reply is all of it, as streamed.
    assert "".join(e.text for e in before) == "Let me look."
    assert "".join(e.text for e in after) == ANSWER
    assert turn.reply == f"Let me look.\n\n{ANSWER}"
    assert all(isinstance(e, TextDelta) for e in before + after) and len(after) > 1
    done = events[-1]
    assert isinstance(done, TurnDone)
    assert replace(done.turn, trace_id=None) == replace(turn, trace_id=None)
    # The same requests as the turn unstreamed, the next turn's included: the history kept is
    # sent the same, though a streamed tool call holds its arguments as JSON text, not a dict.
    assert streamed.requests == unstreamed.requests
    assert all(p.endswith("/invoke-with-response-stream") for p in streamed.paths)
    assert [row.error_type for row in streamed.calls] == [None, None, None]


def test_a_streamed_turn_the_reader_abandons_keeps_nothing_and_records_its_calls():
    # A client that disconnects mid-reply: /chat stops reading and closes the generator.
    stub = ChatStub()
    stub.stream_reply(content=LOOKING, stop_reason="tool_use", model=CHAT, input_tokens=50)
    stub.stream_reply(ANSWER, model=CHAT, input_tokens=70)
    curator = Curator(
        stub.client, FakeTools(), model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR
    )
    conversation = Conversation(conversation_context(TODAY, TIMEZONE))

    async def main() -> None:
        events = curator.events(conversation, "Saturday near Poblenou?")
        async for event in events:
            if event == ToolRunning("search_events"):
                break
        assert isinstance(await anext(events), TextDelta)  # the answer has started
        await events.aclose()

    asyncio.run(main())
    assert conversation.messages == []
    assert [(row.error_type, row.input_tokens) for row in stub.calls] == [
        (None, 50),
        ("GeneratorExit", 70),
    ]


def test_a_stream_that_breaks_fails_the_turn_and_keeps_nothing():
    stub = ChatStub()
    stub.stream_reply(ANSWER, model=CHAT, break_after=3, input_tokens=70)

    with pytest.raises(ModelAPIError):
        streamed_turn(stub, "Saturday?")
    [row] = stub.calls
    assert (row.input_tokens, row.error_type is not None) == (70, True)


# --- prompt and tool definitions -----------------------------------------------------------------


def test_the_calendar_names_each_day_from_today():
    context = conversation_context(TODAY, TIMEZONE)

    assert "Today is Wednesday 2026-11-11" in context
    assert "Wednesday 2026-11-11 (today)" in context
    assert "Saturday 2026-11-14" in context and "Sunday 2026-11-15" in context
    assert "Tuesday 2026-11-24" in context and "2026-11-25" not in context
    assert context.count("day 2026-") == CALENDAR_DAYS + 1  # the calendar, and "Today is"


def test_tool_definitions_are_self_contained_and_match_the_queries():
    by_name = {tool.name: tool.parameters_json_schema for tool in TOOL_DEFINITIONS}

    assert list(by_name) == ["search_events", "get_events", "build_itinerary", "remember"]
    assert b"$ref" not in pydantic_core.to_json(TOOL_DEFINITIONS)
    search = by_name["search_events"]
    assert search["required"] == ["date_from", "date_to"]
    assert search["properties"]["kinds"]["anyOf"][0]["items"]["enum"] == list(q.KINDS)
    assert by_name["get_events"]["properties"]["ids"]["maxItems"] == q.MAX_HYDRATE
    build = by_name["build_itinerary"]
    assert build["required"] == ["ids", "day", "start_time"]
    assert build["properties"]["ids"]["maxItems"] == itinerary.MAX_IDS
    assert not {"lat", "lon"} & {*build["properties"], *search["properties"]}
    remember = by_name["remember"]
    assert remember["required"] == ["topic", "fact"]
    assert remember["properties"]["topic"]["enum"] == list(PROFILE_TOPICS)


# --- the tools over the corpus -------------------------------------------------------------------


def _run_tools(url: URL, calls: list[tuple[str, dict[str, Any]]]) -> list[ToolResult]:
    async def main() -> list[ToolResult]:
        engine = create_async_engine(url)
        tools = CuratorTools(async_sessionmaker(engine, expire_on_commit=False), NOBODY, CATALUNYA)
        try:
            return [await tools(name, tool_input) for name, tool_input in calls]
        finally:
            await engine.dispose()

    return asyncio.run(main())


def test_tools_answer_with_compact_json_from_the_queries(corpus_db):
    weekend = {"date_from": "2026-11-05", "date_to": "2026-11-08"}
    cut, near, hydrated = _run_tools(
        corpus_db,
        [
            ("search_events", {**weekend, "limit": 1}),
            ("search_events", {**weekend, "near": "poblenou", "radius_km": 5}),
            ("get_events", {"ids": [event_id(corpus_db, "Prova U"), "e:999999"]}),
        ],
    )

    assert not (cut.is_error or near.is_error or hydrated.is_error)
    cut_rows = json.loads(cut.content)
    assert cut_rows["truncated"] and cut_rows["total"] > len(cut_rows["events"]) == 1
    near_rows = json.loads(near.content)
    assert near_rows["near"]["name"] == "el Poblenou"
    # Galeria Exemple is ~3.5 km away, so its shows are in and each carries its distance.
    assert near_rows["events"] and all(row["distance_km"] <= 5 for row in near_rows["events"])
    details = json.loads(hydrated.content)
    assert [d["title"] for d in details["events"]] == ["Prova U"]
    assert details["not_found"] == ["e:999999"]
    assert ", " not in cut.content  # compact separators


def test_a_place_that_names_nothing_is_an_error_the_model_can_read(corpus_db):
    weekend = {"date_from": "2026-11-05", "date_to": "2026-11-08"}
    [result] = _run_tools(corpus_db, [("search_events", {**weekend, "near": "Atlantis"})])

    assert result.is_error and "'Atlantis'" in result.content


def test_what_closes_by_a_day_holds_nothing_that_closes_later(corpus_db):
    """So a reply about what closes this weekend cannot name what does not: the curator never
    sees it."""
    weekend = {"date_from": "2026-11-07", "date_to": "2026-11-08"}
    closing, everything = _run_tools(
        corpus_db,
        [("search_events", {**weekend, "closes_by": "2026-11-08"}), ("search_events", weekend)],
    )

    assert [row["title"] for row in json.loads(closing.content)["events"]] == ["Stand a la fira"]
    assert "Prova U" in everything.content and "Prova U" not in closing.content


def test_dates_the_wrong_way_round_are_an_error(corpus_db):
    [result] = _run_tools(
        corpus_db, [("search_events", {"date_from": "2026-11-08", "date_to": "2026-11-05"})]
    )

    assert result.is_error and "after" in result.content


# --- semantic ranking (PR 35) --------------------------------------------------------------------


def test_with_an_embedder_search_takes_a_query_and_nothing_else_changes():
    plain = {tool.name: tool for tool in TOOL_DEFINITIONS}
    ranked = {tool.name: tool for tool in RANKED_TOOL_DEFINITIONS}

    assert list(ranked) == list(plain)
    unranked = ("get_events", "build_itinerary", "remember")
    assert [ranked[name] for name in unranked] == [plain[name] for name in unranked]
    search = ranked["search_events"].parameters_json_schema
    plain_search = plain["search_events"].parameters_json_schema
    assert set(search["properties"]) == {*plain_search["properties"], "query"}
    assert search["required"] == plain_search["required"]
    assert b"query" not in pydantic_core.to_json(TOOL_DEFINITIONS)


def test_without_an_embedder_a_query_is_invalid_input():
    result = asyncio.run(
        CuratorTools(NoDatabase(), NOBODY, CATALUNYA)("search_events", {**SEARCH, "query": "x"})
    )

    assert result.is_error and "query: Extra inputs are not permitted" in result.content


@pytest.mark.parametrize(
    ("embed_model", "sent"),
    [(None, TOOL_DEFINITIONS), (EMBED_SPEC, RANKED_TOOL_DEFINITIONS)],
    ids=["filters", "semantic"],
)
def test_the_curator_is_sent_the_tools_it_runs(embed_model, sent):
    stub = ChatStub()
    stub.reply(content=[text("Hello.")])
    curator = curator_for(
        stub.client,
        NoDatabase(),
        NOBODY,
        tenant=CATALUNYA,
        prompt=git_prompt(),
        model=CHAT_SPEC,
        effort="medium",
        embed_model=embed_model,
        record_trace=None,
    )

    asyncio.run(curator.turn(Conversation(conversation_context(TODAY, TIMEZONE)), "Hi"))

    # In the same order, with no `strict` (CLAUDE.md § 5). Pydantic AI's Anthropic profile drops
    # pydantic's `title`s from the schemas, and changes nothing else.
    assert stub.requests[0]["tools"] == [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": without_titles(t.parameters_json_schema),
        }
        for t in sent
    ]


def test_a_query_the_endpoint_cannot_embed_says_to_search_without_it():
    stub = ChatStub()
    stub.converse_stub.add_client_error("invoke_model", service_error_code="ThrottlingException")

    with pytest.raises(RankingUnavailable, match="search again without `query`"):
        asyncio.run(QueryEmbedder(stub.client, EMBED_SPEC)("abstract painting"))


def test_a_search_with_a_query_keeps_what_is_closest_to_it(corpus_db):
    """The query comes back along the first axis, Col·lecció's direction in the corpus."""
    stub = ChatStub()
    stub.embed_reply({"embeddings": [vector(1.0)]}, input_tokens=3)

    async def main() -> ToolResult:
        engine = create_async_engine(corpus_db)
        tools = CuratorTools(
            async_sessionmaker(engine, expire_on_commit=False),
            NOBODY,
            CATALUNYA,
            QueryEmbedder(stub.client, EMBED_SPEC),
        )
        try:
            return await tools(
                "search_events",
                {
                    "date_from": "2026-11-05",
                    "date_to": "2026-11-08",
                    "query": "a collection",
                    "limit": 2,
                },
            )
        finally:
            await engine.dispose()

    result = asyncio.run(main())

    assert not result.is_error, result.content
    rows = json.loads(result.content)
    assert [row["title"] for row in rows["events"]] == ["Visita", "Col·lecció"]
    assert rows["truncated"]
    assert stub.embed_requests == [
        {
            "texts": ["a collection"],
            "input_type": "search_query",
            "output_dimension": 1024,
            "truncate": "NONE",
        }
    ]


# --- conversations kept in the database (PR 29) -------------------------------------------------


@pytest.fixture(scope="module")
def conversations_db(fresh_database) -> Iterator[URL]:
    """A migrated database the tests below share, each as its own user."""
    with fresh_database() as url:
        command.upgrade(alembic_config(url), "heads")
        yield url


def kept(url: URL, stub: StubLlm, tools: Any, user: str, *steps: str | Point) -> list[Turn]:
    """Run each text of `steps` as the next turn of `user`'s conversation, replayed from the
    database and saved back, as a server would; a Point among them is shared between turns, as a
    client would."""

    async def main() -> list[Turn]:
        engine = create_async_engine(url)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        curator = Curator(stub.client, tools, model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR)
        try:
            user_id = await store.user("test", user)
            done = []
            for step in steps:
                if isinstance(step, Point):
                    await store.share_location(user_id, TODAY, step)
                    continue
                stored = await store.current(user_id, TODAY)
                done.append(await curator.turn(stored.conversation, step, notes=stored.notes))
                await store.save(stored, done[-1])
            return done
        finally:
            await engine.dispose()

    return asyncio.run(main())


def serialized(request: dict[str, Any]) -> str:
    """A request's messages as JSON, without the breakpoint. `json.loads` keeps an object's keys
    in the order they came, so equal strings mean equal bytes on the wire up to whitespace, which
    dict equality would not check."""
    return json.dumps(without_marks(request["messages"]))


def two_turns(stub: StubLlm) -> None:
    """Queue a search, its answer, and a reply to a second question. The search input's keys are
    in an order `jsonb` would not keep: it sorts them by length."""
    stub.reply(content=[thinking(), tool_use("a")], stop_reason="tool_use")
    stub.reply(content=[thinking("Two fit.", "sig-2"), text("Two picks.")])
    stub.reply(content=[text("The second one.")])


def test_a_resumed_turn_starts_with_the_last_request_byte_for_byte(conversations_db):
    stub = ChatStub()
    two_turns(stub)

    kept(conversations_db, stub, FakeTools(), "bytes", "Saturday?", "Which is closer?")

    assert list(SEARCH) == ["date_from", "date_to", "near"]
    for before, after in zip(stub.requests, stub.requests[1:], strict=False):
        assert serialized(after).startswith(serialized(before)[:-1])  # up to the closing ]
    # Replayed from the database, every request is the one an in-memory conversation sends.
    memory = ChatStub()
    two_turns(memory)
    turns(memory, FakeTools(), "Saturday?", "Which is closer?")
    assert [serialized(r) for r in stub.requests] == [serialized(r) for r in memory.requests]


def test_each_message_is_a_row_with_its_turn_and_the_reply_its_rounds(conversations_db):
    stub = ChatStub()
    two_turns(stub)

    first, second = kept(conversations_db, stub, FakeTools(), "rows", "Saturday?", "Closer?")

    [rows] = run_sql(
        conversations_db,
        "SELECT m.position, m.role, m.trace_id, m.iteration_count FROM messages m "
        "JOIN conversations c ON c.id = m.conversation_id JOIN users u ON u.id = c.user_id "
        "WHERE u.external_id = 'rows' ORDER BY m.position",
    )
    assert rows == [
        (0, "user", first.trace_id, None),
        (1, "assistant", first.trace_id, None),
        (2, "user", first.trace_id, None),  # the tool results
        (3, "assistant", first.trace_id, 1),
        (4, "user", second.trace_id, None),
        (5, "assistant", second.trace_id, 0),
    ]


def test_a_cut_off_turn_is_completed_by_the_next_text(conversations_db):
    stub = ChatStub()
    stub.reply(content=[tool_use("a")], stop_reason="max_tokens")
    stub.reply(content=[text("Sorry, again:")])

    kept(conversations_db, stub, FakeTools(), "cut", "Saturday?", "Go on")

    # The stored tool results grew by the next text, which went out as one user turn.
    [[(stored, message_format)]] = run_sql(
        conversations_db,
        "SELECT m.content::text, m.format FROM messages m "
        "JOIN conversations c ON c.id = m.conversation_id "
        "JOIN users u ON u.id = c.user_id WHERE u.external_id = 'cut' AND m.position = 2",
    )
    assert message_format == "pydantic-ai"
    request = json.loads(stored)
    assert request["kind"] == "request"
    assert [p["part_kind"] for p in request["parts"]] == ["tool-return", "user-prompt"]
    sent = stub.requests[1]["messages"][2]
    assert (sent["role"], [b["type"] for b in sent["content"]]) == ("user", ["tool_result", "text"])
    assert sent["content"][1]["text"] == request["parts"][1]["content"] == "Go on"


def test_a_conversation_ends_after_idle_hours_or_when_its_day_is_over(conversations_db):
    async def main() -> list[int]:
        engine = create_async_engine(conversations_db)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        try:
            user_id = await store.user("test", "expiry")
            same = [(await store.current(user_id, TODAY)).id for _ in range(2)]
            async with engine.begin() as conn:
                await conn.execute(
                    sql_text(
                        "UPDATE conversations SET last_turn_at = now() - CAST(:idle AS interval) "
                        "WHERE user_id = :user AND ended_at IS NULL"
                    ),
                    {"idle": IDLE + timedelta(minutes=1), "user": user_id},
                )
            idle = (await store.current(user_id, TODAY)).id
            tomorrow = await store.current(user_id, TODAY + timedelta(days=1))
            assert tomorrow.conversation.context == conversation_context(
                TODAY + timedelta(days=1), TIMEZONE
            )
            return [*same, idle, tomorrow.id]
        finally:
            await engine.dispose()

    first, again, after_idle, next_day = asyncio.run(main())

    assert first == again != after_idle != next_day
    [rows] = run_sql(
        conversations_db,
        "SELECT c.id, c.ended_at IS NOT NULL FROM conversations c JOIN users u ON u.id = c.user_id"
        " WHERE u.external_id = 'expiry' ORDER BY c.id",
    )
    assert rows == [(first, True), (after_idle, True), (next_day, False)]


def test_a_conversation_in_the_old_format_is_never_replayed(conversations_db):
    """Rows in the Messages API's own shape cannot be sent by the loop. Migration 0013 ended
    every conversation that held them; one found open anyway is refused, not half-replayed."""

    async def main() -> None:
        engine = create_async_engine(conversations_db)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        try:
            user_id = await store.user("test", "old-format")
            opened = await store.current(user_id, TODAY)
            async with engine.begin() as conn:
                await conn.execute(
                    sql_text(
                        "INSERT INTO messages (conversation_id, position, role, format, content) "
                        "VALUES (:id, 0, 'user', 'anthropic', CAST(:content AS json))"
                    ),
                    {"id": opened.id, "content": json.dumps([text("Hola")])},
                )
            with pytest.raises(ValueError, match="anthropic messages, which the loop cannot"):
                await store.current(user_id, TODAY)
        finally:
            await engine.dispose()

    asyncio.run(main())


@pytest.fixture
def chat(conversations_db, monkeypatch) -> Iterator[Callable[..., Any]]:
    """`chat(input, *args, user=...)` runs `cli chat` on the conversations database, the model
    stubbed; `chat.stub` holds what it sent, `chat.url` is the database."""
    monkeypatch.setenv("DATABASE_URL", conversations_db.render_as_string(hide_password=False))
    stub = ChatStub()
    monkeypatch.setattr(cli, "get_llm_client", lambda: stub.client)
    monkeypatch.setattr(loop, "CuratorTools", lambda *_: FakeTools())  # built by `curator_for`

    async def summary(turn: Turn) -> str:  # its rows went to the stub, not the database
        return f"[{turn.iteration_count} tool rounds]"

    monkeypatch.setattr(cli, "_turn_summary", summary)

    def _chat(input: str, *args: str, user: str) -> Any:
        _clear_caches()  # each run is a new process, with its own engine
        return CliRunner().invoke(
            cli.app, ["chat", "--today", "2026-11-11", "--user", user, *args], input=input
        )

    _chat.stub = stub
    _chat.url = conversations_db
    yield _chat
    _clear_caches()


def _clear_caches() -> None:
    for cached in (get_settings, get_engine, get_sessionmaker, get_prompt_store):
        cached.cache_clear()


def test_cli_chat_runs_turns_until_end_of_input(chat):
    chat.stub.reply(content=[tool_use("a")], stop_reason="tool_use")
    chat.stub.reply(content=[text("Prova U, at Galeria Exemple.")])
    chat.stub.reply(content=[text("It closes on the 30th.")])

    result = chat("Saturday?\n\nUntil when?\n", user="turns")

    assert result.exit_code == 0, result.output
    assert "today 2026-11-11" in result.output and "Resuming" not in result.output
    assert "Prova U, at Galeria Exemple." in result.output and "[1 tool rounds]" in result.output
    assert "It closes on the 30th." in result.output and "[0 tool rounds]" in result.output
    assert len(chat.stub.requests) == 3  # the blank line was not sent
    first = chat.stub.requests[0]["messages"][0]["content"][0]["text"]
    assert "Wednesday 2026-11-11 (today)" in first


def test_cli_chat_resumes_the_conversation_and_new_starts_another(chat):
    for reply in ("Two picks.", "The second one.", "Hola!"):
        chat.stub.reply(content=[text(reply)])

    first = chat("Saturday?\n", user="resume")
    resumed = chat("Which is closer?\n/new\nHola\n", user="resume")

    assert first.exit_code == resumed.exit_code == 0, resumed.output
    assert "Resuming conversation" in resumed.output and "(2 messages)" in resumed.output
    assert "New conversation" in resumed.output
    assert [len(r["messages"]) for r in chat.stub.requests] == [1, 3, 1]
    assert serialized(chat.stub.requests[1]).startswith(serialized(chat.stub.requests[0])[:-1])
    # Each conversation a Langfuse session of its own, each turn's spans all in it.
    turns = [s for s in chat.stub.spans if s.name == "chat.turn"]
    first, again, new = (t.attributes["langfuse.session.id"] for t in turns)
    assert first == again != new and first.startswith("conversation-")
    assert len({s.attributes["langfuse.user.id"] for s in chat.stub.spans}) == 1


def test_cli_chat_rates_the_last_reply_once(chat):
    chat.stub.reply(content=[text("Two picks.")])

    result = chat("/good\nSaturday?\n/good\n/bad\n/what\n", user="rate")

    assert result.exit_code == 0, result.output
    assert "No reply to rate yet." in result.output and result.output.count("Noted.") == 2
    assert result.output.count(cli.CHAT_HELP) == 2  # on start, and for an unknown command
    [rows] = run_sql(
        chat.url,
        "SELECT f.rating, m.iteration_count FROM feedback f JOIN messages m ON m.id = f.message_id"
        " JOIN conversations c ON c.id = m.conversation_id JOIN users u ON u.id = c.user_id"
        " WHERE u.external_id = 'rate'",
    )
    assert rows == [("bad", 0)]


# --- the profile (PR 30) -------------------------------------------------------------------------


def test_the_context_lists_the_profile_with_the_ids_remember_corrects_by():
    facts = [Fact(3, "media", "Likes video art."), Fact(7, "area", "Starts from Poblenou.")]

    assert "Remembered about this person: nothing yet." in conversation_context(TODAY, TIMEZONE)
    context = conversation_context(TODAY, TIMEZONE, facts)
    assert "[3] media: Likes video art.\n[7] area: Starts from Poblenou.\n</context>" in context


def remembering(url: URL, stub: StubLlm, user: str, text: str) -> tuple[Turn, str]:
    """Run `text` as the first turn of a new conversation of `user`, with the real tools bound to
    them; returns the turn and the context block its conversation opened with."""

    async def main() -> tuple[Turn, str]:
        engine = create_async_engine(url)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        store = ConversationStore(sessions, timezone=TIMEZONE)
        try:
            user_id = await store.user("test", user)
            tools = CuratorTools(sessions, user_id, CATALUNYA)
            curator = Curator(
                stub.client, tools, model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR
            )
            await store.close(user_id)
            stored = await store.current(user_id, TODAY)
            turn = await curator.turn(stored.conversation, text)
            await store.save(stored, turn)
            return turn, stored.conversation.context
        finally:
            await engine.dispose()

    return asyncio.run(main())


def tool_result(request: dict[str, Any]) -> dict[str, Any]:
    """The first tool result of the last message of `request`, parsed."""
    result = request["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and not result["is_error"], result
    [sent] = result["content"]
    return json.loads(sent["text"])


def facts_of(url: URL, user: str) -> list[tuple]:
    [rows] = run_sql(
        url,
        "SELECT f.id, f.topic, f.fact, f.superseded_by FROM profile_facts f "
        f"JOIN users u ON u.id = f.user_id WHERE u.external_id = '{user}' ORDER BY f.id",
    )
    return rows


def test_a_fact_remembered_in_one_conversation_opens_the_next(conversations_db):
    stub = ChatStub()
    likes = {"topic": "media", "fact": "Likes video art."}
    stub.reply(content=[tool_use("a", "remember", **likes)], stop_reason="tool_use")
    stub.reply(content=[text("Video it is.")])
    _, first = remembering(conversations_db, stub, "taste", "I love video art")
    remembered = tool_result(stub.requests[1])

    stub.reply(content=[text("Hola!")])
    _, second = remembering(conversations_db, stub, "taste", "Hola")

    assert "Remembered about this person: nothing yet." in first
    assert f"[{remembered['id']}] media: Likes video art." in second
    assert remembered == {"id": remembered["id"], "replaced": None}
    # The new conversation's first request carries it: the model sees it from the first turn.
    assert stub.requests[-1]["messages"][0]["content"][0]["text"] == second


def test_a_correction_supersedes_the_fact_it_names(conversations_db):
    stub = ChatStub()
    stub.reply(
        content=[tool_use("a", "remember", topic="area", fact="Starts from Gràcia.")],
        stop_reason="tool_use",
    )
    stub.reply(content=[text("Gràcia, noted.")])
    remembering(conversations_db, stub, "moved", "I live in Gràcia")
    old = tool_result(stub.requests[1])["id"]
    moved = {"topic": "area", "fact": "Starts from Poblenou.", "replaces": old}
    stub.reply(content=[tool_use("b", "remember", **moved)], stop_reason="tool_use")
    stub.reply(content=[text("Poblenou, then.")])
    remembering(conversations_db, stub, "moved", "I moved to Poblenou")
    new = tool_result(stub.requests[3])["id"]

    stub.reply(content=[text("Hola!")])
    _, context = remembering(conversations_db, stub, "moved", "Hola")

    assert f"[{new}] area: Starts from Poblenou." in context and "Gràcia" not in context
    # Append-only: the old fact is kept, pointing at the one that replaced it.
    assert facts_of(conversations_db, "moved") == [
        (old, "area", "Starts from Gràcia.", new),
        (new, "area", "Starts from Poblenou.", None),
    ]


def test_a_correction_of_no_live_fact_is_an_error_and_writes_nothing(conversations_db):
    async def main() -> list[ToolResult]:
        engine = create_async_engine(conversations_db)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        store = ConversationStore(sessions, timezone=TIMEZONE)
        try:
            mine = CuratorTools(sessions, await store.user("test", "corrects"), CATALUNYA)
            theirs = CuratorTools(sessions, await store.user("test", "someone else"), CATALUNYA)
            other = json.loads((await theirs("remember", {**fact, "fact": "Theirs."})).content)
            first = json.loads((await mine("remember", fact)).content)["id"]
            await mine("remember", {**fact, "replaces": first})
            return [
                await mine("remember", {**fact, "replaces": first}),  # already replaced
                await mine("remember", {**fact, "replaces": other["id"]}),  # another user's
                await mine("remember", {**fact, "replaces": 10**9}),  # no such fact
            ]
        finally:
            await engine.dispose()

    fact = {"topic": "budget", "fact": "Prefers free entry."}
    replaced, theirs, missing = asyncio.run(main())

    assert all(result.is_error for result in (replaced, theirs, missing))
    successor = facts_of(conversations_db, "corrects")[1][0]
    assert f"already replaced by fact {successor}" in replaced.content
    assert "No remembered fact has id" in theirs.content and "No remembered" in missing.content
    assert len(facts_of(conversations_db, "corrects")) == 2  # the refused facts were rolled back
    assert [row[3] for row in facts_of(conversations_db, "someone else")] == [None]


USER_ROWS = {
    "users": "SELECT count(*) FROM users WHERE id = {user}",
    "profile_facts": "SELECT count(*) FROM profile_facts WHERE user_id = {user}",
    "conversations": "SELECT count(*) FROM conversations WHERE user_id = {user}",
    "messages": "SELECT count(*) FROM messages m JOIN conversations c "
    "ON c.id = m.conversation_id WHERE c.user_id = {user}",
    "feedback": "SELECT count(*) FROM feedback f JOIN messages m ON m.id = f.message_id "
    "JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = {user}",
}


def rows_of(url: URL, user_id: int) -> dict[str, int]:
    counts = run_sql(url, *(sql.format(user=user_id) for sql in USER_ROWS.values()))
    return {table: rows[0][0] for table, rows in zip(USER_ROWS, counts, strict=True)}


def test_forget_leaves_no_rows_of_the_user(conversations_db):
    stub = ChatStub()
    for user in ("forgotten", "kept"):
        stub.reply(
            content=[tool_use("a", "remember", topic="themes", fact="Likes archives.")],
            stop_reason="tool_use",
        )
        stub.reply(content=[text("Archives, noted.")])
        remembering(conversations_db, stub, user, "I like archives")
    run_sql(  # a replaced fact, which points at the one that replaced it
        conversations_db,
        "INSERT INTO profile_facts (user_id, topic, fact, superseded_by) "
        "SELECT f.user_id, f.topic, 'Likes video.', f.id FROM profile_facts f "
        "JOIN users u ON u.id = f.user_id WHERE u.external_id = 'forgotten'",
    )

    async def main() -> tuple[int, int]:
        engine = create_async_engine(conversations_db)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        try:
            forgotten, kept = [await store.user("test", u) for u in ("forgotten", "kept")]
            for user_id in (forgotten, kept):
                assert await store.rate((await store.current(user_id, TODAY)).id, "good")
            await store.forget(forgotten)
            assert await store.remembered(forgotten) == []
            return forgotten, kept
        finally:
            await engine.dispose()

    forgotten, kept = asyncio.run(main())

    assert rows_of(conversations_db, forgotten) == dict.fromkeys(USER_ROWS, 0)
    assert rows_of(conversations_db, kept) == {
        "users": 1,
        "profile_facts": 1,
        "conversations": 1,
        "messages": 4,
        "feedback": 1,
    }


def test_cli_chat_shows_and_forgets_the_profile(chat):
    chat.stub.reply(content=[text("Video, then.")])
    chat("/profile\n", user="forget")  # creates the user
    run_sql(
        chat.url,
        "INSERT INTO profile_facts (user_id, topic, fact) SELECT id, 'media', 'Likes video art.' "
        "FROM users WHERE external_id = 'forget'",
    )

    result = chat("/profile\n/new\nSaturday?\n/forget\n/profile\n", user="forget")

    assert result.exit_code == 0, result.output
    assert "] media: Likes video art." in result.output and "Forgotten" in result.output
    assert result.output.endswith("you> Nothing yet.\n\nyou> ")
    assert "media: Likes video art." in chat.stub.requests[0]["messages"][0]["content"][0]["text"]
    [[(user_id,)]] = run_sql(chat.url, "SELECT id FROM users WHERE external_id = 'forget'")
    # Only what /forget made to carry on with: a new user and a conversation, empty.
    assert rows_of(chat.url, user_id) == {
        "users": 1,
        "profile_facts": 0,
        "conversations": 1,
        "messages": 0,
        "feedback": 0,
    }


def test_cli_chat_forget_deletes_the_users_traces_from_langfuse(chat, monkeypatch):
    langfuse = LangfuseStub(monkeypatch)
    settings = cli.get_settings
    monkeypatch.setattr(cli, "get_settings", lambda: exporting_to(settings()))
    chat.stub.reply(content=[text("Hola!")])

    result = chat("Hola\n/forget\n", user="traced")

    assert result.exit_code == 0 and "Forgotten" in result.output, result.output
    assert langfuse.sent == [[chat.stub.calls[0].trace_id]]


def test_cli_chat_carries_on_as_a_new_user_after_forget(chat, monkeypatch):
    """What is said after /forget, and what `remember` keeps of it, is the new user's."""
    monkeypatch.setattr(loop, "CuratorTools", CuratorTools)  # the real tools, bound to a user
    user = "SELECT id FROM users WHERE external_id = 'carries-on'"
    chat.stub.reply(content=[text("Hola!")])
    chat("Hola\n", user="carries-on")
    [[(forgotten,)]] = run_sql(chat.url, user)
    chat.stub.reply(
        content=[tool_use("a", "remember", topic="themes", fact="Likes archives.")],
        stop_reason="tool_use",
    )
    chat.stub.reply(content=[text("Archives, noted.")])

    result = chat("/forget\nI like archives\n", user="carries-on")

    assert "Archives, noted." in result.output and "error" not in result.output, result.output
    [[(carried_on,)]] = run_sql(chat.url, user)
    assert rows_of(chat.url, forgotten) == dict.fromkeys(USER_ROWS, 0)
    assert rows_of(chat.url, carried_on) == {
        "users": 1,
        "profile_facts": 1,
        "conversations": 1,
        "messages": 4,
        "feedback": 0,
    }


# --- a shared location (P4, PR 38) ---------------------------------------------------------------

# A point in Poblenou, given to more places than SQL rounds a distance to, so a point rounded on
# its way to the query would show.
HERE = Point(41.403629, 2.194012)
WEEKEND = {"date_from": "2026-11-05", "date_to": "2026-11-08"}


def coordinates_in(request: dict[str, Any]) -> list[str]:
    """What of HERE a request to the model carries, at any precision past a few hundred metres."""
    sent = json.dumps(request)
    return [number for number in ("41.403", "2.194") if number in sent]


def user_texts(request: dict[str, Any]) -> list[str]:
    """The text blocks of a request's last message: the user turn it sent."""
    return [block["text"] for block in request["messages"][-1]["content"] if "text" in block]


def test_near_me_is_offered_with_or_without_a_point_and_with_or_without_ranking():
    for definitions in (TOOL_DEFINITIONS, RANKED_TOOL_DEFINITIONS):
        for name in ("search_events", "build_itinerary"):
            schema = next(t for t in definitions if t.name == name).parameters_json_schema
            near_me = schema["properties"]["near_me"]
            assert near_me["type"] == "boolean" and near_me["default"] is False
            assert "near_me" not in schema["required"]


def test_a_shared_location_opens_the_next_turn_once_and_never_reaches_the_model(conversations_db):
    stub = ChatStub()
    for reply in ("Hola!", "Two near you.", "The second closes first."):
        stub.reply(content=[text(reply)])

    kept(conversations_db, stub, FakeTools(), "located", "Hola", HERE, "Near me?", "And then?")

    first, shared, after = stub.requests
    assert user_texts(first) == [conversation_context(TODAY, TIMEZONE), "Hola"]
    assert user_texts(shared) == [LOCATION_SHARED, "Near me?"]
    assert user_texts(after) == ["And then?"]  # announced once
    for before, later in pairwise(stub.requests):
        assert serialized(later).startswith(serialized(before)[:-1])  # up to the closing ]
    assert [coordinates_in(request) for request in stub.requests] == [[], [], []]


def test_a_location_shared_before_the_first_turn_opens_it(conversations_db):
    stub = ChatStub()
    stub.reply(content=[text("Two near you.")])

    kept(conversations_db, stub, FakeTools(), "early", HERE, "Near me?")

    [request] = stub.requests
    assert user_texts(request) == [
        conversation_context(TODAY, TIMEZONE),
        LOCATION_SHARED,
        "Near me?",
    ]
    assert coordinates_in(request) == []


def test_a_location_shared_while_a_turn_runs_is_announced_on_the_next(conversations_db):
    stub = ChatStub()
    stub.reply(content=[text("Hola!")])

    async def main() -> tuple[tuple[str, ...], tuple[str, ...]]:
        engine = create_async_engine(conversations_db)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        curator = Curator(
            stub.client, FakeTools(), model=CHAT_SPEC, effort="medium", **CATALUNYA_CURATOR
        )
        try:
            user_id = await store.user("test", "midturn")
            stored = await store.current(user_id, TODAY)
            await store.share_location(user_id, TODAY, HERE)  # the turn has begun
            turn = await curator.turn(stored.conversation, "Hola", notes=stored.notes)
            await store.save(stored, turn)
            return stored.notes, (await store.current(user_id, TODAY)).notes
        finally:
            await engine.dispose()

    assert asyncio.run(main()) == ((), (LOCATION_SHARED,))


POINTS = (
    "SELECT c.ended_at IS NOT NULL, ST_Y(c.location::geometry), ST_X(c.location::geometry) "
    "FROM conversations c JOIN users u ON u.id = c.user_id "
    "WHERE u.external_id = '{user}' AND c.location IS NOT NULL ORDER BY c.id"
)


def test_a_point_lasts_as_long_as_its_conversation(conversations_db):
    """Replaced by the next share; dropped by /new, by expiry (idle or the next day) and by
    forget."""
    elsewhere = Point(41.3833, 2.1669)

    async def main() -> list[list[tuple[Any, ...]]]:
        engine = create_async_engine(conversations_db)
        store = ConversationStore(
            async_sessionmaker(engine, expire_on_commit=False), timezone=TIMEZONE
        )
        try:
            user_id = await store.user("test", "lasting")
            points = []

            async def held() -> list[tuple[Any, ...]]:
                # On this engine: run_sql starts an event loop of its own, and one is running.
                async with engine.connect() as conn:
                    found = await conn.execute(sql_text(POINTS.format(user="lasting")))
                    return [tuple(row) for row in found]

            await store.share_location(user_id, TODAY, HERE)
            await store.share_location(user_id, TODAY, elsewhere)
            points.append(await held())
            await store.close(user_id)  # /new
            points.append(await held())
            await store.share_location(user_id, TODAY, HERE)
            async with engine.begin() as conn:
                await conn.execute(
                    sql_text(
                        "UPDATE conversations SET last_turn_at = now() - CAST(:idle AS interval) "
                        "WHERE user_id = :user AND ended_at IS NULL"
                    ),
                    {"idle": IDLE + timedelta(minutes=1), "user": user_id},
                )
            await store.current(user_id, TODAY)
            points.append(await held())
            await store.share_location(user_id, TODAY, HERE)
            await store.current(user_id, TODAY + timedelta(days=1))
            points.append(await held())
            await store.share_location(user_id, TODAY + timedelta(days=1), HERE)
            await store.forget(user_id)
            points.append(await held())
            return points
        finally:
            await engine.dispose()

    replaced, closed, idle, next_day, forgotten = asyncio.run(main())

    assert replaced == [(False, elsewhere.lat, elsewhere.lon)]
    assert closed == idle == next_day == forgotten == []


def test_near_me_measures_from_the_shared_point_exactly(writable_corpus_db, monkeypatch):
    asked: list[dict[str, Any]] = []
    search = q.search_events

    async def spy(session: Any, **arguments: Any) -> q.SearchResult:
        asked.append(arguments)
        return await search(session, **arguments)

    monkeypatch.setattr(q, "search_events", spy)

    async def main() -> list[ToolResult]:
        engine = create_async_engine(writable_corpus_db)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            store = ConversationStore(sessions, timezone=TIMEZONE)
            user_id = await store.user("test", "near-me")
            await store.share_location(user_id, TODAY, HERE)
            tools = CuratorTools(sessions, user_id, CATALUNYA)
            return [
                await tools("search_events", {**WEEKEND, "near_me": True, **extra})
                for extra in ({}, {"radius_km": 1}, {"near": "Poblenou"})
            ]
        finally:
            await engine.dispose()

    near_me, within, both = asyncio.run(main())

    assert not (near_me.is_error or within.is_error)
    assert [(a["lat"], a["lon"]) for a in asked] == [(HERE.lat, HERE.lon)] * 2  # not rounded
    rows = json.loads(near_me.content)
    assert rows["near"] is None and "41.40" not in near_me.content
    # Each distance is one SQL measures from the stored point to a venue, and nearest come first.
    [[(from_venues,)]] = run_sql(
        writable_corpus_db,
        "SELECT array_agg(round((ST_Distance(v.geom, c.location) / 1000)::numeric, 1)::float) "
        "FROM graf.venues v, conversations c WHERE c.location IS NOT NULL AND v.geom IS NOT NULL",
    )
    distances = [row["distance_km"] for row in rows["events"] if row["distance_km"] is not None]
    assert distances and set(distances) <= set(from_venues)
    assert distances == sorted(distances)
    # Annex Exemple is under 1 km from HERE, Galeria Exemple over 3: only Annex's rows stay.
    assert {row["distance_km"] for row in json.loads(within.content)["events"]} == {
        min(from_venues)
    }
    assert both.is_error and "not both" in both.content


def test_near_me_with_no_point_shared_is_an_error_the_model_can_read(corpus_db):
    results = _run_tools(
        corpus_db,
        [
            ("search_events", {**WEEKEND, "near_me": True}),
            ("build_itinerary", {**VISIT, "near_me": True}),
        ],
    )

    assert all(r.is_error and "No location has been shared" in r.content for r in results)


def test_cli_chat_at_shares_the_point_before_the_first_message(chat):
    chat.stub.reply(content=[text("Two near you.")])

    result = chat("Near me?\n", "--at", f"{HERE.lat},{HERE.lon}", user="at")
    refused = chat("", "--at", "2.19,410", user="at")

    assert result.exit_code == 0, result.output
    assert "Location shared: 41.403629, 2.194012" in result.output
    [request] = chat.stub.requests
    assert user_texts(request)[1:] == [LOCATION_SHARED, "Near me?"]
    assert coordinates_in(request) == []
    assert run_sql(chat.url, POINTS.format(user="at"))[0] == [(False, HERE.lat, HERE.lon)]
    assert refused.exit_code == 2 and "off the map" in refused.output
