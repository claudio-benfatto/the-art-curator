"""The curator's turn: a manual tool loop, capped at MAX_TOOL_ROUNDS (CLAUDE.md § 7).

Each call goes through `LlmClient.request` or `stream` with the whole conversation, as Pydantic AI
messages (ADR 0002). The client puts one cache breakpoint on the last block of the last message
and one on the system prompt (CLAUDE.md § 6); the loop asks for thinking at a fixed effort. After
the last permitted round, one more call with `tool_choice: none` makes the model answer with what
it has, so the cap bounds cost without leaving the user unanswered.

History is append-only and replayed exactly as the model returned it: each `ModelResponse` is
appended as it is, thinking parts and their signatures included. Opus 4.5+ keeps earlier thinking
in context, and any edit to an earlier block breaks the cache from that block on. A turn that
fails leaves the conversation as it was.

A turn may open with `notes`: fixed sentences from the server ahead of the user's text, such as
`prompt.LOCATION_SHARED`. Each is a `UserPromptPart` of the user turn, so a block of its own on the
wire, stored and replayed with it.

`iteration_count` (tool rounds) goes on the turn's span and the returned `Turn`; it is the
evidence for whether the loop is needed at all.

`events` is the turn as it happens, for `/chat`: each tool as it starts, the reply's text as it
streams, then the `Turn`. Text is forwarded from every response, so words the model writes
before a tool call arrive too, ahead of that tool's `ToolRunning`. `Turn.reply` is the same
text, every response's, so `cli chat` and the eval read what `/chat` showed: a model that
answers alongside a tool call and then ends with nothing more has still answered. Thinking is
not forwarded. `turn` runs the same loop unstreamed and
returns the `Turn`: what `cli chat` and the eval use, and the only path open to a chat model
without the streaming grant.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.agent.prompt import SystemPrompt
from art_curator.agent.tools import CuratorTools, ToolResult, query_embedder
from art_curator.llm.client import ChatPurpose, LlmClient, PromptRef
from art_curator.llm.spec import ModelSpec
from art_curator.obs import telemetry
from art_curator.obs.turn_traces import RecordTrace
from art_curator.tenant import Tenant

MAX_TOOL_ROUNDS = 4
# Room for adaptive thinking plus a reply, and under the SDK's limit for a call that is not
# streamed (it refuses a non-streaming request it expects to run past 10 minutes). Streamed calls
# send the same, so both paths make the same request.
MAX_TOKENS = 16000
CAPPED = "Not run: this turn used all its tool calls. Answer with what you have."

RunTool = Callable[[str, dict[str, Any]], Awaitable[ToolResult]]


@dataclass
class Conversation:
    """One conversation, in memory: its opening context and every message as sent."""

    context: str  # frozen at the start: the first part of the first user turn
    messages: list[ModelMessage] = field(default_factory=list)

    def with_user_text(self, text: str, notes: Sequence[str] = ()) -> list[ModelMessage]:
        """The messages plus `text` as the user's next turn, each of `notes` a part before it.
        Nothing earlier changes: a turn cut off after its tool results already ends with a
        `ModelRequest`, and the new parts join it, after its tool results (ADR 0002, Q9: they
        go out as blocks of one user message, in order)."""
        parts = [UserPromptPart(block) for block in (*notes, text)]
        if not self.messages:
            return [ModelRequest(parts=[UserPromptPart(self.context), *parts])]
        last = self.messages[-1]
        if isinstance(last, ModelRequest):
            return [*self.messages[:-1], replace(last, parts=[*last.parts, *parts])]
        return [*self.messages, ModelRequest(parts=parts)]


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict[str, Any]
    is_error: bool


@dataclass(frozen=True)
class Turn:
    # The text of every response of the turn, in order: what `/chat` streamed. Empty when none
    # had any (a refusal, say).
    reply: str
    iteration_count: int  # tool rounds run, at most MAX_TOOL_ROUNDS
    stop_reason: str | None  # of the last response
    trace_id: str | None  # shared by every llm_calls row of the turn
    tool_calls: list[ToolCall]


@dataclass(frozen=True)
class ToolRunning:
    """A tool call is about to run (SSE `status`). Not sent for a call the cap leaves unrun."""

    name: str


@dataclass(frozen=True)
class TextDelta:
    """The next piece of a response's text (SSE `text`)."""

    text: str


@dataclass(frozen=True)
class TurnDone:
    """The turn is over and appended to the conversation (SSE `done`). Always the last event."""

    turn: Turn


TurnEvent = ToolRunning | TextDelta | TurnDone


class Curator:
    def __init__(
        self,
        llm: LlmClient,
        run_tool: RunTool,
        *,
        model: ModelSpec,
        effort: str,
        system: str,
        prompt: PromptRef,
        tool_definitions: Sequence[ToolDefinition],
        record_trace: RecordTrace | None = None,
        purpose: ChatPurpose = "chat",
    ) -> None:
        """`system` and `tool_definitions` are what the model is sent, rendered for the tenant
        (`SystemPrompt.render`, `CuratorTools.definitions`); the definitions must match what
        `run_tool` runs. `prompt` is the version `system` was rendered from, and `purpose` what
        the calls are for: every model call is recorded with both. `record_trace` is given each
        turn's trace id before its first model call."""
        self._llm = llm
        self._run_tool = run_tool
        self._model = model
        self._effort = effort
        self._system = system
        self._prompt = prompt
        self._tool_definitions = tool_definitions
        self._record_trace = record_trace
        self._purpose = purpose

    async def turn(
        self, conversation: Conversation, text: str, *, notes: Sequence[str] = ()
    ) -> Turn:
        """Answer `text`, calling tools as the model asks, and append the exchange to
        `conversation`. If any call fails the exception propagates and nothing is appended."""
        events = [
            event async for event in self.events(conversation, text, notes=notes, stream=False)
        ]
        done = events[-1]
        assert isinstance(done, TurnDone)  # always the last event
        return done.turn

    async def events(
        self,
        conversation: Conversation,
        text: str,
        *,
        notes: Sequence[str] = (),
        stream: bool = True,
    ) -> AsyncIterator[TurnEvent]:
        """`turn`, as events. With `stream`, each model call is streamed and its text yielded
        as it arrives; without, only `ToolRunning` and the final `TurnDone` are. The exchange is
        appended just before `TurnDone`: a turn that fails, or that the reader stops reading,
        leaves the conversation as it was, and its model calls are recorded all the same."""
        messages = conversation.with_user_text(text, notes)
        texts: list[str] = []  # every response's text parts, in order: the reply
        tool_calls: list[ToolCall] = []
        rounds = 0
        with self._llm.tracer.start_as_current_span("chat.turn") as span:
            trace_id, _ = telemetry.span_ids(span)
            if self._record_trace is not None and trace_id is not None:
                await self._record_trace(trace_id)
            while True:
                final = rounds == MAX_TOOL_ROUNDS
                request = {
                    "purpose": self._purpose,
                    "model": self._model,
                    "messages": messages,
                    "system": self._system,
                    "prompt": self._prompt,
                    "tools": self._tool_definitions,
                    "settings": self._settings(final=final),
                }
                if stream:
                    async with self._llm.stream(**request) as response_stream:
                        async for event in response_stream:
                            if delta := _text_delta(event):
                                yield TextDelta(delta)
                        response = response_stream.get()
                else:
                    response = await self._llm.request(**request)
                messages.append(response)
                texts += [part.content for part in response.parts if isinstance(part, TextPart)]
                calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
                if not calls:
                    break
                # Every call is answered, or the next request is refused. A call made despite
                # `tool_choice: none` is answered without running, so the cap holds.
                results = []
                for call in calls:
                    if final:
                        result = ToolResult(CAPPED, True)
                    else:
                        yield ToolRunning(call.tool_name)
                        result = await self._run(call)
                    tool_calls.append(
                        ToolCall(call.tool_name, call.args_as_dict(), result.is_error)
                    )
                    results.append(result.part(call))
                messages.append(ModelRequest(parts=results))
                if final:
                    break
                rounds += 1
                if stop_reason(response) != "tool_use":  # cut off (max_tokens) after the calls
                    break
            span.set_attributes(
                {
                    "art_curator.iteration_count": rounds,
                    "art_curator.stop_reason": stop_reason(response) or "",
                }
            )
        conversation.messages = messages
        turn = Turn("\n\n".join(texts), rounds, stop_reason(response), trace_id, tool_calls)
        yield TurnDone(turn)

    def _settings(self, *, final: bool) -> ModelSettings:
        """Unified settings only: the client turns `thinking` into adaptive thinking at that
        effort on Opus 4.6, and adds the cache breakpoints (ADR 0002, decision 5)."""
        settings: dict[str, Any] = {"thinking": self._effort, "max_tokens": MAX_TOKENS}
        if final:
            settings["tool_choice"] = "none"
        return ModelSettings(**settings)

    async def _run(self, call: ToolCallPart) -> ToolResult:
        with self._llm.tracer.start_as_current_span(f"tool.{call.tool_name}") as span:
            result = await self._run_tool(call.tool_name, call.args_as_dict())
            span.set_attribute("art_curator.tool.is_error", result.is_error)
            return result


def curator_for(
    llm: LlmClient,
    sessions: async_sessionmaker[AsyncSession],
    user_id: int,
    *,
    tenant: Tenant,
    prompt: SystemPrompt,
    model: ModelSpec,
    effort: str,
    embed_model: ModelSpec | None,
    record_trace: RecordTrace | None,
    purpose: ChatPurpose = "chat",
) -> Curator:
    """`tenant`'s curator over its own tools, bound to one user: what `cli chat`, `/chat` and the
    eval run. `prompt` is the version of the system prompt it is given, for every call it makes:
    the API's `PromptStore.current` as the turn starts, or the git copy. With `embed_model`,
    `search_events` takes a `query` ranked by that model's vectors. `record_trace` has no
    default: a caller with a real person passes `trace_recorder`'s, or forgetting them leaves
    their traces in Langfuse (`obs/turn_traces.py`). The eval passes `purpose="eval_chat"`, so
    its turns do not spend the daily chat budget."""
    tools = CuratorTools(sessions, user_id, tenant, query_embedder(llm, embed_model))
    return Curator(
        llm,
        tools,
        model=model,
        effort=effort,
        system=prompt.render(tenant),
        prompt=prompt.ref,
        tool_definitions=tools.definitions,
        record_trace=record_trace,
        purpose=purpose,
    )


def stop_reason(response: ModelResponse) -> str | None:
    """Why the model stopped, in the provider's own words (`tool_use`, `max_tokens`, `end_turn`),
    as the `llm_calls` row records it: not Pydantic AI's normalised `finish_reason`."""
    return (response.provider_details or {}).get("finish_reason")


def _text_delta(event: ModelResponseStreamEvent) -> str:
    """The text `event` adds to the reply, or "" if none. A text part's first piece arrives
    with the part's start, the rest as deltas."""
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
        return event.part.content
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
        return event.delta.content_delta
    return ""
