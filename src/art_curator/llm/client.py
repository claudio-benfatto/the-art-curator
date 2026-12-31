"""The only place a model is called (CLAUDE.md § 2). Every call — success or failure — writes one
`llm_calls` row with tokens, cost and latency before control returns to the caller.

`request` and `stream` are the provider-neutral surface (ADR 0002): callers pass Pydantic AI
messages, tool definitions and unified settings, and name the model as a `ModelSpec`, whose
provider picks the transport. Pydantic AI's model layer builds each provider's request over the
SDK clients this module holds; nothing else in the code base touches it. Its instrumentation is
off (ADR 0002, decision 4): the `llm.{purpose}` span here is the only one.

The methods below them (`create_message`, `stream_message`, `converse_message`) are the older
surface, which callers leave one by one (ADR 0002, steps 3 to 5) before it goes in step 6.

Three transports, all Bedrock. `create_message` picks between the first two by model ID, so
callers name a model and nothing else changes:
- **Mantle** (`anthropic.claude-*`) — the Messages-API endpoint. Blocked for this account today
  (CLAUDE.md, Current state); kept ready for when that lifts.
- **InvokeModel** (`global.` / `us.` / `eu.` … inference profiles) — the runtime endpoint, same
  Messages shape. Chat runs here on Opus 4.6. No top-level automatic caching (§ 6).
- **Converse** (`converse_message`) — the runtime endpoint's model-agnostic shape, for
  discovery, extraction and judge.

Embeddings (`embed`) go through Pydantic AI's `Embedder`, chosen by the spec's provider as
`request` chooses a model. Today's one provider, `bedrock-embed`, is runtime InvokeModel with
each embedding model's own body: Converse does not serve embedding models.

`stream_message` is `create_message` streamed, for `/chat`: the same routing and the same row,
written when the stream ends or breaks, from what it reported by then.

A client given a `RequestPacer` keeps every call under a requests-per-minute quota by waiting
before it, on all four paths alike. Given a `db_history` too, the pacer also counts the calls other
processes made in the last minute, as their `llm_calls` rows show.
"""

import asyncio
import dataclasses
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, Literal, get_args

import boto3
import httpx2
from anthropic import AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle, DefaultAsyncHttpxClient
from anthropic.lib.streaming import AsyncMessageStream
from anthropic.types import Message, TextBlockParam
from botocore.config import Config as BotoConfig
from opentelemetry import trace
from pydantic_ai.direct import model_request, model_request_stream
from pydantic_ai.embeddings import Embedder, EmbeddingResult, EmbeddingSettings
from pydantic_ai.embeddings.bedrock import BedrockEmbeddingModel, BedrockEmbeddingSettings
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.config import get_settings
from art_curator.db.columns import EMBED_DIMENSIONS
from art_curator.db.models import LlmCall
from art_curator.db.session import get_sessionmaker
from art_curator.llm.pricing import Usage, cost_usd, price_for
from art_curator.llm.spec import CHAT_PROVIDERS, ModelSpec, is_profile_model
from art_curator.obs import telemetry

# The curator's turns: a person's, and `eval-curation`'s, which are kept apart so that they do not
# count towards the daily chat budget (`agent/limits.py`). Nothing else treats them differently.
ChatPurpose = Literal["chat", "eval_chat"]
CHAT_PURPOSES: tuple[str, ...] = get_args(ChatPurpose)
Purpose = Literal[ChatPurpose, "discover", "extract", "embed", "judge", "smoke"]
PURPOSES: tuple[str, ...] = get_args(Purpose)

PROVIDER_MANTLE = "bedrock-mantle"
PROVIDER_INVOKE = "bedrock-invoke"
PROVIDER_CONVERSE = "bedrock-converse"

# The Converse client. botocore's own retries would resend a request without a row, and a read
# that timed out has already been generated and billed, so there are none: one attempt, one row.
# The timeout outlasts the longest answer we ask for: 8192-token answers took 25-39 s on
# 2026-10-29, so extraction's 16384-token listings may take ~80 s, past botocore's 60 s default.
RUNTIME_CONFIG = BotoConfig(read_timeout=300, retries={"total_max_attempts": 1, "mode": "standard"})

EPHEMERAL = {"type": "ephemeral"}
# Top-level automatic caching. Mantle only — InvokeModel rejects it (CLAUDE.md § 6).
AUTO_CACHE = EPHEMERAL

Recorder = Callable[[LlmCall], Awaitable[None]]
# How many seconds ago each recorded call to a model started, for the calls that started within
# the last `window` seconds: (model, window) -> ages.
History = Callable[[str, float], Awaitable[list[float]]]

# Every embedding is EMBED_DIMENSIONS long whichever candidate made it: `db.models` sizes the
# pgvector column with it, so one column holds either model's vectors.
# Which side of a search a text is on. Cohere encodes the two differently; Titan has one mode.
EmbedInput = Literal["document", "query"]
# What every embedding request asks for, whatever the provider: vectors the pgvector column holds.
EMBED_SETTINGS = EmbeddingSettings(dimensions=EMBED_DIMENSIONS)
# Bedrock's own on top: Titan's vectors normalised, as they always were, so cosine distance in
# pgvector reads them directly.
BEDROCK_EMBED_SETTINGS = BedrockEmbeddingSettings(**EMBED_SETTINGS, bedrock_titan_normalize=True)


# The settings a caller may not pass to `request` or `stream`. Provider keys would tie the caller
# to one provider (ADR 0002, decision 5), and the cache layout is this module's to set (§ 6).
PROVIDER_SETTING_PREFIXES = ("anthropic_", "bedrock_")
CLIENT_OWNED_SETTINGS = frozenset({"cache"})

# Added to every request to a model reached through the Messages API, the chat path (§ 6): a
# breakpoint on the last block of the last message, moved every turn, and one on the system
# prompt. Never `anthropic_cache`, the top-level breakpoint InvokeModel refuses. They are added
# whatever the purpose, so Smoke sends what chat sends.
MESSAGES_CACHE_SETTINGS: dict[str, Any] = {
    "anthropic_cache_messages": True,
    "anthropic_cache_instructions": True,
}


@dataclass(frozen=True)
class PromptRef:
    """Which version of a named prompt a call was sent, as `llm_calls.prompt` records it:
    `curator-system@12` for one saved in Langfuse, `curator-system@git-1a2b3c4d` for the copy in
    git, by a hash of its text (ADR 0006)."""

    name: str
    version: int | str  # Langfuse numbers its versions; the git copy's is `git-` and the hash

    def __str__(self) -> str:
        return f"{self.name}@{self.version}"


class MissingUsageError(RuntimeError):
    """A response carried no token count, so the call cannot be priced. Recorded as an error
    rather than as a free call."""


def static_prefix(*texts: str) -> list[TextBlockParam]:
    """System prompt blocks, with a cache breakpoint on the last one.

    The API renders tools → system → messages, so this breakpoint covers the tool definitions
    too. Nothing per-request (timestamps, ids) may go in `texts` — it would break the prefix.

    On Opus 4.6 the minimum cacheable prefix is 4096 tokens, well above our ~2.5k static prefix,
    so this breakpoint alone caches nothing there. `cached_tail` is what makes caching work on
    that model; this one starts paying off if chat moves back to a 512-minimum model.
    """
    if not texts:
        raise ValueError("static_prefix needs at least one block")
    blocks: list[TextBlockParam] = [{"type": "text", "text": t} for t in texts]
    blocks[-1]["cache_control"] = dict(EPHEMERAL)
    return blocks


def cached_tail(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy of `messages` with a cache breakpoint on the final content block.

    Caching is a prefix match, so a breakpoint at the end of the conversation caches everything
    before it — tools, system prompt and all earlier turns. This is how the InvokeModel path
    caches without top-level `cache_control`; move it each turn (CLAUDE.md § 6).
    """
    if not messages:
        raise ValueError("cached_tail needs at least one message")
    out = [dict(m) for m in messages]
    last = out[-1]
    content = last["content"]
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content, "cache_control": dict(EPHEMERAL)}]
    else:
        blocks = [dict(b) for b in content]
        blocks[-1]["cache_control"] = dict(EPHEMERAL)
        last["content"] = blocks
    return out


@dataclass
class _ResponseIds:
    """The request id of the response the current call received, kept by `_keep_request_id`."""

    request_id: str | None = None


# Set afresh by each `request` and `stream` call, in its own task's context. It is not reset
# afterwards: a stream's block may be closed from another context, where a reset would fail, and
# the next call sets its own anyway.
_RESPONSE_IDS: ContextVar[_ResponseIds | None] = ContextVar("_RESPONSE_IDS", default=None)


async def _keep_request_id(response: httpx2.Response) -> None:
    if (ids := _RESPONSE_IDS.get()) is not None:
        ids.request_id = _request_id(response.headers)


def _keep_invoke_request_id(parsed: Mapping[str, Any] | None = None, **_: Any) -> None:
    """botocore's `after-call` hook for runtime InvokeModel, which the `bedrock-embed` branch
    calls: Pydantic AI's `EmbeddingResult` carries no AWS request id (Cohere's body `id` at
    most), so it is read from the response metadata here. botocore runs in a worker thread,
    which Pydantic AI starts with a copy of the caller's context: the `_ResponseIds` it finds is
    the caller's own."""
    if (ids := _RESPONSE_IDS.get()) is not None and parsed is not None:
        ids.request_id = parsed.get("ResponseMetadata", {}).get("RequestId")


def http_client(**kwargs: Any) -> httpx2.AsyncClient:
    """The HTTP client for the Messages SDK clients: the SDK's default, with a hook that keeps
    each response's request id for the call that received it. Pydantic AI hands back only the
    message id (`msg_bdrk_…`), and the id AWS support asks for is InvokeModel's
    `x-amzn-requestid` header (ADR 0002, decision 3). `kwargs` go to the SDK's default client."""
    return DefaultAsyncHttpxClient(event_hooks={"response": [_keep_request_id]}, **kwargs)


def _capture_request_id() -> _ResponseIds:
    ids = _ResponseIds()
    _RESPONSE_IDS.set(ids)
    return ids


def db_recorder(sessionmaker: async_sessionmaker[AsyncSession]) -> Recorder:
    """Write each row in its own transaction, so a caller's rollback can't erase spend."""

    async def record(row: LlmCall) -> None:
        async with sessionmaker() as session, session.begin():
            session.add(row)

    return record


# A row is written when its call ends, so a call started `latency_ms` before `created_at`. Both
# times are the database's, so the ages do not depend on this machine's clock.
_RECENT_CALLS = text(
    """
    SELECT extract(epoch FROM now() - started) AS age
    FROM (
        SELECT created_at - latency_ms * interval '1 millisecond' AS started
        FROM llm_calls
        WHERE model = :model AND created_at > now() - make_interval(secs => :window)
    ) AS calls
    WHERE started > now() - make_interval(secs => :window)
    """
)


def db_history(sessionmaker: async_sessionmaker[AsyncSession]) -> History:
    """The calls `llm_calls` holds, failed ones included: Bedrock counts a refused call too."""

    async def history(model: str, window: float) -> list[float]:
        async with sessionmaker() as session:
            result = await session.execute(_RECENT_CALLS, {"model": model, "window": window})
            return [float(age) for age in result.scalars()]

    return history


async def trace_spend(
    session: AsyncSession, trace_id: str | None, purpose: str | None = None
) -> tuple[int, Decimal]:
    """The calls `llm_calls` recorded under one trace, for `purpose` if given, and what they cost:
    what a command that called a model reports at the end. Spend is recorded in its own
    transactions, so a dry run's rollback leaves it."""
    query = select(func.count(), func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
        LlmCall.trace_id == trace_id
    )
    if purpose is not None:
        query = query.where(LlmCall.purpose == purpose)
    calls, cost = (await session.execute(query)).one()
    return calls, cost


class RequestPacer:
    """Keeps the calls to each model under a requests-per-minute quota by waiting instead of
    being refused. Bedrock counts requests per model per minute (Opus 4.6: 5 on this account,
    2026-11-23), and a refused call stops an eval run partway.

    A call that would be one too many in the last WINDOW_SECONDS waits until the oldest of those
    calls leaves the window. Calls to one model take their turns in order; other models are not
    held up.

    Without a `history`, only this process's calls are counted, and a run started straight after
    another is refused: Bedrock still counts the first run's last calls. With one, the first call
    to each model also counts the calls `history` reports from the last WINDOW_SECONDS. Those
    are calls that have ended: one another process has in flight is not seen."""

    # A minute, and a second's margin: our clock and Bedrock's do not start the minute together.
    WINDOW_SECONDS = 61.0

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        history: History | None = None,
    ) -> None:
        if per_minute < 1:
            raise ValueError("a pacer allows at least one call a minute")
        self.per_minute = per_minute
        self.waited_seconds = 0.0  # every wait so far, added up
        self._clock = clock
        self._sleep = sleep
        self._sent: defaultdict[str, deque[float]] = defaultdict(deque)  # model -> call times
        self._turns: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._history = history
        self._asked_history: set[str] = set()  # models whose earlier calls are counted

    async def wait_for_turn(self, model: str) -> None:
        """Return once a call to `model` fits under the quota, and count that call."""
        async with self._turns[model]:
            sent = self._sent[model]
            if self._history is not None and model not in self._asked_history:
                self._asked_history.add(model)
                now = self._clock()
                ages = await self._history(model, self.WINDOW_SECONDS)
                # This is the model's first call here, so `sent` is empty: oldest first, as if
                # this process had made them.
                sent.extend(sorted(now - age for age in ages))
            while True:
                now = self._clock()
                while sent and now - sent[0] >= self.WINDOW_SECONDS:
                    sent.popleft()
                if len(sent) < self.per_minute:
                    break
                delay = self.WINDOW_SECONDS - (now - sent[0])
                await self._sleep(delay)
                self.waited_seconds += delay
            sent.append(self._clock())


@dataclass(frozen=True)
class _Outcome:
    usage: Usage
    request_id: str | None
    stop_reason: str | None
    output: Any  # completion body, for the span (masked per purpose)


@dataclass(frozen=True)
class _Prepared:
    """A `request` or `stream` call, ready to send: what Pydantic AI is given, and the request as
    the span shows it."""

    model: Model
    messages: list[ModelMessage]
    settings: ModelSettings
    parameters: ModelRequestParameters
    span_body: dict[str, Any]


@dataclass
class _Recording:
    """What a call hands back to `_recording`: its outcome once it has one. A stream that breaks
    sets the outcome it had reached before re-raising, so its row still carries those tokens."""

    outcome: _Outcome | None = None


class LlmClient:
    """Wraps the model transports. Each call runs in its own OTel span, whose ids land on the
    `llm_calls` row. Recording failures propagate: a call that can't be recorded is an error,
    not a warning."""

    def __init__(
        self,
        *,
        mantle: AsyncAnthropicBedrockMantle,
        invoke: AsyncAnthropicBedrock,
        runtime: Any,  # boto3 bedrock-runtime client (untyped)
        record: Recorder,
        tracer: trace.Tracer | None = None,
        pacer: RequestPacer | None = None,
    ) -> None:
        self._mantle = mantle
        self._invoke = invoke
        self._runtime = runtime
        self._record = record
        self._tracer = tracer or telemetry.get_tracer()
        # None: calls go out as soon as they are made. A caller that must stay under a quota
        # (`eval-curation`) sets one.
        self.pacer = pacer
        self._models: dict[ModelSpec, Model] = {}
        self._embedders: dict[ModelSpec, Embedder] = {}
        runtime.meta.events.register(
            "after-call.bedrock-runtime.InvokeModel", _keep_invoke_request_id
        )

    async def request(
        self,
        *,
        purpose: Purpose,
        model: ModelSpec,
        messages: Sequence[ModelMessage],
        system: str | None = None,
        tools: Sequence[ToolDefinition] = (),
        settings: ModelSettings | None = None,
        prompt: PromptRef | None = None,
    ) -> ModelResponse:
        """One model call, over the transport `model.provider` names (ADR 0002, decision 1).

        `system` is sent as the instructions of a copy of the last `ModelRequest`, so it is never
        part of the history a caller stores. `settings` take Pydantic AI's unified keys only
        (`max_tokens`, `temperature`, `tool_choice`, `thinking`, ...): the provider's own keys,
        the cache layout's among them, are this method's to add. `prompt` says which version of a
        prompt `system` came from: it is recorded, never sent.
        """
        prepared = self._prepare(purpose, model, messages, system, tools, settings)

        async def call() -> tuple[ModelResponse, _Outcome]:
            ids = _capture_request_id()
            response = await model_request(
                prepared.model,
                prepared.messages,
                model_settings=prepared.settings,
                model_request_parameters=prepared.parameters,
                instrument=False,
            )
            return response, _outcome_from_response(response, ids)

        return await self._recorded(
            model.provider, purpose, model.model_id, prepared.span_body, call, prompt=prompt
        )

    @asynccontextmanager
    async def stream(
        self,
        *,
        purpose: Purpose,
        model: ModelSpec,
        messages: Sequence[ModelMessage],
        system: str | None = None,
        tools: Sequence[ToolDefinition] = (),
        settings: ModelSettings | None = None,
        prompt: PromptRef | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        """`request`, streamed: the same arguments and one `llm_calls` row, written when the
        block exits. On an inference profile it authorizes as
        `bedrock:InvokeModelWithResponseStream`, which only the chat model is granted.

            async with llm.stream(purpose="chat", model=spec, messages=...) as stream:
                async for event in stream:
                    ...
                response = stream.get()

        A block that exits normally reads whatever it left unread, so the row has the final
        usage. One that exits on an exception (a broken stream, or the caller giving up on it: a
        cancelled task, a closed generator) records the usage the stream had reported by then:
        the input and cache tokens of its start, and output tokens only if they arrived. That
        undercounts output, but never records the call as free.
        """
        prepared = self._prepare(purpose, model, messages, system, tools, settings)
        async with self._recording(
            model.provider, purpose, model.model_id, prepared.span_body, prompt=prompt
        ) as recording:
            ids = _capture_request_id()
            async with model_request_stream(
                prepared.model,
                prepared.messages,
                model_settings=prepared.settings,
                model_request_parameters=prepared.parameters,
                instrument=False,
            ) as stream:
                try:
                    yield stream
                    async for _ in stream:  # what the block left unread
                        pass
                except BaseException:
                    recording.outcome = _Outcome(
                        usage=_usage_from(stream.usage),
                        request_id=ids.request_id or stream.provider_response_id,
                        stop_reason=None,
                        output=None,
                    )
                    raise
                recording.outcome = _outcome_from_response(stream.get(), ids)

    def _prepare(
        self,
        purpose: Purpose,
        model: ModelSpec,
        messages: Sequence[ModelMessage],
        system: str | None,
        tools: Sequence[ToolDefinition],
        settings: ModelSettings | None,
    ) -> _Prepared:
        """Check a `request` or `stream` call before anything is spent, and build what is sent."""
        if purpose in CHAT_PURPOSES and model.provider not in CHAT_PROVIDERS:
            raise ValueError(
                f"chat is Claude over the Messages API, so not {model} (CLAUDE.md § 4)"
            )
        settings = settings or {}
        if refused := sorted(
            key
            for key in settings
            if key.startswith(PROVIDER_SETTING_PREFIXES) or key in CLIENT_OWNED_SETTINGS
        ):
            raise ValueError(
                f"{', '.join(refused)}: callers pass unified settings only; the provider's own "
                "keys and the cache layout are llm/client.py's to set (ADR 0002, decision 5)"
            )
        if "max_tokens" not in settings:
            # Pydantic AI would ask for the model's whole output instead, and stream a request
            # that large even through `request`: on an inference profile that needs the
            # streaming grant, which only chat has.
            raise ValueError("set max_tokens: every model call names its own limit")
        sent_settings: dict[str, Any] = dict(settings)
        if model.provider in CHAT_PROVIDERS:
            sent_settings |= MESSAGES_CACHE_SETTINGS
        return _Prepared(
            model=self._model_for(model),
            messages=_with_instructions(messages, system),
            settings=ModelSettings(**sent_settings),
            parameters=ModelRequestParameters(function_tools=list(tools), allow_text_output=True),
            span_body={
                "system": system,
                "messages": list(messages),
                "tools": [tool.name for tool in tools],
                "settings": dict(settings),
            },
        )

    def _model_for(self, spec: ModelSpec) -> Model:
        """Pydantic AI's model for `spec`, built once over the SDK clients this client holds, so
        their timeouts and retries are the ones they had before (ADR 0002, decision 2)."""
        if spec not in self._models:
            match spec.provider:
                case "bedrock-invoke":
                    model: Model = AnthropicModel(
                        spec.model_id, provider=AnthropicProvider(anthropic_client=self._invoke)
                    )
                case "bedrock-mantle":
                    model = AnthropicModel(
                        spec.model_id, provider=AnthropicProvider(anthropic_client=self._mantle)
                    )
                case "bedrock-converse":
                    model = BedrockConverseModel(
                        spec.model_id, provider=BedrockProvider(bedrock_client=self._runtime)
                    )
                case _:
                    raise ValueError(f"{spec} is not a model `request` or `stream` can call")
            self._models[spec] = model
        return self._models[spec]

    async def create_message(self, *, purpose: Purpose, model: str, **params: Any) -> Message:
        """Messages API. Routed by model ID: an inference-profile ID (`global.` …) goes to the
        runtime InvokeModel endpoint, a bare `anthropic.` ID to Mantle. `params` are passed
        through (system, messages, tools, thinking, output_config, max_tokens, ...)."""
        if params.get("stream"):
            raise ValueError("call stream_message to stream; create_message waits for the reply")
        client, provider = self._messages_transport(model, params)

        async def call() -> tuple[Message, _Outcome]:
            # The raw response, for its headers: the SDK's own `_request_id` reads only
            # Anthropic's header, which InvokeModel does not send.
            raw = await client.messages.with_raw_response.create(model=model, **params)
            msg = await raw.parse()
            return msg, _outcome_from_message(msg, request_id=_request_id(raw.headers))

        return await self._recorded(provider, purpose, model, params, call)

    @asynccontextmanager
    async def stream_message(
        self, *, purpose: Purpose, model: str, **params: Any
    ) -> AsyncIterator[AsyncMessageStream]:
        """`create_message`, streamed: the same routing and params, and one `llm_calls` row,
        written when the block exits. On an inference profile it authorizes as
        `bedrock:InvokeModelWithResponseStream`, which only the chat model is granted.

            async with llm.stream_message(purpose="chat", model=..., **params) as stream:
                async for event in stream:
                    ...
                message = await stream.get_final_message()

        A block that exits normally drains whatever it left unread, so the row has the final
        usage. One that exits on an exception — a broken stream, or the caller giving up on it
        (a cancelled task, a closed generator) — records the usage the stream had reported by
        then: the input and cache tokens of `message_start`, and output tokens only if a
        `message_delta` arrived. That undercounts output, but never records the call as free.
        """
        if "stream" in params:
            raise ValueError("stream_message streams already; leave out stream=")
        client, provider = self._messages_transport(model, params)

        async with (
            self._recording(provider, purpose, model, params) as recording,
            client.messages.stream(model=model, **params) as stream,
        ):
            try:
                yield stream
                message = await stream.get_final_message()
            except BaseException:
                recording.outcome = _outcome_so_far(stream)
                raise
            recording.outcome = _outcome_from_message(
                message, request_id=_request_id(stream.response.headers)
            )

    def _messages_transport(
        self, model: str, params: dict[str, Any]
    ) -> tuple[AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle, str]:
        """The Messages client and provider name for `model`, by its ID."""
        if is_profile_model(model):
            if "cache_control" in params:
                # Silent non-caching is the failure mode we'd otherwise debug later: the runtime
                # endpoint rejects top-level cache_control. Use cached_tail() instead (§ 6).
                raise ValueError(
                    f"{model} is served by InvokeModel, which has no top-level cache_control; "
                    "mark the breakpoint with cached_tail()"
                )
            return self._invoke, PROVIDER_INVOKE
        return self._mantle, PROVIDER_MANTLE

    @property
    def tracer(self) -> trace.Tracer:
        """For callers that open a parent span, so their calls share its trace id."""
        return self._tracer

    async def converse_message(
        self, *, purpose: Purpose, model: str, **params: Any
    ) -> dict[str, Any]:
        """Bedrock runtime Converse: any Bedrock model, including Claude via an inference
        profile. `params` use Converse's own field names (messages, system, inferenceConfig,
        toolConfig, ...). Not named `converse` so the architecture grep can tell it apart from
        a direct SDK call."""
        if purpose in CHAT_PURPOSES:
            raise ValueError("chat is Claude-only and goes through create_message (CLAUDE.md § 4)")

        async def call() -> tuple[dict[str, Any], _Outcome]:
            resp = await asyncio.to_thread(self._runtime.converse, modelId=model, **params)
            return resp, _outcome_from_converse(resp)

        return await self._recorded(PROVIDER_CONVERSE, purpose, model, params, call)

    async def embed(
        self, *, purpose: Purpose, model: ModelSpec, text: str, input_type: EmbedInput
    ) -> list[float]:
        """One text, one vector of `EMBED_DIMENSIONS` floats, over the transport
        `model.provider` names. Pydantic AI's `Embedder` builds the embedding model's own
        request, so a model it does not know is refused before anything is sent."""
        embedder = self._embedder_for(model)

        async def call() -> tuple[list[float], _Outcome]:
            ids = _capture_request_id()
            if input_type == "document":
                result = await embedder.embed_documents(text)
            else:
                result = await embedder.embed_query(text)
            [vector] = result.embeddings
            return list(vector), _outcome_from_embedding(result, ids)

        span_body = {"text": text, "input_type": input_type}
        return await self._recorded(model.provider, purpose, model.model_id, span_body, call)

    def _embedder_for(self, spec: ModelSpec) -> Embedder:
        """Pydantic AI's embedder for `spec`, built once over the boto3 client this client
        holds, with its instrumentation off: the `llm.embed` span is the only one (ADR 0002,
        decision 4)."""
        if spec not in self._embedders:
            match spec.provider:
                case "bedrock-embed":
                    model = BedrockEmbeddingModel(
                        spec.model_id,
                        provider=BedrockProvider(bedrock_client=self._runtime),
                        settings=BEDROCK_EMBED_SETTINGS,
                    )
                case _:
                    raise ValueError(f"{spec} is not a model `embed` can call")
            self._embedders[spec] = Embedder(model, settings=EMBED_SETTINGS, instrument=False)
        return self._embedders[spec]

    async def _recorded[T](
        self,
        provider: str,
        purpose: Purpose,
        model: str,
        request: dict[str, Any],
        call: Callable[[], Awaitable[tuple[T, _Outcome]]],
        *,
        prompt: PromptRef | None = None,
    ) -> T:
        async with self._recording(provider, purpose, model, request, prompt=prompt) as recording:
            result, recording.outcome = await call()
        return result

    @asynccontextmanager
    async def _recording(
        self,
        provider: str,
        purpose: Purpose,
        model: str,
        request: dict[str, Any],
        *,
        prompt: PromptRef | None = None,
    ) -> AsyncIterator[_Recording]:
        """One span and one `llm_calls` row around the call made inside the block, which sets
        `outcome` when it has one. The row is written however the block exits: an exception,
        cancellation included, is recorded as `error_type` with whatever outcome was set."""
        if purpose not in PURPOSES:
            raise ValueError(f"unknown purpose {purpose!r}")
        price_for(model)  # unpriced model: fail before spending anything
        if self.pacer is not None:
            # Before the span and the clock start: a wait for the quota is not the call's latency.
            await self.pacer.wait_for_turn(model)

        # The span records and re-raises exceptions itself (status ERROR).
        with self._tracer.start_as_current_span(
            f"llm.{purpose}", kind=trace.SpanKind.CLIENT
        ) as span:
            span.set_attributes(
                telemetry.request_attributes(provider=provider, model=model, purpose=purpose)
            )
            if prompt is not None:
                span.set_attributes(telemetry.prompt_attributes(prompt.name, prompt.version))
            trace_id, span_id = telemetry.span_ids(span)
            row = LlmCall(
                trace_id=trace_id,
                span_id=span_id,
                provider=provider,
                model=model,
                purpose=purpose,
                prompt=str(prompt) if prompt is not None else None,
                input_tokens=0,
                output_tokens=0,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
                cost_usd=Decimal(0),
            )

            recording = _Recording()
            start = time.perf_counter()
            try:
                yield recording
            except BaseException as exc:  # a stream the caller abandoned is a row too
                row.latency_ms = _elapsed_ms(start)
                row.error_type = type(exc).__name__
                if recording.outcome is not None:
                    _set_usage(row, recording.outcome)
                row.request_id = row.request_id or _request_id_from_error(exc)
                await self._record(row)
                raise
            row.latency_ms = _elapsed_ms(start)

            outcome = recording.outcome
            if outcome is None:
                raise RuntimeError("a recorded call finished without an outcome")
            _set_usage(row, outcome)

            span.set_attributes(
                telemetry.usage_attributes(
                    input_tokens=row.input_tokens,
                    output_tokens=row.output_tokens,
                    cache_creation_input_tokens=row.cache_creation_input_tokens,
                    cache_read_input_tokens=row.cache_read_input_tokens,
                    cost_usd=row.cost_usd,
                    stop_reason=row.stop_reason,
                )
            )
            span.set_attributes(
                telemetry.body_attributes(purpose, input=request, output=outcome.output)
            )
            await self._record(row)


def _set_usage(row: LlmCall, outcome: _Outcome) -> None:
    usage = outcome.usage
    row.request_id = outcome.request_id
    row.input_tokens = usage.input_tokens
    row.output_tokens = usage.output_tokens
    row.cache_creation_input_tokens = usage.cache_write_tokens
    row.cache_read_input_tokens = usage.cache_read_tokens
    row.cost_usd = cost_usd(row.model, usage)
    row.stop_reason = outcome.stop_reason


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _with_instructions(messages: Sequence[ModelMessage], system: str | None) -> list[ModelMessage]:
    """A copy of `messages` whose last `ModelRequest` carries `system` as its instructions, which
    Pydantic AI sends as the system prompt. The caller's history is left as it was."""
    out = list(messages)
    if system is None:
        return out
    for index in range(len(out) - 1, -1, -1):
        if isinstance(message := out[index], ModelRequest):
            out[index] = dataclasses.replace(message, instructions=system)
            return out
    raise ValueError("a system prompt needs a ModelRequest to go with")


def _usage_from(usage: RequestUsage) -> Usage:
    """Pydantic AI counts cache reads and writes inside `input_tokens`; `Usage`, like the
    `llm_calls` row and the APIs, outside them (ADR 0002, decision 3)."""
    written = usage.cache_write_tokens
    return Usage(
        input_tokens=usage.input_tokens - usage.cache_read_tokens - written,
        output_tokens=usage.output_tokens,
        cache_write_5m_tokens=written - usage.cache_write_1h_tokens,
        cache_write_1h_tokens=usage.cache_write_1h_tokens,
        cache_read_tokens=usage.cache_read_tokens,
    )


def _outcome_from_response(response: ModelResponse, ids: _ResponseIds) -> _Outcome:
    """The row's values from a response. The stop reason is the provider's own (`tool_use`,
    `max_tokens`), not Pydantic AI's normalised `finish_reason`. The request id is AWS's: the
    header the hook kept on the Messages paths, the response metadata's on Converse, which
    Pydantic AI hands back as `provider_response_id`.

    Pydantic AI reads the counts through genai-prices' provider data, and when it cannot (a
    provider that data does not know, or an extraction that fails) it returns every count at 0,
    with at most a warning. Every real call has input tokens, so no tokens at all means the count
    was lost: an error row, never a free call."""
    usage = response.usage
    if usage.unmeasured_requests or not (usage.input_tokens or usage.output_tokens):
        raise MissingUsageError(f"{response.model_name} answered without a token count")
    details = response.provider_details or {}
    return _Outcome(
        usage=_usage_from(response.usage),
        request_id=ids.request_id or response.provider_response_id,
        stop_reason=details.get("finish_reason"),
        output=response.parts,
    )


def _request_id(headers: Mapping[str, str]) -> str | None:
    """The request id a Messages endpoint sent: Mantle in Anthropic's `request-id` header, the
    runtime InvokeModel endpoint in AWS's `x-amzn-requestid` (the one to quote to AWS)."""
    return headers.get("request-id") or headers.get("x-amzn-requestid")


def _outcome_from_message(msg: Message, *, request_id: str | None) -> _Outcome:
    """`request_id` comes from the response headers: a message carries none of its own when it
    came from InvokeModel, and none at all when it was assembled from a stream."""
    u = msg.usage
    written = u.cache_creation_input_tokens or 0
    if u.cache_creation is not None:
        write_5m = u.cache_creation.ephemeral_5m_input_tokens
        write_1h = u.cache_creation.ephemeral_1h_input_tokens
    else:  # no TTL breakdown: every write used the default 5-minute TTL
        write_5m, write_1h = written, 0
    return _Outcome(
        usage=Usage(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_write_5m_tokens=write_5m,
            cache_write_1h_tokens=write_1h,
            cache_read_tokens=u.cache_read_input_tokens or 0,
        ),
        request_id=request_id,
        stop_reason=msg.stop_reason,
        output=msg.content,
    )


def _outcome_so_far(stream: AsyncMessageStream) -> _Outcome | None:
    """The outcome a stream had reached when it broke: its message as accumulated so far, or
    None if not even `message_start` arrived (nothing to read the usage from)."""
    try:
        snapshot = stream.current_message_snapshot
    except AssertionError:  # the SDK asserts a snapshot exists; before message_start none does
        return None
    return _outcome_from_message(snapshot, request_id=_request_id(stream.response.headers))


def _outcome_from_converse(resp: dict[str, Any]) -> _Outcome:
    # Converse's inputTokens excludes cache reads/writes; writes carry no TTL split (5m default).
    u = resp.get("usage", {})
    return _Outcome(
        usage=Usage(
            input_tokens=u.get("inputTokens", 0),
            output_tokens=u.get("outputTokens", 0),
            cache_write_5m_tokens=u.get("cacheWriteInputTokens", 0),
            cache_read_tokens=u.get("cacheReadInputTokens", 0),
        ),
        request_id=resp.get("ResponseMetadata", {}).get("RequestId"),
        stop_reason=resp.get("stopReason"),
        output=resp.get("output"),
    )


def _outcome_from_embedding(result: EmbeddingResult, ids: _ResponseIds) -> _Outcome:
    """The input tokens are Pydantic AI's `EmbeddingResult.usage`, which each provider's model
    fills in its own way: on Bedrock from the `x-amzn-bedrock-input-token-count` header, the count
    Bedrock bills. A count it cannot find comes back as 0. Every real embedding has tokens, so on
    any provider 0 means the count was lost: an error row, never a free call."""
    if not result.usage.input_tokens:
        raise MissingUsageError(f"{result.model_name} answered without a token count")
    [vector] = result.embeddings
    return _Outcome(
        usage=Usage(input_tokens=result.usage.input_tokens),
        request_id=ids.request_id,
        stop_reason=None,
        output={"dimensions": len(vector)},  # the span gets the vector's length, not the vector
    )


def _request_id_from_error(exc: BaseException) -> str | None:
    # Pydantic AI's ModelHTTPError carries the response headers when the SDK had them (the
    # Messages paths); otherwise the SDK's own error is its cause. anthropic.APIStatusError
    # carries the HTTP response; botocore ClientError a dict with ResponseMetadata.
    if isinstance(exc, ModelHTTPError) and exc.headers and (found := _request_id(exc.headers)):
        return found
    response = getattr(exc, "response", None)
    if isinstance(response, httpx2.Response):
        return _request_id(response.headers)
    if isinstance(response, dict):
        return response.get("ResponseMetadata", {}).get("RequestId")
    if isinstance(exc, ModelAPIError) and exc.__cause__ is not None:
        return _request_id_from_error(exc.__cause__)
    return None


def messages_clients(aws_region: str) -> tuple[AsyncAnthropicBedrockMantle, AsyncAnthropicBedrock]:
    """The two Messages clients, with the SDK's own spans off.

    Our `llm.<purpose>` span already carries each call's usage, and its bodies only for the
    purposes allowed out (§ 1). The SDK's span would count every call twice in Langfuse, and
    `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content` in the environment would put any
    purpose's messages in it. `open_telemetry=False` turns off the span and that variable both.
    """
    mantle = AsyncAnthropicBedrockMantle(
        aws_region=aws_region, http_client=http_client(), open_telemetry=False
    )
    invoke = AsyncAnthropicBedrock(
        aws_region=aws_region, http_client=http_client(), open_telemetry=False
    )
    return mantle, invoke


@lru_cache
def get_llm_client() -> LlmClient:
    settings = get_settings()
    telemetry.setup_telemetry()
    mantle, invoke = messages_clients(settings.aws_region)
    return LlmClient(
        mantle=mantle,
        invoke=invoke,
        runtime=boto3.client(
            "bedrock-runtime", region_name=settings.aws_region, config=RUNTIME_CONFIG
        ),
        record=db_recorder(get_sessionmaker()),
    )
