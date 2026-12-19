"""`llm/client.py`: one `llm_calls` row per call, with the right tokens and cost (CLAUDE.md § 2)."""

import asyncio
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pydantic_ai.usage
import pytest
from anthropic import APIStatusError, BadRequestError, PermissionDeniedError
from anthropic.types import Message
from pydantic import BaseModel
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from art_curator.db.models import LLM_PURPOSES
from art_curator.llm.client import (
    AUTO_CACHE,
    EMBED_DIMENSIONS,
    PROVIDER_CONVERSE,
    PROVIDER_INVOKE,
    PROVIDER_MANTLE,
    PURPOSES,
    MissingUsageError,
    RequestPacer,
    cached_tail,
    db_history,
    db_recorder,
    is_profile_model,
    messages_clients,
    static_prefix,
)
from art_curator.llm.pricing import UnknownModelError
from art_curator.llm.spec import ModelSpec
from art_curator.llm.tools import flat_schema, forced_tool, with_failed_result
from tests.db import run_sql
from tests.llm_stub import StubLlm

OPUS = "anthropic.claude-opus-5"  # Mantle ID
CHAT = "global.anthropic.claude-opus-4-6-v1"  # inference profile → InvokeModel
HAIKU = "anthropic.claude-haiku-4-5"
MESSAGES = [{"role": "user", "content": "hi"}]


def test_purposes_match_the_schema_check():
    assert set(PURPOSES) == set(LLM_PURPOSES)


def test_message_writes_one_row_with_cost():
    stub = StubLlm()
    stub.reply(
        input_tokens=400,
        output_tokens=600,
        cache_read_input_tokens=2500,
        request_id="req_1",
    )
    msg = asyncio.run(
        stub.client.create_message(purpose="chat", model=OPUS, max_tokens=64, messages=MESSAGES)
    )

    assert msg.content[0].text == "ok"
    [row] = stub.calls
    assert (row.provider, row.model, row.purpose) == (PROVIDER_MANTLE, OPUS, "chat")
    assert (row.input_tokens, row.output_tokens, row.cache_read_input_tokens) == (400, 600, 2500)
    assert row.cost_usd == Decimal("0.018250")  # see test_pricing
    assert row.request_id == "req_1"
    assert row.stop_reason == "end_turn"
    assert row.error_type is None
    assert row.latency_ms >= 0


def test_cache_writes_are_priced_by_ttl():
    stub = StubLlm()
    stub.reply(
        cache_creation_input_tokens=3000,
        cache_creation={"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 1000},
    )
    asyncio.run(
        stub.client.create_message(purpose="chat", model=OPUS, max_tokens=64, messages=MESSAGES)
    )

    [row] = stub.calls
    assert row.cache_creation_input_tokens == 3000
    # 2000 × 6.25 + 1000 × 10 = 22 500 µ$
    assert row.cost_usd == Decimal("0.022500")


def test_failed_call_is_recorded_and_reraised():
    stub = StubLlm()
    stub.fail(400, request_id="req_bad")
    with pytest.raises(BadRequestError):
        asyncio.run(
            stub.client.create_message(
                purpose="extract", model=HAIKU, max_tokens=64, messages=MESSAGES
            )
        )

    [row] = stub.calls
    assert row.error_type == "BadRequestError"
    assert row.request_id == "req_bad"
    assert row.cost_usd == Decimal(0)
    assert row.input_tokens == 0


def test_unpriced_model_fails_before_calling():
    stub = StubLlm()
    with pytest.raises(UnknownModelError):
        asyncio.run(
            stub.client.create_message(
                purpose="chat", model="anthropic.claude-unpriced", max_tokens=64, messages=MESSAGES
            )
        )
    assert stub.requests == []
    assert stub.calls == []


def test_create_message_refuses_to_stream():
    # A stream is recorded only by stream_message, which reads it to the end.
    stub = StubLlm()
    with pytest.raises(ValueError, match="stream_message"):
        asyncio.run(
            stub.client.create_message(
                purpose="chat", model=OPUS, max_tokens=64, messages=MESSAGES, stream=True
            )
        )
    assert stub.requests == [] and stub.calls == []


def test_cache_layout_reaches_the_wire():
    stub = StubLlm()
    stub.reply()
    asyncio.run(
        stub.client.create_message(
            purpose="chat",
            model=OPUS,
            max_tokens=64,
            system=static_prefix("persona", "rules"),
            cache_control=AUTO_CACHE,
            messages=MESSAGES,
        )
    )

    [body] = stub.requests
    assert body["cache_control"] == {"type": "ephemeral"}
    first, last = body["system"]
    assert "cache_control" not in first
    assert last["cache_control"] == {"type": "ephemeral"}


def test_static_prefix_needs_a_block():
    with pytest.raises(ValueError):
        static_prefix()


# --- Transport routing (CLAUDE.md § 4) -----------------------------------------------------------


def test_profile_ids_route_to_invoke_and_bare_ids_to_mantle():
    assert is_profile_model(CHAT) and is_profile_model("eu.anthropic.claude-opus-4-6-v1")
    assert not is_profile_model(OPUS) and not is_profile_model("anthropic.claude-haiku-4-5")


def test_chat_model_goes_through_invoke():
    stub = StubLlm()
    stub.reply(input_tokens=10, output_tokens=5, model=CHAT, request_id="aws-req-invoke")
    asyncio.run(
        stub.client.create_message(purpose="chat", model=CHAT, max_tokens=64, messages=MESSAGES)
    )

    [row] = stub.calls
    assert row.provider == PROVIDER_INVOKE
    # Sent as x-amzn-requestid (the stub does as InvokeModel does), which the SDK does not read.
    assert row.request_id == "aws-req-invoke"
    assert row.cost_usd == Decimal("0.000175")  # Opus pricing: 10 × 5 + 5 × 25


def test_invoke_rejects_top_level_cache_control():
    # It would be accepted-and-ignored or rejected upstream; either way, silently uncached.
    stub = StubLlm()
    with pytest.raises(ValueError, match="cached_tail"):
        asyncio.run(
            stub.client.create_message(
                purpose="chat",
                model=CHAT,
                max_tokens=64,
                messages=MESSAGES,
                cache_control=AUTO_CACHE,
            )
        )
    assert stub.requests == [] and stub.calls == []


# --- Streaming (PLAN.md § 8, PR 33) --------------------------------------------------------------

USAGE = {
    "input_tokens": 120,
    "output_tokens": 45,
    "cache_read_input_tokens": 4000,
    "cache_creation_input_tokens": 900,
}
REPLY = "Three shows near Poblenou this weekend."


def stream(stub: StubLlm, model: str, **params: Any) -> tuple[list[Any], Message]:
    """Read one stream to the end: its events and its final message."""
    params = {"max_tokens": 64, "messages": MESSAGES, **params}

    async def main() -> tuple[list[Any], Message]:
        async with stub.client.stream_message(purpose="chat", model=model, **params) as s:
            events = [event async for event in s]
            return events, await s.get_final_message()

    return asyncio.run(main())


@pytest.mark.parametrize(
    ("model", "provider", "path"),
    [
        (CHAT, PROVIDER_INVOKE, f"/model/{CHAT}/invoke-with-response-stream"),
        (OPUS, PROVIDER_MANTLE, "/v1/messages"),
    ],
)
def test_a_stream_is_one_row_costed_as_the_same_call_unstreamed(model, provider, path):
    streamed = StubLlm()
    streamed.stream_reply(REPLY, model=model, request_id="req_s", **USAGE)
    events, message = stream(streamed, model)

    unstreamed = StubLlm()
    unstreamed.reply(REPLY, model=model, **USAGE)
    asyncio.run(
        unstreamed.client.create_message(
            purpose="chat", model=model, max_tokens=64, messages=MESSAGES
        )
    )

    deltas = [e.delta.text for e in events if e.type == "content_block_delta"]
    assert len(deltas) > 1 and "".join(deltas) == message.content[0].text == REPLY
    assert streamed.paths[0].endswith(path)
    [row], [same] = streamed.calls, unstreamed.calls
    assert (row.provider, row.request_id, row.stop_reason) == (provider, "req_s", "end_turn")
    tokens = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    assert [getattr(row, t) for t in tokens] == [getattr(same, t) for t in tokens]
    assert row.cost_usd == same.cost_usd > 0
    assert row.error_type is None


def test_a_streamed_request_is_the_unstreamed_one():
    # InvokeModel takes `stream` out of the body and into the URL: the bodies are byte-identical,
    # so a streamed turn reads the cache an unstreamed one wrote.
    streamed, unstreamed = StubLlm(), StubLlm()
    streamed.stream_reply(model=CHAT)
    unstreamed.reply(model=CHAT)
    stream(streamed, CHAT, messages=cached_tail(MESSAGES))
    asyncio.run(
        unstreamed.client.create_message(
            purpose="chat", model=CHAT, max_tokens=64, messages=cached_tail(MESSAGES)
        )
    )
    assert streamed.requests == unstreamed.requests


def test_a_streamed_message_comes_back_whole():
    blocks = [
        {"type": "thinking", "thinking": "Weighing it.", "signature": "sig-1"},
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "t1", "name": "search_events", "input": {"near": "Gràcia"}},
    ]
    stub = StubLlm()
    stub.stream_reply(content=blocks, stop_reason="tool_use", model=CHAT)
    _, message = stream(stub, CHAT)

    assert [b.to_dict(exclude_none=True) for b in message.content] == blocks
    assert message.stop_reason == "tool_use"


@pytest.mark.parametrize("model", [CHAT, OPUS])
def test_a_broken_stream_is_a_row_with_the_tokens_it_reported(model):
    stub = StubLlm()
    stub.stream_reply(REPLY, model=model, break_after=4, **USAGE)  # start, block start, 2 words
    with pytest.raises(APIStatusError):
        stream(stub, model)

    [row] = stub.calls
    assert row.error_type is not None
    # message_start's input and cache tokens are billed; the output count never arrived.
    assert (row.input_tokens, row.cache_read_input_tokens, row.output_tokens) == (120, 4000, 0)
    assert row.cost_usd > 0


def test_a_stream_refused_before_it_starts_is_a_row():
    stub = StubLlm()
    stub.fail(403, request_id="req_denied")
    with pytest.raises(PermissionDeniedError):
        stream(stub, CHAT)

    [row] = stub.calls
    assert (row.error_type, row.request_id, row.cost_usd) == (
        "PermissionDeniedError",
        "req_denied",
        Decimal(0),
    )


def test_a_stream_the_caller_abandons_is_a_row():
    # What a client disconnecting mid-reply does to /chat: the generator reading the stream is
    # closed at the event it was waiting on.
    stub = StubLlm()
    stub.stream_reply(REPLY, model=CHAT, **USAGE)

    async def words() -> AsyncIterator[str]:
        async with stub.client.stream_message(
            purpose="chat", model=CHAT, max_tokens=64, messages=MESSAGES
        ) as s:
            async for event in s:
                if event.type == "content_block_delta":
                    yield event.delta.text

    async def main() -> str:
        reader = words()
        first = await anext(reader)
        await reader.aclose()
        return first

    assert asyncio.run(main()) == "Three "
    [row] = stub.calls
    assert row.error_type == "GeneratorExit"
    assert row.input_tokens == 120


def test_a_stream_left_unread_is_read_to_the_end_for_its_row():
    stub = StubLlm()
    stub.stream_reply(REPLY, model=CHAT, **USAGE)

    async def main() -> None:
        async with stub.client.stream_message(
            purpose="chat", model=CHAT, max_tokens=64, messages=MESSAGES
        ):
            pass

    asyncio.run(main())
    [row] = stub.calls
    assert (row.error_type, row.output_tokens, row.stop_reason) == (None, 45, "end_turn")


def test_stream_message_refuses_a_stream_flag_and_unpriced_models():
    stub = StubLlm()
    with pytest.raises(ValueError, match="stream"):
        stream(stub, CHAT, stream=True)
    with pytest.raises(UnknownModelError):
        stream(stub, "global.anthropic.claude-unpriced")
    assert stub.requests == [] and stub.calls == []


# --- Cache breakpoints (CLAUDE.md § 6) -----------------------------------------------------------


def test_cached_tail_marks_the_last_block_only():
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
    ]
    out = cached_tail(messages)

    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out[-1]["content"][0]
    assert out[0] == {"role": "user", "content": "first"}  # input untouched
    assert messages[-1]["content"][-1] == {"type": "text", "text": "b"}


def test_cached_tail_wraps_a_string_message():
    out = cached_tail([{"role": "user", "content": "hi"}])
    assert out[0]["content"] == [
        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
    ]


def test_cached_tail_needs_a_message():
    with pytest.raises(ValueError):
        cached_tail([])


def test_cached_tail_reaches_the_wire():
    stub = StubLlm()
    stub.reply(model=CHAT)
    asyncio.run(
        stub.client.create_message(
            purpose="chat",
            model=CHAT,
            max_tokens=64,
            system=static_prefix("persona"),
            messages=cached_tail(MESSAGES),
        )
    )

    [body] = stub.requests
    assert "cache_control" not in body
    assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_converse_writes_one_row():
    stub = StubLlm()
    stub.converse_stub.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 3300,
                "outputTokens": 600,
                "totalTokens": 3900,
                "cacheReadInputTokens": 0,
                "cacheWriteInputTokens": 0,
            },
            "metrics": {"latencyMs": 10},
            "ResponseMetadata": {"RequestId": "aws-req-1"},
        },
    )
    resp = asyncio.run(
        stub.client.converse_message(
            purpose="judge",
            model=HAIKU,
            messages=[{"role": "user", "content": [{"text": "hi"}]}],
        )
    )

    assert resp["stopReason"] == "end_turn"
    [row] = stub.calls
    assert (row.provider, row.purpose, row.request_id) == (PROVIDER_CONVERSE, "judge", "aws-req-1")
    assert (row.input_tokens, row.output_tokens) == (3300, 600)
    assert row.cost_usd == Decimal("0.006300")


def test_converse_refuses_chat():
    stub = StubLlm()
    with pytest.raises(ValueError, match="Claude-only"):
        asyncio.run(stub.client.converse_message(purpose="chat", model=HAIKU, messages=[]))
    assert stub.calls == []


TITAN = ModelSpec("bedrock-embed", "amazon.titan-embed-text-v2:0")
COHERE = ModelSpec("bedrock-embed", "cohere.embed-v4:0")
VECTOR = [0.5] * EMBED_DIMENSIONS


def embed(stub: StubLlm, model: ModelSpec, text: str = "x", input_type: Any = "query") -> Any:
    return asyncio.run(
        stub.client.embed(purpose="embed", model=model, text=text, input_type=input_type)
    )


def test_titan_embedding_writes_one_row():
    stub = StubLlm()
    stub.embed_reply({"embedding": VECTOR, "inputTextTokenCount": 7}, input_tokens=7)
    vector = embed(stub, TITAN, "a show", "document")

    assert vector == VECTOR
    assert stub.embed_requests == [
        {"inputText": "a show", "dimensions": EMBED_DIMENSIONS, "normalize": True}
    ]
    [row] = stub.calls
    assert (row.provider, row.model, row.purpose) == ("bedrock-embed", TITAN.model_id, "embed")
    assert (row.input_tokens, row.output_tokens, row.request_id) == (7, 0, "aws-embed-stub")
    assert row.stop_reason is None
    assert row.cost_usd == Decimal("0.000000")  # 7 × $0.026004 / 1M rounds to nothing


@pytest.mark.parametrize(
    "embeddings",
    [[VECTOR], {"float": [VECTOR]}],
    ids=["list", "by-type"],
)
def test_cohere_embedding_reads_either_response_shape(embeddings):
    stub = StubLlm()
    stub.embed_reply({"id": "e1", "embeddings": embeddings}, input_tokens=50_000)
    vector = embed(stub, COHERE, "sculpture", "query")

    assert vector == VECTOR
    assert stub.embed_requests == [
        {
            "texts": ["sculpture"],
            "input_type": "search_query",
            "output_dimension": EMBED_DIMENSIONS,
            "truncate": "NONE",
        }
    ]
    [row] = stub.calls
    assert row.input_tokens == 50_000
    assert row.cost_usd == Decimal("0.006000")  # 50k × $0.12 / 1M
    # AWS's request id, which support asks for, and not Cohere's own `id` in the body.
    assert row.request_id == "aws-embed-stub"


def test_cohere_documents_are_embedded_as_documents():
    stub = StubLlm()
    stub.embed_reply({"embeddings": [VECTOR]}, input_tokens=3)
    embed(stub, COHERE, input_type="document")
    assert stub.embed_requests[0]["input_type"] == "search_document"


# What the hand-written path (`_embed_request`, removed in ADR 0002 step 4) sent, at 43dfa8e.
# Deleted in step 6 with the other equivalence tests.
OLD_TITAN_BODY = {"inputText": "x", "dimensions": EMBED_DIMENSIONS, "normalize": True}
OLD_COHERE_BODY = {
    "texts": ["x"],
    "input_type": "search_query",
    "embedding_types": ["float"],
    "output_dimension": EMBED_DIMENSIONS,
}


def test_titan_body_is_the_old_paths():
    stub = StubLlm()
    stub.embed_reply({"embedding": VECTOR}, input_tokens=1)
    embed(stub, TITAN)
    assert stub.embed_requests == [OLD_TITAN_BODY]


def test_cohere_body_differs_from_the_old_path_in_two_fields():
    """Pydantic AI sends `truncate: NONE` and leaves out `embedding_types`. Neither changes a
    vector: float is Cohere's default embedding type (the vector comes back as a plain list,
    which the client reads), and NONE only refuses a text past Cohere v4's 128k-token input,
    which a summary never reaches."""
    stub = StubLlm()
    stub.embed_reply({"embeddings": [VECTOR]}, input_tokens=1)
    embed(stub, COHERE)
    [sent] = stub.embed_requests
    added = {k: v for k, v in sent.items() if k not in OLD_COHERE_BODY}
    dropped = {k: v for k, v in OLD_COHERE_BODY.items() if k not in sent}
    assert added == {"truncate": "NONE"}
    assert dropped == {"embedding_types": ["float"]}
    assert {k: v for k, v in sent.items() if k in OLD_COHERE_BODY} == {
        k: v for k, v in OLD_COHERE_BODY.items() if k in sent
    }


def test_embedding_goes_through_our_boto3_client_and_is_built_once():
    stub = StubLlm()
    stub.embed_reply({"embedding": VECTOR}, input_tokens=1)
    stub.embed_reply({"embedding": VECTOR}, input_tokens=1)
    embed(stub, TITAN)
    embed(stub, TITAN)
    assert len(stub.embed_requests) == 2  # both reached the Stubber on the client's runtime
    assert list(stub.client._embedders) == [TITAN]


def test_titan_count_in_the_body_alone_is_an_error_row():
    """Pydantic AI reads Bedrock's header only, the count Bedrock bills: Titan's own
    `inputTextTokenCount`, which the old path fell back on, is no longer read."""
    stub = StubLlm()
    stub.embed_reply({"embedding": VECTOR, "inputTextTokenCount": 9})
    with pytest.raises(MissingUsageError):
        embed(stub, TITAN)
    [row] = stub.calls
    assert (row.error_type, row.input_tokens) == ("MissingUsageError", 0)


def test_embedding_without_a_token_count_is_an_error_row():
    """A call that cannot be priced is recorded as failed, never as free."""
    stub = StubLlm()
    stub.embed_reply({"embeddings": [VECTOR]})
    with pytest.raises(MissingUsageError):
        embed(stub, COHERE)
    [row] = stub.calls
    assert (row.error_type, row.input_tokens) == ("MissingUsageError", 0)


def test_refused_embedding_is_an_error_row_with_the_request_id():
    stub = StubLlm()
    stub.converse_stub.add_client_error(
        "invoke_model",
        service_error_code="AccessDeniedException",
        service_message="not available for this account",
        http_status_code=403,
        response_meta={
            "RequestId": "aws-denied",
            "HTTPHeaders": {"x-amzn-requestid": "aws-denied"},
        },
    )
    with pytest.raises(ModelHTTPError) as raised:
        embed(stub, COHERE)
    assert isinstance(raised.value, ModelAPIError)  # what the callers catch
    [row] = stub.calls
    assert (row.provider, row.error_type, row.request_id) == (
        "bedrock-embed",
        type(raised.value).__name__,
        "aws-denied",
    )
    assert row.cost_usd == 0


def test_embedding_span_is_ours_alone():
    """Pydantic AI's embedding instrumentation is off: `llm.embed` is the only span."""
    stub = StubLlm()
    stub.embed_reply({"embeddings": [VECTOR]}, input_tokens=2)
    embed(stub, COHERE)
    [span] = stub.spans
    assert span.name == "llm.embed"
    assert span.attributes["art_curator.provider"] == "bedrock-embed"
    assert span.attributes["gen_ai.system"] == "aws.bedrock"


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (ModelSpec("bedrock-invoke", CHAT), "not a model `embed` can call"),
        (ModelSpec("bedrock-embed", CHAT), "Unsupported Bedrock embedding model"),
    ],
)
def test_unknown_embedding_model_fails_before_calling(model, match):
    stub = StubLlm()
    with pytest.raises((ValueError, UserError), match=match):
        embed(stub, model)
    assert stub.calls == []
    assert stub.embed_requests == []


def test_db_recorder_writes_the_row(migrated_db):
    async def run() -> None:
        engine = create_async_engine(migrated_db)
        try:
            stub = StubLlm(record=db_recorder(async_sessionmaker(engine)))
            stub.reply(input_tokens=10, output_tokens=5, request_id="req_db")
            await stub.client.create_message(
                purpose="smoke", model=OPUS, max_tokens=8, messages=MESSAGES
            )
        finally:
            await engine.dispose()

    asyncio.run(run())
    [rows] = run_sql(
        migrated_db,
        "SELECT purpose, input_tokens, output_tokens, cost_usd FROM llm_calls "
        "WHERE request_id = 'req_db'",
    )
    # 10 × 5 + 5 × 25 = 175 µ$
    assert rows == [("smoke", 10, 5, Decimal("0.000175"))]


# --- pacing --------------------------------------------------------------------------------------


class FakeTime:
    """A clock that only moves when the pacer sleeps, so a test waits for nothing."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_a_call_one_over_the_quota_waits_for_the_oldest_to_leave_the_minute():
    time = FakeTime()
    pacer = RequestPacer(2, clock=time.clock, sleep=time.sleep)

    async def calls() -> None:
        await pacer.wait_for_turn(CHAT)  # at 0
        time.now = 10.0
        await pacer.wait_for_turn(CHAT)  # at 10: two in the window
        await pacer.wait_for_turn(CHAT)  # one too many: waits until the first is a window old

    asyncio.run(calls())

    # The first call went out 10 s before, so the third waits out the rest of its window.
    assert time.slept == [RequestPacer.WINDOW_SECONDS - 10.0]
    assert time.now == RequestPacer.WINDOW_SECONDS
    assert pacer.waited_seconds == RequestPacer.WINDOW_SECONDS - 10.0


def test_each_model_has_its_own_count():
    time = FakeTime()
    pacer = RequestPacer(1, clock=time.clock, sleep=time.sleep)

    async def calls() -> None:
        await pacer.wait_for_turn(CHAT)
        await pacer.wait_for_turn(HAIKU)  # another model's quota: no wait

    asyncio.run(calls())

    assert time.slept == [] and pacer.waited_seconds == 0


def test_a_pacer_counts_the_calls_another_process_made_in_the_last_minute():
    time = FakeTime()
    asked: list[str] = []

    async def history(model: str, window: float) -> list[float]:
        asked.append(model)
        assert window == RequestPacer.WINDOW_SECONDS
        return [50.0, 20.0] if model == CHAT else []  # seconds ago

    pacer = RequestPacer(2, clock=time.clock, sleep=time.sleep, history=history)

    async def calls() -> None:
        await pacer.wait_for_turn(CHAT)  # two in the window already: waits for the older one
        await pacer.wait_for_turn(HAIKU)  # nothing recorded for it: no wait
        await pacer.wait_for_turn(HAIKU)

    asyncio.run(calls())

    # The call made 50 s before leaves the window 11 s from now.
    assert time.slept == [RequestPacer.WINDOW_SECONDS - 50.0]
    assert asked == [CHAT, HAIKU]  # once a model: after that, this process keeps the count


def test_db_history_reports_the_calls_that_started_in_the_window(migrated_db):
    model = "test.pacer-history"  # no other test records calls to it
    run_sql(
        migrated_db,
        "INSERT INTO llm_calls (created_at, provider, model, purpose, cost_usd, latency_ms) VALUES "
        # ended 10 s ago after 10 s: started 20 s ago
        f"(now() - interval '10 seconds', 'p', '{model}', 'chat', 0, 10000), "
        # ended 30 s ago after 40 s, refused: started 70 s ago, outside the window
        f"(now() - interval '30 seconds', 'p', '{model}', 'chat', 0, 40000), "
        # started 90 s ago
        f"(now() - interval '89 seconds', 'p', '{model}', 'chat', 0, 1000), "
        # another model's call
        "(now() - interval '5 seconds', 'p', 'test.another-model', 'chat', 0, 1000)",
    )

    async def run() -> list[float]:
        engine = create_async_engine(migrated_db)
        try:
            return await db_history(async_sessionmaker(engine))(model, 61.0)
        finally:
            await engine.dispose()

    [age] = asyncio.run(run())
    assert 20.0 <= age < 25.0


def test_a_pacer_allows_at_least_one_call_a_minute():
    with pytest.raises(ValueError, match="at least one"):
        RequestPacer(0)


def test_a_paced_client_waits_before_the_call_and_records_every_call():
    time = FakeTime()
    stub = StubLlm()
    stub.client.pacer = RequestPacer(2, clock=time.clock, sleep=time.sleep)
    for _ in range(3):
        stub.reply()

    async def three() -> None:
        for _ in range(3):
            await stub.client.create_message(
                purpose="chat", model=CHAT, max_tokens=64, messages=MESSAGES
            )

    asyncio.run(three())

    assert len(stub.calls) == 3  # waited, never refused
    assert time.slept == [RequestPacer.WINDOW_SECONDS]
    # The wait is before the clock starts: no row carries a minute of latency.
    assert all(row.latency_ms < 1000 * RequestPacer.WINDOW_SECONDS for row in stub.calls)


# --- request and stream, on Pydantic AI's model layer (ADR 0002, step 2) -------------------------

INVOKE = ModelSpec("bedrock-invoke", CHAT)
MANTLE = ModelSpec("bedrock-mantle", OPUS)
CONVERSE = ModelSpec("bedrock-converse", "global.anthropic.claude-haiku-4-5-20251001-v1:0")
HISTORY = [ModelRequest(parts=[UserPromptPart("hi")])]
LIMIT: ModelSettings = {"max_tokens": 64}


def request(stub: StubLlm, model: ModelSpec = INVOKE, **kwargs: Any) -> ModelResponse:
    kwargs = {"purpose": "chat", "messages": HISTORY, "settings": LIMIT, **kwargs}
    return asyncio.run(stub.client.request(model=model, **kwargs))


def stream_request(stub: StubLlm, model: ModelSpec = INVOKE) -> tuple[list[Any], ModelResponse]:
    """Read one `stream` to the end: its events and its response."""

    async def main() -> tuple[list[Any], ModelResponse]:
        async with stub.client.stream(
            purpose="chat", model=model, messages=HISTORY, settings=LIMIT
        ) as s:
            events = [event async for event in s]
            return events, s.get()

    return asyncio.run(main())


def converse_reply(stub: StubLlm, **usage: int) -> None:
    stub.converse_stub.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0, **usage},
            "metrics": {"latencyMs": 10},
            "ResponseMetadata": {"RequestId": "aws-req-converse"},
        },
    )


@pytest.mark.parametrize(
    ("model", "request_id"),
    [
        # InvokeModel's id is AWS's header, which the SDK does not read: the client's hook does.
        (INVOKE, "req_messages"),
        (MANTLE, "req_messages"),
        (CONVERSE, "aws-req-converse"),
    ],
    ids=["invoke", "mantle", "converse"],
)
def test_a_request_is_one_row_under_its_spec(model, request_id):
    stub = StubLlm()
    if model is CONVERSE:
        converse_reply(stub, inputTokens=3300, outputTokens=600, totalTokens=3900)
    else:
        stub.reply("ok", model=model.model_id, request_id=request_id, output_tokens=5)
    response = request(stub, model, purpose="judge" if model is CONVERSE else "chat")

    assert response.parts == [TextPart("ok")]
    [row] = stub.calls
    # The prefix is the provider; the ID pricing.yaml and IAM key on is stored bare.
    assert (row.provider, row.model) == (model.provider, model.model_id)
    assert (row.request_id, row.stop_reason, row.error_type) == (request_id, "end_turn", None)
    if model is CONVERSE:
        assert row.cost_usd == Decimal("0.006300")  # as converse_message records it


def test_cache_tokens_are_not_counted_twice():
    """Pydantic AI counts cache reads and writes inside its input tokens; the row does not."""
    stub = StubLlm()
    stub.reply(
        model=CHAT,
        input_tokens=300,
        cache_read_input_tokens=600,
        cache_creation_input_tokens=100,
        output_tokens=10,
    )
    response = request(stub)

    assert response.usage.input_tokens == 1000
    [row] = stub.calls
    assert (row.input_tokens, row.cache_read_input_tokens, row.cache_creation_input_tokens) == (
        300,
        600,
        100,
    )
    # Opus 4.6: 300 × 5 + 600 × 0.5 + 100 × 6.25 + 10 × 25 = 2675 µ$
    assert row.cost_usd == Decimal("0.002675")


def test_converse_cache_tokens_are_not_counted_twice():
    stub = StubLlm()
    converse_reply(stub, inputTokens=30, cacheReadInputTokens=5, cacheWriteInputTokens=3)
    request(stub, CONVERSE, purpose="extract")

    [row] = stub.calls
    assert (row.input_tokens, row.cache_read_input_tokens, row.cache_creation_input_tokens) == (
        30,
        5,
        3,
    )


def test_one_hour_cache_writes_are_priced_as_one_hour():
    stub = StubLlm()
    stub.reply(
        model=CHAT,
        cache_creation_input_tokens=3000,
        cache_creation={"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 1000},
    )
    request(stub)

    [row] = stub.calls
    assert row.cache_creation_input_tokens == 3000
    assert row.cost_usd == Decimal("0.022500")  # as test_cache_writes_are_priced_by_ttl


def test_a_refused_request_is_a_row_with_the_request_id_from_its_headers():
    stub = StubLlm()
    stub.fail(403, request_id="req_denied")
    with pytest.raises(ModelHTTPError) as raised:
        request(stub)

    [row] = stub.calls
    assert row.error_type == type(raised.value).__name__
    assert (row.request_id, row.input_tokens, row.cost_usd) == ("req_denied", 0, Decimal(0))


def test_a_refused_converse_request_is_a_row_with_the_aws_request_id():
    stub = StubLlm()
    stub.converse_stub.add_client_error(
        "converse",
        service_error_code="AccessDeniedException",
        service_message="not available for this account",
        http_status_code=403,
        response_meta={"RequestId": "aws-denied"},
    )
    with pytest.raises(ModelHTTPError):
        request(stub, CONVERSE, purpose="extract")

    [row] = stub.calls
    assert (row.request_id, row.cost_usd) == ("aws-denied", Decimal(0))


def test_a_response_without_a_token_count_is_an_error_row():
    """A call that cannot be priced is recorded as failed, never as free."""
    stub = StubLlm()

    def unmeasured(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("x")], usage=RequestUsage(unmeasured_requests=1))

    stub.client._models[INVOKE] = FunctionModel(unmeasured)
    with pytest.raises(MissingUsageError):
        request(stub)
    [row] = stub.calls
    assert (row.error_type, row.input_tokens) == ("MissingUsageError", 0)


class _NoProviderData:
    """genai-prices' data with no entry for any provider: what Pydantic AI reads counts through."""

    def find_provider(self, *args: Any, **kwargs: Any) -> Any:
        raise LookupError("no such provider")


@pytest.mark.parametrize("call", ["invoke", "stream", "converse"])
def test_counts_pydantic_ai_could_not_read_are_an_error_row(monkeypatch, call):
    """When genai-prices cannot read the counts, Pydantic AI returns them all at 0, without an
    error: the client records that as a lost count, never as a free call."""
    monkeypatch.setattr(pydantic_ai.usage, "get_snapshot", _NoProviderData)
    stub = StubLlm()
    with pytest.raises(MissingUsageError):
        if call == "converse":
            converse_reply(stub, inputTokens=30, outputTokens=5)
            request(stub, CONVERSE, purpose="extract")
        elif call == "stream":
            stub.stream_reply(model=CHAT, input_tokens=100, output_tokens=5)
            stream_request(stub)
        else:
            stub.reply(model=CHAT, input_tokens=100, output_tokens=5)
            request(stub)
    [row] = stub.calls
    assert (row.error_type, row.cost_usd) == ("MissingUsageError", Decimal(0))


@pytest.mark.parametrize("model", [INVOKE, MANTLE], ids=["invoke", "mantle"])
def test_a_stream_is_one_row_costed_as_the_same_request(model):
    streamed = StubLlm()
    streamed.stream_reply(REPLY, model=model.model_id, request_id="req_s", **USAGE)
    events, response = stream_request(streamed, model)

    unstreamed = StubLlm()
    unstreamed.reply(REPLY, model=model.model_id, **USAGE)
    request(unstreamed, model)

    deltas = [e.delta.content_delta for e in events if isinstance(e, PartDeltaEvent)]
    starts = [e.part.content for e in events if isinstance(e, PartStartEvent)]
    assert len(deltas) > 1 and "".join(starts + deltas) == REPLY
    assert response.parts == [TextPart(REPLY)]
    [row], [same] = streamed.calls, unstreamed.calls
    assert (row.provider, row.request_id, row.stop_reason) == (model.provider, "req_s", "end_turn")
    tokens = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    assert [getattr(row, t) for t in tokens] == [getattr(same, t) for t in tokens]
    assert row.cost_usd == same.cost_usd > 0
    if model is INVOKE:
        # The bodies are byte-identical (InvokeModel moves `stream` into the URL), so either path
        # reads the cache the other wrote.
        assert streamed.requests == unstreamed.requests


def test_stream_broken_partway_is_a_row_with_the_tokens_it_reported():
    stub = StubLlm()
    stub.stream_reply(REPLY, model=CHAT, request_id="req_broken", break_after=4, **USAGE)
    with pytest.raises(ModelAPIError):
        stream_request(stub)

    [row] = stub.calls
    assert row.error_type is not None
    # The start's input and cache tokens are billed; the output count never arrived.
    assert (row.input_tokens, row.cache_read_input_tokens, row.output_tokens) == (120, 4000, 0)
    assert row.request_id == "req_broken"
    assert row.cost_usd > 0


def test_stream_refused_before_it_starts_is_a_row():
    stub = StubLlm()
    stub.fail(403, request_id="req_denied")
    with pytest.raises(ModelHTTPError):
        stream_request(stub)

    [row] = stub.calls
    assert (row.request_id, row.cost_usd) == ("req_denied", Decimal(0))
    assert row.error_type is not None


def test_stream_the_caller_abandons_is_a_row():
    # What a client disconnecting mid-reply does to /chat.
    stub = StubLlm()
    stub.stream_reply(REPLY, model=CHAT, **USAGE)

    async def words() -> AsyncIterator[str]:
        async with stub.client.stream(
            purpose="chat", model=INVOKE, messages=HISTORY, settings=LIMIT
        ) as s:
            async for event in s:
                if isinstance(event, PartDeltaEvent):
                    yield event.delta.content_delta

    async def main() -> str:
        reader = words()
        first = await anext(reader)
        await reader.aclose()
        return first

    # "Three " came in the part's start event, before the first delta.
    assert asyncio.run(main()) == "shows "
    [row] = stub.calls
    assert row.error_type == "GeneratorExit"
    assert row.input_tokens == 120


def test_stream_left_unread_is_read_to_the_end_for_its_row():
    stub = StubLlm()
    stub.stream_reply(REPLY, model=CHAT, **USAGE)

    async def main() -> None:
        async with stub.client.stream(
            purpose="chat", model=INVOKE, messages=HISTORY, settings=LIMIT
        ):
            pass

    asyncio.run(main())
    [row] = stub.calls
    assert (row.error_type, row.output_tokens, row.stop_reason) == (None, 45, "end_turn")


@pytest.mark.parametrize(
    ("model", "settings", "match"),
    [
        (ModelSpec("bedrock-invoke", "global.anthropic.claude-unpriced"), LIMIT, "unpriced"),
        (CONVERSE, LIMIT, "Claude over the Messages API"),
        (ModelSpec("bedrock-embed", "cohere.embed-v4:0"), LIMIT, "Claude over the Messages API"),
        (INVOKE, {"max_tokens": 8, "anthropic_cache": True}, "anthropic_cache"),
        (INVOKE, {"max_tokens": 8, "bedrock_cache_messages": True}, "bedrock_cache_messages"),
        (INVOKE, {"max_tokens": 8, "cache": True}, "cache"),
        (INVOKE, {}, "max_tokens"),
    ],
    ids=[
        "unpriced",
        "chat-on-converse",
        "chat-on-embed",
        "anthropic-key",
        "bedrock-key",
        "cache",
        "no-limit",
    ],
)
def test_a_call_the_client_refuses_spends_nothing(model, settings, match):
    for call in (request, stream_request):
        stub = StubLlm()
        with pytest.raises((ValueError, UnknownModelError), match=match):
            if call is request:
                request(stub, model, settings=settings)
            else:
                asyncio.run(_open_stream(stub, model, settings))
        assert stub.requests == [] and stub.converse_requests == [] and stub.calls == []


async def _open_stream(stub: StubLlm, model: ModelSpec, settings: ModelSettings) -> None:
    async with stub.client.stream(purpose="chat", model=model, messages=HISTORY, settings=settings):
        pass


def test_an_embedding_model_cannot_be_requested():
    stub = StubLlm()
    with pytest.raises(ValueError, match="not a model"):
        request(stub, ModelSpec("bedrock-embed", "cohere.embed-v4:0"), purpose="smoke")
    assert stub.calls == []


def test_the_chat_request_carries_the_cache_layout_and_chats_settings():
    """§ 5 and § 6 on the wire: adaptive thinking at the asked effort, a breakpoint on the system
    prompt and on the last block of the last message only, none at the top level, and the
    system prompt sent without entering the caller's history."""
    history = [
        ModelRequest(parts=[UserPromptPart("first")]),
        ModelResponse(parts=[TextPart("reply")]),
        ModelRequest(parts=[UserPromptPart("context"), UserPromptPart("second")]),
    ]
    tool = ToolDefinition(
        name="search_events",
        description="Search.",
        parameters_json_schema={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    stub = StubLlm()
    stub.reply(model=CHAT, input_tokens=10)
    request(
        stub,
        messages=history,
        system="persona",
        tools=[tool],
        settings={"max_tokens": 64, "thinking": "medium", "tool_choice": "none"},
    )

    [body] = stub.requests
    assert "cache_control" not in body
    assert body["thinking"]["type"] == "adaptive" and "budget_tokens" not in body["thinking"]
    assert body["output_config"] == {"effort": "medium"}
    assert body["system"] == [
        {"type": "text", "text": "persona", "cache_control": {"type": "ephemeral", "ttl": "5m"}}
    ]
    marked = [
        (m, b)
        for m, message in enumerate(body["messages"])
        for b, block in enumerate(message["content"])
        if "cache_control" in block
    ]
    last = len(body["messages"]) - 1
    assert marked == [(last, len(body["messages"][last]["content"]) - 1)]
    # The capped final call keeps its tools, so the prefix it shares with the turn is unchanged.
    assert body["tool_choice"] == {"type": "none"}
    assert [t["name"] for t in body["tools"]] == ["search_events"]
    assert all(m.instructions is None for m in history if isinstance(m, ModelRequest))
    assert stub.paths == [f"/model/{CHAT}/invoke"]  # Messages, not a beta path


def test_a_converse_request_carries_no_cache_settings():
    stub = StubLlm()
    converse_reply(stub, inputTokens=10)
    request(stub, CONVERSE, purpose="extract", system="rules", settings={"max_tokens": 8})

    [sent] = stub.converse_requests
    assert sent["system"] == [{"text": "rules"}]
    assert sent["inferenceConfig"] == {"maxTokens": 8}
    assert all("cachePoint" not in block for m in sent["messages"] for block in m["content"])


# --- the forced tool on the wire (ADR 0002, Q3 and Q8) --------------------------------------------


# A schema with what pydantic writes into one: titles, and a nested model behind a `$ref`. No
# docstring: it would become the schema's description.
class Answer(BaseModel):
    when: "Day"
    title: str  # a property named `title` is a property, not a keyword


class Day(BaseModel):
    day: int


FORCED = forced_tool("record", "Record the answer.", Answer)
TOOL_ANSWER = ModelResponse(parts=[ToolCallPart("record", {"title": 1}, tool_call_id="use_1")])
RETRY = with_failed_result(HISTORY, TOOL_ANSWER, "when: Field required")


def test_a_forced_tool_on_converse_is_sent_without_strict_or_titles():
    """Q3: the schema reaches Converse with every `title` keyword dropped by Pydantic AI's Bedrock
    profile (`EXTRACT_VERSION` 4 says so), and with no `strict`. The tool is forced as `any`: it
    is the only one sent."""
    stub = StubLlm()
    converse_reply(stub, inputTokens=10)
    request(stub, CONVERSE, purpose="extract", tools=[FORCED.definition],
            settings={**LIMIT, **FORCED.settings})  # fmt: skip

    [sent] = stub.converse_requests
    [tool] = sent["toolConfig"]["tools"]
    assert tool == {
        "toolSpec": {
            "name": "record",
            "description": "Record the answer.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "when": {
                            "type": "object",
                            "properties": {"day": {"type": "integer"}},
                            "required": ["day"],
                        },
                        "title": {"type": "string"},
                    },
                    "required": ["when", "title"],
                }
            },
        }
    }
    assert sent["toolConfig"]["toolChoice"] == {"any": {}}
    assert "title" in flat_schema(Answer)  # what was dropped on the way


def test_a_failed_tool_result_is_an_error_result_carrying_our_text_alone():
    """Q8: `with_failed_result` answers the call with a `ToolReturnPart` whose outcome is
    `retried`. Converse gets a `toolResult` with `status: error`, and the Messages API a
    `tool_result` with `is_error: true`, each with our text and nothing added around it."""
    stub = StubLlm()
    converse_reply(stub, inputTokens=10)
    stub.reply(model=CHAT, input_tokens=10)
    for model in (CONVERSE, INVOKE):
        request(stub, model, purpose="judge", messages=RETRY, tools=[FORCED.definition],
                settings={**LIMIT, **FORCED.settings})  # fmt: skip

    [converse] = stub.converse_requests
    assert converse["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "use_1", "name": "record", "input": {"title": 1}}}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "use_1",
                        "content": [{"text": "when: Field required"}],
                        "status": "error",
                    }
                }
            ],
        },
    ]
    [messages] = stub.requests
    [result] = messages["messages"][2]["content"]
    assert result["is_error"] is True
    assert result["content"] == [{"type": "text", "text": "when: Field required"}]


def test_each_request_is_one_span_of_ours():
    """Pydantic AI's instrumentation is off: its spans would carry venue text (§ 1)."""
    stub = StubLlm()
    stub.reply(model=CHAT, input_tokens=10)
    stub.stream_reply(model=CHAT, input_tokens=10)
    request(stub, purpose="smoke")
    stream_request(stub)

    assert [s.name for s in stub.spans] == ["llm.smoke", "llm.chat"]
    assert {s.attributes["gen_ai.system"] for s in stub.spans} == {"aws.bedrock"}
    assert {s.attributes["art_curator.provider"] for s in stub.spans} == {"bedrock-invoke"}
    # Chat and Smoke carry their bodies; Pydantic AI's parts serialise.
    assert '"hi"' in stub.spans[0].attributes["langfuse.observation.input"]


def test_the_sdk_adds_no_spans_of_its_own_even_when_the_environment_asks(monkeypatch):
    # Ours (`llm.<purpose>`) already carry the usage and, for chat only, the bodies (§ 1). The
    # SDK's would count each call twice in Langfuse, and this variable would put any purpose's
    # messages in them.
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")

    for client in messages_clients("eu-west-1"):
        assert client.open_telemetry["traces"]["enabled"] is False
