"""OpenTelemetry setup and the span attributes `llm/client.py` puts on every model call.

Spans always exist once `setup_telemetry()` has run, so every `llm_calls` row carries a trace
and span id. Export to Langfuse (OTLP/HTTP) is optional and off by default; `LANGFUSE` picks the
local Compose instance or Langfuse Cloud. Without it, spans still correlate rows within a request.

Bodies (prompt and completion text) go on spans only for purposes in `BODY_PURPOSES`. Discovery
and extraction prompts contain venue-page text, and judge prompts check summaries against it —
third-party prose that must not reach a persistent store (CLAUDE.md § 1). Langfuse is one, so
those are masked.

A chat turn's spans carry its Langfuse session and user (`trace_attributes`), every one of them:
Langfuse v4 filters observations, not traces. `obs/turn_traces.py` deletes a forgotten user's.

FastAPI's request spans carry the URL path, and ours name the person (`/users/<id>/...`),
so `HideUrlPath` blanks it: a client's id for someone never leaves the database.
"""

import base64
import dataclasses
import json
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from decimal import Decimal
from functools import lru_cache
from typing import Any

import httpx2
from opentelemetry import context, trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Span as SdkSpan
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span
from pydantic_core import to_jsonable_python

from art_curator.config import (
    LOCAL_LANGFUSE_PUBLIC_KEY,
    LOCAL_LANGFUSE_SECRET_KEY,
    Settings,
    get_settings,
)

TRACER_NAME = "art_curator"
SERVICE_NAME = "art-curator"

# Allowlist, not denylist: a new purpose stays masked until someone decides otherwise.
BODY_PURPOSES = frozenset({"chat", "eval_chat", "smoke"})
BODY_KEYS = ("langfuse.observation.input", "langfuse.observation.output")

# OpenTelemetry's `gen_ai.system` for each provider a model spec names (`llm/spec.py`). A provider
# missing here is reported under its own name.
GEN_AI_SYSTEMS = {
    "bedrock-invoke": "aws.bedrock",
    "bedrock-mantle": "aws.bedrock",
    "bedrock-converse": "aws.bedrock",
    "bedrock-embed": "aws.bedrock",
}


@dataclasses.dataclass(frozen=True)
class LangfuseTarget:
    """Where spans go: a Langfuse instance and the project keys it takes."""

    host: str
    public_key: str
    secret_key: str = dataclasses.field(repr=False)


def langfuse_target(settings: Settings) -> LangfuseTarget | None:
    """The instance `LANGFUSE` names, or None when it is off. Local always takes the keys the
    Compose service seeds, so switching between local and cloud changes `LANGFUSE` alone."""
    match settings.langfuse:
        case "off":
            return None
        case "local":
            return LangfuseTarget(
                settings.langfuse_local_base_url,
                LOCAL_LANGFUSE_PUBLIC_KEY,
                LOCAL_LANGFUSE_SECRET_KEY,
            )
        case "cloud":
            # Settings refuses cloud without both keys, so neither is None here.
            assert settings.langfuse_public_key is not None
            assert settings.langfuse_secret_key is not None
            return LangfuseTarget(
                settings.langfuse_base_url,
                settings.langfuse_public_key,
                settings.langfuse_secret_key.get_secret_value(),
            )


def langfuse_client(target: LangfuseTarget, *, timeout: float = 30.0) -> httpx2.AsyncClient:
    """A client of `target`'s public API, as its project: what deletes traces and reads and saves
    prompts."""
    return httpx2.AsyncClient(
        base_url=target.host, auth=(target.public_key, target.secret_key), timeout=timeout
    )


def langfuse_exporter(target: LangfuseTarget) -> OTLPSpanExporter:
    creds = f"{target.public_key}:{target.secret_key}"
    return OTLPSpanExporter(
        endpoint=f"{target.host.rstrip('/')}/api/public/otel/v1/traces",
        headers={
            "Authorization": f"Basic {base64.b64encode(creds.encode()).decode()}",
            "x-langfuse-ingestion-version": "4",
        },
    )


# A key of our own in the OTel context, not Baggage: the propagators send Baggage with every
# outgoing request, so the session and user would reach the model provider in its headers.
_TRACE_ATTRIBUTES = context.create_key("art_curator.trace_attributes")


@contextmanager
def trace_attributes(*, session_id: str, user_id: str | None = None) -> Iterator[None]:
    """Langfuse's session (and user) on every span started inside, by `TraceAttributes`."""
    attributes = {"langfuse.session.id": session_id}
    if user_id is not None:
        attributes["langfuse.user.id"] = user_id
    token = context.attach(context.set_value(_TRACE_ATTRIBUTES, attributes))
    try:
        yield
    finally:
        context.detach(token)


def conversation_attributes(conversation_id: int, user_id: int) -> AbstractContextManager[None]:
    """A stored conversation as a Langfuse session, under our own user id: the client's (a
    Telegram user id) never leaves the database."""
    return trace_attributes(session_id=f"conversation-{conversation_id}", user_id=f"user-{user_id}")


class TraceAttributes(SpanProcessor):
    """Copies what `trace_attributes` set onto each span as it starts."""

    def on_start(self, span: SdkSpan, parent_context: context.Context | None = None) -> None:
        attributes = context.get_value(_TRACE_ATTRIBUTES, parent_context)
        if isinstance(attributes, dict):
            span.set_attributes(attributes)


class HideUrlPath(SpanProcessor):
    """Blanks the path FastAPI puts on a request's span, which has the client's id for the user in
    it. The span's name and `http.route` still give the route, as a template."""

    def on_start(self, span: SdkSpan, parent_context: context.Context | None = None) -> None:
        if span.attributes and "url.path" in span.attributes:
            span.set_attribute("url.path", "hidden")


@lru_cache
def setup_telemetry() -> TracerProvider:
    """Install the global tracer provider, once per process."""
    settings = get_settings()
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(TraceAttributes())
    provider.add_span_processor(HideUrlPath())
    if (target := langfuse_target(settings)) is not None:
        provider.add_span_processor(BatchSpanProcessor(langfuse_exporter(target)))
    trace.set_tracer_provider(provider)
    return provider


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def span_ids(span: Span) -> tuple[str | None, str | None]:
    """Hex trace and span id, as stored in `llm_calls`; None for a non-recording span."""
    ctx = span.get_span_context()
    if not ctx.is_valid:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def request_attributes(*, provider: str, model: str, purpose: str) -> dict[str, Any]:
    return {
        "art_curator.purpose": purpose,
        "art_curator.provider": provider,
        "gen_ai.system": GEN_AI_SYSTEMS.get(provider, provider),
        "gen_ai.request.model": model,
        "langfuse.observation.type": "generation",
        "langfuse.observation.model.name": model,
    }


def prompt_attributes(name: str, version: int | str) -> dict[str, Any]:
    """The prompt version a call was sent. Langfuse links a generation to the version it holds of
    that name and number, so its own attributes are left out for the git copy, whose version is a
    hash and not a number: Langfuse has no such version to link to (ADR 0006)."""
    attrs: dict[str, Any] = {"art_curator.prompt": f"{name}@{version}"}
    if isinstance(version, int):
        attrs["langfuse.observation.prompt.name"] = name
        attrs["langfuse.observation.prompt.version"] = version
    return attrs


def usage_attributes(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation_input_tokens: int,
    cache_read_input_tokens: int,
    cost_usd: Decimal,
    stop_reason: str | None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.usage.input_tokens": input_tokens,
        "gen_ai.usage.output_tokens": output_tokens,
        "langfuse.observation.usage_details": json.dumps(
            {
                "input": input_tokens,
                "output": output_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
            }
        ),
        # Our cost, from pricing.yaml — Langfuse doesn't know Bedrock model ids.
        "langfuse.observation.cost_details": json.dumps({"total": float(cost_usd)}),
    }
    if stop_reason is not None:
        attrs["art_curator.stop_reason"] = stop_reason
    return attrs


def body_attributes(purpose: str, *, input: Any, output: Any) -> dict[str, str]:
    """Prompt/completion as span attributes — empty unless `purpose` may carry bodies."""
    if purpose not in BODY_PURPOSES:
        return {}
    return {BODY_KEYS[0]: _to_json(input), BODY_KEYS[1]: _to_json(output)}


def _to_json(value: Any) -> str:
    return json.dumps(value, default=_json_default, ensure_ascii=False)


def _json_default(value: Any) -> Any:
    # Pydantic AI's messages and parts are dataclasses (`request` and `stream` bodies).
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable_python(value)
    # SDK content blocks (pydantic) appear in histories that echo `response.content` back.
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value)
