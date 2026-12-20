"""Spans around model calls: ids on the row, usage on the span, bodies masked by purpose."""

import asyncio
import json

import httpx2
import pytest
from anthropic import BadRequestError
from fastapi import FastAPI
from opentelemetry import propagate
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import ValidationError

from art_curator.config import Settings
from art_curator.obs.telemetry import (
    BODY_KEYS,
    BODY_PURPOSES,
    HideUrlPath,
    LangfuseTarget,
    langfuse_exporter,
    langfuse_target,
    setup_telemetry,
    trace_attributes,
)
from tests.llm_stub import StubLlm

OPUS = "anthropic.claude-opus-5"
HAIKU = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
SECRET_PAGE_TEXT = "Verbatim third-party venue prose that must never be exported."


def _chat(stub: StubLlm, purpose: str = "chat", content: str = "hi") -> None:
    asyncio.run(
        stub.client.create_message(
            purpose=purpose,
            model=OPUS,
            max_tokens=64,
            messages=[{"role": "user", "content": content}],
        )
    )


def _converse(stub: StubLlm, purpose: str, text: str) -> None:
    stub.converse_stub.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "summary"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
            "metrics": {"latencyMs": 1},
        },
    )
    asyncio.run(
        stub.client.converse_message(
            purpose=purpose, model=HAIKU, messages=[{"role": "user", "content": [{"text": text}]}]
        )
    )


def test_row_carries_the_span_ids():
    stub = StubLlm()
    stub.reply(input_tokens=10, output_tokens=5)
    _chat(stub)

    [row] = stub.calls
    [span] = stub.spans
    assert row.trace_id == format(span.context.trace_id, "032x")
    assert row.span_id == format(span.context.span_id, "016x")
    assert len(row.trace_id) == 32 and len(row.span_id) == 16


def test_calls_in_one_trace_share_the_trace_id():
    stub = StubLlm()
    tracer = stub.client._tracer
    stub.reply()
    stub.reply()
    with tracer.start_as_current_span("request"):
        _chat(stub)
        _chat(stub)

    first, second = stub.calls
    assert first.trace_id == second.trace_id
    assert first.span_id != second.span_id


def test_span_carries_usage_and_our_cost():
    stub = StubLlm()
    stub.reply(input_tokens=400, output_tokens=600, cache_read_input_tokens=2500)
    _chat(stub)

    attrs = next(iter(stub.spans)).attributes
    assert attrs["art_curator.purpose"] == "chat"
    assert attrs["gen_ai.request.model"] == OPUS
    assert attrs["gen_ai.usage.input_tokens"] == 400
    assert attrs["langfuse.observation.type"] == "generation"
    assert json.loads(attrs["langfuse.observation.cost_details"]) == {"total": 0.01825}
    usage = json.loads(attrs["langfuse.observation.usage_details"])
    assert usage["cache_read_input_tokens"] == 2500


def test_failed_call_has_ids_and_an_error_span():
    stub = StubLlm()
    stub.fail(400)
    with pytest.raises(BadRequestError):
        _chat(stub)

    [row] = stub.calls
    [span] = stub.spans
    assert row.span_id == format(span.context.span_id, "016x")
    assert span.status.status_code is StatusCode.ERROR


# --- Masking (CLAUDE.md § 1) ---------------------------------------------------------------------


def test_chat_bodies_are_exported():
    stub = StubLlm()
    stub.reply("a reply")
    _chat(stub, content="where should I go?")

    attrs = next(iter(stub.spans)).attributes
    assert "where should I go?" in attrs["langfuse.observation.input"]
    assert "a reply" in attrs["langfuse.observation.output"]


@pytest.mark.parametrize("purpose", ["discover", "extract", "judge"])
def test_page_text_purposes_never_export_bodies(purpose):
    stub = StubLlm()
    _converse(stub, purpose, SECRET_PAGE_TEXT)

    [span] = stub.spans
    assert not set(BODY_KEYS) & set(span.attributes)
    assert not any(SECRET_PAGE_TEXT in str(v) for v in span.attributes.values())


def test_extract_on_mantle_is_masked_too():
    stub = StubLlm()
    stub.reply()
    _chat(stub, purpose="extract", content=SECRET_PAGE_TEXT)

    [span] = stub.spans
    assert not any(SECRET_PAGE_TEXT in str(v) for v in span.attributes.values())


def test_spans_inside_trace_attributes_carry_the_session_and_user():
    # Langfuse v4 filters observations, not traces: each span needs them, not only the root.
    stub = StubLlm()
    stub.reply(input_tokens=10, output_tokens=5)
    stub.reply(input_tokens=10, output_tokens=5)
    with trace_attributes(session_id="conversation-7", user_id="user-3"):
        _chat(stub)
    _chat(stub)

    inside, outside = stub.spans
    assert inside.attributes["langfuse.session.id"] == "conversation-7"
    assert inside.attributes["langfuse.user.id"] == "user-3"
    assert "langfuse.session.id" not in outside.attributes
    assert "langfuse.user.id" not in outside.attributes


def test_the_session_and_user_never_leave_in_request_headers():
    # OTel Baggage would carry them; it also rides every outgoing request, to the model provider.
    headers: dict[str, str] = {}
    with trace_attributes(session_id="conversation-7", user_id="user-3"):
        propagate.inject(headers)
    assert "conversation-7" not in repr(headers)
    assert "user-3" not in repr(headers)


def test_request_spans_never_carry_the_clients_user_id():
    # FastAPI puts the URL path on them, and ours hold a Telegram user id.
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(HideUrlPath())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = FastAPI(telemetry={"tracer_provider": provider})

    @app.delete("/users/{user}/profile")
    async def forget(user: str) -> None: ...

    async def main() -> None:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.delete("/users/123456789/profile")
            await client.delete("/users/123456789/nowhere")  # no such route

    asyncio.run(main())

    spans = exporter.get_finished_spans()
    assert "DELETE /users/{user}/profile" in {span.name for span in spans}
    assert not any("123456789" in span.to_json() for span in spans)


def test_the_exporting_provider_hides_the_path():
    processors = setup_telemetry()._active_span_processor._span_processors
    assert any(isinstance(processor, HideUrlPath) for processor in processors)


def test_body_allowlist_is_deliberate():
    # Widening this list is a copyright decision (CLAUDE.md § 1), not a refactor.
    # `eval_chat` is the same conversation as `chat`, run by the eval (ADR 0003): no page text.
    assert {"chat", "eval_chat", "smoke"} == BODY_PURPOSES


# --- Langfuse export -----------------------------------------------------------------------------


def _settings(**values: str) -> Settings:
    """Settings from these values alone: no `.env`, no environment."""
    return Settings(_env_file=None, **values)


@pytest.fixture(autouse=True)
def _no_langfuse_env(monkeypatch):
    for var in (
        "LANGFUSE",
        "LANGFUSE_ENABLED",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
        "LANGFUSE_LOCAL_BASE_URL",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_the_suite_never_exports_whatever_the_local_env_file_says(tmp_path, monkeypatch):
    monkeypatch.undo()  # this module's fixture deletes the variable; every other test keeps it
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "LANGFUSE=cloud\nLANGFUSE_PUBLIC_KEY=pk-lf-project\nLANGFUSE_SECRET_KEY=sk-lf-project\n"
    )
    assert langfuse_target(Settings()) is None


def test_langfuse_is_off_by_default():
    assert langfuse_target(_settings()) is None


def test_langfuse_exporter_targets_the_otlp_endpoint():
    exporter = langfuse_exporter(LangfuseTarget("http://localhost:3000/", "pk", "sk"))
    assert exporter._endpoint == "http://localhost:3000/api/public/otel/v1/traces"
    assert exporter._headers["Authorization"] == "Basic cGs6c2s="  # base64("pk:sk")
    assert exporter._headers["x-langfuse-ingestion-version"] == "4"


def test_local_langfuse_takes_the_seeded_keys_whatever_the_cloud_ones_are():
    # Switching to local must not need the cloud keys taken out of .env.
    settings = _settings(
        langfuse="local", langfuse_public_key="pk-lf-cloud", langfuse_secret_key="sk-lf-cloud"
    )
    assert langfuse_target(settings) == LangfuseTarget(
        "http://localhost:3000", "pk-lf-local", "sk-lf-local"
    )


def test_local_langfuse_inside_compose_is_the_service():
    settings = _settings(langfuse="local", langfuse_local_base_url="http://langfuse:3000")
    assert langfuse_target(settings).host == "http://langfuse:3000"


def test_cloud_langfuse_takes_the_project_keys_and_defaults_to_the_eu():
    settings = _settings(
        langfuse="cloud", langfuse_public_key="pk-lf-cloud", langfuse_secret_key="sk-lf-cloud"
    )
    assert langfuse_target(settings) == LangfuseTarget(
        "https://cloud.langfuse.com", "pk-lf-cloud", "sk-lf-cloud"
    )


def test_cloud_langfuse_takes_another_region():
    settings = _settings(
        langfuse="cloud",
        langfuse_base_url="https://us.cloud.langfuse.com",
        langfuse_public_key="pk-lf-cloud",
        langfuse_secret_key="sk-lf-cloud",
    )
    assert langfuse_target(settings).host == "https://us.cloud.langfuse.com"


def test_the_secret_key_is_not_in_the_targets_repr():
    target = LangfuseTarget("https://cloud.langfuse.com", "pk-lf-cloud", "sk-lf-cloud")
    assert "sk-lf-cloud" not in repr(target)


@pytest.mark.parametrize(
    ("values", "says"),
    [
        ({"langfuse": "cloud"}, "needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"),
        (
            {"langfuse": "cloud", "langfuse_public_key": "pk-lf-cloud", "langfuse_secret_key": ""},
            "needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY",
        ),
        (
            {
                "langfuse": "cloud",
                "langfuse_public_key": "pk-lf-local",
                "langfuse_secret_key": "sk-lf-local",
            },
            "the local instance's key",
        ),
        (
            {
                "langfuse": "cloud",
                "langfuse_base_url": "http://localhost:3000",
                "langfuse_public_key": "pk-lf-cloud",
                "langfuse_secret_key": "sk-lf-cloud",
            },
            "is not https",
        ),
        ({"langfuse_enabled": "true"}, "write LANGFUSE=local instead"),
        ({"langfuse_enabled": "cloud"}, "write LANGFUSE=cloud instead"),
        (
            {
                "langfuse": "cloud",
                "langfuse_host": "https://us.cloud.langfuse.com",
                "langfuse_public_key": "pk-lf-cloud",
                "langfuse_secret_key": "sk-lf-cloud",
            },
            "reads LANGFUSE_BASE_URL, not LANGFUSE_HOST",
        ),
        ({"langfuse": "on"}, "'off', 'local' or 'cloud'"),
    ],
)
def test_a_langfuse_setting_that_would_only_fail_later_is_refused(values, says):
    with pytest.raises(ValidationError, match=says):
        _settings(**values)


@pytest.mark.parametrize("off", ["false", "False", "0", ""])
def test_the_old_switch_left_off_is_harmless(off):
    assert langfuse_target(_settings(langfuse_enabled=off)) is None


def test_the_old_host_left_in_env_is_harmless_off_cloud():
    # The old .env.example wrote LANGFUSE_HOST=http://localhost:3000: local ignores it.
    settings = _settings(langfuse="local", langfuse_host="http://localhost:3000")
    assert langfuse_target(settings).host == "http://localhost:3000"


def test_a_blank_old_host_line_does_not_block_cloud():
    settings = _settings(
        langfuse="cloud",
        langfuse_host="",
        langfuse_public_key="pk-lf-project",
        langfuse_secret_key="sk-lf-project",
    )
    assert langfuse_target(settings).host == "https://cloud.langfuse.com"


def test_the_old_names_are_not_printed_by_cli_config():
    dumped = _settings().model_dump()
    assert "langfuse_enabled" not in dumped
    assert "langfuse_host" not in dumped
