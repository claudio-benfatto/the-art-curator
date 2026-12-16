"""`cli smoke` end to end: stubbed model, real database, row checked by trace id."""

import pytest
import typer
from typer.testing import CliRunner

from art_curator import cli
from art_curator.config import get_settings
from art_curator.db.session import get_engine, get_sessionmaker
from art_curator.llm.client import EMBED_DIMENSIONS, db_recorder
from tests.db import run_sql
from tests.llm_stub import StubLlm

CONVERSE_OK = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 30, "outputTokens": 20, "totalTokens": 50},
    "metrics": {"latencyMs": 5},
    "ResponseMetadata": {"RequestId": "aws-smoke"},
}


def _clear_caches() -> None:
    for cached in (get_settings, get_engine, get_sessionmaker):
        cached.cache_clear()


@pytest.fixture
def stub(migrated_db, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", migrated_db.render_as_string(hide_password=False))
    for var in ("EXTRACT_MODEL", "LANGFUSE_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    _clear_caches()
    stub = StubLlm(record=db_recorder(get_sessionmaker()))
    monkeypatch.setattr(cli, "get_llm_client", lambda: stub.client)
    yield stub
    _clear_caches()


def _smoke_rows(url) -> list[tuple]:
    [rows] = run_sql(
        url, "SELECT provider, cost_usd, error_type FROM llm_calls WHERE purpose = 'smoke'"
    )
    return rows


def test_smoke_passes_on_converse(stub, migrated_db):
    stub.converse_stub.add_response("converse", CONVERSE_OK)
    result = CliRunner().invoke(cli.app, ["smoke"])

    assert result.exit_code == 0, result.output
    assert "OK" in result.output
    assert "$0.000130" in result.output  # Haiku: 30 × 1 + 20 × 5 = 130 µ$
    assert ("bedrock-converse", pytest.approx(0.00013), None) in [
        (p, float(c), e) for p, c, e in _smoke_rows(migrated_db)
    ]


def test_smoke_fails_and_still_records_a_refused_call(stub, migrated_db):
    stub.converse_stub.add_client_error(
        "converse",
        service_error_code="AccessDeniedException",
        service_message="not available for this account",
        http_status_code=403,
    )
    result = CliRunner().invoke(cli.app, ["smoke"])

    # Pydantic AI's error class for the refusal; botocore's AccessDeniedException is its cause.
    assert result.exit_code == 1
    assert "FAIL: call raised ModelAuthenticationError" in result.output
    assert "AccessDeniedException" in result.output
    assert any(e == "ModelAuthenticationError" for _, _, e in _smoke_rows(migrated_db))


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("anthropic.claude-opus-5", "bedrock-mantle"),
        ("global.anthropic.claude-sonnet-4-6", "bedrock-invoke"),
    ],
)
def test_smoke_via_request_on_the_messages_api(stub, model, provider):
    stub.reply(input_tokens=12, output_tokens=3, model=model)
    result = CliRunner().invoke(
        cli.app, ["smoke", "--via", "request", "--model", f"{provider}:{model}"]
    )

    assert result.exit_code == 0, result.output
    assert f"{provider} {model}" in result.output
    # Asked as chat asks: adaptive thinking at an effort, and the client's cache breakpoints.
    [body] = stub.requests
    assert body["thinking"]["type"] == "adaptive"
    assert body["output_config"] == {"effort": "low"}
    assert body["messages"][-1]["content"][-1]["cache_control"]["type"] == "ephemeral"


def test_smoke_via_stream(stub, migrated_db):
    model = "global.anthropic.claude-opus-4-6-v1"
    stub.stream_reply(input_tokens=12, output_tokens=3, model=model)
    result = CliRunner().invoke(
        cli.app, ["smoke", "--via", "stream", "--model", f"bedrock-invoke:{model}"]
    )

    assert result.exit_code == 0, result.output
    assert f"bedrock-invoke {model}" in result.output
    assert stub.paths == [f"/model/{model}/invoke-with-response-stream"]
    assert "$0.000135" in result.output  # Opus 4.6: 12 × 5 + 3 × 25 = 135 µ$


def test_smoke_via_embed(stub, migrated_db):
    stub.embed_reply({"embeddings": [[0.1] * EMBED_DIMENSIONS]}, input_tokens=10)
    result = CliRunner().invoke(
        cli.app, ["smoke", "--via", "embed", "--model", "bedrock-embed:cohere.embed-v4:0"]
    )

    assert result.exit_code == 0, result.output
    assert "bedrock-invoke cohere.embed-v4:0" in result.output
    assert "$0.000001" in result.output  # 10 × $0.12 / 1M = 1.2 µ$, stored to 6 dp


def test_smoke_fails_an_embedding_of_the_wrong_length(stub):
    stub.embed_reply({"embeddings": [[0.1] * 1536]}, input_tokens=10)
    result = CliRunner().invoke(
        cli.app, ["smoke", "--via", "embed", "--model", "bedrock-embed:cohere.embed-v4:0"]
    )

    assert result.exit_code == 1
    assert f"embedding has 1536 dimensions, not {EMBED_DIMENSIONS}" in result.output


@pytest.mark.parametrize(
    ("via", "model"),
    [
        ("request", "bedrock-embed:cohere.embed-v4:0"),
        # Only the chat model is granted streaming.
        ("stream", "bedrock-converse:global.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("embed", "bedrock-converse:cohere.embed-v4:0"),
    ],
)
def test_smoke_refuses_a_model_its_method_cannot_reach(monkeypatch, via, model):
    """The spec picks the transport, and a method that cannot reach it is refused before any
    call. No database needed."""
    monkeypatch.setattr(cli, "get_llm_client", lambda: pytest.fail("no call expected"))
    result = CliRunner().invoke(cli.app, ["smoke", "--via", via, "--model", model])

    assert result.exit_code == 1
    assert f"not {model}" in result.output


def test_smoke_refuses_a_bare_model_id(monkeypatch):
    monkeypatch.setattr(cli, "get_llm_client", lambda: pytest.fail("no call expected"))
    result = CliRunner().invoke(cli.app, ["smoke", "--model", "cohere.embed-v4:0"])

    # Typer's usage error. Its text is not checked here: Rich colours and wraps it on CI.
    assert result.exit_code == 2


def test_the_model_option_names_the_missing_provider():
    """What `--model` says to a bare ID, read from its parser rather than Typer's styled box."""
    with pytest.raises(typer.BadParameter, match="names no provider"):
        cli._model_option("cohere.embed-v4:0")
    assert cli._model_option("bedrock-embed:cohere.embed-v4:0").model_id == "cohere.embed-v4:0"
