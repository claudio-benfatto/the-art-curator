import re
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from art_curator.api.auth import key_hash
from art_curator.cli import app
from art_curator.config import Settings, get_settings
from art_curator.eval import retrieval
from art_curator.llm.pricing import price_for
from art_curator.llm.spec import ModelSpec, ModelSpecError

ENV_VARS = (
    "API_CLIENT_KEYS",
    "CLI_API_KEY",
    "USER_TURNS_PER_DAY",
    "CHAT_BUDGET_USD_PER_DAY",
    "AWS_REGION",
    "CHAT_MODEL",
    "CHAT_EFFORT",
    "EXTRACT_MODEL",
    "EMBED_MODEL",
    "JUDGE_MODEL",
    "DATABASE_URL",
    "GRAF_BASE_URL",
    "HTTP_USER_AGENT",
    "HTTP_DELAY_S",
    "HTTP_TIMEOUT_S",
    "HTTP_MAX_ATTEMPTS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults():
    s = Settings(_env_file=None)
    assert s.aws_region == "eu-west-1"
    assert s.chat_model.provider == "bedrock-invoke"
    assert s.chat_model.model_id.startswith("global.anthropic.")
    assert s.extract_model.provider == "bedrock-converse"
    assert s.extract_model.model_id.startswith("global.anthropic.")
    assert s.embed_model is None
    assert s.database_url.startswith("postgresql+asyncpg://")


def test_chat_limits_start_at_twenty_turns_and_three_dollars_a_day():
    s = Settings(_env_file=None)
    assert (s.user_turns_per_day, s.chat_budget_usd_per_day) == (20, Decimal(3))
    off = Settings(_env_file=None, user_turns_per_day="0", chat_budget_usd_per_day="0")
    assert (off.user_turns_per_day, off.chat_budget_usd_per_day) == (0, 0)  # the chat off
    for bad in ({"user_turns_per_day": "-1"}, {"chat_budget_usd_per_day": "NaN"}):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad)


def test_http_defaults():
    s = Settings(_env_file=None)
    assert s.graf_base_url.endswith("/wp-json/wp/v2")
    # Cloudflare rejects some default Python agents; ours must identify the project.
    assert "art-curator" in s.http_user_agent
    assert s.http_delay_s > 0
    assert s.http_max_attempts >= 1


def test_every_setting_is_documented_in_env_example():
    """`.env.example` is the only place a new operator learns a knob exists."""
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    documented = {
        line.split("=", 1)[0].strip()
        for line in example.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    # A retired setting, kept only to refuse it with the line to write, is not offered.
    offered = {name for name, field in Settings.model_fields.items() if not field.exclude}
    missing = {name.upper() for name in offered} - documented
    assert not missing, f"undocumented in .env.example: {sorted(missing)}"


def _tf_default(name: str) -> str:
    tf = (Path(__file__).resolve().parents[1] / "infra/terraform/variables.tf").read_text()
    match = re.search(rf'variable "{name}" \{{.*?default\s*=\s*"([^"]+)"', tf, re.DOTALL)
    assert match, f"no default for {name} in variables.tf"
    return match.group(1)


def test_model_defaults_match_terraform():
    # A mismatch isn't caught anywhere else: the app role's IAM just denies the call.
    s = Settings(_env_file=None)
    assert s.chat_model.model_id == "global." + _tf_default("chat_model_id")
    assert s.extract_model.model_id == "global." + _tf_default("extract_model_id")


def _tf_list_default(name: str) -> list[str]:
    tf = (Path(__file__).resolve().parents[1] / "infra/terraform/variables.tf").read_text()
    match = re.search(rf'variable "{name}" \{{.*?default\s*=\s*\[(.*?)\]', tf, re.DOTALL)
    assert match, f"no list default for {name} in variables.tf"
    return re.findall(r'"([^"]+)"', match.group(1))


def _smoke_calls() -> set[tuple[ModelSpec, str]]:
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/smoke.yml"
    matrix = yaml.safe_load(workflow.read_text())["jobs"]["smoke"]["strategy"]["matrix"]
    return {(ModelSpec.parse(leg["model"]), leg["via"]) for leg in matrix["include"]}


def test_smoke_workflow_calls_every_granted_model():
    """A grant the smoke run skips is unproven; a call to a model without one is a red run."""
    chat = "global." + _tf_default("chat_model_id")
    granted = {
        (ModelSpec("bedrock-converse", "global." + _tf_default("extract_model_id")), "request"),
        (ModelSpec("bedrock-invoke", chat), "request"),
        (ModelSpec("bedrock-invoke", chat), "stream"),  # InvokeModelWithResponseStream
        *(
            (ModelSpec("bedrock-invoke", "global." + m), "request")
            for m in _tf_list_default("chat_candidate_model_ids")
        ),
        *(
            (ModelSpec("bedrock-embed", m), "embed")
            for m in _tf_list_default("embed_candidate_model_ids")
        ),
    }
    assert _smoke_calls() == granted


def test_eval_retrieval_scores_every_granted_embedding_model():
    """A candidate the check skips is never compared; one without a grant is a refused call."""
    assert list(retrieval.CANDIDATES) == _tf_list_default("embed_candidate_model_ids")


def test_every_smoke_model_is_priced():
    # The client refuses an unpriced model before calling it, so the leg could never pass.
    for model, _ in _smoke_calls():
        price_for(model.model_id)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "bedrock-mantle:anthropic.claude-sonnet-5")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    s = Settings(_env_file=None)
    assert s.chat_model == ModelSpec("bedrock-mantle", "anthropic.claude-sonnet-5")
    assert s.aws_region == "us-east-1"


def test_a_bare_model_id_is_refused_with_the_line_to_write(monkeypatch):
    """The prefix states the transport: guessing it from the ID is what it replaced."""
    monkeypatch.setenv("EXTRACT_MODEL", "global.anthropic.claude-haiku-4-5-20251001-v1:0")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    line = "EXTRACT_MODEL=bedrock-converse:global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert line in str(caught.value)


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("CHAT_MODEL", "bedrock-converse:global.anthropic.claude-opus-4-6-v1"),  # § 4
        # Until step 2 the client sends a profile ID over InvokeModel and any other to Mantle:
        # a provider that says otherwise would be ignored.
        ("CHAT_MODEL", "bedrock-mantle:global.anthropic.claude-opus-4-6-v1"),
        ("CHAT_MODEL", "bedrock-invoke:anthropic.claude-opus-5"),
        ("CHAT_MODEL", "bedrock-embed:cohere.embed-v4:0"),
        ("EMBED_MODEL", "bedrock-invoke:cohere.embed-v4:0"),
        ("EXTRACT_MODEL", "bedrock-embed:cohere.embed-v4:0"),
        ("JUDGE_MODEL", "bedrock-embed:cohere.embed-v4:0"),
    ],
)
def test_a_model_on_the_wrong_provider_is_refused(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError, match=var.lower()):
        Settings(_env_file=None)


def test_blank_embed_model_is_unset(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "")
    assert Settings(_env_file=None).embed_model is None


def test_judge_model_defaults_to_the_chat_model_over_converse(monkeypatch):
    """The chat model's ID is the one already in the app role's IAM and in pricing.yaml; Converse
    is the judges' transport, so a blank judge is not moved onto InvokeModel."""
    monkeypatch.setenv("CHAT_MODEL", "bedrock-invoke:global.anthropic.claude-sonnet-4-6")
    monkeypatch.setenv("JUDGE_MODEL", "")
    assert Settings(_env_file=None).judge_model == ModelSpec(
        "bedrock-converse", "global.anthropic.claude-sonnet-4-6"
    )

    monkeypatch.setenv("JUDGE_MODEL", "bedrock-converse:global.anthropic.claude-haiku-4-5-v1:0")
    assert Settings(_env_file=None).judge_model.model_id.startswith("global.anthropic.claude-haiku")


def test_client_keys_are_names_and_hashes(monkeypatch):
    assert Settings(_env_file=None).api_client_keys == {}
    monkeypatch.setenv("API_CLIENT_KEYS", f"telegram:{key_hash('a')}, ops:{key_hash('b')},")
    assert Settings(_env_file=None).api_client_keys == {
        "telegram": key_hash("a"),
        "ops": key_hash("b"),
    }


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        (key_hash("a"), "NAME:SHA256"),  # no name
        ("telegram:the-key-itself", "NAME:SHA256"),
        (f"Tele gram:{key_hash('a')}", "NAME:SHA256"),
        (f"ops:{key_hash('a')},ops:{key_hash('b')}", "ops is listed twice"),
        (f"ops:{key_hash('a')},cli:{key_hash('a')}", "cli has another client's key"),
    ],
)
def test_client_keys_that_could_not_work_are_refused(monkeypatch, value, problem):
    monkeypatch.setenv("API_CLIENT_KEYS", value)
    with pytest.raises(ValidationError, match=problem):
        Settings(_env_file=None)


def test_ingest_clients_are_clients_with_a_key(monkeypatch):
    assert Settings(_env_file=None).ingest_clients == frozenset()  # nobody, unless named
    monkeypatch.setenv("API_CLIENT_KEYS", f"crm:{key_hash('a')},telegram:{key_hash('b')}")
    monkeypatch.setenv("INGEST_CLIENTS", " crm, ")
    assert Settings(_env_file=None).ingest_clients == {"crm"}

    monkeypatch.setenv("INGEST_CLIENTS", "crm,cmr")
    with pytest.raises(ValidationError, match="cmr has no key in API_CLIENT_KEYS"):
        Settings(_env_file=None)


def test_cli_api_key_prints_a_key_and_the_entry_that_lists_it(monkeypatch):
    printed = [CliRunner().invoke(app, ["api-key", "telegram"]) for _ in range(2)]

    keys = []
    for result in printed:
        assert result.exit_code == 0, result.output
        key, entry = (line.strip() for line in result.stdout.splitlines() if line.startswith("  "))
        monkeypatch.setenv("API_CLIENT_KEYS", entry)
        assert Settings(_env_file=None).api_client_keys == {"telegram": key_hash(key)}
        assert re.fullmatch(r"[A-Za-z0-9_-]{43}", key)  # 32 bytes; no dots, as a JWT has
        keys.append(key)
    assert keys[0] != keys[1]

    assert CliRunner().invoke(app, ["api-key", "Tele:gram"]).exit_code == 2


def test_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("EXTRACT_MODEL=bedrock-converse:anthropic.claude-haiku-5\nUNRELATED=1\n")
    assert Settings(_env_file=env).extract_model.model_id == "anthropic.claude-haiku-5"


def test_cli_prints_config(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "bedrock-mantle:anthropic.claude-sonnet-5")
    result = CliRunner().invoke(app, ["config"])
    assert result.exit_code == 0
    assert "chat_model=bedrock-mantle:anthropic.claude-sonnet-5\n" in result.stdout
    assert "extract_model=bedrock-converse:global.anthropic.claude-haiku" in result.stdout
    assert "judge_model=bedrock-converse:anthropic.claude-sonnet-5\n" in result.stdout
    assert "embed_model=\n" in result.stdout


@pytest.mark.parametrize(
    ("text", "spec"),
    [
        (
            "bedrock-converse:global.anthropic.claude-haiku-4-5-20251001-v1:0",
            ModelSpec("bedrock-converse", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ),
        ("bedrock-embed:cohere.embed-v4:0", ModelSpec("bedrock-embed", "cohere.embed-v4:0")),
        (" bedrock-invoke:global.x ", ModelSpec("bedrock-invoke", "global.x")),
    ],
)
def test_a_spec_splits_on_its_first_colon_and_prints_back(text, spec):
    assert ModelSpec.parse(text) == spec
    assert str(spec) == text.strip()


@pytest.mark.parametrize(
    "text",
    [
        "cohere.embed-v4:0",  # a bare ID with a `:` of its own
        "global.anthropic.claude-opus-4-6-v1",
        "bedrock:global.anthropic.claude-opus-4-6-v1",  # Pydantic AI's provider name, not ours
        "bedrock-invoke:",
        "",
    ],
)
def test_a_spec_without_a_known_provider_or_an_id_is_refused(text):
    with pytest.raises(ModelSpecError):
        ModelSpec.parse(text)


def test_cli_hides_database_password(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://app:s3cret@db.example:5432/app")
    result = CliRunner().invoke(app, ["config"])
    assert result.exit_code == 0
    assert "s3cret" not in result.stdout
    assert "database_url=postgresql+asyncpg://app:***@db.example:5432/app" in result.stdout


def test_a_blank_prompt_label_is_the_git_copy():
    for blank in ("", "  "):
        assert Settings(_env_file=None, prompt_label=blank).prompt_label is None
    assert Settings(_env_file=None).prompt_label is None


def test_a_prompt_label_needs_langfuse():
    """With LANGFUSE off, a label would serve the git copy for ever, without a word."""
    with pytest.raises(ValidationError, match="production is a label in Langfuse"):
        Settings(_env_file=None, langfuse="off", prompt_label="production")
    on = Settings(_env_file=None, langfuse="local", prompt_label=" production ")
    assert on.prompt_label == "production"
