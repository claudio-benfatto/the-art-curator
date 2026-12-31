"""All configuration comes from the environment (or `.env`). Nothing else reads env vars."""

import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    Field,
    PlainSerializer,
    SecretStr,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from art_curator.llm.spec import ModelSpec, ModelSpecError, Provider, chat_model_problem

# The keys of the project the Compose `langfuse` service seeds on first boot
# (docker-compose.yml). Local-only dev values, not secrets.
LOCAL_LANGFUSE_PUBLIC_KEY = "pk-lf-local"
LOCAL_LANGFUSE_SECRET_KEY = "sk-lf-local"

# LANGFUSE_ENABLED values that meant off, and so can be left in `.env` without changing anything.
_OLD_SWITCH_OFF = frozenset({"", "false", "0", "no", "off"})

# Opus 4.6 takes low/medium/high/max: no xhigh (CLAUDE.md § 5).
Effort = Literal["low", "medium", "high", "max"]

# A model setting: `provider:model_id` in the environment, a `ModelSpec` here, the same text again
# in `model_dump()`. NoDecode: the text is parsed by `_parse_model`, not read as JSON.
ModelName = Annotated[ModelSpec, NoDecode, PlainSerializer(str, return_type=str)]

# The provider each model setting used before specs named one (ADR 0002). Only the refusal of a
# bare ID uses it, to say what to write: nothing is routed on it.
_USUAL_PROVIDER: dict[str, Provider] = {
    "chat_model": "bedrock-invoke",
    "extract_model": "bedrock-converse",
    "embed_model": "bedrock-embed",
    "judge_model": "bedrock-converse",
}

# What a client may be called in API_CLIENT_KEYS, and the hash of its key there.
CLIENT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
KEY_SHA256 = re.compile(r"[0-9a-f]{64}")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    aws_region: str = "eu-west-1"

    # Models, each `provider:model_id` (`llm/spec.py`): the provider names the transport, the ID
    # is what Bedrock is sent, and what pricing.yaml and the Terraform IAM are keyed on.
    # Chat is Claude over the Messages API (bedrock-invoke or bedrock-mantle, CLAUDE.md § 4); the
    # others may be any Bedrock model. Chat runs on Opus 4.6 through a global inference profile:
    # Mantle (and Opus 5 everywhere) is blocked for this account (CLAUDE.md, Current state), so
    # restoring Opus 5 here is a one-line change.
    chat_model: ModelName = ModelSpec("bedrock-invoke", "global.anthropic.claude-opus-4-6-v1")
    # Fixed per deployment: changing it mid-conversation invalidates the messages cache.
    # `eval-curation --effort` sweeps it.
    chat_effort: Effort = "medium"
    # A global inference profile, called via Bedrock Converse: Mantle refuses every model
    # for this account until AWS resolves it (CLAUDE.md, Current state). The ID must match
    # Terraform's extract_model_id with a `global.` prefix, or the app role's IAM denies it.
    extract_model: ModelName = ModelSpec(
        "bedrock-converse", "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    )
    # Semantic ranking (`search_events` takes a `query`) and `cli embed`: a bedrock-embed model.
    # Unset: no ranking, and the curator is sent the tools without `query`. `eval-retrieval`
    # chooses it.
    embed_model: ModelName | None = None
    # The judges (`eval-extraction --judge`, `eval-curation`). Blank means the chat model's ID
    # over Converse, the judges' transport: that ID is already in the app role's IAM and in
    # pricing.yaml, and any other needs both.
    judge_model: ModelName = Field(default=None, validate_default=True)  # type: ignore[assignment]
    # Bedrock's requests-per-minute quota for one model, which the API, `eval-curation`, `embed`
    # and `eval-retrieval` pace their calls to rather than be refused (`llm/client.RequestPacer`).
    # 5 for Opus 4.6 on this account (2026-11-23), below AWS's default; an increase is a support
    # case (infra/README.md step 6). Raise it to what `terraform output chat_requests_per_minute`
    # shows.
    requests_per_minute: int = Field(default=5, ge=1)

    # Async driver for the app; Alembic uses the same URL. Default is the Compose `db` service.
    database_url: str = "postgresql+asyncpg://art_curator:art_curator@localhost:5432/art_curator"

    # The deployment's tenant file (`tenant.py`): its name, timezone, prompt text, branding and
    # what a batch may carry. Unset, chat, the API and loading refuse to run: there is no default
    # tenant. A relative path is from the working directory.
    tenant_config: Path | None = None

    # Ingestion HTTP. `HTTP_*` rather than `GRAF_*` because the P2 venue crawler shares them.
    # The User-Agent is descriptive on purpose: Cloudflare rejects some default Python agents,
    # and a contactable agent is the minimum courtesy for crawling someone else's site.
    graf_base_url: str = "https://graf.cat/wp-json/wp/v2"
    http_user_agent: str = "art-curator/0.1"
    http_delay_s: float = 0.5
    http_timeout_s: float = 30.0
    http_max_attempts: int = 3

    # Where spans are exported to Langfuse over OTLP, if anywhere. OTel + llm_calls work without.
    # - off: nowhere.
    # - local: the Compose `langfuse` service, always with its seeded project's keys
    #   (`obs/telemetry.py`). It is on localhost from the laptop; inside Compose,
    #   LANGFUSE_LOCAL_BASE_URL names the service instead.
    # - cloud: Langfuse Cloud at LANGFUSE_BASE_URL (the name Langfuse's own SDKs read), with the
    #   project's own keys. The EU region is the default; https://us.cloud.langfuse.com (or jp.,
    #   hipaa.) for another. Chat bodies go there as they go to local (`BODY_PURPOSES`).
    # The keys and LANGFUSE_BASE_URL are read only for cloud, so switching is a change to LANGFUSE.
    langfuse_local_base_url: str = "http://localhost:3000"
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    # The names before LANGFUSE and LANGFUSE_BASE_URL. Kept only to refuse them where ignoring
    # them would change where traces go without a word: LANGFUSE_ENABLED set to anything but
    # false (`true`, or a new value such as `cloud` under the old name), and LANGFUSE_HOST with
    # LANGFUSE=cloud (cloud would fall back to the EU host). Text, so any value gets the message.
    langfuse_enabled: str | None = Field(default=None, exclude=True)
    langfuse_host: str | None = Field(default=None, exclude=True)
    # Declared after the settings it checks, so its validator sees them (`_langfuse_is_complete`).
    langfuse: Literal["off", "local", "cloud"] = "off"
    # Which version of the curator's system prompt the API serves (ADR 0006,
    # `obs/prompt_store.py`). Blank: the copy in git, `agent/system_prompt.md`, and no request to
    # Langfuse for a prompt. Otherwise a label in the Langfuse project LANGFUSE names, such as
    # `production`, read again every minute; when Langfuse cannot serve it, the last version it
    # did, or the git copy. The CLI's own commands serve the git copy unless `--prompt-label`.
    # Declared after LANGFUSE, which its validator reads.
    prompt_label: str | None = None

    # Who may call the HTTP API (`api/auth.py`): client name -> SHA-256 of its key, written
    # `name:hash,name:hash`. The name is what `users.client` says, so renaming a client loses its
    # users. Empty, the API refuses to start: there is no unauthenticated mode, even on localhost.
    api_client_keys: Annotated[dict[str, str], NoDecode] = Field(default_factory=dict)
    # Which of those clients may load data (`POST /ingest/batches`), as `name,name`: a tenant's
    # pipeline, never a chat client. Empty, nobody may; `cli load` needs no key.
    # Declared after the keys, so its validator sees them.
    ingest_clients: Annotated[frozenset[str], NoDecode] = frozenset()
    # What the API's `/chat` allows a day, at the tenant's midnight (`agent/limits.py`, ADR 0003).
    # Turns one person may begin: 20 is ~$1.60 at PLAN.md § 6's rate.
    user_turns_per_day: int = Field(default=20, ge=0)
    # What everyone's chat together may cost, in-process `cli chat` included: $3 is ~40 exchanges.
    # 0 turns the chat off.
    chat_budget_usd_per_day: Decimal = Field(default=Decimal(3), ge=0, allow_inf_nan=False)
    # The key `cli chat --api` sends. The API never reads it.
    cli_api_key: SecretStr | None = None

    @field_validator("api_client_keys", mode="before")
    @classmethod
    def _parse_client_keys(cls, v: object) -> object:
        """`name:hash,...` becomes a dict. An entry that could not work is refused here: a key
        pasted instead of its hash, one client listed twice, or one key shared by two."""
        if not isinstance(v, str):
            return v
        keys: dict[str, str] = {}
        for entry in filter(None, (part.strip() for part in v.split(","))):
            name, _, sha256 = entry.partition(":")
            if not CLIENT_NAME.fullmatch(name) or not KEY_SHA256.fullmatch(sha256):
                raise ValueError(
                    "each entry is NAME:SHA256, the line `art_curator.cli api-key NAME` prints"
                )
            if name in keys:
                raise ValueError(f"{name} is listed twice")
            if sha256 in keys.values():
                raise ValueError(f"{name} has another client's key: the key decides the client")
            keys[name] = sha256
        return keys

    @field_validator("ingest_clients", mode="before")
    @classmethod
    def _parse_ingest_clients(cls, v: object, info: ValidationInfo) -> object:
        """`name,...` becomes a set. A name with no key is refused here: it could never load, and
        is most likely a misspelling of one that should."""
        if not isinstance(v, str):
            return v
        names = frozenset(filter(None, (part.strip() for part in v.split(","))))
        keys = info.data.get("api_client_keys")  # absent when it is invalid, which says so itself
        if keys is not None and (unlisted := sorted(names - keys.keys())):
            raise ValueError(f"{', '.join(unlisted)} has no key in API_CLIENT_KEYS")
        return names

    @field_validator("cli_api_key", "tenant_config", mode="before")
    @classmethod
    def _blank_is_unset(cls, v: str | None) -> str | None:
        return v or None

    @field_validator("chat_model", "extract_model", "embed_model", "judge_model", mode="before")
    @classmethod
    def _parse_model(cls, v: object, info: ValidationInfo) -> object:
        """Text from the environment becomes a `ModelSpec`. Blank leaves EMBED_MODEL unset and
        makes JUDGE_MODEL the chat model over Converse. A bare ID is refused with the line to
        write instead: guessing its transport is what the prefix replaced."""
        if not isinstance(v, str | None):
            return v  # a ModelSpec default, or not text at all: pydantic's own error says so
        text = (v or "").strip()
        if not text and info.field_name == "embed_model":
            return None
        if not text and info.field_name == "judge_model":
            chat = info.data.get("chat_model")
            if chat is None:
                raise ValueError("blank means the chat model, and CHAT_MODEL is invalid")
            return ModelSpec("bedrock-converse", chat.model_id)
        try:
            return ModelSpec.parse(text)
        except ModelSpecError as exc:
            name = info.field_name or ""  # always set for a field validator
            usual = _USUAL_PROVIDER[name]
            raise ValueError(f"{exc} Most likely: {name.upper()}={usual}:{text}") from exc

    @field_validator("chat_model")
    @classmethod
    def _chat_is_claude_over_messages(cls, v: ModelSpec) -> ModelSpec:
        if problem := chat_model_problem(v):
            raise ValueError(problem)
        return v

    @field_validator("embed_model")
    @classmethod
    def _embed_is_an_embedding_model(cls, v: ModelSpec | None) -> ModelSpec | None:
        if v is not None and v.provider != "bedrock-embed":
            raise ValueError(f"{v}: an embedding model's provider is bedrock-embed")
        return v

    @field_validator("extract_model", "judge_model")
    @classmethod
    def _writes_text(cls, v: ModelSpec) -> ModelSpec:
        if v.provider == "bedrock-embed":
            raise ValueError(f"{v}: bedrock-embed models return vectors, not text")
        return v

    @field_validator("langfuse_public_key", "langfuse_secret_key", "langfuse_host", mode="before")
    @classmethod
    def _blank_langfuse_value_is_unset(cls, v: str | None) -> str | None:
        return v or None

    @field_validator("langfuse_enabled")
    @classmethod
    def _old_switch_is_off(cls, v: str | None) -> str | None:
        if (old := (v or "").strip().lower()) not in _OLD_SWITCH_OFF:
            meant = old if old in ("local", "cloud") else "local"
            raise ValueError(f"LANGFUSE_ENABLED is gone: write LANGFUSE={meant} instead")
        return v

    # Field validators rather than a model validator: a refusal then quotes only the one value it
    # is about, never the whole input with CLI_API_KEY and the Langfuse secret in it.
    @field_validator("langfuse")
    @classmethod
    def _langfuse_is_complete(cls, v: str, info: ValidationInfo) -> str:
        """Refuse a cloud setting the exporter would only fail on later, in the background."""
        if v != "cloud":
            return v
        if info.data.get("langfuse_host") is not None:
            raise ValueError("cloud reads LANGFUSE_BASE_URL, not LANGFUSE_HOST: rename the line")
        public_key = info.data.get("langfuse_public_key")
        if public_key is None or info.data.get("langfuse_secret_key") is None:
            raise ValueError(
                "cloud needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, "
                "from the Langfuse Cloud project's settings"
            )
        if public_key == LOCAL_LANGFUSE_PUBLIC_KEY:
            raise ValueError(
                f"cloud with {LOCAL_LANGFUSE_PUBLIC_KEY}, the local instance's key: "
                "set the Langfuse Cloud project's keys, or LANGFUSE=local"
            )
        base_url = info.data.get("langfuse_base_url", "")
        if not base_url.startswith("https://"):
            raise ValueError(
                f"cloud sends to LANGFUSE_BASE_URL, and {base_url} is not https: "
                "most likely https://cloud.langfuse.com, or LANGFUSE=local"
            )
        return v

    @field_validator("prompt_label", mode="before")
    @classmethod
    def _blank_label_is_unset(cls, v: str | None) -> str | None:
        return (v or "").strip() or None

    @field_validator("prompt_label")
    @classmethod
    def _label_needs_langfuse(cls, v: str | None, info: ValidationInfo) -> str | None:
        """A label with nowhere to read it from would serve the git copy forever, without a
        word."""
        if v is not None and info.data.get("langfuse") == "off":
            raise ValueError(
                f"{v} is a label in Langfuse, and LANGFUSE is off: set LANGFUSE, or leave "
                "PROMPT_LABEL blank to serve the copy in git"
            )
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
