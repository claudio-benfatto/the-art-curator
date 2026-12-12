"""All configuration comes from the environment (or `.env`). Nothing else reads env vars."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Opus 4.6 takes low/medium/high/max: no xhigh (CLAUDE.md § 5).
Effort = Literal["low", "medium", "high", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    aws_region: str = "eu-west-1"

    # Bedrock model IDs. Chat is Claude-only; the others may be any Bedrock model.
    # Chat runs on Opus 4.6 through a global inference profile: Mantle (and Opus 5 everywhere)
    # is blocked for this account (CLAUDE.md, Current state). `llm/client.py` routes on the
    # `global.` prefix, so restoring Opus 5 here is a one-line change.
    chat_model: str = "global.anthropic.claude-opus-4-6-v1"
    # Fixed per deployment: changing it mid-conversation invalidates the messages cache.
    # `eval-curation --effort` sweeps it.
    chat_effort: Effort = "medium"
    # A global inference profile, called via Bedrock Converse: Mantle refuses every model
    # for this account until AWS resolves it (CLAUDE.md, Current state). Must match Terraform's
    # extract_model_id with a `global.` prefix, or the app role's IAM denies it.
    extract_model: str = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    # Semantic ranking (`search_events` takes a `query`) and `cli embed`. Unset: no ranking, and
    # the curator is sent the tools without `query`. `eval-retrieval` chooses it.
    embed_model: str | None = None
    # The summary-faithfulness judge (`eval-extraction --judge`). Blank means the chat model,
    # which is already in the app role's IAM and in pricing.yaml; any other ID needs both.
    judge_model: str = ""
    # Bedrock's requests-per-minute quota for one model, which the API, `eval-curation`, `embed`
    # and `eval-retrieval` pace their calls to rather than be refused (`llm/client.RequestPacer`).
    # 5 for Opus 4.6 on this account (2026-11-23), below AWS's default; an increase is a support
    # case (infra/README.md step 6). Raise it to what `terraform output chat_requests_per_minute`
    # shows.
    requests_per_minute: int = Field(default=5, ge=1)

    # Async driver for the app; Alembic uses the same URL. Default is the Compose `db` service.
    database_url: str = "postgresql+asyncpg://art_curator:art_curator@localhost:5432/art_curator"

    # Ingestion HTTP. `HTTP_*` rather than `GRAF_*` because the P2 venue crawler shares them.
    # The User-Agent is descriptive on purpose: Cloudflare rejects some default Python agents,
    # and a contactable agent is the minimum courtesy for crawling someone else's site.
    graf_base_url: str = "https://graf.cat/wp-json/wp/v2"
    http_user_agent: str = "art-curator/0.1"
    http_delay_s: float = 0.5
    http_timeout_s: float = 30.0
    http_max_attempts: int = 3

    # Optional span export to Langfuse over OTLP. OTel + llm_calls work without it.
    # The key defaults match the Compose `langfuse` service's seeded project.
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = "pk-lf-local"
    langfuse_secret_key: SecretStr = SecretStr("sk-lf-local")

    # The one bearer token every client of the HTTP API sends (`api/main.py`). Unset, the API
    # refuses to start: there is no unauthenticated mode, even on localhost.
    api_token: SecretStr | None = None

    @field_validator("embed_model", "api_token", mode="before")
    @classmethod
    def _blank_is_unset(cls, v: str | None) -> str | None:
        return v or None

    @model_validator(mode="after")
    def _judge_defaults_to_chat(self) -> Self:
        if not self.judge_model:
            self.judge_model = self.chat_model
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
