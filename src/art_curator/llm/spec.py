"""A model is named `provider:model_id`: the transport that reaches it, and the ID Bedrock is sent.

The provider is stated, never guessed from the ID (ADR 0002, decision 2). A bare ID is refused
with a message naming the prefix to add. This module imports nothing from Pydantic AI, so config
and the CLI can name a model without loading the model layer.
"""

from dataclasses import dataclass
from typing import Literal, Self, get_args

# Each value is also the `llm_calls.provider` its calls are recorded under.
Provider = Literal[
    "bedrock-invoke",  # Messages API over InvokeModel: a runtime inference-profile ID (`global.`)
    "bedrock-mantle",  # Messages API over Mantle: refused for this account (CLAUDE.md)
    "bedrock-converse",  # Converse, through boto3: any Bedrock chat model
    "bedrock-embed",  # InvokeModel through boto3, with an embedding model's own request body
]
PROVIDERS: tuple[Provider, ...] = get_args(Provider)

# Chat is Claude-only, over the Messages API (CLAUDE.md § 4).
CHAT_PROVIDERS: tuple[Provider, ...] = ("bedrock-invoke", "bedrock-mantle")

# Cross-region inference profile prefixes. A model ID carrying one is served by the runtime
# endpoint (InvokeModel); a bare `anthropic.` ID is a Mantle ID.
PROFILE_PREFIXES = ("global.", "us.", "eu.", "jp.", "apac.", "au.")


def is_profile_model(model_id: str) -> bool:
    return model_id.startswith(PROFILE_PREFIXES)


class ModelSpecError(ValueError):
    """A model name that is not `provider:model_id` with a known provider."""


@dataclass(frozen=True)
class ModelSpec:
    provider: Provider
    model_id: str

    @classmethod
    def parse(cls, text: str) -> Self:
        """`bedrock-converse:global.anthropic.claude-haiku-4-5-20251001-v1:0` and the like.

        Split on the first `:` only: Bedrock IDs contain `:` themselves (`…-v1:0`). That is also
        why a bare ID such as `cohere.embed-v4:0` seems to have a prefix, and is still refused.
        """
        provider, colon, model_id = text.strip().partition(":")
        if not colon or provider not in PROVIDERS:
            raise ModelSpecError(
                f"{text!r} names no provider. Write it as provider:model_id, where provider is "
                f"one of {', '.join(PROVIDERS)}."
            )
        if not model_id:
            raise ModelSpecError(f"{text!r} names a provider but no model ID after it.")
        return cls(provider, model_id)  # type: ignore[arg-type]  # checked against PROVIDERS

    def __str__(self) -> str:
        return f"{self.provider}:{self.model_id}"


def chat_model_problem(spec: ModelSpec) -> str | None:
    """Why `spec` cannot be a chat model, or None when it can.

    Chat is Claude over the Messages API (CLAUDE.md § 4). And until chat moves to the client's
    `request` and `stream` (ADR 0002, step 5), it calls the older Messages methods, which pick the
    transport from the ID: a profile ID goes over InvokeModel, any other over Mantle. A provider
    that disagrees would be ignored, and the call recorded under the other one, so it is refused.
    """
    if spec.provider not in CHAT_PROVIDERS:
        return (
            f"{spec}: chat runs over the Messages API, so its provider is one of "
            f"{', '.join(CHAT_PROVIDERS)} (CLAUDE.md § 4)"
        )
    profile = is_profile_model(spec.model_id)
    if spec.provider == "bedrock-invoke" and not profile:
        return (
            f"{spec}: bedrock-invoke takes an inference-profile ID "
            f"({', '.join(PROFILE_PREFIXES)}); any other ID is sent to Mantle"
        )
    if spec.provider == "bedrock-mantle" and profile:
        return (
            f"{spec}: an inference-profile ID is sent over InvokeModel, so write "
            f"bedrock-invoke:{spec.model_id}"
        )
    return None
