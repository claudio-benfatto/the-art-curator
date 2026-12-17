"""The forced-tool pattern, shared by discovery, extraction and both judges.

Bedrock has no structured outputs on this endpoint (CLAUDE.md § 5). The closest equivalent is one
tool the model must call, whose input is validated with pydantic and, when invalid, handed back
as a failed tool result for one more try. These are the pieces of that exchange, in Pydantic AI's
message types (ADR 0002, decision 6); how many tries, and what to do when they run out, is the
caller's business.

Nothing here calls a model.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition


class ForcedTool(NamedTuple):
    """One tool and the settings that make the model call it: pass `definition` in `tools` and
    merge `settings` into the call's settings."""

    definition: ToolDefinition
    settings: ModelSettings


def flat_schema(output: type[BaseModel]) -> dict[str, Any]:
    """`output`'s JSON schema as one object: every `$ref` replaced by what it points at."""
    schema = output.model_json_schema()
    defs = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, list):
            return [inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            rest = {key: value for key, value in node.items() if key != "$ref"}
            return inline({**defs[node["$ref"].rpartition("/")[2]], **rest})
        return {key: inline(value) for key, value in node.items()}

    return inline(schema)


def forced_tool(name: str, description: str, output: type[BaseModel]) -> ForcedTool:
    """A tool whose input is `output`, which the model must call. `strict` is off: Bedrock's
    Messages endpoint has no strict tools (CLAUDE.md § 5), and the input is validated with
    pydantic instead."""
    definition = ToolDefinition(
        name=name,
        description=description,
        parameters_json_schema=flat_schema(output),
        strict=False,
    )
    return ForcedTool(definition, ModelSettings(tool_choice=[name]))


def tool_calls(response: ModelResponse) -> list[ToolCallPart]:
    """Every tool call of a response; none if the model answered in text."""
    return [part for part in response.parts if isinstance(part, ToolCallPart)]


def merged_input(calls: Sequence[ToolCallPart]) -> dict[str, Any]:
    """The input of every call in one reply, read as one answer. A forced tool can still be
    called more than once in a reply, with the answer split between the calls: exhibitions in
    one, events in the next (Miró, 2026-10-30). A list given in several calls is joined; any
    other key repeated keeps its first value."""
    merged: dict[str, Any] = {}
    for call in calls:
        for key, value in call.args_as_dict().items():
            if key not in merged:
                merged[key] = value
            elif isinstance(merged[key], list) and isinstance(value, list):
                merged[key] = merged[key] + value
    return merged


def validation_feedback(exc: ValidationError) -> str:
    """Location and message only. pydantic's default rendering echoes the input back, and a
    rejected string could be a quote from the page (CLAUDE.md § 1)."""
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'input'}: {error['msg']}"
        for error in exc.errors()
    )


def with_failed_result(
    messages: Sequence[ModelMessage], response: ModelResponse, error: str
) -> list[ModelMessage]:
    """`messages` plus the model's reply and `error` as the failed result of its tool calls: the
    conversation to send for the retry. Every call gets one, since the calls were read as one
    answer (`merged_input`), and Converse refuses a conversation that leaves any call unanswered
    (ValidationException, pilot run 2026-10-30).

    A failed result is a `ToolReturnPart` with `outcome="retried"`: Converse sends it as a
    `toolResult` with `status: "error"` and `error` as its only text, and the Messages API as a
    `tool_result` with `is_error: true` (ADR 0002, Q8). `RetryFeedbackPart` answers no call, so
    it cannot stand for one."""
    results = [
        ToolReturnPart(
            tool_name=call.tool_name,
            content=error,
            tool_call_id=call.tool_call_id,
            outcome="retried",
        )
        for call in tool_calls(response)
    ]
    return [*messages, response, ModelRequest(parts=results)]
