---
status: proposed (2026-12-15)
---

# Model calls go through Pydantic AI's model layer

Every model call already goes through `llm/client.py` (CLAUDE.md § 2), but that module speaks
three wire formats: the Anthropic Messages shape on Mantle and InvokeModel, Converse's own shape
over boto3, and each embedding family's own body. Callers speak them too. `agent/loop.py` builds
Anthropic `tool_use`/`tool_result` blocks and stores them in `messages.content`; `llm/tools.py`,
`discover`, `extract`, `judge` and `curation_judge` build Converse `toolSpec`/`toolResult`
dicts; `eval/curation.py` reads Anthropic blocks back. Moving one purpose to another provider, or
another transport, means a new outcome mapper in the client *and* a rewrite of its callers.

We put **Pydantic AI's model layer** between `llm/client.py` and the SDKs, and make its message
types the one vocabulary callers speak. Model choice becomes a config value naming a provider and
a model; the provider-specific request and response shapes live in Pydantic AI.

## What we use, and what we don't

Only the facade, never the framework:

| Used | Where |
|---|---|
| `pydantic_ai.direct.model_request` / `model_request_stream` | `llm/client.py` only |
| `Model` classes and providers: `AnthropicModel` + `AnthropicProvider` (over our `AsyncAnthropicBedrock`/`Mantle` clients), `BedrockConverseModel` + `BedrockProvider` (over our boto3 client) | `llm/client.py` only |
| `Embedder` + `BedrockEmbeddingSettings` | `llm/client.py` only |
| `ModelSettings` (`max_tokens`, `temperature`, `tool_choice`, `thinking`) and the provider settings (`anthropic_cache_messages`, `anthropic_cache_instructions`, `bedrock_cache_messages`) | built in `llm/client.py`; callers pass the unified keys only |
| Message types: `ModelRequest`, `ModelResponse`, `UserPromptPart`, `TextPart`, `ThinkingPart`, `ToolCallPart`, `ToolReturnPart`, `RetryPromptPart`, `ModelMessagesTypeAdapter` | everywhere: the shared vocabulary |
| `ToolDefinition`, `ModelRequestParameters` | callers build `ToolDefinition`s; the client builds the parameters |
| `pydantic_ai.exceptions.ModelAPIError` / `ModelHTTPError` | wherever a model failure is caught |

Not used, and banned by `tests/test_boundaries.py`: `Agent` and anything under
`pydantic_ai.agent`, toolsets, capabilities, `pydantic_graph`, durable execution, `pydantic_evals`,
`Agent.instrument_all`, the `logfire` extra, `genai-prices` for cost, and Pydantic AI's retrying
transport. The loop stays ours (§ 7), cost stays `pricing.yaml`'s, tracing stays ours (below).

## Decisions

1. **The client's surface becomes provider-neutral.** `LlmClient` keeps its role and its
   recording; its methods change shape:

   ```python
   async def request(self, *, purpose, model: ModelSpec, messages: list[ModelMessage],
                     system: str | None = None, tools: Sequence[ToolDefinition] = (),
                     settings: ModelSettings | None = None) -> ModelResponse
   @asynccontextmanager
   async def stream(self, *, purpose, model, messages, system=None, tools=(), settings=None
                    ) -> AsyncIterator[StreamedResponse]
   async def embed(self, *, purpose, model, text, input_type) -> list[float]  # unchanged
   ```

   `create_message`, `stream_message` and `converse_message` go. `system` is set as the
   instructions of the copy that is sent, so it is never stored in history and a prompt change
   reaches open conversations, as today.

2. **A model is named `provider:model_id`.** `CHAT_MODEL`, `EXTRACT_MODEL`, `EMBED_MODEL` and
   `JUDGE_MODEL` take a `ModelSpec`, parsed in `config.py`:

   | Prefix | Built as | Today's equivalent |
   |---|---|---|
   | `bedrock-invoke:` | `AnthropicModel` over `AsyncAnthropicBedrock` | `create_message` with a `global.` ID |
   | `bedrock-mantle:` | `AnthropicModel` over `AsyncAnthropicBedrockMantle` | `create_message` with an `anthropic.` ID |
   | `bedrock-converse:` | `BedrockConverseModel` over the `RUNTIME_CONFIG` boto3 client | `converse_message` |
   | `bedrock-embed:` | `Embedder` over the same boto3 client | `embed` (recorded as `bedrock-invoke` today) |

   A new provider (Anthropic API, Claude Platform on AWS, another vendor) is a new row and a
   factory branch in `llm/client.py`, and nothing else. The prefix is what `llm_calls.provider`
   records. The first three are that column's values today. `bedrock-embed` is new: embeddings
   go over InvokeModel and are recorded as `bedrock-invoke` today, beside chat. Embedding needs
   its own prefix because it is built as an `Embedder`, not a `Model`. So embedding rows written
   before step 4 carry `bedrock-invoke`, later ones `bedrock-embed`, and a query over embedding
   cost selects on `purpose = 'embed'`, not on provider. The bare ID is what `pricing.yaml`,
   Terraform IAM, `llm_calls.model` and the extraction markers key on: **the prefix never goes
   into a model ID that is stored**, or every page would look extracted by another model and be
   paid for again.

3. **Recording stays in the client, from `ModelResponse`.** The pacer, the span, the row and the
   "unpriced model fails before spending" check are unchanged. What maps where:

   | `llm_calls` | From |
   |---|---|
   | `input_tokens` | `usage.input_tokens - cache_read_tokens - cache_write_tokens`: Pydantic AI counts cache tokens *inside* `input_tokens`, our `Usage` outside |
   | `cache_creation_input_tokens` | `cache_write_tokens`, split 5m/1h by `cache_write_1h_tokens` |
   | `cache_read_input_tokens` | `cache_read_tokens` |
   | `stop_reason` | `provider_details['finish_reason']` (raw: `tool_use`, `max_tokens`), not the normalised `finish_reason` |
   | `request_id` | AWS's `x-amzn-requestid` where we can read it (step 0), else `provider_response_id`; on failure from `ModelHTTPError.headers` |
   | `error_type` | the exception's class, now `ModelHTTPError` and its categories |

   A stream that breaks records `stream.usage` as reported so far, replacing `_outcome_so_far`.
   A response with no usage (`unmeasured_requests`) is a `MissingUsageError` row, as today.

4. **No Pydantic AI instrumentation.** Every call passes `instrument=False`. Its `gen_ai` spans
   would log message bodies for every purpose, and the extraction and judge bodies hold venue
   text (§ 1). Our `llm.{purpose}` span with `body_attributes`' masking stays the only one;
   `gen_ai.system` comes from the spec instead of the hard-coded `aws.bedrock`.

5. **Chat settings are unified keys, provider keys only where unavoidable.** The loop asks for
   `thinking=<effort>`, `max_tokens` and, on the last round, `tool_choice='none'`. The client adds
   what the cache layout needs for the model's provider: `anthropic_cache_messages=True` (the
   breakpoint `cached_tail` placed) and `anthropic_cache_instructions=True` (`static_prefix`'s)
   on Anthropic models; never `anthropic_cache`, which InvokeModel refuses. `cached_tail` and
   `static_prefix` go. Haiku 4.5's "no effort, no adaptive thinking" (§ 5) becomes "the
   extraction callers send no `thinking`".

6. **Forced tools are provider-neutral.** `llm/tools.py` keeps its pattern and loses Converse:
   `forced_tool` returns a `ToolDefinition` (same `flat_schema`), the call sends it with
   `tool_choice=[name]`, `tool_calls` reads `ToolCallPart`s (`args_as_dict()`), `merged_input`
   is unchanged, and `with_failed_result` appends the `ModelResponse` and one `RetryPromptPart`
   per call (the "answer every call" rule, now independent of Converse).
   `validation_feedback` is unchanged. `stopReason == "max_tokens"` becomes
   `finish_reason == "length"`.

7. **Conversations are stored as Pydantic AI messages.** One `messages` row per `ModelMessage`,
   `content` its `ModelMessagesTypeAdapter` JSON, still `json` not `jsonb`. A new
   `messages.format` column (`anthropic` | `pydantic-ai`) marks the rows; the migration ends every
   open conversation, so old rows are kept for reading but never replayed. Conversations already
   end daily, so nothing a user would notice is lost. `eval/curation.tool_uses` reads
   `ToolCallPart`/`ToolReturnPart` pairs; `ToolResult.block` becomes `ToolResult.part`, a
   `ToolReturnPart`, with errors as `RetryPromptPart`.

8. **Pin Pydantic AI exactly.** The cache now depends on Pydantic AI turning the same history
   into the same bytes every turn (`.claude/rules/cache.md`), and that mapping can change in any
   release. `pydantic-ai-slim[anthropic,bedrock]==X.Y.Z`; an upgrade is its own PR that reruns
   the wire tests and the live cache check.

## Constraints amended

- **§ 2:** "never construct a model client" extends to `Model`, providers, `Embedder` and
  `pydantic_ai.direct`. `test_boundaries.py` and the `claude-review.yml` wording get both lists.
- **§ 4:** "Amazon Bedrock; chat is Claude-only" becomes "Bedrock today; chat is Claude-only
  until `eval-curation` shows another model as good". The provider becomes config; the rule
  stays, as a check in `config.py` instead of in the code's shape. Relaxing it is its own ADR:
  the cache layout and the thinking settings are Claude-specific, and § 6 would need restating
  per provider.
- **§ 5:** stays true; it now describes the settings the client builds, not params callers pass.
- **§ 6:** the breakpoint is `anthropic_cache_messages`, not `cached_tail`. Same layout.

## Considered options

- **Keep the hand-written transports.** They work, and the client already routes on the ID.
  Rejected: each new provider costs a transport, an outcome mapper and a new message shape in
  every caller, which is the coupling this ADR removes.
- **Pydantic AI's `Agent`.** Rejected: it owns the tool loop, its retries and its output
  validation, so § 7's hand-counted cap and `iteration_count` would be inferred from its run
  rather than enforced, and its instrumentation would need taming (§ 1).
- **Our own provider protocol with hand-written adapters.** The same seam, but we would write and
  maintain every provider's mapping, thinking-signature replay and streaming included.
- **LiteLLM.** An OpenAI-shaped facade: Anthropic thinking blocks and cache breakpoints pass
  through as extensions rather than first-class types, and it brings its own cost table.

## Risks

- **Byte-identical replay.** Thinking signatures, tool-call argument order and block order now
  come from Pydantic AI's mapping. Step 0 checks it offline; the live check is
  `cache_read_input_tokens > 0` from turn two of a conversation past 4096 tokens.
- **`tool_choice='none'` might drop the tool definitions** instead of sending `tool_choice:
  none`. That changes the prefix, so the capped final call would miss the cache: cost, not
  correctness. Step 0 says which.
- **Schema rewriting.** Pydantic AI may transform tool schemas per model profile, or add
  `strict`. Neither Bedrock endpoint takes `strict: true` (§ 5). The wire tests pin the schema
  sent; if extraction's Converse body changes, `EXTRACT_VERSION` is bumped on purpose.
- **SDK versions.** Pydantic AI needs `anthropic>=1.15`; we lock 1.7.0, pinned `<2` because 2.x
  sends an API version Bedrock refuses. 1.15+ is still 1.x, but it is a new SDK on the chat path
  and goes through Smoke on every transport. `httpx2` is shared, so no second HTTP stack.
- **The AWS request id.** On the Anthropic path `provider_response_id` is the message id
  (`msg_bdrk_…`), not the id AWS support asks for. Step 0 finds whether it is reachable
  (`provider_details`, or an `httpx2` response hook on the client we build); errors carry it in
  `ModelHTTPError.headers` either way.
- **Weight.** The slim package still installs `pydantic-graph`, `genai-prices` and `griffelib`.
  We use `pydantic-graph` and `griffelib` nowhere, and the boundary test keeps it that way.
  `genai-prices` is not unused: Pydantic AI reads every response's token counts through its
  provider data (below). Its prices never reach a row.

## Spike results

Step 0 was not run as a PR of its own. Step 2 adds the pin (`pydantic-ai-slim==2.81.0`, which
lifts `anthropic` from 1.7.0 to 1.17.0) and answers the questions the client depends on with wire
tests over `tests/llm_stub.py` (`tests/test_llm_client.py`). The other questions go to the step
that depends on them, with the same "if the answer is bad" column as the plan.

| # | Answer | Step |
|---|---|---|
| Q2 | `tool_choice='none'` sends `{"type": "none"}` and keeps `tools`: the capped call's prefix is unchanged | 2 |
| Q4 | Unified `thinking="medium"` on Opus 4.6 sends `thinking: {type: adaptive, display: summarized}` and `output_config.effort: medium`, no `budget_tokens`. `display` is new on our wire. It is Opus 4.6's default, and Smoke's chat legs now send `thinking="low"`, so the paid run proves InvokeModel takes it | 2 |
| Q5 | `instructions` become `system`. `anthropic_cache_instructions` marks it, and `anthropic_cache_messages` marks the last block of the last message and nothing else. No top-level `cache_control`. Each breakpoint is written `{"type": "ephemeral", "ttl": "5m"}`, where `cached_tail` wrote no `ttl`: the same 5-minute TTL, and Smoke proves InvokeModel accepts it | 2 |
| Q6 | `AnthropicModel` calls `beta.messages.create` with no `anthropic_beta` in the body. On InvokeModel the path is `/model/{id}/invoke`, as before. Smoke settles whether the endpoint agrees | 2 |
| Q7 | `provider_response_id` is the message id on the Messages paths and AWS's `RequestId` on Converse. The client reads AWS's header with an `httpx2` response hook on the SDK clients it builds (`llm/client.http_client`). Errors carry the header in `ModelHTTPError.headers`; on Converse the botocore `ClientError` is the error's `__cause__` | 2 |
| Q11 | A stream broken after its start raises `ModelAPIError`, and `stream.usage` still holds the input and cache tokens | 2 |
| Q1, Q9 | A `ThinkingPart` replays with its text and `signature` unchanged, in its place before the text and the tool call, and a call's arguments keep the order the model wrote them, streamed (arguments held as JSON text) or not, and after a JSON round trip through `messages`. Several `UserPromptPart`s in one `ModelRequest` go out as text blocks of one user message, in order, and so do `ToolReturnPart`s followed by `UserPromptPart`s (`tool_result`s, then `text`). On our wire, new for chat: every `tool_result` carries `is_error` and its content as a list of text blocks, non-final calls send `tool_choice: {type: auto}`, and the Anthropic profile drops pydantic's `title`s from the tool schemas. All of it is the same on every call, so the prefix holds from one call to the next; old conversations are ended by migration 0013 rather than replayed | 5 |
| Q3, Q8 | Q3: `strict=False` sends no `strict`, but the schema is rewritten: Pydantic AI's Bedrock profile drops every `title` keyword (property names stay). A forced tool that is the only tool resolves to `tool_choice: required`, sent as `toolChoice: {any: {}}` on Converse and `{type: any}` on the Messages API, where we named it. Everything else in the extraction body (system prompt, messages, inference settings, tool name and description) is the old one, so `EXTRACT_VERSION` moves to 4 for the titles and the tool choice. Q8: `RetryFeedbackPart` answers no call, so it cannot stand for a failed result; a `ToolReturnPart` with `outcome="retried"` does. Converse gets a `toolResult` with `status: error`, the Messages API a `tool_result` with `is_error: true`, each with our text alone, so the retry's messages are the old ones | 3 |
| Q10 | Yes: `BedrockEmbeddingModel(provider=BedrockProvider(bedrock_client=…))` sends `invoke_model` on our client. Titan v2's body is the old one, `{inputText, dimensions, normalize}`. Cohere v4's adds `truncate: "NONE"` and leaves out `embedding_types: ["float"]`; neither changes a vector (float is Cohere's default type, and NONE only refuses a text past 128k tokens). `usage.input_tokens` is the `x-amzn-bedrock-input-token-count` header, 0 when it is missing: the client makes 0 a `MissingUsageError` row, and Titan's body count is no longer a fallback. The result carries no AWS request id (Cohere's body `id` at most), so the client reads `RequestId` in a botocore `after-call` hook on InvokeModel. A refusal is a `ModelHTTPError` with the headers, so `error_type` names Pydantic AI's category (`ModelRateLimitError` for a throttle) | 4 |

Found on the way, and handled in the client:

- **A request without `max_tokens` is streamed.** Pydantic AI fills in the model's maximum output,
  the SDK refuses to send that unstreamed, and Pydantic AI then streams it. On an inference profile
  that needs `InvokeModelWithResponseStream`, which only chat is granted. `request` and `stream`
  refuse a call without `max_tokens`.
- **`error_type` names Pydantic AI's classes**: a 403 is `ModelAuthenticationError` on every
  transport, where it was `PermissionDeniedError` or `AccessDeniedException`. A query over
  refusals must match both until the old methods go.
- **Token counts are read through `genai-prices`.** `RequestUsage.extract` finds the provider in
  `genai-prices`' data and reads the counts with it, on the Messages and the Converse paths alike.
  When it cannot, because the data has no such provider or the extraction fails, it returns
  every count at 0, with at most a warning. The client treats a response with no input and no
  output tokens as a `MissingUsageError` row, as decision 3 does for missing usage. A
  `genai-prices` bump in the lock therefore reruns the client tests, like a Pydantic AI upgrade.
- Pydantic AI's version check runs only in its CLI. Its cost calculation (`genai-prices`'
  prices) runs only in its `Agent` and its instrumentation, neither of which we use.

## Plan

Each step is one PR. Steps 2 to 5 run old and new methods side by side; step 6 deletes the old.

| # | PR | Done when |
|---|---|---|
| 0 | **Spike: wire capture.** Add the dependency; tests that drive Pydantic AI over the existing `tests/llm_stub.py` SDK/boto3 fakes and assert the request bodies. Answers: thinking signature replay, `tool_choice='none'`, schema rewriting/`strict`, unified `thinking` on Opus 4.6 (adaptive, `output_config.effort`, no `budget_tokens`), `instructions` → `system` with its breakpoint, Converse `provider_response_id`, the AWS request id, `Embedder` usage and `bedrock_client` injection | each answer recorded in this ADR; a blocker turns it to `rejected` |
| 1 | **Spec and boundaries.** `ModelSpec` in `config.py`, prefixed defaults, `test_config.py` strips the prefix before comparing with `variables.tf`; `test_boundaries.py` bans the framework imports and allows the facade only in `llm/client.py` | CI green; `cli config` prints the specs |
| 2 | **Client on Pydantic AI.** `request` and `stream` built on the facade, with the recording table of decision 3; `instrument=False`; `smoke --via` takes `request`, `stream`, `embed` | `test_llm_client.py` covers each transport's row, error row and broken-stream row; Smoke green on the three chat-model prefixes (paid, minutes) |
| 3 | **Forced-tool callers.** `llm/tools.py`, `discover`, `extract`, `judge`, `curation_judge` on `request`; caller tests use `FunctionModel` behind a real `LlmClient`, so rows are still written | the extraction body for a fixture page matches step 0's capture, or `EXTRACT_VERSION` is bumped; `eval-extraction` on the gold set within noise of P2's numbers |
| 4 | **Embeddings.** `embed` on `Embedder`, recorded as `bedrock-embed`; `ingest/embedding`, `agent/tools.query_embedder`, `eval/retrieval_runner`; `test_smoke.py` expects `bedrock-embed cohere.embed-v4:0` | a Titan and a Cohere vector for the same text match the old path's (cosine > 0.999); Smoke green on `bedrock-embed:` |
| 5 | **Chat.** `agent/loop.py` on `stream`/`request` with `ModelMessage` history; `ToolResult.part`; `messages.format` and the migration that ends open conversations; `eval/curation.tool_uses`; `curation_runner` catches `ModelAPIError` | `test_agent.py`, `test_api.py` green; a live conversation past 4096 tokens reads the cache from turn two; `eval-curation` judged as sensible as the P3 sign-off |
| 6 | **Cleanup and docs.** Old methods, `cached_tail`, `static_prefix`, the Converse dict helpers and the direct `anthropic`/`boto3` imports outside the client factory go; AGENTS.md §§ 2, 4, 5, 6, `.claude/rules/{bedrock,cache,claude-api}.md`, `claude-review.yml`; status → accepted | `grep -rn "from anthropic\|converse_message\|create_message" src tests` finds only the factory |

Paid runs: Smoke ×4, one `eval-extraction`, one `eval-curation`, one cache check; record each
with `/record-run` in the current phase file.

## Not decided here

- Moving chat off Claude, or off Bedrock (the Claude Platform on AWS fallback of PLAN.md § 10):
  this ADR makes either a config change plus an eval, and leaves the decision to the data.
- Whether `pricing.yaml` should be checked against `genai-prices` in CI. It stays the source.
