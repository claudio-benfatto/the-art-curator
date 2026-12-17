---
paths:
  - "src/art_curator/llm/**"
  - "src/art_curator/config.py"
  - "infra/terraform/**"
  - ".github/workflows/smoke.yml"
  - ".env.example"
  - "tests/test_config.py"
  - "tests/test_llm_client.py"
  - "tests/llm_stub.py"
---

# Amazon Bedrock (AGENTS.md § 4)

Bedrock gives multi-vendor models (incl. embeddings, which Anthropic doesn't offer) under one IAM/bill. **Chat stays on Claude** via the Messages API; extraction, judge and embeddings may use any Bedrock model.

Three transports, all behind `llm/client.py`. `create_message` routes on the model ID, so callers name a model and nothing else changes:

| Transport | Model ID | Used by |
|---|---|---|
| Mantle (`AnthropicBedrockMantle`) | `anthropic.claude-opus-5` | nothing today — **refuses every model for this account** (Current state) |
| InvokeModel (`AnthropicBedrock`) | `global.anthropic.claude-opus-4-6-v1` | chat (and the Sonnet 4.6 candidate). Same Messages shape, so tools, thinking and `cache_control` all work |
| Converse (boto3) | any profile ID | extraction, judge |
| InvokeModel (boto3, `embed`) | foundation-model ID, in-region | embeddings: Converse does not serve them, and each family has its own body |

Env-driven. Each model is `provider:model_id` (`llm/spec.py`, ADR 0002): `bedrock-invoke`, `bedrock-mantle`, `bedrock-converse` or `bedrock-embed`. A bare ID is refused at startup. Keep comments on their own lines in `.env`: dotenv reads `EMBED_MODEL=   # note` as the value `# note`.

```
AWS_REGION=eu-west-1
# InvokeModel; Opus 5 + Mantle blocked
CHAT_MODEL=bedrock-invoke:global.anthropic.claude-opus-4-6-v1
EXTRACT_MODEL=bedrock-converse:global.anthropic.claude-haiku-4-5-20251001-v1:0
# Blank: no semantic ranking (left off at P3); bedrock-embed:cohere.embed-v4:0 if turned on
EMBED_MODEL=
# Blank: the chat model's ID over Converse (eval-extraction --judge, eval-curation)
JUDGE_MODEL=
```

`request` and `stream` route on the spec's provider (ADR 0002 step 2). The older Messages methods, which chat still calls until step 5, pick the transport from the ID: an inference-profile ID (`global.` …) goes to the runtime endpoint, a bare `anthropic.` ID to Mantle. Config refuses a chat spec whose provider disagrees. `pricing.yaml` and the Terraform IAM are keyed on the exact ID the client sends, and `tests/test_config.py` checks the defaults against `infra/terraform/variables.tf` — a mismatch surfaces only as an IAM denial at runtime.

Global endpoint by default. Regional (EU) endpoints cost **+10%** — only switch for a data-residency reason.

**Not available on Bedrock** (don't design against them): Message Batches endpoint, structured outputs on the Messages endpoint, MCP connector, programmatic tool calling, task budgets, server-side refusal `fallbacks` (use the SDK's client-side fallback), Models API, cache diagnostics. Bedrock's own batch inference exists but drops tool use/structured output and needs ~100+ records per job, so **extraction runs on-demand**.

**Settled — do not re-litigate:** a Claude Max subscription cannot back this application. Per claude.com/pricing, *"API access is separate and billed independently. The Max plan is for Claude's web, desktop, and mobile interfaces."* It remains the right tool for *developing* here (prompt iteration, gold-set construction) — just not for serving users.

## Account access

**Bedrock access is partly blocked (2026-09-22), pending AWS.** `get-foundation-model-availability` reports `AUTHORIZED` / `AVAILABLE` — **that does not prove a model can be called.** Observed from the same account, credentials and region:

| Call | Result |
|---|---|
| Opus 5 — Mantle, and runtime (`global.` and `eu.` profiles) | 403 "not available for this account" |
| Sonnet 5, Opus 4.8, Opus 4.7, Haiku 4.5 — Mantle | 403, same message |
| Opus 4.6, Haiku 4.5, Nova Micro — runtime | works |

**Mantle is blocked account-wide, not per model.** Haiku 4.5 is the control: it has a Marketplace agreement and works on the runtime endpoint, yet Mantle still refuses it. Sonnet 5 was refused after its agreement was applied too.

**Opus 4.6 is allowed 5 requests a minute** (and 3M tokens a minute) on this account, checked 2026-11-23. One turn can make 5 calls, so a single user can be refused mid-turn. The 5 is a limit AWS set on this account, below the 10,000 default (2026-11-29), and **Terraform cannot raise it**: `RequestServiceQuotaIncrease` only takes a value above the default, so the 2026-11-28 apply asking for 50 was refused. An increase is a support case (`infra/README.md` step 6). `quotas.tf` only reads the quota, and `terraform output chat_requests_per_minute` shows the applied value; until it rises, `eval-curation` paces itself to `REQUESTS_PER_MINUTE`, which should match it.

AWS support (2026-09-23): access to the newest models "depends on additional eligibility factors… account usage history and continued engagement", is not permanent, and is reassessed as usage grows. Nothing we can configure — so **don't spend more time on Bedrock access**; the P1/P2 extraction work generates the usage that may lift it.

Consequences: chat runs on **Opus 4.6 via InvokeModel** (§ 4), with the cache layout in § 6. Switching back is `CHAT_MODEL` plus the Terraform `chat_model_id` — the client already routes on the ID. If a newer model is still out of reach when chat quality is judged at P3, the fallback is Claude Platform on AWS (PLAN.md § 10), which rewrites § 4 more deeply.

## Response details the client relies on

- InvokeModel sends its request id as `x-amzn-requestid`, not the `request-id` header the SDK reads. The client reads either, on both Messages paths.
- `embed` records the token count Pydantic AI's `EmbeddingResult.usage` gives. On Bedrock that is the `x-amzn-bedrock-input-token-count` header, the count Bedrock bills (Titan's count in the body is not read). On any provider, a response with 0 tokens is recorded as a `MissingUsageError` row, never as a free call.
- botocore's retries are off for extraction, with a 300 s read timeout (`RUNTIME_CONFIG`). A call the endpoint refuses stops the run after writing what was extracted.
