---
name: add-bedrock-model
description: Grant and wire up a Bedrock model end to end (a chat or embedding candidate, or a new CHAT/EXTRACT model), covering Terraform IAM and Marketplace agreement, pricing.yaml, config.py and .env.example, the Smoke matrix, tests/test_config.py, then a gated apply and a Smoke run. Use when adding, swapping or trying a model on Bedrock.
argument-hint: "[model-id] [role: chat | extract | chat-candidate | embed-candidate]"
disable-model-invocation: true
---

# Add a Bedrock model

Add $ARGUMENTS. This has come up for Sonnet 5, the move of chat to Opus 4.6, and the P3 candidates (Sonnet 4.6, Titan V2, Cohere Embed v4). Every file below must agree on the **exact** model ID. A mismatch isn't caught anywhere else: the app role's IAM just denies the call at runtime (`.claude/rules/bedrock.md`, `.claude/rules/terraform.md`).

Read `.claude/rules/bedrock.md` first, including the account-access table. Mantle is refused for this account, and `AUTHORIZED`/`AVAILABLE` from `get-foundation-model-availability` doesn't prove a model can be called. Chat stays Claude-only (AGENTS.md § 4).

## 1. Settle the IDs

| Role | Endpoint | ID the client sends | ID Terraform takes |
|---|---|---|---|
| `chat`, `extract`, `chat-candidate` | runtime, `global.` inference profile | `global.<catalog id>` | `<catalog id>` (no `global.`) |
| `embed-candidate` | runtime InvokeModel, in-region (eu-west-1), no profile | `<foundation-model id>` | the same |

Find the catalog ID with a read-only call (allowed by AGENTS.md § 9):

```bash
aws bedrock list-foundation-models --region eu-west-1 --query 'modelSummaries[].modelId'
```

Find out whether the model is **sold through Marketplace**: third-party models like Anthropic's and Cohere's are, and Amazon's own (Titan, Nova) aren't. A Marketplace model needs an agreement before the smoke role's first call, because that role can't subscribe on first use.

## 2. Change the code (one PR)

Work through every row that applies to the role. Each is a place a past addition had to touch.

| File | What to change | For |
|---|---|---|
| `infra/terraform/variables.tf` | `chat_model_id` / `extract_model_id` default, or append to `chat_candidate_model_ids` / `embed_candidate_model_ids`. Keep the comment above the variable current (why this model, its price) | all |
| `infra/terraform/variables.tf` | append the catalog ID to `bedrock_agreement_model_ids` with a one-line reason in the comment | Marketplace-sold |
| `infra/terraform/bedrock.tf` | usually nothing: grants are generated from the variables. Streaming (`InvokeModelWithResponseStream`) goes to the chat model alone. Read the header comment if the role is new | check |
| `src/art_curator/llm/pricing.yaml` | an entry keyed on the **client** ID: input, output, cache columns (5-min write = 1.25× input, 1-hour = 2×, read = 0.1×). An embedding model has input only, and never cache columns. Cite the source in a comment: Anthropic list price, checked against the AWS Price List API (offer `AmazonBedrockFoundationModels`, `_Global` usage types, eu-west-1) | all |
| `src/art_curator/config.py` + `.env.example` | the default for `CHAT_MODEL` / `EXTRACT_MODEL`, with the same comment in both | chat, extract |
| `.github/workflows/smoke.yml` | one matrix leg per grant: `via: messages` for chat or a chat candidate, plus `via: stream` for the chat model; `converse` for extract; `embed` for an embedding model | all |
| `src/art_curator/eval/retrieval.py` | append to `CANDIDATES` | embed-candidate |
| `src/art_curator/llm/client.py` | only if the model family is new to `embed` (each family has its own request body) or needs a new transport | rare |

Then check the API shape and the cache minimum for the new model in `.claude/rules/claude-api.md` and `.claude/rules/cache.md`. Effort levels, adaptive thinking and the cacheable-prefix minimum all differ by model (Opus 4.6 and Haiku 4.5: 4096 tokens; Sonnet 4.6: 1024). If the model rejects a parameter the client sends, that's a client change in this same PR, with a stubbed test.

Run the fast checks, which cover every cross-file rule above:

```bash
uv run pytest tests/test_config.py tests/test_pricing.py tests/test_llm_client.py
uv run ruff check . && uv run ruff format --check .
terraform -chdir=infra/terraform fmt -check && terraform -chdir=infra/terraform validate
```

`test_config.py` checks the defaults against Terraform, the Smoke matrix against the grants, the retrieval candidates against the embed grants, and that every Smoke model is priced.

## 3. Apply and prove it

1. Open the PR. CI posts a `terraform plan` for `infra/` changes: read it and check that it adds only the expected grant (and agreement), nothing else.
2. After merge, the apply runs from `main` behind the protected environment, and **Claudio approves it**. Never run `terraform apply` yourself (it asks, per `.claude/settings.json`).
3. Dispatch the Smoke workflow. It costs a fraction of a cent per leg, so ask first:

   ```bash
   gh api -X POST repos/claudio-benfatto/the-art-curator/actions/workflows/smoke.yml/dispatches -f ref=main
   ```

   A leg passes when one real call is recorded with tokens, a trace id and the cost `pricing.yaml` predicts. A 403 "not available for this account" is the access block in `.claude/rules/bedrock.md`, not a bug: record it in that table and stop.
4. Record the Smoke run id and per-leg results with the `record-run` skill. Update `.claude/rules/bedrock.md` if the account-access table changed, and AGENTS.md Current state only if the chat or extract model changed.

## Don't

- Don't create or change anything in the AWS console or with a writing `aws` CLI call (AGENTS.md § 9).
- Don't add a grant without a Smoke leg, or a leg without a grant: `test_config.py` fails either way, and that's intended.
- Don't switch to a regional (EU) profile for convenience. It costs +10% and is only for data residency.
- Don't raise the requests-per-minute quota in Terraform. It's a support case (`infra/README.md` step 6).
