# AGENTS.md

Instructions for coding agents working in this repo. Scope, rationale and build order live in [PLAN.md](PLAN.md); what each phase built and measured lives in [docs/phases/](docs/phases/).

Code comments cite `CLAUDE.md § N` and `CLAUDE.md, Current state`: those are the numbered hard constraints and the Current state section below. Detail that matters only for some files lives in `.claude/rules/`, named under each constraint. Read the rule before working on those files if your tool does not load it.

## What this is

The Art Curator: an LLM art curator for Catalunya. Ingests venue/exhibition data, learns user taste implicitly from chat, replies with curated geographically-ordered itineraries. **v1 is a proof of concept**, not a product.

## Hard constraints

These are not style preferences. Violating any of them breaks a decision that was made deliberately.

### 1. Prose is stored only when its owner gave it to us

What prose may be stored depends on who owns it (ADR 0005). A tenant's own texts are theirs to give; GRAF's descriptive text and venue-site prose are copyrighted by others; facts are nobody's.

- **The canonical tables** (`venues`, `items`, `occurrences`, `places`) hold facts and short labels, and one column of prose: `items.description`, whose `description_origin` says whose it is. `owner` is the tenant's own text, stored, embedded and shown as given, and only where the tenant config's `owner_descriptions` is true; the loader refuses it elsewhere, and Catalunya runs false. `generated` is our summary of text we do not own. `attributes` hold short values only (`contract.py`).
- **A pipeline never marks third-party text `owner`.** Onboarding a tenant includes their confirmation that they own what they send.
- Exhibition/event **titles are persisted** — they are needed as dedup identifiers. Explicitly decided, not an oversight.
- `tests/test_no_verbatim.py` enforces both halves. Do not skip or weaken it.

**Third-party prose is never persisted.** These are the GRAF pipeline's rules, for GRAF's and venue sites' text:

- **Do not add a description/summary/body column to any GRAF-sourced table.** If a schema change seems to need one, it is the wrong schema change.
- `acf.desc_ca` / `desc_es` / `desc_en` from the GRAF API are **read-and-discard**. Never write them to Postgres, never put them in a prompt that produces stored output, never log them anywhere persistent. The same goes for `content` / `excerpt` on events and `description` on terms and users: `graf.scrub()` drops all of them from every response before validation.
- **Third-party prose must not enter the repository either.** Fixtures are scrubbed at capture (`pipeline graf sync --record`), and `test_no_verbatim.py` scans every `fixtures/` folder under `tests/` for banned keys. Prose in a pushed commit means a history rewrite.
- Venue-page text lands in `graf.venue_pages.raw_text`, and a listing's numbered links in `graf.venue_pages.links`, with a **7-day TTL**. That table is a processing cache, not a corpus, and the purge job is not optional. What text is kept, and why: `.claude/rules/venue-pages.md`.
- Embeddings are computed **only from an item's description** (our summary, or the owner's own text: ADR 0005), themes and media (`ingest/embedding.document`), never from `raw_text`, titles or GRAF prose. Never feed third-party text into a persistent vector store (this rules out Bedrock Knowledge Bases over venue pages).
- What survives extraction is an **LLM-written original summary** plus `source_url`. The extraction prompt forbids reproducing spans longer than ~25 words.

### 2. Every model call goes through `llm/client.py`

Token counts and cost are recorded *inside* the client wrapper. There is no code path that reaches a model without being recorded — that is what "observability is not an afterthought" means here architecturally.

- Never construct a model client (`AnthropicBedrockMantle`, `AnthropicBedrock`, boto3 `bedrock-runtime`) outside `llm/client.py`. CI greps for this.
- Never call `messages.create`, `converse` or `invoke_model` directly from application code.
- Every call — chat, extraction, embeddings, judge — writes a row to `llm_calls` with provider, model, tokens, cache hits, cost and latency.

### 3. The backend never knows what Telegram is

`api/` and `agent/` must not import or reference Telegram types. The bot is a client over `POST /chat`. A web client later should require zero backend changes.

Similarly, `queries/events.py` is the shared query module — it backs both the agent tools and the dev-time MCP server. Keep it free of agent or transport concerns.

And the core never knows a pipeline (ADR 0004). A pipeline lives in `pipelines/<name>/` and reaches the core only through `contract.py`, `ingest/load.py` and `llm/client.py`, plus the few modules `PIPELINE_MAY_IMPORT` in `tests/test_boundaries.py` names (settings, sessions, column helpers, `text.py`). Nothing outside `pipelines/` imports one: the CLI finds each pipeline's `cli` module and mounts it as `pipeline <name>`. `queries/` names no source: whatever rule one source needs runs in its pipeline, before the batch.

### 4. Amazon Bedrock; chat is Claude-only

Bedrock gives multi-vendor models (incl. embeddings, which Anthropic doesn't offer) under one IAM/bill. **Chat stays on Claude** via the Messages API; extraction, judge and embeddings may use any Bedrock model.

- All model IDs come from env (`CHAT_MODEL`, `EXTRACT_MODEL`, `EMBED_MODEL`, `JUDGE_MODEL`), and `create_message` routes on the ID. `pricing.yaml`, the Terraform IAM and `tests/test_config.py` are keyed on the exact ID the client sends.
- Global endpoint by default. Regional (EU) endpoints cost **+10%**.
- Several Claude API features are not on Bedrock (Message Batches, structured outputs on Messages, MCP connector, programmatic tool calling, and more): don't design against them. Extraction runs on-demand.
- **Settled, do not re-litigate:** a Claude Max subscription cannot back this application.

Transports, env defaults, the full list of what Bedrock lacks and the account's access: `.claude/rules/bedrock.md`.

### 5. Current Claude API shape

Training priors are stale here. Opus 4.6 needs `thinking: {type: "adaptive"}` set explicitly and never `budget_tokens`; Haiku 4.5 takes no `effort` and no adaptive thinking; there is no assistant prefill and no `strict: true`, so validate every tool input and extraction output with pydantic. The full list: `.claude/rules/claude-api.md`.

### 6. Cache layout

One breakpoint at the end of the conversation, moved every turn (`cached_tail(messages)` in `llm/client.py`). Never put `datetime.now()` or a per-request ID before it. Opus 4.6 and Haiku 4.5 cache only past 4096 tokens, so early turns pay full price and extraction never caches: expected, not a bug. Why, and how to verify: `.claude/rules/cache.md`.

### 7. The agent loop is capped at 4 tool iterations

Hard client-side count, enforced in `agent/loop.py`, with `iteration_count` on every trace. The cap bounds cost and latency; the metric is the evidence for whether the loop is needed at all. If traces show the overwhelming majority of exchanges are search → hydrate → answer, the loop can collapse to a workflow — but that is a decision made from data, not a guess.

Manual loop, ~60 lines. Not the beta Tool Runner, not Managed Agents, not the Agent SDK.

### 8. The model does no arithmetic

Dates and distances are computed in Postgres/PostGIS, where they are exact. `search_events` returns compact rows; `get_events` hydrates the shortlist. If the model is doing date math or distance estimation, the tool surface is wrong.

### 9. AWS infrastructure is Terraform, only

Every AWS resource (IAM roles and policies, RDS/Aurora, S3, scheduled jobs, networking) is declared in `infra/terraform/`. This starts in P0: the IAM policy that grants Bedrock access is the first resource.

- **No console or ad-hoc `aws` CLI creation** of anything that persists. Read-only CLI calls for inspection are fine.
- If a change is needed, change the `.tf` code and `terraform apply`. Never hand-edit a resource that Terraform manages. If drift is found, fix it by importing or reconciling in code, not by clicking.
- Remote state in S3 with locking. Never commit `*.tfstate`, `.terraform/` or `*.tfvars` containing secrets.
- Least-privilege IAM: the app's role gets `bedrock-mantle:CreateInference` / `bedrock:InvokeModel` scoped to the configured model ARNs only.
- The rare step Terraform cannot express (e.g. bootstrapping the state bucket) goes in `infra/README.md` as a numbered manual step. It is never done silently.

### 10. CI is GitHub Actions

All CI lives in `.github/workflows/`. No other CI system, and no checks that only run on someone's laptop.

- **On every PR:** `ruff`, `pytest` against a Postgres + PostGIS + pgvector service container, the model-client grep (constraint 2), `tests/test_no_verbatim.py` (constraint 1), and `terraform fmt -check` / `validate` / `plan` when `infra/` changes.
- **CI never calls a model.** Tests stub `llm/client.py`. A live Bedrock smoke test is a separate `workflow_dispatch` job, run on purpose because it costs money. The one exception is `claude-review.yml`: Claude reviews each non-draft PR against this file, through the Anthropic API rather than Bedrock, so it never touches the app's quota or `llm_calls`. It is advisory, not a required check.
- **CI never calls GRAF either** — fixture tests replay recorded responses. `graf.yml` is the one live job: manual (plus PRs that edit it), no AWS, a throwaway database; it syncs twice and checks the P1 floors and idempotency in SQL.
- **AWS auth from Actions uses GitHub OIDC** with a role declared in Terraform. Never store long-lived AWS keys as repo secrets.
- `terraform apply` runs only from `main`, behind a protected GitHub environment that needs manual approval.
- Use plain `gh` commands when interacting with github. No command pipes such as `echo "pushing code" | gh ...` as they are not allowed in the sandbox.
- Pin third-party actions to a commit SHA.

Account notes for Terraform (Smoke after IAM changes, the quota): `.claude/rules/terraform.md`.

## Stack & conventions

Python 3.12+, FastAPI, SQLAlchemy 2.0 + Alembic, Postgres 16 + PostGIS + pgvector, `anthropic[bedrock]` + `boto3` for models, `pydantic-settings` for config, Terraform for AWS infra, `typer` for the CLI, `httpx2` + `trafilatura` for crawling (`httpx2`, not `httpx`: it is what `anthropic` already pins), `python-telegram-bot` for the client, OpenTelemetry + Langfuse for tracing, `pytest`. Docker Compose for local infra through P3; AWS (RDS/Aurora) after. Keep Postgres behind a connection string so the move is a config change.

- All configuration through `config.py` / env. No hardcoded model IDs or endpoints. Prices live in `pricing.yaml`. What is the tenant's (name, timezone, prompt text, bot branding, `owner_descriptions`, `travel_times`) lives in the YAML file `TENANT_CONFIG` names (`tenant.py`), never in code: what `tenants/catalunya.yaml` renders is kept byte for byte in `tests/snapshots/` (`tests/test_tenant.py`).
- Async throughout the request path; the ingest CLI may be sync where it's simpler.
- Crawl politely: descriptive User-Agent, per-host delay, honour `robots.txt` via `urllib.robotparser`, cap ~8 pages per venue.
- Skip extraction when `content_hash` is unchanged. Re-extracting unchanged pages is the main avoidable cost.

## Commands

Managed with `uv`. Commands not yet implemented are the intended surface; update as they land.

```bash
uv sync                                             # create .venv from uv.lock
uv run ruff check . && uv run ruff format --check .
uv run python -m art_curator.cli config             # print effective settings

docker compose up -d db langfuse
uv run alembic upgrade heads                        # core + graf branches; a new tenant: core@head (no GRAF table)

uv run python -m art_curator.cli smoke              # traced test call, verifies cost recording; --model PROVIDER:ID, --via request|stream|embed
curl --data-binary @FILE .../ingest/batches         # the same load over HTTP, for a client in INGEST_CLIENTS; ?dry_run=true (README.md, "A new tenant")
uv run python -m art_curator.cli load FILE          # one batch (contract.py) -> canonical tables, then embeds what changed if EMBED_MODEL is set (model calls); --dry-run
uv run python -m art_curator.cli pipeline graf sync          # pull GRAF facts, snapshot events; --dry-run rolls back
uv run python -m art_curator.cli pipeline graf load-places   # barris, districts, municipalities from open data -> graf.places; --dry-run
uv run python -m art_curator.cli pipeline graf discover      # find each pilot site's listing page (model calls); --venue, --dry-run
uv run python -m art_curator.cli pipeline graf crawl --pilot # fetch pinned/accepted listing pages; purges first; --venue, --dry-run
uv run python -m art_curator.cli pipeline graf purge-pages   # NULL raw_text + links older than 7 days (crawl also does this)
uv run python -m art_curator.cli pipeline graf extract       # crawled pages -> exhibitions + art_events (model calls); purges first; --venue, --limit, --dry-run
uv run python -m art_curator.cli pipeline graf load          # graf.* -> batches (open-data, graf, venue-sites) -> canonical tables, then embeds as load does; --dry-run
docker compose exec -T db psql -U art_curator -d art_curator < src/art_curator/pipelines/graf/reconcile.sql  # after a load: canonical rows against graf.*, read-only; every ok is t
uv run python -m art_curator.cli embed              # summaries -> pgvector with EMBED_MODEL, skips unchanged (model calls)
uv run python -m art_curator.cli eval-retrieval     # score the embedding candidates on eval/gold/retrieval.yaml (model calls); --model, --draft FILE
uv run python -m art_curator.cli pipeline graf eval-extraction  # score extraction + discovery against the gold set (model calls); --venue
uv run python -m art_curator.cli pipeline graf eval-extraction --draft FILE  # unconfirmed labels for the pages not labelled yet
uv run python -m art_curator.cli pipeline graf eval-extraction --judge  # also check every summary against its page (JUDGE_MODEL)
uv run python -m art_curator.cli eval-curation      # scripted conversations through the curator, scored (model calls); --gold FILE (default: Catalunya's), --scenario, --effort, --model, --semantic/--filters, --arm, --today, --no-judge, --transcript, --prompt-label LABEL (a Langfuse version in place of git's)
uv run python -m art_curator.cli chat               # talk to the curator; resumes the open conversation; /new, /good, /bad, /profile, /forget; --user, --today, --at LAT,LON, --prompt-label LABEL (in-process only)
uv run python -m art_curator.cli chat --api http://127.0.0.1:8000  # the same conversation over HTTP, streamed; CLI_API_KEY
uv run python -m art_curator.cli prompt push         # agent/system_prompt.md -> a new Langfuse version, no label; skips if unchanged
uv run python -m art_curator.cli prompt pull         # the version labelled production -> agent/system_prompt.md; --label
uv run python -m art_curator.cli api-key NAME       # a new key for one client of the API, and its API_CLIENT_KEYS entry; stores nothing
uv run python -m art_curator.cli invite create      # a single-use code that admits one person to the API, shown once; --expires 7d|12h, --note
uv run python -m art_curator.cli user admit CLIENT USER  # admit someone without a code; user revoke CLIENT USER refuses them again
uv run python -m art_curator.cli user limit CLIENT USER 50  # their own daily turns in place of USER_TURNS_PER_DAY; default clears it
uv run uvicorn art_curator.api.main:app            # the HTTP API on 127.0.0.1:8000; will not start without API_CLIENT_KEYS
docker compose up -d --build api                    # the same API in Compose, paced to REQUESTS_PER_MINUTE; healthy once GET /health answers (README.md)
uv run python -m art_curator.clients.telegram_bot   # the Telegram bot, a client of the API; TELEGRAM_BOT_TOKEN, CURATOR_API_KEY
uv run python -m art_curator.mcp_server             # dev MCP over queries/ (stdio); .mcp.json registers it
uv run python -m art_curator.pipelines.graf.mcp_server  # dev MCP over the GRAF pipeline's tables (stdio); .mcp.json too

uv run pytest
docker compose up -d                                # full stack incl. api + bot
```

`mcp_server.py` is a dev-time MCP surface over `queries/` (`events.py`, `itinerary.py`), for interrogating the canonical tables from Claude Code while building gold sets. It is **not** on the serving path, and `mcp` is a dev dependency. One read-only tool per query (venues, the curator's `search_events` and `get_events`, `build_itinerary`, `resolve_place`, `llm_calls` cost), each in a `SET TRANSACTION READ ONLY` session against `DATABASE_URL`. The GRAF pipeline's working tables have their own server, `pipelines/graf/mcp_server.py` (its venues, seeds, pages, exhibitions, art events, GRAF events). **No tool returns `raw_text` or link text**: a page is its metadata (status, hash, word and link counts computed in SQL, whether the text is still held). `test_no_verbatim.py` checks every tool's output schema and fetches a page with planted markers through every tool; a new tool fails it until it is listed there. To read a page, open it in a browser.

## Current state

- **Phases.** P0 to P4 are done; P3 was signed off 2026-12-03, with 9 of 10 scenarios judged sensible by a person, and P4, the Telegram bot, on 2026-12-14. P5 is under way (`docs/phases/p5.md`; the Catalunya cutover, PR 48, was signed off 2026-12-23; PR 49, the example tenant, met its done-when 2026-12-24, with 4 of 5 scenarios judged sensible): a single-tenant core fed by ingestion pipelines, with GRAF as the first, and owner-supplied texts allowed (ADR 0004, ADR 0005; § 1 rewritten in PR 44, § 3's pipeline boundary in PR 45). Since PR 45 the GRAF code is a pipeline (`pipelines/graf/`), and `pipeline graf load` fills the canonical tables from its `graf` schema. Since PR 46 chat serves from the canonical tables, with one id space (`e:<occurrence id>`), so an instance must have run `pipeline graf load` before it serves. Since PR 47 a deployment needs `TENANT_CONFIG`, and the bot takes its branding from `GET /about`. PR 49 adds `POST /ingest/batches`, for the clients `INGEST_CLIENTS` names, and `examples/`, an invented tenant to copy. P6 is under way (`docs/phases/p6.md`): since PR 52 the curator offers an itinerary whenever it recommends two or more venues for one day, for every tenant, and calls `build_itinerary` once the person accepts or asks for one; its sign-off is PR 53. P3 was the real checkpoint: if the curator isn't good over 20 venues of data, scaling to 158 won't fix it.
- **Chat** runs on Opus 4.6 via InvokeModel at effort `medium`, and the loop keeps its cap of 4. Semantic ranking is built but off: `EMBED_MODEL` stays blank, since the A/B showed no gain.
- **Bedrock access is partly blocked.** Opus 5 and every Mantle call are refused for this account. Nothing we can configure, so don't spend time on it. Switching back is `CHAT_MODEL` plus the Terraform `chat_model_id`.
- **Opus 4.6 allows 5 requests a minute** on this account, and one turn can make 5 calls. The model-calling commands pace to `REQUESTS_PER_MINUTE`. Raising it is an AWS support case, not Terraform.
- **`anthropic[bedrock]` is pinned `<2`:** 2.x sends an API version Bedrock refuses for Opus 4.6 and Haiku 4.5.
- **Database tests** create and drop throwaway databases on the `DATABASE_URL` server and skip if it's unreachable; CI sets `REQUIRE_DB=1` so they fail instead. Several modules' database tests have only run in CI, because the sandbox blocks the local Postgres socket. The API image has been built and the API has run live in Compose, with the bot, since 2026-12-14 (P4 PR 41).
- **Event history** accrues only where `pipeline graf sync` runs against a database that is kept; the `GRAF` workflow's is thrown away. Until P7 schedules it, run it locally to keep snapshots.
- **`pricing.yaml`** holds Anthropic list prices, checked against the AWS Price List API but not yet against a bill.

## Keeping these docs current

A PR records what it built and measured in the matching `docs/phases/pN.md`, and changes PLAN.md only when a decision or the build order changes. Change this file only when a hard constraint, a command or a fact under Current state changes, and keep it, with CLAUDE.md, under 200 lines.
