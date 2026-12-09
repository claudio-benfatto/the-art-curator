# CLAUDE.md

Operational guidance for Claude Code working in this repo. Scope, rationale and build order live in [PLAN.md](PLAN.md).

## What this is

The Art Curator: an LLM art curator for Catalunya. Ingests venue/exhibition data, learns user taste implicitly from chat, replies with curated geographically-ordered itineraries. **v1 is a proof of concept**, not a product.

## Hard constraints

These are not style preferences. Violating any of them breaks a decision that was made deliberately.

### 1. Never persist third-party prose

The copyright posture is **facts from GRAF, prose from nobody**. GRAF's descriptive text and venue-site prose are copyrighted; facts are not.

- **Do not add a description/summary/body column to any GRAF-sourced table.** If a schema change seems to need one, it is the wrong schema change.
- `acf.desc_ca` / `desc_es` / `desc_en` from the GRAF API are **read-and-discard**. Never write them to Postgres, never put them in a prompt that produces stored output, never log them anywhere persistent. The same goes for `content` / `excerpt` on events and `description` on terms and users: `graf.scrub()` drops all of them from every response before validation.
- **Third-party prose must not enter the repository either.** Fixtures are scrubbed at capture (`sync-graf --record`), and `test_no_verbatim.py` scans `tests/fixtures/` for banned keys. Prose in a pushed commit means a history rewrite.
- Venue-page text lands in `venue_pages.raw_text` with a **7-day TTL**: all visible text (`pages.page_text`: no markup, nav, asides and footers included; only scripts, styles and other never-rendered elements removed) from up to 8 exhibition/agenda pages per venue. Not the main-body `extract()`: it drops the dates, which sit in page headers and sidebars. Not `html2txt`'s default cleaning either: it removes any div whose class contains "footer", which on FUGA and Sala Parés was the listing itself. A listing page's numbered same-site links land in `venue_pages.links` under the same TTL: link text is third-party too, the purge NULLs both, and a CHECK refuses links without `raw_text`. That table is a processing cache, not a corpus. The purge job is not optional.
- Embeddings are computed **only from our own summaries** (summary, themes, media: `ingest/embedding.document`), never from `raw_text`, titles or GRAF prose. Never feed third-party text into a persistent vector store (this rules out Bedrock Knowledge Bases over venue pages).
- What survives extraction is an **LLM-written original summary** plus `source_url`. The extraction prompt forbids reproducing spans longer than ~25 words.
- `tests/test_no_verbatim.py` enforces this. Do not skip or weaken it.

Exhibition/event **titles are persisted** — they are needed as dedup identifiers. Explicitly decided, not an oversight.

### 2. Every model call goes through `llm/client.py`

Token counts and cost are recorded *inside* the client wrapper. There is no code path that reaches a model without being recorded — that is what "observability is not an afterthought" means here architecturally.

- Never construct a model client (`AnthropicBedrockMantle`, `AnthropicBedrock`, boto3 `bedrock-runtime`) outside `llm/client.py`. CI greps for this.
- Never call `messages.create`, `converse` or `invoke_model` directly from application code.
- Every call — chat, extraction, embeddings, judge — writes a row to `llm_calls` with provider, model, tokens, cache hits, cost and latency.

### 3. The backend never knows what Telegram is

`api/` and `agent/` must not import or reference Telegram types. The bot is a client over `POST /chat`. A web client later should require zero backend changes.

Similarly, `queries/events.py` is the shared query module — it backs both the agent tools and the dev-time MCP server. Keep it free of agent or transport concerns.

### 4. Amazon Bedrock; chat is Claude-only

Bedrock gives multi-vendor models (incl. embeddings, which Anthropic doesn't offer) under one IAM/bill. **Chat stays on Claude** via the Messages API; extraction, judge and embeddings may use any Bedrock model.

Three transports, all behind `llm/client.py`. `create_message` routes on the model ID, so callers name a model and nothing else changes:

| Transport | Model ID | Used by |
|---|---|---|
| Mantle (`AnthropicBedrockMantle`) | `anthropic.claude-opus-5` | nothing today — **refuses every model for this account** (Current state) |
| InvokeModel (`AnthropicBedrock`) | `global.anthropic.claude-opus-4-6-v1` | chat (and the Sonnet 4.6 candidate). Same Messages shape, so tools, thinking and `cache_control` all work |
| Converse (boto3) | any profile ID | extraction, judge |
| InvokeModel (boto3, `embed`) | foundation-model ID, in-region | embeddings: Converse does not serve them, and each family has its own body |

Env-driven:

```
AWS_REGION=eu-west-1
CHAT_MODEL=global.anthropic.claude-opus-4-6-v1                 # InvokeModel; Opus 5 + Mantle blocked
EXTRACT_MODEL=global.anthropic.claude-haiku-4-5-20251001-v1:0  # Converse
EMBED_MODEL=                                                   # blank: no semantic ranking (left off at P3); cohere.embed-v4:0 if turned on
JUDGE_MODEL=                                                   # blank: CHAT_MODEL (eval-extraction --judge)
```

An inference-profile ID (`global.` …) selects the runtime endpoint; a bare `anthropic.` ID selects Mantle. `pricing.yaml` and the Terraform IAM are keyed on the exact ID the client sends, and `tests/test_config.py` checks the defaults against `infra/terraform/variables.tf` — a mismatch surfaces only as an IAM denial at runtime.

Global endpoint by default. Regional (EU) endpoints cost **+10%** — only switch for a data-residency reason.

**Not available on Bedrock** (don't design against them): Message Batches endpoint, structured outputs on the Messages endpoint, MCP connector, programmatic tool calling, task budgets, server-side refusal `fallbacks` (use the SDK's client-side fallback), Models API, cache diagnostics. Bedrock's own batch inference exists but drops tool use/structured output and needs ~100+ records per job, so **extraction runs on-demand**.

**Settled — do not re-litigate:** a Claude Max subscription cannot back this application. Per claude.com/pricing, *"API access is separate and billed independently. The Max plan is for Claude's web, desktop, and mobile interfaces."* It remains the right tool for *developing* here (prompt iteration, gold-set construction) — just not for serving users.

### 5. Current Claude API shape

Training priors on these are stale — several changed in 2025–26.

- **Opus 4.6 (chat today): `thinking: {type: "adaptive"}` must be set explicitly** — omitting it means no thinking, unlike Opus 5 where thinking is on by default. `budget_tokens` still works there but is deprecated; don't use it.
- **`effort` on Opus 4.6 is `low`/`medium`/`high`/`max`** — no `xhigh` (that arrived with Opus 4.7). Inside `output_config`, not top-level.
- Opus 5 (if access returns): `thinking: {type: "adaptive"}`, and **never `budget_tokens`** — removed, returns 400.
- **Haiku 4.5 is different:** no `effort` (errors), no adaptive thinking. Extraction runs Haiku with thinking off.
- **No assistant prefill** — 400 on Opus 5. Use tool schemas or system-prompt instructions.
- **No structured outputs / `strict: true` on Bedrock's Messages endpoint.** Validate every tool input and extraction output with pydantic; on failure return a `tool_result` with `is_error: true` (chat) or retry once (extraction).
- Parse tool inputs with `json.loads()`. Never string-match the serialized input.
- **A forced tool is not called exactly once.** Haiku 4.5 sometimes splits one answer over several calls in a reply, sends a list as its JSON text, or leaves an empty list out, and repeats it at temperature 0. `llm/tools.merged_input` reads the calls as one answer, and a retry must answer *every* call or Converse refuses it (`ValidationException`).

### 6. Cache layout

**A breakpoint at the end of the conversation, moved every turn** — `cached_tail(messages)` in `llm/client.py`. Caching is a prefix match, so that one breakpoint covers tools, system prompt and every earlier turn.

```
tool definitions → system prompt → conversation … [breakpoint on the last block]
```

This replaces the original design (one breakpoint on the static prefix + top-level automatic caching), which the current transport and model rule out:

- **InvokeModel has no top-level `cache_control`** — it's a Mantle-only feature. `create_message` raises if you pass it with a profile model, because the alternative is a silently uncached conversation.
- **Opus 4.6's minimum cacheable prefix is 4096 tokens**, and our static prefix is ~2.5k. A breakpoint on the prefix alone would cache **nothing**. `static_prefix()` still marks it, which costs nothing and starts working if chat moves back to a 512-minimum model.

So caching begins only once a conversation passes 4096 tokens. Early turns pay full price — expected, not a bug.

Verified 2026-09-23 on Opus 4.6: a 7k-token prefix wrote 7015 tokens, and the next call read all 7015.

Never put `datetime.now()` or a per-request ID before the breakpoint. Verify with `usage.cache_read_input_tokens`; if it stays zero across turns, something in the prefix is varying.

Minimum cacheable prefix is model-dependent and **not monotonic across generations**: Opus 5 is 512; **Opus 4.6 and Haiku 4.5 are 4096**. The extraction prompt plus its tool schema is ~3.5k tokens (measured 2026-10-29), so it **silently never caches** — no error, just `cache_creation_input_tokens: 0`. Cost estimates already assume this; don't hunt for a hit that cannot exist.

TTL is 5 minutes by default. The 1-hour TTL costs 2× on write and needs three reads to pay off — measure the start-to-start gap before switching.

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
- **CI never calls a model.** Tests stub `llm/client.py`. A live Bedrock smoke test is a separate `workflow_dispatch` job, run on purpose because it costs money.
- **CI never calls GRAF either** — fixture tests replay recorded responses. `graf.yml` is the one live job: manual (plus PRs that edit it), no AWS, a throwaway database; it syncs twice and checks the P1 floors and idempotency in SQL.
- **AWS auth from Actions uses GitHub OIDC** with a role declared in Terraform. Never store long-lived AWS keys as repo secrets.
- `terraform apply` runs only from `main`, behind a protected GitHub environment that needs manual approval.
- Use plain `gh` commands when interacting with github. No command pipes such as `echo "pushing code" | gh ...` as they are not allowed in the sandbox.
- Pin third-party actions to a commit SHA.

## The GRAF API

WordPress REST, no auth, `robots.txt` permits everything outside `/wp-admin/`. Counts are as of 2026-10-02 and drift — assert floors against live GRAF, exact numbers only against fixtures.

| Endpoint | Count | Notes |
|---|---|---|
| `/wp-json/wp/v2/event-venues` | 570 | Venue taxonomy terms. Geo + address, **no URL**. 568 on 09-18 |
| `/wp-json/wp/v2/users` | 158 | Venue profiles; 146 have `url`, **nothing geographic** |
| `/wp-json/wp/v2/events` | 56–104 | **Live window, not an archive** (104 on 09-18, 56 on 10-02) |

**A term is a space; a profile is an organisation.** Neither is enough alone, so `sync-graf` joins them per term (`ingest/matching.py`: slug → base slug → normalized name → guarded containment). The join is **many-to-one**: MACBA is one profile and four terms, which is why `venues.source_profile_id` is not unique (migration 0002). It is recomputed from scratch every run, as is `is_pilot`; the report's `contains` and `changes` blocks are what a human reviews.

**`event.author` is not a venue↔profile join.** Measured 2026-09-23: 10 of 38 (term, author) pairs disagree with the name join, because `Barcelona Gallery Weekend` authors events at six different galleries.

Gotchas:

- **`longtitude` is misspelled in their API.** The field is literally `longtitude`, not `longitude`. Latitude is spelled correctly. Both are strings.
- **14 terms sit at `0.000000 / 0.000000`.** They are stored with `geom = NULL`, never as a point in the Gulf of Guinea (constraint 8).
- The taxonomy's `rest_base` is `event-venues` (plural); the taxonomy *name* is `event-venue` (singular). Event objects carry `event-venues: [<term_id>]`.
- **`events` returns only the live window regardless of date filters.** Passing `start=2020-01-01` changes nothing. This is why `event_snapshots` exists and why nightly sync is load-bearing — history is unrecoverable if we miss it.
- Event `date` is `null`. Use `start` / `end` (ISO 8601 with offset).
- **An event (post `id`) has one or more occurrences** at `/events/{id}/occurrences`, each with its own `occurrence_id`, `start`, `end`. Hence `event_snapshots` (keyed on `source, source_event_id`) + `event_occurrences` (keyed on `source, source_occurrence_id`). On 2026-09-22 all 58 live events had exactly one occurrence — a multi-week show is one occurrence spanning its run. The list endpoint's `occurrence_id` is a **string**; `/occurrences` returns an **int**. The single-event endpoint omits it.
- **`/events` returns one row per occurrence**, so a post id can repeat across rows. Snapshots dedupe by post id.
- `per_page` maxes at 100, but **a page can come back short** (100 requested → 36 returned, `x-wp-total: 58`). Paginate by `x-wp-totalpages`, never by "page was not full" — and read it from the `Headers` object, since `dict(headers)` loses case-insensitivity.
- `modified_gmt` is naive UTC, `modified` is site-local; `_event_price-*` arrive as `""`; names and titles carry HTML entities. The full list of field traps is the `ingest/graf.py` docstring.
- Some venue `url` values point at Instagram. Those venues are `crawl_enabled=false` and stay facts-only.
- Use `curl` over `urllib` when probing — Cloudflare rejects some Python UAs. `sync-graf` uses `httpx2` with the `HTTP_USER_AGENT` setting; if Cloudflare starts challenging it, `graf.yml` goes red while fixture CI stays green.

Useful ACF fields on events: `event_category`, `_event_free`, `_event_price-min`, `_event_price-max`, `_event_web_{ca,es,en}`, `event_contact_email`, `is_online_event`, `date_text`, `register_deadline`. The `title_*` fields are usable; the `desc_*` fields are **not** (constraint 1).

## Stack & conventions

Python 3.12+, FastAPI, SQLAlchemy 2.0 + Alembic, Postgres 16 + PostGIS + pgvector, `anthropic[bedrock]` + `boto3` for models, `pydantic-settings` for config, Terraform for AWS infra, `typer` for the CLI, `httpx2` + `trafilatura` for crawling (`httpx2`, not `httpx`: it is what `anthropic` already pins), `python-telegram-bot` for the client, OpenTelemetry + Langfuse for tracing, `pytest`. Docker Compose for local infra through P3; AWS (RDS/Aurora) after. Keep Postgres behind a connection string so the move is a config change.

- All configuration through `config.py` / env. No hardcoded model IDs or endpoints. Prices live in `pricing.yaml`.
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
uv run alembic upgrade head

uv run python -m art_curator.cli smoke              # traced test call, verifies cost recording; --model, --via converse|messages|stream|embed
uv run python -m art_curator.cli sync-graf          # pull GRAF facts, snapshot events; --dry-run rolls back
uv run python -m art_curator.cli load-places        # barris, districts, municipalities from open data -> places; --dry-run
uv run python -m art_curator.cli discover           # find each pilot site's listing page (model calls); --venue, --dry-run
uv run python -m art_curator.cli crawl --pilot      # fetch pinned/accepted listing pages; purges first; --venue, --dry-run
uv run python -m art_curator.cli purge-pages        # NULL raw_text + links older than 7 days (crawl also does this)
uv run python -m art_curator.cli extract            # crawled pages -> exhibitions + art_events (model calls); purges first; --venue, --limit, --dry-run
uv run python -m art_curator.cli embed              # summaries -> pgvector with EMBED_MODEL, skips unchanged (model calls)
uv run python -m art_curator.cli eval-retrieval     # score the embedding candidates on eval/gold/retrieval.yaml (model calls); --model, --draft FILE
uv run python -m art_curator.cli eval-extraction    # score extraction + discovery against the gold set (model calls); --venue
uv run python -m art_curator.cli eval-extraction --draft FILE  # unconfirmed labels for the pages not labelled yet
uv run python -m art_curator.cli eval-extraction --judge  # also check every summary against its page (JUDGE_MODEL)
uv run python -m art_curator.cli eval-curation      # scripted conversations through the curator, scored (model calls); --scenario, --effort, --model, --semantic/--filters, --arm, --today, --no-judge, --transcript
uv run python -m art_curator.cli chat               # talk to the curator; resumes the open conversation; /new, /good, /bad, /profile, /forget; --user, --today
uv run python -m art_curator.cli chat --api http://127.0.0.1:8000  # the same conversation over HTTP, streamed
uv run uvicorn art_curator.api.main:app            # the HTTP API on 127.0.0.1:8000; will not start without API_TOKEN
uv run python -m art_curator.mcp_server             # dev MCP over queries/events.py (stdio); .mcp.json registers it

uv run pytest
docker compose up -d                                # full stack incl. api + bot
```

`mcp_server.py` is a dev-time MCP surface over `queries/events.py`, for interrogating the corpus from Claude Code while building the P2 gold set. It is **not** on the serving path, and `mcp` is a dev dependency. One read-only tool per query (venues, seeds, pages, exhibitions, art events, GRAF events, `llm_calls` cost), each in a `SET TRANSACTION READ ONLY` session against `DATABASE_URL`. **No tool returns `raw_text` or link text**: a page is its metadata (status, hash, word and link counts computed in SQL, whether the text is still held). `test_no_verbatim.py` checks every tool's output schema and fetches a page with planted markers through every tool; a new tool fails it until it is listed there. To read a page, open it in a browser.

`.claude/settings.json` is the shared Claude Code setup. Tests, `ruff`, `uv sync` and read-only commands run without prompting. Anything that spends money or changes shared state asks first, even when a local allow rule would cover it: the model-calling and live-fetching CLI commands, `terraform apply`/`destroy`/`import`/`state`, `alembic downgrade`, `gh pr merge`, force pushes, and edits to `test_no_verbatim.py` and `test_boundaries.py`. Two hooks run on every edit. `hooks/guard.py` refuses an edit that CI would fail on § 1 (prose keys in JSON fixtures), § 2 or § 3, using the patterns imported from those tests. `hooks/format.py` runs `ruff format` on the edited file. The guard fails open, so CI stays the real check. `tests/test_claude_hooks.py` covers the guard's wiring.

## Current state

**P1 is built (2026-10-02)**: PRs 11–16, breakdown in PLAN.md § 8. It is done when the `GRAF` workflow runs green against live GRAF; the last replayed live fetch (10-02) gave 570 terms, 556 with geometry, 156 joined (149 with a website, 1 ambiguous), 20/20 pilots (18 crawlable), 56 events. **P3 (agent loop, `/chat`, curation eval) is done, signed off 2026-12-03: PRs 26–36, numbers and decisions in PLAN.md § 8 (Sign-off).** A person judged 9 of 10 scenarios sensible. Chat stays on Opus 4.6 at effort `medium`, the loop keeps its cap of 4, and semantic ranking stays off.

**P2 is done**: PRs 17–25 are merged (polite page fetch + robots, two-pass discovery, `venue_seeds` + `cli discover`, `cli crawl` + `cli purge-pages`, extraction core, page links, `cli extract`, queries + dev MCP, gold set + `cli eval-extraction`, summary judge). `discover` reads a page, sends its text to Haiku and keeps only the verdict (enums and a count) in `venue_seeds`. Human decisions go in `ingest/seeds.yaml` (`pin` / `reject` per venue), never in the table. `discover` was run against the live pilots on 2026-10-07 and the sites it could not settle are pinned.

`crawl` is the first thing that writes `venue_pages.raw_text`. It fetches a venue's pins, or else its accepted seeds (a pin replaces them), and stores text and hash only for an `ok` page; `thin` / `blocked` / `robots` / `error` are a `status` (migration 0005) with both NULL, and `unavailable` is reported but never written. It purges text past 7 days before fetching, even on `--dry-run`, and exits 1 after committing if a listing 404s or redirects to the homepage. Run against the live pilots on 2026-10-08: 18 sites, 21 pages, 20 `ok` and 1 `thin` (Galería Alegría's splash page), Dilalica without a seed, no broken seeds; a second run left every hash unchanged. On 2026-10-29 CaixaForum answered 403 (`blocked`, left facts-only) and the other 19 listings were `ok`. Since PR 22 a crawl also fetches, once each, the own pages extraction named for shows that are not over (`kind = 'detail'`, after the listings, inside the 8-page cap).

`llm/extract.py` (PR 21) turns one page's text into `Exhibition[]` / `ArtEvent[]`. `cli extract` (PR 22) is what calls it. The model transcribes dates as written and names an item's own page by link number; `resolve_dates` infers the year from the fetch day and `longest_shared_run` caps what a summary may share with the page at 20 words. One retry per page, shared by validation and the guard. There are two prompts, by page kind: a listing records facts only, and only a show's own page gets `summary_en`, themes and media (`LISTING` / `DETAIL`). Changing either prompt or tool schema means bumping `EXTRACT_VERSION` (a test pins a hash of all four). `llm/tools.py` holds the forced-tool pieces that discovery and extraction share.

PR 21a (migration 0006) stores what extraction needs for that: `crawl` keeps an `ok` listing's numbered links in `venue_pages.links`, since `raw_text` has no URLs in it. Pages crawled before 0006 have no links until the next crawl.

`cli extract` (PR 22, migration 0007; `ingest/extraction.py`) sends a page to the model only when its `content_hash`, `EXTRACT_VERSION` or model differs from the markers its last extraction left on `venue_pages`, a failed page included, so an unchanged page is never paid for twice. It purges first, like `crawl`. What it finds goes to `exhibitions` (key: venue + `title_key`) and `art_events` (+ start date, `NULLS NOT DISTINCT`), facts plus our `summary_en` and nothing else that can hold a sentence. A show seen again takes each field's newest non-empty value, except `summary_en`, where the longer one stays. A failed page, or a listing that found items last time and none now (the third broken-seed sign), exits 1 after committing. First live run (2026-10-29, `EXTRACT_VERSION` 1, one prompt that described every item): 19 listings, 12 ok and 7 failed (4 cut off at 8192 output tokens, 2 over the 40-item cap, 1 year-only date), $0.72 or $0.038 a page, about 6× the old estimate (PLAN.md § 6). A second run made zero calls. Version 2 (facts-only listings, descriptions from a show's own page, merged tool calls) made detail pages $0.0105 a page but listings no cheaper ($0.76): facts are still ~107 output tokens an item and listings are archives. Version 3 keeps a listing's first 40 items in page order, since all 10 listings with rows run newest first, and reports a capped listing with nothing current. botocore's retries are off with a 300 s read timeout (`RUNTIME_CONFIG`), and a call the endpoint refuses stops the run after writing what was extracted. Version 3 ran on the pilots on 2026-10-30: 45 of 45 pages ok, none cut off, $0.69 ($0.015 a page, ~$0.022 a listing), and a second run made zero calls, which meets PR 22's done-when. **The database tests of `cli extract` have not run outside CI.**

PR 23 adds `queries/events.py` and the dev MCP server (above). Its database tests have not run outside CI either: the sandbox blocks the local Postgres socket.

PR 26 adds `search_events` and `get_events` to `queries/events.py`, and as MCP tools: exhibitions, art events and GRAF occurrences as one list, ids prefixed `x:` / `a:` / `g:`, runs, distances and the GRAF overlap rule all in SQL (rules in the section comment there; the same title is GRAF's whole, or up to its first ". ", since GRAF writes "Title. Artist"). GRAF titles have no stored `title_key`, so the overlap rule normalises **both** titles with one SQL expression (`_match_key`), never one in Python and one in SQL. **Its database tests have not run outside CI.**

PR 27 (migration 0008) adds `places` and `cli load-places`: Barcelona's 73 barris and 10 districts (Open Data BCN, CC BY 4.0; centroid computed by PostGIS) and 947 municipalities (IDESCAT/ICGC, Generalitat open licence; the municipal seat), replaced whole each load. Attribution is part of both licences: it is in `ingest/places.py` and printed by every load. `queries/events.resolve_place` turns a name into a point in SQL, places and venues with a point alike, through `_match_key` on both sides; rules in its section comment. `search_events(near=...)` uses it, and an unknown or ambiguous name raises `UnresolvedPlace` with candidates, each askable as "name, within" ("Canyelles, Garraf"). `places` is a facts-only table in `test_no_verbatim.py`. Its database tests passed locally. First live `load-places` (2026-11-10): 73 barris, 10 districts, 947 municipalities, 1030 rows; the resolver was checked on those downloads with all 600 live GRAF terms.

PR 28 adds `agent/`: `tools.py` (the `search_events` and `get_events` definitions, a pydantic model per input, `CuratorTools` running each call in a read-only transaction), `prompt.py` (the static system prompt, and `conversation_context`: today and a 14-day calendar in `SITE_TIMEZONE`, the first block of the first user turn) and `loop.py` (`Curator.turn`). An input that fails validation, names no tool, or that the query refuses (an `UnresolvedPlace` among them) goes back as an `is_error` tool result, never as an exception. The loop sends adaptive thinking, `CHAT_EFFORT` (default `medium`) and `cached_tail` on every call, runs at most 4 tool rounds and then makes one call with `tool_choice: none`; history is append-only, the response blocks replayed as `to_dict(exclude_none=True)` gave them, and a failed turn leaves the conversation as it was. A turn is one `chat.turn` span with `art_curator.iteration_count`, plus a `tool.<name>` span per call. `search_events` has no `lat`/`lon` for the model until a client sends a location (P5): any point it gave would be an estimate. `cli chat [--today YYYY-MM-DD]` is in-process (kept in the database since PR 29), and prints each turn's tool calls, rounds, tokens and cost from `llm_calls`. `anthropic[bedrock]` is pinned `<2` (PLAN.md § 9). Static prefix ~5.6k characters (prompt + tool schemas), ~7.3k since PR 30's `remember`, well under 4096 tokens. First live run (2026-11-11, Opus 4.6, effort `medium`): the § 1 question answered over the pilots, which meets PR 28's live done-when. Search then hydrate, 2 rounds, 3 calls, **$0.117**: input 2,194, cache read 6,800, cache write 10,237, output 1,530. Writes were 55% of the cost: call 1 is under 4096 tokens, call 2 writes the search result, call 3 reads it and writes the hydrated shortlist, which pays off only if the next turn comes within 5 minutes. The reply offered to check opening hours, which no tool holds; the prompt now says so. It also leaned on what the model knows of artists ("Casas is known for…"), ran to nine items, and its route order is not geographic. Those three are left to PR 31's scenarios rather than tuned on one run. Its database tests have not run outside CI.

PR 29 (migration 0009) keeps conversations: `users` (`client`, `external_id`), `conversations` (the frozen context block and its `day`), `messages` (one row per API message) and `feedback` (`good`/`bad`, one a reply). `agent/store.py` (`ConversationStore`) loads the user's open conversation, or opens one, before every turn and appends what the turn added, so the loop itself stays in memory and any process can serve the next turn. **`messages.content` is `json`, not `jsonb`**: `jsonb` reorders keys, a tool call's input would come back in another order, and the replayed request would stop matching the cached one. A conversation ends after 6 h without a turn or once its `day` is over in `SITE_TIMEZONE`, and a partial unique index allows one open conversation a user. Every row of a turn carries its `trace_id`; the turn's last assistant message carries `iteration_count` and is what feedback rates. A turn cut off after its tool results is completed by the next text, which updates that one row. `cli chat` resumes across runs, as `--user` (default `local`, client `cli`); `/new` closes the conversation and `/good`, `/bad` rate the last reply. `users`, `conversations`, `messages` and `feedback` are classified in `test_no_verbatim.py`. Its database tests passed in CI. Live (2026-11-13): a turn resumed in a new `cli chat` run within 5 min read the cache, which meets PR 29's done-when.

PR 30 (migration 0010) adds `profile_facts` and `agent/profile.py`: the `remember(topic, fact, replaces?)` tool writes one short English fact under a topic from `PROFILE_TOPICS`. Append-only: `replaces` marks the old fact `superseded_by` the new one in the same statement that checks it is the user's and still live, and a refusal (`UnknownFact`) rolls the new fact back. `remember` is the only tool that writes, so `CuratorTools` is now bound to one user and runs a read-only transaction for every other tool. A new conversation's context block lists the live facts with their ids; a fact remembered mid-conversation shows only through its tool result until the next conversation, since re-rendering would edit the prefix. `ConversationStore.forget` deletes the user's facts and conversations (messages and feedback cascade) and keeps the `users` row. `cli chat` adds `/profile` and `/forget`. `profile_facts` is classified in `test_no_verbatim.py`, and `remember` is listed there as a tool that reads nothing. Its database tests passed locally. Live (2026-11-18, `cli chat`): one message remembered taste and area in the same round as the search (no extra round), and not the weekend plan; the next conversation searched near Poblenou unasked; "I've moved to Gràcia" replaced the area fact; `/forget` emptied the profile. That meets PR 30's done-when. Turns cost $0.128, $0.108 (new conversation: cache write 9.9k) and $0.021 (cache read 20.5k, input 4). Two faults are left to PR 31's scenarios, as with PR 28's: after the move it did not search again and judged distances itself ("a short trip down", CLAUDE.md § 8), and it twice said a show ending Saturday 11-21 "closes Friday", with the calendar in context.

PR 31 adds `eval/curation.py` (scenarios, grounding, report; pure), `eval/curation_runner.py` (the conversations, the SQL checks) and `llm/curation_judge.py`, behind `cli eval-curation`. The scenarios are `eval/gold/curation.yaml`: 10 conversations, 15 turns, written by people, kept small on purpose (~$1.90 a run with the judge; the noise rerun goes `--no-judge`). A scenario never names a show; each turn carries relative dates (`saturday`, `today+13`) and the hard constraints the user set (dates, area as place + km, free, kinds, `ends` for "what closes"), which carry over to later turns, plus per-turn checks: `searches` (a search the tool refused does not count), `searches_near` (some search measured from within 1.5 km of a place: where the user is when they set no distance, checked in PostGIS) and `remembers` (exactly those topics, so `[budget]` also fails on a remembered one-off area; never `language`, which nothing reads). Each scenario runs in memory as a throwaway `users.client = 'eval'` user with the scenario's profile, deleted afterwards (cascade), so a run leaves only `llm_calls`; each turn is its own trace. An item is **named** when a title the tools returned appears in the reply (`title_key`, whole words), or a piece of it at ". " of two words or more that no other title has, whole or within it; once per item across its two GRAF titles; a translated title is not counted. Named items are checked **by `search_events` itself**, one wide search per constraint, so the check tests the curator, not the SQL. The judge (one Converse call per scenario, `JUDGE_MODEL`) gives taste fit and the reply's unsupported claims, which must be passages of the reply. The report gives named items, unsupported claims, off-constraint items, nearest-first order, checks, taste, the rounds distribution, truncation share, cost per exchange, cache share (counted only on calls after a 4096+ prefix) and p50/p95 latency; a Markdown transcript goes to the system temp dir for the human "sensible" read. The places of `area` and `searches_near` are resolved before any model call. A run is paced to `REQUESTS_PER_MINUTE` (`--per-minute`; `llm/client.RequestPacer` waits before a call rather than be refused, per model, and counts the last minute's `llm_calls` rows of other processes too, so a run started straight after another is not refused), and quota waits are left out of the latency it reports. First live attempt (2026-11-23): one scenario ran, then a 429 stopped the run, which is what the pacing is for. Baseline 2026-11-23, paced: numbers and faults in PLAN.md § 8. A pair of reruns after the prompt changes (same day) agree within noise except nearest-first order, which replies grouped by venue defeat; the judge's unsupported claims are about half false (PLAN.md § 8, Reruns). A third run after those changes met every check (32 of 32, nothing off constraint, $0.080 an exchange); what is left is a few slips of outside knowledge a run, among them an address invented for an item it never hydrated, now forbidden by the prompt (not measured). Tuning stops there: the P3 bar is the human sensible read.

PR 32 (Terraform) grants what P3 measures: `bedrock:InvokeModelWithResponseStream` on the chat model alone (for PR 33's stream), a chat candidate (`chat_candidate_model_ids`: Sonnet 4.6 via its `global.` profile, $3/$15 and a 1024-token cache minimum, so the ~2k-token static prefix caches on the first call) and two embedding candidates (`embed_candidate_model_ids`: Titan Text Embeddings V2 and Cohere Embed v4, called in-region in eu-west-1, one IAM grant each on the regional model ARN). Sonnet 4.6 and Cohere are sold through Marketplace, so they are in `bedrock_agreement_model_ids`; Titan needs no agreement. All three are in `pricing.yaml`. `LlmClient.embed` (one text, one vector of `EMBED_DIMENSIONS` = 1024 floats, either model, so one pgvector column holds both) is here instead of PR 35, because the Smoke workflow has to call the embedding models. It reads the token count from Bedrock's `x-amzn-bedrock-input-token-count` header (Titan also puts it in the body), and a response with neither is recorded as a `MissingUsageError` row, never as a free call. The Smoke workflow is a matrix with one leg per granted model and no inputs (`cli smoke --via converse|messages|embed`), and `tests/test_config.py` checks the matrix against the Terraform defaults and `pricing.yaml`. The gated CI apply has run (by 2026-11-20, the first through CI since the 09-23 laptop apply); the Smoke run (2026-11-29, run `46307629743`) is green on every leg but PR 33's: Cohere sends the token header, and the account can call Sonnet 4.6 ($0.000102 for 14 in / 4 out, as `pricing.yaml` predicts).

PR 33 adds `LlmClient.stream_message`: `create_message` streamed (an async context manager over the SDK's `messages.stream()`), same routing and one `llm_calls` row, written however the block exits. A block that exits normally drains what it left unread, so the row has the final usage; one that exits on an exception (a broken stream, a cancelled task, a closed generator: a client gone mid-reply) records what the stream had reported, `message_start`'s input and cache tokens and output only if a `message_delta` arrived. That undercounts output but never records a free call. `create_message` and `stream_message` share `_recording`, which now records on any `BaseException`, cancellation included. `Curator.events(..., stream=True)` yields `ToolRunning` (a tool is about to run), `TextDelta` (from every response, so words written before a tool call arrive too; thinking is not forwarded) and a last `TurnDone`; `turn()` drains the same loop unstreamed, so `cli chat` and the eval stay off the streaming grant, which the Sonnet candidate does not have. A streamed request body is byte-identical to the unstreamed one (InvokeModel moves `stream` into the URL), so either path reads the other's cache. The Smoke workflow gains a `chat streamed` leg (`--via stream`): one leg per IAM grant, and the chat model has two. Its first Smoke run (2026-11-29) failed: InvokeModel sends its request id as `x-amzn-requestid`, not the `request-id` header the SDK reads, so a streamed message had no id to fall back on. The client now reads either header off the response, on both paths (unstreamed InvokeModel rows had `request_id` NULL until then), and the stub sends InvokeModel's. Smoke re-ran green after the fix (2026-11-29, run `46308703427`).

PR 34 adds `api/main.py` (FastAPI) and `clients/api.py`. `POST /chat` runs a turn on `Curator.events` and streams it as SSE: `status` (a tool is about to run), `text`, then `done` (`message_id`, `iteration_count`, `stop_reason`) or `error`; the turn is saved just before `done`, so a failure or a disconnect saves nothing. FastAPI's native SSE sends a keep-alive comment every 15 s of silence and runs the generator in one task, so a disconnect cancels it mid-await (recorded by `stream_message`). `POST /feedback` rates a reply by the `message_id` `done` gave, only within the user's own conversations (`ConversationStore.rate_reply`). A user is `/users/{client}/{user}`, two opaque strings, never our id: `GET`/`DELETE …/profile` (show, forget) and `DELETE …/conversation` (what `/new` does). Every route wants `Authorization: Bearer $API_TOKEN`; without the setting the API refuses to start. `clients/api.py` (`CuratorApi`) is the HTTP client `cli chat --api URL` uses and the bot will: the same user (`client = cli`), so a conversation begun in-process carries on over HTTP. Over `--api`, `/good` and `/bad` rate the last reply of that session, and the summary line has no cost (costs stay on the server). `test_boundaries.py` now requires `api/` to exist and checks that `agent/` imports no transport, `api/` no client, and `clients/` nothing of the backend. Compose `api` (`docker/api/Dockerfile`, port on 127.0.0.1 only) reads `.env` and mounts `~/.aws` read-only; `.dockerignore` keeps `.env` out of the image. Tests reach the app through `httpx2.ASGITransport`, in the test's own event loop, so nothing listens on a port. **Its database tests have not run outside CI, the image has not been built, and it has not run live.**

PR 35 (migration 0011) is semantic ranking, built ahead of its gate (PLAN.md § 8, Semantic ranking): it changes nothing until `EMBED_MODEL` is set. `exhibitions` and `art_events` gain `embedding` (pgvector `vector(1024)`, the `pgvector` package's SQLAlchemy type, exchanged with asyncpg as text), `embed_model` and `embedded_hash`, all three or none (CHECK). `cli embed` (`ingest/embedding.py`) embeds every item with a summary from `document(summary_en, themes, media)` (never the title), one call an item, and skips an item whose text hash and model match its markers. With `EMBED_MODEL` set, `curator_for` (`agent/loop.py`, used by `cli chat`, `/chat` and the eval) gives the curator `RANKED_TOOL_DEFINITIONS`: `search_events` takes `query` (English words), which `QueryEmbedder` embeds as a query, and `search_events` keeps the `limit` rows closest to it, rows without a vector of that model last, then lists them nearest first as before. A query the endpoint cannot embed is an `is_error` result telling the model to search without it. Unset, the tools sent are byte-identical to PR 34's. `eval-retrieval` (`eval/retrieval.py`, `retrieval_runner.py`) embeds the pool and the ~20 queries of `eval/gold/retrieval.yaml` per candidate in memory and reports recall@5, recall@10 and MRR on the confirmed queries; `--draft` pools both candidates' top 8. The 20 queries are labelled (2026-11-30: 74 labels over a pool of 66 items with a summary, from both candidates' top 8 plus 7 a person added; tours, school workshops and openings that only name a show are not labels). `eval-retrieval` chose Cohere Embed v4 (MRR 0.86 against Titan's 0.76, 2026-11-30) and `embed` embedded the 66 items, but the `eval-curation --filters` / `--semantic` A/B showed no gain (the model passed a `query` in 5 of 14 searches), so `EMBED_MODEL` stays blank. `--semantic` refuses to start if nothing is embedded with that model. `embed` and `eval-retrieval` are paced like `eval-curation` (`--per-minute`, default `REQUESTS_PER_MINUTE`): unpaced, on 2026-11-29, Titan was refused after ~70 calls in 13 s and Cohere after ~10. The MCP server's `search_events` has no `query`: it makes no model calls. **Its database tests have not run outside CI.**

PR 24 is built: `eval/extraction.py` (gold set, matching, scores, report; pure) and `eval/runner.py` (each labelled page's text, the model calls). The gold set is `eval/gold/extraction.yaml`: facts only, each page pinned to the `content_hash` it was labelled against, `confirmed: true` only once a person has checked every item on the live page. A page is scored from its stored text if the hash matches, else from a fresh fetch if *that* matches, else reported stale; the eval writes nothing but `llm_calls` and the purge. `--draft` writes extraction's answers as unconfirmed labels, which are never scored; a long listing is drafted `partial` (first 10 of each kind), which counts towards recall and the fields but not precision, since its later finds were never checked. The labels are in (2026-11-09: 36 pages, 14 venues, 200 items) and PR 24's done-when is met; the baseline and what it got wrong are in PLAN.md § 8. Precision moves between 1.00 and 0.78 run to run on one MACBA page alone, so compare a prompt change across more than one run. Its database tests passed locally.

PR 25 adds `llm/judge.py` and `eval-extraction --judge`: after extraction, each page with summaries goes to `JUDGE_MODEL` (blank: the chat model, already in IAM and `pricing.yaml`) with the text they were written from, one forced-tool call per page over Converse, thinking off, one retry. A summary is *supported* or *unsupported*, and an unsupported one comes back with its claims, which must be word-for-word passages of the summary: a claim that is not, where a page quote would turn up, is refused like any invalid answer, so the report prints only our own text. The report adds the share supported, each unsupported claim, unjudged pages and the judge's share of the cost. A run the endpoint stopped is not judged. **Not run live yet**, and its database test has not run outside CI.

Event history accrues only where `sync-graf` runs against a database that is kept — the `GRAF` workflow's is thrown away. Until P6 schedules it, run it locally to keep snapshots.

**P0 is done, signed off 2026-09-23.** Scaffold, CI, Compose + db image, schema + Alembic, Terraform (applied), GitHub OIDC with a gated apply, pricing, `llm/client.py`, telemetry, `cli smoke`. All of `infra/README.md` is done, including steps 4 and 5.

The done-when was met twice, which matters because the two runs prove different things:

- **Locally** (`cli smoke`): Haiku 4.5 over runtime Converse, 14 in / 4 out, $0.000034 matching `pricing.yaml`, traced, one `llm_calls` row. Runs on developer credentials, which are broader than the app role — a local pass says nothing about IAM scope.
- **From CI** (Smoke workflow, run `35839097437`): same call, same cost, through the `smoke` environment's OIDC role, which carries the app's Bedrock policy. **This is the run that proves the least-privilege scope in `bedrock.tf` is actually sufficient.** Re-run it after any change to the model IDs or that policy.

Two things to know about the applied state:

- The 2026-09-23 apply was run **manually from a laptop**, and the two gated CI apply runs queued for the same commits were cancelled as redundant. PR 32's gated apply (by 2026-11-20) was the next one through CI, so the gated path has now run against the current state.
- `pricing.yaml` agreement is still self-consistency, not ground truth: `cli smoke` checks the recorded cost against the table, not against a bill. The 2026-09-23 calls are the first real datapoints to reconcile against AWS billing.

Telemetry (`obs/telemetry.py`) is plain OpenTelemetry — no Langfuse SDK. Every model call gets a span whose ids land on its `llm_calls` row. `LANGFUSE_ENABLED=true` exports spans to Langfuse over OTLP; the key defaults match the Compose `langfuse` service. Prompt/completion bodies go on spans only for `BODY_PURPOSES` (`chat`, `smoke`); extract and judge prompts carry venue-page text, so their bodies never leave the process (§ 1).

Tests use `tests/llm_stub.py`: the real `LlmClient` over a mock HTTP transport (Mantle and InvokeModel) and a botocore `Stubber` (Converse, embeddings). `stream_reply` queues a stream in the encoding the endpoint sends: AWS event-stream frames for InvokeModel, SSE for Mantle, optionally broken partway by an error frame.

`pricing.yaml` holds Anthropic list prices. The global endpoint bills at list: checked 2026-11-20 against the AWS Price List API for eu-west-1 (offer `AmazonBedrockFoundationModels`, `_Global` usage types) for Opus 4.6, Sonnet 4.6 and Haiku 4.5. The embedding prices come from the same API. Not yet checked against a bill.

DB tests create and drop their own throwaway databases on the `DATABASE_URL` server and skip if it's unreachable; CI sets `REQUIRE_DB=1` so they fail instead.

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

**P3 is the real checkpoint.** If the curator isn't good over 20 venues of data, scaling to 158 won't fix it. Don't build P4–P6 to avoid finding out.
