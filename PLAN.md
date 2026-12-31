# The Art Curator — v1 Plan

Scope, decisions and build order. Operational rules (the things that are easy to get wrong) live in [AGENTS.md](AGENTS.md). What each phase built and measured lives in [docs/phases/](docs/phases/). Decisions that need more than a table row are ADRs in [docs/adr/](docs/adr/).

**Status:** P0 done, signed off 2026-09-23. P1 built — PRs 11–16 (§ 8); done when the `GRAF` workflow runs green against live GRAF. P2 done: PRs 17–25 merged (24's baseline 2026-11-09; 25's judge not run live yet). P3 done, signed off 2026-12-03: PRs 26–36 (§ 8, Sign-off); 9 of 10 scenarios sensible; chat stays on Opus 4.6 at effort `medium`, the loop stays, semantic ranking stays off. P4 done, signed off 2026-12-14: PRs 37–42 (`docs/phases/p4.md`); the bot streams, ranks from a shared location, rates and forgets, at $0.100 an exchange. P5: PRs 43–49 merged, both done-whens met by 2026-12-24 (`docs/phases/p5.md`), a single-tenant core fed by ingestion pipelines, GRAF as the first (ADR 0004, ADR 0005, both accepted 2026-12-21). P6 planned 2026-12-24: PRs 50–53 (`docs/phases/p6.md`), `build_itinerary` for every tenant. P6a planned 2026-12-25: PRs 54–56 (`docs/phases/p6a.md`), the curator's prompt in Langfuse (ADR 0006, accepted 2026-12-25).
**Last updated:** 2026-12-25 (rev. 26: P6a planned, the curator's prompt in Langfuse)

---

## 1. Goal

Answer *"I have Saturday afternoon in Barcelona, I like video art and installation, I'm near Poblenou — what should I see?"* with a curated, geographically-ordered itinerary, learning taste implicitly from conversation.

**v1 is a proof of concept.** The one question it answers: *is the curator actually any good?* No GDPR work, no public launch.

---

## 2. Decisions

| Area | Decision | Why | Rejected |
|---|---|---|---|
| First client | Telegram bot over a client-agnostic FastAPI `/chat` | Chat is the product's native shape; identity for free | Web-first (3–4× effort before first use) |
| Data sources | GRAF REST API for facts; LLM extraction from venue sites for prose. From P5 ([ADR 0004](docs/adr/0004-single-tenant-core-with-ingestion-pipelines.md)): one tenant per instance, fed by ingestion pipelines through one load contract; GRAF and the venue sites are the Catalunya tenant's pipeline | GRAF prose is copyrighted, facts aren't | GRAF-only; other aggregators (need entity resolution) — a second source is allowed if venues don't overlap ([ADR 0001](docs/adr/0001-event-sources-do-not-share-venues.md)) |
| Copyright | Facts from GRAF, prose from nobody — enforced in the schema. From P5 ([ADR 0005](docs/adr/0005-content-policy-by-ownership.md)): a tenant's own texts may be stored verbatim; third-party prose still never | See CLAUDE.md § 1 | Display-layer filtering |
| Crawl scope | ~20 pilot venues | Measure extraction accuracy before scaling | All 158 up front |
| Retrieval | SQL hard filters (date, PostGIS radius) → compact rows → hydrate shortlist | Exact filtering; shortlisting legible in traces | Stuffing 30–60 full records |
| Semantic ranking | pgvector over our own summaries, optional `query` on `search_events` — **built in P3, left off**: the A/B showed no gain (§ 8, Sign-off) | Taste and "more like X" queries; one SQL query with PostGIS | Bedrock Knowledge Bases for events (no geo radius; would persist third-party prose) |
| Agent | Manual loop, hard cap 4 tool iterations, `iteration_count` traced; kept at P3 sign-off | Refinement is the core interaction; cap bounds cost. 100 of 105 measured turns used ≤ 2 rounds, but a workflow saves no call (§ 8, Sign-off) | Fixed workflow; multi-agent |
| LLM provider | **Amazon Bedrock** | Multi-vendor models (incl. embeddings) under one IAM/bill; managed AWS services later | First-party API (Claude-only, no embeddings); Claude Max (cannot back an app) |
| Chat model | Claude Opus 4.6 via `AnthropicBedrock` (InvokeModel), effort `medium` — **Claude-only** | Newest Claude this account can call (§ 9); keeps Claude's native API shape. Beat Sonnet 4.6 and effort `low` at P3 (§ 8, Sign-off) | Opus 5 / Mantle (refused); model-agnostic chat via Converse |
| Other models | Extraction, judge, embeddings: any Bedrock model, env-selected | Bulk work; swap by measurement | — |
| Extraction mode | On-demand, not batch | Bedrock batch drops tool use/structured output, min ~100 records/job | Bedrock batch inference |
| Observability | OTel + `llm_calls` in Postgres + Langfuse, from P0 | Cost attribution can't be retrofitted | Adding later |
| User profile | Implicit, agent-written, append-only facts | Forms lie about taste | Onboarding questionnaire |
| Stack | Python, FastAPI, Postgres + PostGIS + pgvector | Scraping/LLM ecosystem; exact geo | TypeScript; SQLite |
| Hosting | Local Docker Compose through P3, AWS (RDS/Aurora) after | Don't pay for infra before the curator is proven | AWS from P0 |
| Cloud infra | Terraform only (`infra/terraform/`), from P0 | Reproducible, reviewable, no console drift | Console/ad-hoc CLI; CDK/CloudFormation |
| CI | GitHub Actions; OIDC to AWS; `plan` on PR, gated `apply` on `main` | Repo already on GitHub; no stored cloud keys | Other CI; long-lived AWS keys in secrets |
| Languages | Reply in user's language; English canonical in storage | Simple dedup and search | Fixed language list |
| Routes | Nearest-neighbour order, estimated travel times, a Google Maps link per leg. A tenant can plug in a router (`queries/travel.py`, `travel_times`) | The estimate is within 8 minutes of a real router on 13 Barcelona legs (2026-12-30), and calls no service | One routing engine for every tenant |

---

## 3. Architecture

```
graf.cat REST API ─┐
                   ├─► ingest ─► Postgres ────────► curator agent ─► FastAPI ─► Telegram
venue websites  ───┘   crawl +   PostGIS+pgvector   capped loop      /chat SSE   bot
                       extract   facts+summaries    + tools
                          │                            │
                          └──── Amazon Bedrock ────────┘   (Claude chat; extraction/embeddings any model)
                                       │
                                       └─► llm/client.py ─► OTel ─► llm_calls + Langfuse
```

Layering rules: backend never knows about Telegram · `queries/events.py` backs both agent tools and the dev MCP server · every model call (incl. embeddings) goes through `llm/client.py`.

```
.github/workflows/         CI: lint, tests, invariant checks, terraform plan/apply; manual smoke + live GRAF
infra/terraform/           all AWS resources (IAM for Bedrock in P0; RDS, S3, schedulers in P8)
infra/README.md            manual steps Terraform can't express
src/art_curator/
  config.py                pydantic-settings; model IDs, region, knobs
  db/                      models.py, session.py
  llm/client.py            the only model call site — Mantle (Claude) + bedrock-runtime (others), records cost
  llm/pricing.py           pricing.yaml → cost per call
  llm/extract.py           page → Exhibition[]
  llm/judge.py             summary faithfulness (P2) · curation_judge.py: taste + unsupported claims (P3)
  queries/events.py        shared query module (incl. search_events, get_events, resolve_place)
  queries/itinerary.py     P6: order of the stops, distances between them, maps link
  ingest/                  http.py, graf.py, matching.py, sync.py (P1) · crawl.py, discover.py, extraction.py (P2) · places.py, embedding.py (P3)
  agent/                   loop.py, tools.py, prompt.py, profile.py, store.py (conversations), location.py (P4), admission.py (invites), limits.py (daily cap and budget; ADR 0003)
  obs/                     telemetry.py
  eval/                    extraction.py, runner.py (P2) · curation.py, curation_runner.py, retrieval.py, retrieval_runner.py (P3)
  api/main.py              POST /chat (SSE), POST /feedback, /users/{user}/profile (GET, DELETE), /conversation (DELETE), /location (PUT, P4) and /admission (POST, ADR 0003)
  api/auth.py              client keys: the key decides the client (ADR 0003)
  clients/api.py           the HTTP client: cli chat --api (P3), the Telegram bot (P4)
  clients/telegram_bot.py  P4
  mcp_server.py            dev-time only
  cli.py                   smoke, sync-graf, discover, crawl, extract, eval-extraction · load-places, chat, eval-curation, embed, eval-retrieval · api-key, invite create, user admit, user revoke, user limit (ADR 0003)
```

---

## 4. Data model

Each table lands in the phase that first writes it — no speculative schema.

| Layer | Tables | Phase |
|---|---|---|
| Facts (source) | `venues` (`source`, source-scoped ids, name, address, `geom`, website/instagram URL, crawl flags) · `event_snapshots` (one row per event: `source`, source-scoped ids, venue, title, category, free, price range, URLs, first/last seen) · `event_occurrences` (start/end per occurrence, first/last seen) — **no description columns**; `source` is `"graf"` today, other event sources are additive | P0 |
| Derived (LLM) | `venue_pages` (url, status, `content_hash`, `raw_text`; **7-day TTL**) | P0 |
| | `venue_pages.links` (a listing's numbered same-site links; same TTL as `raw_text`) | P2 |
| | `venue_pages.kind` (listing/detail) + extraction markers (status, hash, `EXTRACT_VERSION`, model, item count; no text) | P2 |
| | `venue_seeds` (venue, listing URL, page type, confidence, dated-item count, language, status, model, `discovered_at`; no free text) | P2 |
| | `exhibitions` (venue, title, dates, artists, `summary_en`, themes, media, source_url, confidence, model, hash) · `art_events` (same + `exhibition_id`) | P2 |
| | `embedding` (pgvector, 1024) + `embed_model`, `embedded_hash` on both; all three or none | P3 (PR 35) |
| Reference | `places` (kind barri/district/municipality, source code, name, aliases, `within`, point; Open Data BCN CC BY 4.0 + IDESCAT/ICGC open licence) | P3 |
| User | `users` (`client`, `external_id`; `revoked_at`, `turns_day`, `turns_today`, `turns_per_day`, ADR 0003) · `conversations` (context block, `ended_at`) · `messages` (API content blocks as sent, `trace_id`, `iteration_count`) · `profile_facts` (append-only, `superseded_by`) · `feedback` | P3 |
| | `conversations.location` (shared point) + `located_at`; both or neither, dropped when the conversation ends | P4 (PR 38) |
| Telemetry | `llm_calls` (trace/span, provider, model, purpose `chat/eval_chat/discover/extract/embed/judge/smoke`, tokens incl. cache, cost, latency, stop_reason) | P0 |

`interactions` is dropped: `messages` + `feedback` cover what P3 and P4 read. So is `itineraries` (2026-12-24): `messages` holds each `build_itinerary` call with its result, and nothing else would read the table.

---

## 5. Agent tools

| Tool | Returns |
|---|---|
| `search_events(date_from, date_to, near? \| near_me?, radius_km?, closes_by?, kinds?, free_only?, query?, limit)` | Compact rows (~50 tok): prefixed id, kind, title, venue, start/end, `ends_in_days`, `distance_km`, `at_venue`, `is_free`, artists/media/themes; plus `total` matched. plus `near`, the place it resolved to. `query` only with `EMBED_MODEL` (PR 35) |
| `get_events(ids ≤ 10)` | `summary_en`, all facts, venue name/address/website, source/detail URL, price |
| `remember(topic, fact, replaces?)` | Profile fact id |
| `build_itinerary(ids ≤ 8, day, near? \| near_me?, start_time)` | At most 4 stops in order, one per venue: suggested arrival and stay, recorded start times, and the way from the stop before (walking distance and time, a Google Maps link). P6 (PR 52) |

The model does no date/distance arithmetic: dates are ISO strings read off a calendar, places are names resolved in SQL. A client's shared location reaches the search as `near_me`: the tool reads the stored point server-side and the model never sees coordinates (P4, PR 38). `get_venue` folded into `get_events` (§ 8, P3). `query` picks which rows survive `limit` (§ 8, P3, Semantic ranking).

---

## 6. Cost model

Assumptions: Bedrock global endpoint at Anthropic list price (verify in P0; regional EU endpoints +10%). The original extraction assumption, ~3.3k in / 0.6k out per page, was wrong by ~6×; the measured run replaces it.

**Extraction measured 2026-10-29** (`EXTRACT_VERSION` 1, 19 pilot listings, 25 calls): $0.72, **$0.038 a page**. Input 4.8k–24k tokens a call (median 9.7k, ~3.5k of it prompt + tool schema, so it never reaches Haiku's 4096-token caching minimum on its own). Output median 3.5k, and 4 calls cut off at 8192. Output was 64% of the cost: every show on a listing was described, and 82 of the 103 stored were over.

**Version 3, 2026-10-30: $0.015 a page across 45 pages, ~$0.022 a listing.** 45 of 45 ok (one after a retry), none cut off, no listing capped with nothing current; a second run made zero calls.

**Version 2, 2026-10-30** (facts only on listings, descriptions from a show's own page): listings $0.76 for 22 calls, no cheaper, and 2 still cut off at 16k. A listed item is still **~107 output tokens** (Pigment: 9,116 for 85 items); archive items had rarely carried a summary anyway. Listing cost scales with item count, and listings are archives: Pigment 77 of 79 over, ADN 78 of 81. **Detail pages: $0.0105 a page** (26 pages, 32 calls), which works. All 10 listings with rows run newest first, so version 3 keeps a listing's first 40 items in page order (§ 8, Extraction call). Expected, not measured: 40 exhibitions ≈ 4.3k output tokens, ~$0.03 with a 10k-token page; both lists full ≈ 10k, ~$0.06.

| Item | Estimate |
|---|---|
| Extraction, pilot initial | v1 $0.72 (19 listings); v2 $0.76 (listings) + $0.27 (26 detail pages); **v3 $0.69 for all 45 pages** (46 calls, none cut off), so ~$0.41 for the 19 listings at the v2 detail-page rate |
| Extraction, pilot nightly (~10% changed) | ~$0.07/night, ~$2/mo |
| Extraction, all 158 venues | ~8× the pilots: ~$5.5 initial, ~$16/mo nightly |
| Chat, Opus 4.6, compact + hydrate + caching | ~$0.05/exchange (same per-token price as Opus 5; caching starts only past 4096 tokens) — **likely low**: a first exchange of 3 calls is ~3k + 6k + 9k input tokens with nothing cached under 4096, ≈ $0.07–0.09 in + ~$0.04 out. **First live exchange (2026-11-11): $0.117**, 2 rounds, 55% of it cache writes (CLAUDE.md, Current state). **Measured at sign-off (2026-11-30): $0.078/exchange**, first turns $0.04–0.16, follow-ups $0.01–0.04; Sonnet 4.6 $0.045 (§ 8, Sign-off). **Telegram, live (2026-12-14): $0.100/exchange** over 12: a turn after a pause of over 5 minutes rewrites the expired cache, $0.15–0.24 (`p4.md`, Sign-off) |
| **PoC total** (300 exchanges + pilot extraction) | **~$32/mo** at the bot's measured $0.100 an exchange (~$25 at the eval's $0.078, ~$18 at $0.05) |

Embeddings are noise ($0.0004 to embed the pilots' 66 summaries with Cohere v4). Chat stays on Opus 4.6: Sonnet 4.6 is 43% cheaper but worse on the checks (§ 8, Sign-off).

---

## 7. Ingestion

1. **`sync-graf`** — venue terms (~570), profiles (158), events (live window, 56–104 → snapshot). Facts only. A term (space) is joined to a profile (organisation, carries the URL); the join and `is_pilot` are recomputed every run, never accumulated (CLAUDE.md § The GRAF API).
2. **`crawl`** — robots check, accepted seeds + detail URLs from extraction, ≤8 pages/site, all visible text, `content_hash` (§ 8).
3. **`extract`** — skip unchanged hash; schema-validated `Exhibition[]` with original English summary.
4. **`embed`** — embed `summary_en` + themes + media of every exhibition and art event with a summary, skipping unchanged text and model (P3).
5. **`resolve`** — match venue-extracted ↔ GRAF on venue + date overlap + fuzzy title.

**Pilot venues:** MACBA, Fundació Joan Miró, CaixaForum Barcelona, La Escocesa, ESPRONCEDA, àngels barcelona, ADN Galeria, Chiquita Room, ProjecteSD, Galeria Marc Domènech, RocioSantaCruz, Pigment Gallery, FUGA Gallery, Dilalica, ethall, Sala Parés, House of Chappaz, Galería Alegría, #plantauno, ACVic.
All 20 resolve; 18 have a crawlable URL — ProjecteSD (blank profile URL) and #plantauno (no profile) stay facts-only.

---

## 8. Build order

| Phase | Deliverable | Done when |
|---|---|---|
| **P0** | Compose (Postgres+PostGIS+pgvector, Langfuse), schema (facts, `venue_pages`, `llm_calls`), config, Terraform (state backend + least-privilege Bedrock IAM + GitHub OIDC role), GitHub Actions CI, instrumented Bedrock client, OTel + `llm_calls` | Smoke call to Haiku 4.5 (runtime Converse) traced with correct cost — Opus 5 / Mantle blocked pending AWS, see § 9 |
| **P1** | `sync-graf` | ~570 venue terms, ~556 with geometry (`0,0` → NULL); ≥145 joined to a website, ≤2 ambiguous; 20/20 pilots; a second run changes no ids, joins or `first_seen_at` |
| **P2** | `crawl` + `extract` + gold-set eval + dev MCP server | Extraction scored against ~30 hand-checked pages, re-runnable |
| **P3** | Agent loop, `/chat`, `cli chat`, profile, feedback, curation eval, pgvector ranking (gated) | `eval-curation` baseline (§ 8, P3 breakdown); cache hit >80% on calls past Opus 4.6's 4096-token minimum; cost within 2× estimate; `iteration_count` recorded; semantic ranking A/B'd, or skipped on measured evidence |
| **P4** | Telegram bot | Streamed replies, location, 👍/👎, `/forget`: a live phone session where drafts stream, a shared location ranks from that point, each press is one `feedback` row, `/forget` leaves no rows, and cost stays within 2× § 6 (`docs/phases/p4.md`) |
| **P5** | Single-tenant core: canonical model, load contract, tenant config, one bot per tenant; GRAF, crawl and extraction as the first ingestion pipeline (ADR 0004, ADR 0005) | Catalunya after the cutover meets P3's bar on the P3 scenarios; a new tenant from `examples/` migrates with no GRAF table, loads over HTTP and answers only from its own items, over its own bot (`docs/phases/p5.md`) |
| **P6** | `build_itinerary`, for every tenant | On the example tenant and on Catalunya: a one-day plan over 2+ venues comes as an ordered itinerary, its maps link opens on a phone with the right stops in order, and P3's bar still holds (`docs/phases/p6.md`) |
| **P6a** | The curator's system prompt edited in Langfuse, with a copy in git (ADR 0006) | A collaborator's edit is saved, scored, promoted, seen in a reply from the bot with no deploy, rolled back and pulled into git; with Langfuse down the API still starts and answers (`docs/phases/p6a.md`) |
| **P7** | Nightly scheduler + `venue_pages` purge | Unattended refresh; cache ≤7 days |
| **P8** | Move to AWS (RDS/Aurora, scheduled jobs) via Terraform, with ADR 0003's stage 2: API and bot in private subnets, the bot's token and key in Secrets Manager, log retention, a Bedrock budget alarm | `terraform apply` from clean builds the environment; app is a connection-string swap; only the bot can reach the API |

**P3 is the real checkpoint.** If the curator isn't good over 20 venues, scaling won't fix it.

**The bot comes before `build_itinerary`** (decided 2026-12-10). It needs nothing from the itinerary: it is a client over `POST /chat`, `/feedback` and the profile `DELETE`, all built in P3. The order also helps P6: the bot's shared location is what gives `build_itinerary` a real `start_lat`/`start_lon` instead of one the model estimated.

**The single-tenant core comes before `build_itinerary`** (decided 2026-12-21). Demos to art organisations need their own data, region and bot, and the itinerary needs none of that. It works the same over the canonical model, so P6 is not made harder.

### Phase breakdowns

Each phase's PRs, design decisions, baselines and sign-off are in `docs/phases/p0.md` to `p6a.md`, with what each PR built and measured. Citations such as `PLAN.md § 8, P3`, `§ 8, Dates` or `§ 8, Sign-off` refer to those files. A new phase gets its own file.

---

## 9. Open risks

- **Extraction accuracy** across heterogeneous sites — measured in P2, not discovered once the bot is in use (P4). A listing can lend one show a neighbour's dates (Stan Douglas, found in the P3 read, not by the gold set).
- **Unusable venue sites** — surveyed by hand 2026-10-03 (curl, our UA): **5 of 18** crawlable pilots stay facts-only. `blocked` (Cloudflare challenge): Fundació Joan Miró, CaixaForum. `thin` (JS-rendered): Dilalica, Sala Parés, Espronceda. Above the ~4 threshold; decided to accept the gaps rather than add a headless fetch. Robots allows our UA on all 18. P2 accuracy is measured over the other 13.
- **The gold set decays** — page text cannot outlive the 7-day TTL, so labels are pinned to a `content_hash` and go stale when a venue updates its page. Expect to re-label a few pages per month while extraction is being tuned.
- **Newest-model access on Bedrock** — AWS (2026-09-23): eligibility depends on account usage history, is reassessed as usage grows, and isn't configurable. Opus 5 refused everywhere; Mantle refused for every model, including Haiku 4.5 (which works on the runtime endpoint) and Sonnet 5 (agreement applied). **Worked around, not blocking:** chat on Opus 4.6, extraction on Haiku 4.5, both via runtime inference profiles. Revisit at P3; Claude Platform on AWS if quality demands a newer model.
- **No structured outputs on Bedrock's Messages endpoint** — tool inputs validated with pydantic, `is_error` + retry on failure.
- ~~**Langfuse SDK surface unverified**~~ — sidestepped 2026-09-22: no Langfuse SDK; plain OTel exports to its OTLP endpoint (`/api/public/otel/v1/traces`, verified against current docs). Not yet exercised against the running Compose instance.
- **p95 latency** with three round trips — measured 22–25 s at P3; effort `low` did not lower it (33 s). Next fallback: merge search + hydrate.
- **Coverage bounds the checkpoint** — 5 of 18 sites are facts-only, and the current shows sit at 12 venues. A scenario asking for an area with no pilot venue measures GRAF, not the curator; scenarios are placed where the data is, and that limit is stated with the P3 result. Measured at sign-off: 18 of 73 searchable items carry media, none from GRAF, so taste matching concentrates on the MACBA (§ 8, Sign-off).
- **Venue text reaches chat through our summaries** — `summary_en` is written by Haiku from venue pages, so a page could plant instructions in it. `remember` is the only tool that writes. The system prompt treats tool results as data, and profile facts are listed in the eval transcript for review.
- **Anthropic SDK 2.x** — sends an API version Bedrock refuses for Opus 4.6 and Haiku 4.5 (Messages path). Pinned below 2 in PR 28; lifted only with a move to a 4.7+ model.
- **GRAF's live event window** (56–104 events) — long-running shows depend on crawling.
- **Event history accrues only where `sync-graf` runs against a kept database** — locally, today; the `GRAF` workflow's DB is thrown away. Events that leave the window between runs are lost until P7 schedules it.
- **GRAF coverage** — 414 of 570 terms join no profile, so have no URL; 23 of 146 URL-bearing profiles join no term (mostly festivals/associations, but also `Galeria N2` ↔ `N2 Galeria`, `Fundació Vila Casas` ↔ `Museu Can Framis`). No pilot affected; an alias table if P2 needs them. Only 1 joined venue is Instagram-only.
- **The join is partly heuristic and recomputed each run** — 28 containment joins, and a GRAF rename can silently move a URL between venues. The `sync-graf` report lists both for review.
- **A second user on a 5-a-minute quota** — the bot is the first client that can run two turns at once, and one turn can make 5 calls. P4 paces the API's calls instead of letting the sixth fail, so a busy minute means a slow reply, not an error. More users means an AWS quota case (CLAUDE.md, Current state).
- ~~**Moving the live Catalunya instance**~~ (P5, PR 48; done 2026-12-23, every check reconciled) — its GRAF snapshot history cannot be fetched again. The transition is a migration plus a pipeline run, checked by reconciling counts in SQL and rerunning the P3 scenarios before the old query path goes; back up the database first.
- **An itinerary does not know opening hours** (P6) — no record holds them, so a stop may be closed when the person gets there. Since 2026-12-30 the curator suggests arrival times all the same, and tells the person to check opening hours; the fix is a structured fact in the load contract, not in P6.
- **An itinerary needs venue points** (P6) — the load contract lets a venue have none, and the core does not geocode (ADR 0004). A tenant whose source has no coordinates keeps the plain list.
- **A prompt edit can reach the live bot unreviewed** (P6a) — any member of the Langfuse project may promote a version. The app checks its variables and tool names, not its meaning, and nothing forces an eval run. Rolling back is moving the label (ADR 0006).
- **EU database right** — reduced, not zero; blocking for any public launch.

---

## 10. Deferred

- GDPR, consent, data export — before any launch.
- Web client, real routing engine. (Map image of an itinerary: PR 57, after P6a; `docs/phases/p6.md`, After P6a.)
- Additional aggregators + entity resolution.
- Instagram-only coverage; venue outreach / opt-out list.
- **External art-knowledge RAG** (artists, movements) via Bedrock Knowledge Bases — needs licensable sources first (Wikipedia/Wikidata with attribution: yes; museum/gallery texts: no).
- **Bedrock batch inference** — only if extraction volume passes ~100 pages/run and structured output isn't needed.
- **Programmatic tool calling** — not native on Bedrock; would need a self-hosted sandbox.
- **Claude Platform on AWS** — Anthropic-operated, full API parity, AWS billing. The fallback if Bedrock's Claude feature gaps start to bite.
