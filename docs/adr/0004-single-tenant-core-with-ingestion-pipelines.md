---
status: accepted (2026-12-21); supersedes ADR 0001; contract, loader and canonical tables built in P5 PR 44
---

# A single-tenant core, fed by ingestion pipelines through one load contract

The curator is to be demoed to art organisations, and offered to each as its own instance: its
data, its region, its branding, its Telegram bot. Today the core is shaped around one corpus.
Venues exist only as GRAF terms. Items live in three tables with GRAF- and crawl-specific columns
(`event_snapshots` + `event_occurrences`, `exhibitions`, `art_events`), which `queries/events.py`
unions under GRAF-only rules (`_graf_live`, `_has_extracted_twin`, `CATEGORIES`, `g:` ids). Source
ids are integers. The prompt, the tool descriptions, `places` and `SITE_TIMEZONE` are Catalunya's.
None of that fits an organisation that brings its own data from a CRM, a database or an API.

This ADR decides four things:

1. **One tenant per instance.** A deployment (database, API, bot) serves one organisation. There is
   no tenant column and no tenant filter in any query. GRAF/Catalunya becomes one such tenant.
2. **Many sources per tenant.** A tenant may feed its instance from several sources. Every row
   from a source carries `source` and an `external_id` unique within it. The core never reconciles
   sources: merging, deduplication, quality and coordinates are the job of the ingestion pipeline
   in front of the app.
3. **One load contract.** Pipelines hand the core versioned canonical batches, through one loader.
   No pipeline writes core tables directly, so the tables can change without breaking them.
4. **GRAF is a pipeline, not the core.** GRAF sync, the venue crawl and extraction move into
   `art_curator.pipelines.graf`, keep every rule they have today, and emit batches. The core knows
   nothing about GRAF.

## Decision

### Canonical model

- `venues`: `source`, `external_id`, name, address, city, region, postcode, country, `geom`
  (geography point, nullable), `website_url`, `attributes jsonb` (a source's own facts, such as
  GRAF's profile id).
- `items`: `source`, `external_id`, `venue_id` (a venue of any source), `kind` (`exhibition` or one
  of `EVENT_KINDS`), `category` (the source's own label), `title`, `title_en`, `artists`, `media`
  (`MEDIA`), `themes`, `description` + `description_origin` (ADR 0005), `is_free`, `price_min`,
  `price_max`, `currency`, `url`, `source_url`, `at_venue`, `is_online`, `parent_item_id` (an
  event's exhibition), `withdrawn_at`, the embedding trio, `content_hash`, first/last seen,
  `attributes jsonb`.
- `occurrences`: `item_id`, `external_id`, `starts_on`, `ends_on`, `start_time`, as local dates and
  times in the tenant's timezone. The pipeline converts; date arithmetic stays in SQL (AGENTS.md
  § 8), and the query layer no longer converts timestamps.
- `places`: `source`, `external_id`, name, aliases, `kind` (free text), `rank` (specificity: what
  `resolve_place` prefers, replacing the order of `PLACE_KINDS`), `within`, `geom`.
- Every source-fed table is `UNIQUE (source, external_id)`. Conversation tables and `llm_calls` do
  not change.
- The model sees one id space for items (an occurrence id), in place of `x:`, `a:` and `g:`.
- `MEDIA`, `EVENT_KINDS` and `PROFILE_TOPICS` stay the product's vocabulary, in code. A pipeline
  maps onto them, and a source's own label survives in `category`.

### Load contract

- `art_curator/contract.py`: pydantic models with a `contract_version`.
  `Batch{source, mode: upsert | snapshot, venues, items (with occurrences), places}`. One batch,
  one source. Rows refer to each other by `external_id`. A venue reference may name another source
  (`{source, external_id}`), so a ticketing source can hang items off a CRM's venues. A reference
  to a venue not loaded is a reported error, never a guess.
- `snapshot` mode withdraws that source's items missing from the batch (`withdrawn_at`), and
  touches no other source. That is GRAF's live window, made generic.
- `ingest/load.py` validates, upserts by `(source, external_id)` in one transaction, and reports.
  `--dry-run` is the real write rolled back, as `sync-graf` does today. Changed items are embedded
  after commit when `EMBED_MODEL` is set.
- Two entry points over the same function: `cli load FILE` and `POST /ingest/batches`, for a key
  whose client is listed in `INGEST_CLIENTS` (ADR 0003's keys; a chat client cannot ingest).

### Pipelines

- A pipeline lives in `art_curator/pipelines/<name>/` and reaches the core only through
  `contract`, `ingest.load` and `llm/client.py` (AGENTS.md § 2). Nothing outside `pipelines/`
  imports it. `tests/test_boundaries.py` checks both, as it checks Telegram today.
- A pipeline's own working tables (GRAF's snapshot history, `venue_pages`, `venue_seeds`) live in
  its own Postgres schema, on its own Alembic branch, applied only where the pipeline runs. A new
  tenant's instance has none of them.
- **The GRAF pipeline** keeps every rule it has today: `scrub()`, the 7-day `venue_pages` TTL and
  purge, summaries only with `longest_shared_run`, polite crawling, the `content_hash` skip,
  `seeds.yaml`, the recomputed profile join. Two rules move out of `queries/` and into the
  pipeline: the GRAF ↔ venue-site twin rule runs before the batch is built, and the live window
  becomes a `snapshot` batch. It emits two sources, `graf` and `venue-sites`.
- New tenants' pipelines are built when a tenant arrives, one per source, and need not live in
  this repository: the contract is the boundary.

### Per-tenant configuration and bot

- `TENANT_CONFIG` names a YAML file: name, region, timezone, languages, a coverage note (what the
  records hold), an optional prompt paragraph, the bot's branding, and `owner_descriptions`
  (ADR 0005). The system prompt and tool descriptions are rendered from it once at startup, so
  they stay one static cached prefix per deployment (AGENTS.md § 6). The tenant's timezone
  replaces `SITE_TIMEZONE` in the calendar, the store and the limits.
- `tenants/catalunya.yaml` renders today's prompt byte for byte.
- **One Telegram bot per tenant**, with its own token and its own API key. The bot reads its
  branding from `GET /about` and sets its Telegram description and commands from it, so
  `clients/telegram_bot.py` names no tenant. The API learns nothing about Telegram (AGENTS.md § 3).

### The existing Catalunya instance

Migrated in place, not rebuilt: GRAF's `/events` is a live window, so its snapshot history cannot be
fetched again, and the extractions were paid for. Its working tables move into the `graf` schema,
and the pipeline's first run loads the canonical tables from them. The old item tables are dropped
once the canonical rows reconcile with them and the P3 scenarios recommend the same items. Open
conversations are closed at the migration, since their stored `x:`/`a:`/`g:` ids would no longer
hydrate.

## Considered options

- **Many tenants in one instance, scoped by a collection.** It would share one pacer and one
  database, but every query would need a tenant filter that must never be missed, and a leak
  between tenants is the worst failure a demo can have. Rejected: organisations are offered their
  own instance.
- **Keep the three item tables and add generic columns.** Less migration, but GRAF's rules would
  stay in the query layer, and every new source would need its own candidate query and id prefix.
- **Pipelines write the canonical tables directly.** The simplest core, but the schema becomes
  every pipeline's interface, and any change to it breaks all of them.
- **Rebuild Catalunya from a fresh pipeline run.** Simpler code, but it loses GRAF's history.

## Consequences

- ADR 0001 is superseded. Its "no venue in two sources" assumption becomes the pipeline's
  business: the core accepts an item of one source at a venue of another, and never matches venues
  across sources.
- `queries/events.py` becomes source-agnostic: one candidate query over `items` and
  `occurrences`, no `CATEGORIES`, no twin rule, no live-window rule.
- The integer source ids become text, and a CRM's UUID fits.
- The P2 extraction and retrieval evals move with the GRAF pipeline. `eval-curation` stays in the
  core and takes a per-tenant gold file.
- AGENTS.md § 3 gains the pipeline boundary. Its commands section changes as the GRAF commands move
  under a `pipeline graf` sub-app.
- Not covered: the web client, hosting (P7), geocoding (a pipeline's job), and a structured
  opening-hours fact (a tenant may use `attributes` and the coverage note until then).
