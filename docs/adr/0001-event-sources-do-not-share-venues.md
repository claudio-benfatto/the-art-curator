---
status: accepted (2026-12-12); queries scoped by source 2026-12-15, the overlap check not built; to be superseded by ADR 0004 (proposed 2026-12-21)
---

# Event sources do not share venues

GRAF is the only event source today, and the goal is several (none chosen yet). PLAN.md § 2
rejected other aggregators because they would need entity resolution: deciding when a venue in
one source is a venue in another. We assume instead that **no venue appears in more than one
source**. A venue stays keyed on `(source, source_venue_id)`, there is no cross-source venue
join, and events from two structured sources are never deduplicated against each other. This
keeps each source independent, keyed, synced and queried on its own, and avoids a matching
layer, with its heuristics and review loop, for a proof of concept.

The assumption is pairwise: every source added is checked against every other, so it gets more
likely to break with each one. That is why it is checked on every sync, not trusted.

## Considered options

- **A canonical venue with a per-source mapping table.** The right shape if sources do
  overlap. Rejected for now: it needs name and geo matching across every pair of sources,
  reviewed by a person the way `ingest/matching.py`'s `contains` joins are. It also needs every
  `venues.id` foreign key migrated.
- **Matching on `website_url` alone.** Cheap, but it misses venues without a URL. A URL also
  names an organisation, not a space (MACBA is one profile and four GRAF terms), so it would
  merge spaces that should stay apart.

## Consequences

- **Every query is scoped by `source`, not only venue comparisons.** The schema is ready: every
  fact table carries `source`, and external ids are unique only within it. So is the sync:
  `ingest/sync.py` filters every venue read and write on `SOURCE`. Until 2026-12-15 the query
  layer was not: five functions in `queries/events.py` assumed one source, and now filter on
  `ingest.graf.SOURCE` (`test_another_sources_rows_leave_grafs_alone` covers each):
  - `_graf_live` took the latest sync as `max(last_seen_at)` over every snapshot. A sync of a
    second source would hide every GRAF event from search, and the next GRAF sync would hide
    the other source's. The latest sync is now GRAF's own.
  - `_graf_candidates`, `graf_events` and `_graf_details` (`get_events` for a `g:` id) read
    every snapshot, whatever its source: another source's events would be listed or hydrated
    as `g:` GRAF rows, with their category ids read through GRAF's `CATEGORIES`. All three now
    read GRAF's rows only, so a second source's events are in no list, and no id names them,
    until it has candidates and details of its own.
  - `_has_extracted_twin` treated venues sharing a `source_profile_id` as one organisation, but
    those ids are unique only within a source. It now also needs the same `source`.

  Also, `models._source()` defaults `source` to `'graf'`, so a second ingestor that forgets to
  set it writes GRAF rows without any error. The default goes when that ingestor lands.
- **The assumption is checked, not trusted.** Each sync of a non-GRAF source reports its venues
  that share a `website_url`, or a normalised name within 100 m (PostGIS), with another
  source's venue. Report-only, like `sync-graf`'s `contains` block. It lands with the second
  source's ingestor, since nothing before that could call it.
- **If it breaks,** the result is duplicate venue rows and the same show listed twice in
  search. Nothing in the data is corrupted. `ingest/seeds.load_sites` groups crawl sites by
  `website_url` across sources, so a shared site is still crawled once. The fix is the
  canonical-venue option, in an ADR that supersedes this one.
- **Not covered:** events with no venue (online events, festivals) can still arrive from two
  sources.
- **Pilot venues are per source.** `PILOT_VENUES` matches GRAF term names only.

## Not decided here

What a second source's rows look like. `event_snapshots` and `venues` were shaped on GRAF:
`source_category_id` is a GRAF taxonomy id, `web_url_ca/es/en` and `title_en` are GRAF's
language fields, and `source_profile_id` is GRAF's term-to-profile join. Whether these stay as
nullable columns, move to a per-source table, or map onto a shared vocabulary is a separate
decision, made when the second source is chosen and its fields are known.
