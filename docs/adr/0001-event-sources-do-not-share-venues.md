---
status: accepted (2026-12-12), not yet implemented
---

# Event sources do not share venues

GRAF is the only event source today, and a second one is planned. PLAN.md § 2 rejected other
aggregators because they would need entity resolution: deciding when a venue in one source is a
venue in another. We assume instead that **no venue appears in more than one source**. A venue
stays keyed on `(source, source_venue_id)`, there is no cross-source venue join, and events
from two structured sources are never deduplicated against each other. This keeps each ingestor
independent and avoids a matching layer, with its heuristics and review loop, for a proof of
concept.

## Considered options

- **A canonical venue with a per-source mapping table.** The right shape if sources do
  overlap. Rejected for now: it needs name and geo matching across every pair of sources,
  reviewed by a person the way `ingest/matching.py`'s `contains` joins are. It also needs every
  `venues.id` foreign key migrated.
- **Matching on `website_url` alone.** Cheap, but it misses venues without a URL. A URL also
  names an organisation, not a space (MACBA is one profile and four GRAF terms), so it would
  merge spaces that should stay apart.

## Consequences

- **Every venue-level comparison is scoped by `source`.** `_has_extracted_twin` in
  `queries/events.py` treats venues sharing a `source_profile_id` as one organisation, but
  those ids are unique only within a source. It needs `twin_venue.source = venues.source`.
- **The assumption is checked, not trusted.** Each sync of a non-GRAF source reports its venues
  that share a `website_url`, or a normalised name within 100 m (PostGIS), with another
  source's venue. Report-only, like `sync-graf`'s `contains` block.
- **If it breaks,** the result is duplicate venue rows and the same show listed twice in
  search. Nothing in the data is corrupted. `ingest/seeds.load_sites` groups crawl sites by
  `website_url` across sources, so a shared site is still crawled once. The fix is the
  canonical-venue option, in an ADR that supersedes this one.
- **Not covered:** events with no venue (online events, festivals) can still arrive from two
  sources.
- **Pilot venues are per source.** `PILOT_VENUES` matches GRAF term names only.
