---
paths:
  - "src/art_curator/pipelines/graf/{api,matching,sync,batch}.py"
  - "src/art_curator/queries/**"
  - "tests/pipelines/graf/fixtures/graf/**"
  - "tests/pipelines/graf/test_graf_*.py"
  - "tests/pipelines/graf/test_sync_graf.py"
  - "tests/pipelines/graf/test_matching.py"
  - "tests/pipelines/graf/test_batch.py"
  - ".github/workflows/graf.yml"
---

# The GRAF API

WordPress REST, no auth, `robots.txt` permits everything outside `/wp-admin/`. Counts are as of 2026-10-02 and drift — assert floors against live GRAF, exact numbers only against fixtures.

| Endpoint | Count | Notes |
|---|---|---|
| `/wp-json/wp/v2/event-venues` | 570 | Venue taxonomy terms. Geo + address, **no URL**. 568 on 09-18 |
| `/wp-json/wp/v2/users` | 158 | Venue profiles; 146 have `url`, **nothing geographic** |
| `/wp-json/wp/v2/events` | 56–104 | **Live window, not an archive** (104 on 09-18, 56 on 10-02) |

**A term is a space; a profile is an organisation.** Neither is enough alone, so `pipeline graf sync` joins them per term (`pipelines/graf/matching.py`: slug → base slug → normalized name → guarded containment). The join is **many-to-one**: MACBA is one profile and four terms, which is why `venues.source_profile_id` is not unique (migration 0002). It is recomputed from scratch every run, as is `is_pilot`; the report's `contains` and `changes` blocks are what a human reviews.

**`event.author` is not a venue↔profile join.** Measured 2026-09-23: 10 of 38 (term, author) pairs disagree with the name join, because `Barcelona Gallery Weekend` authors events at six different galleries.

Gotchas:

- **`longtitude` is misspelled in their API.** The field is literally `longtitude`, not `longitude`. Latitude is spelled correctly. Both are strings.
- **14 terms sit at `0.000000 / 0.000000`.** They are stored with `geom = NULL`, never as a point in the Gulf of Guinea (constraint 8).
- The taxonomy's `rest_base` is `event-venues` (plural); the taxonomy *name* is `event-venue` (singular). Event objects carry `event-venues: [<term_id>]`.
- **`events` returns only the live window regardless of date filters.** Passing `start=2020-01-01` changes nothing. This is why `event_snapshots` exists and why nightly sync is load-bearing — history is unrecoverable if we miss it.
- Event `date` is `null`. Use `start` / `end` (ISO 8601 with offset), but **not their offset: it is `+02:00` all year**, wrong from the last Sunday of October to the last of March (seen 2026-12-24: `2027-01-14T19:00:00+02:00` for 19:00 in Barcelona). The clock time is right. `api.parse_wall_clock` reads it as Europe/Madrid whatever the offset says.
- **An event (post `id`) has one or more occurrences** at `/events/{id}/occurrences`, each with its own `occurrence_id`, `start`, `end`. Hence `event_snapshots` (keyed on `source, source_event_id`) + `event_occurrences` (keyed on `source, source_occurrence_id`). On 2026-09-22 all 58 live events had exactly one occurrence — a multi-week show is one occurrence spanning its run. The list endpoint's `occurrence_id` is a **string**; `/occurrences` returns an **int**. The single-event endpoint omits it.
- **`/events` returns one row per occurrence**, so a post id can repeat across rows. Snapshots dedupe by post id.
- `per_page` maxes at 100, but **a page can come back short** (100 requested → 36 returned, `x-wp-total: 58`). Paginate by `x-wp-totalpages`, never by "page was not full" — and read it from the `Headers` object, since `dict(headers)` loses case-insensitivity.
- `modified_gmt` is naive UTC, `modified` is site-local; `_event_price-*` arrive as `""`; names and titles carry HTML entities. The full list of field traps is the `pipelines/graf/api.py` docstring.
- Some venue `url` values point at Instagram. Those venues are `crawl_enabled=false` and stay facts-only.
- Use `curl` over `urllib` when probing — Cloudflare rejects some Python UAs. `pipeline graf sync` uses `httpx2` with the `HTTP_USER_AGENT` setting; if Cloudflare starts challenging it, `graf.yml` goes red while fixture CI stays green.

Useful ACF fields on events: `event_category`, `_event_free`, `_event_price-min`, `_event_price-max`, `_event_web_{ca,es,en}`, `event_contact_email`, `is_online_event`, `date_text`, `register_deadline`. The `title_*` fields are usable; the `desc_*` fields are **not** (constraint 1).

## Matching titles in SQL

GRAF titles have no stored `title_key`, so the GRAF overlap rule normalises **both** titles with one SQL expression (`_match_key`), never one in Python and one in SQL. Since P5 PR 45 the rule runs in the pipeline, before the batch (`pipelines/graf/batch.py`), and the live window is the `graf` batch's `snapshot` mode. Since PR 46 search reads only the canonical tables, so neither rule is in `queries/` any more; `resolve_place` still uses its own `_match_key` on both sides of a name.
