---
paths:
  - "src/art_curator/pipelines/graf/{crawl,pages,extraction,discover,http,seeds,extract,judge,batch}.py"
  - "src/art_curator/pipelines/graf/models.py"
  - "src/art_curator/pipelines/graf/seeds.yaml"
  - "src/art_curator/ingest/embedding.py"
  - "src/art_curator/llm/tools.py"
  - "src/art_curator/db/**"
  - "migrations/**"
  - "tests/pipelines/graf/fixtures/crawl/**"
  - "tests/test_no_verbatim.py"
---

# Venue pages, crawl and extraction (AGENTS.md § 1)

## What text is kept

- Venue-page text lands in `venue_pages.raw_text` with a **7-day TTL**: all visible text (`pages.page_text`: no markup, nav, asides and footers included; only scripts, styles and other never-rendered elements removed) from up to 8 exhibition/agenda pages per venue. Not the main-body `extract()`: it drops the dates, which sit in page headers and sidebars. Not `html2txt`'s default cleaning either: it removes any div whose class contains "footer", which on FUGA and Sala Parés was the listing itself. A listing page's numbered same-site links land in `venue_pages.links` under the same TTL: link text is third-party too, the purge NULLs both, and a CHECK refuses links without `raw_text`. That table is a processing cache, not a corpus. The purge job is not optional.

## Crawl and extraction rules

- `crawl` stores text and hash only for an `ok` page. `thin` / `blocked` / `robots` / `error` are a `status` with both NULL, and `unavailable` is reported but never written. It purges text past 7 days before fetching, even on `--dry-run`.
- Human decisions about listing pages go in `pipelines/graf/seeds.yaml` (`pin` / `reject` per venue), never in the `venue_seeds` table.
- `pipeline graf extract` sends a page to the model only when its `content_hash`, `EXTRACT_VERSION` or model differs from the markers its last extraction left, so an unchanged page is never paid for twice.
- Changing either extraction prompt (`LISTING` / `DETAIL`) or tool schema means bumping `EXTRACT_VERSION`: a test pins a hash of all four.
- A listing records facts only; only a show's own page gets `summary_en`, themes and media. `longest_shared_run` caps what a summary may share with its page at 20 words, and one retry per page is shared by validation and that guard.
- `exhibitions` and `art_events` hold facts plus our `summary_en`, and nothing else that can hold a sentence. A new table must be classified in `test_no_verbatim.py`.

What each run built and measured: `docs/phases/p2.md`.
