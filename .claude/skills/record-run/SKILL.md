---
name: record-run
description: Record the result of a live run (a PR's live done-when, a pilot crawl/extract run, an eval, a Smoke run) by pulling its calls, tokens, cache share and cost from llm_calls and writing it into the matching docs/phases/pN.md in house style. Use after any command that called a model or a live site, or when asked to record, log or write up a run.
argument-hint: "[what ran, e.g. \"PR 38 done-when\"]"
---

# Record a live run

Record: $ARGUMENTS

Runs are recorded in `docs/phases/pN.md` and nowhere else (AGENTS.md, Keeping these docs current). Past examples: "Record PR 29's live done-when: a resumed turn read the cache", "Record the version 3 pilot run (P2 #22)", "Record the first live load-places run", "Sign off P3".

## 1. Pin down the run

You need four things before writing. Ask for whatever the conversation doesn't already show.

- **What ran:** the exact command and flags, and the git commit it ran from.
- **When:** a start and end time, or the trace id(s). Times in `llm_calls.created_at` are UTC.
- **Which PR and phase it belongs to.** It goes under that phase's `## Build notes`, in the paragraph for that PR, or in the breakdown's baseline/sign-off block for an eval.
- **What it was meant to show:** the PR's done-when from the phase's PR table.

Never re-run a model-calling or live-fetching command just to get numbers. Those commands cost money and ask first (`.claude/settings.json`). Record from what was already run, and ask Claudio if a run is missing.

## 2. Get the numbers from `llm_calls`

Every model call writes one row (AGENTS.md § 2), so this is the ground truth. Don't rely on numbers a command printed. For a window:

```bash
docker compose exec -T db psql -U art_curator -d art_curator -c "
SELECT purpose, model, count(*) AS calls, count(error_type) AS errors,
       sum(input_tokens) AS input, sum(cache_read_input_tokens) AS cache_read,
       sum(cache_creation_input_tokens) AS cache_write, sum(output_tokens) AS output,
       sum(cost_usd) AS cost_usd,
       round(100.0 * sum(cache_read_input_tokens)
             / nullif(sum(input_tokens + cache_read_input_tokens + cache_creation_input_tokens), 0), 1) AS cache_pct,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
FROM llm_calls
WHERE created_at BETWEEN '<start UTC>' AND '<end UTC>'
GROUP BY purpose, model ORDER BY cost_usd DESC;"
```

- For one chat turn or eval scenario, filter on `trace_id = '<id>'` instead of a time window.
- For a quick look by day, the dev MCP server's `llm_costs` tool (`since`, `purpose`) gives the same totals without SQL.
- If `errors` > 0, list them: `SELECT error_type, count(*) ... GROUP BY 1`.

Cache share only means something on calls whose prefix passed the model's cache minimum (4096 tokens for Opus 4.6 and Haiku 4.5, `.claude/rules/cache.md`). Say which calls you counted. Extraction never caches, so don't report a cache share for it.

For runs with no model calls (`pipeline graf crawl`, `sync`, `load-places`, `load`), take the counts from the command's own report or from SQL on the tables it wrote.

## 3. Write it in house style

One paragraph, or a bold-labelled block for an eval. Lead with the date and the setup, then the numbers, then the verdict against the done-when, then what's left open. Examples already in the docs:

> Live (2026-11-13): a turn resumed in a new `cli chat` run within 5 min read the cache, which meets PR 29's done-when.

> First live run (2026-11-11, Opus 4.6, effort `medium`): the § 1 question answered over the pilots, which meets PR 28's live done-when. Search then hydrate, 2 rounds, 3 calls, **$0.117**: input 2,194, cache read 6,800, cache write 10,237, output 1,530.

> Version 3 ran on the pilots on 2026-10-30: 45 of 45 pages ok, none cut off, $0.69 ($0.015 a page, ~$0.022 a listing), and a second run made zero calls, which meets PR 22's done-when.

Rules:

- **Dates are absolute** (2026-12-10), never "today" or "last run".
- **The setup is named:** model, effort, `EXTRACT_VERSION` or prompt state, `--per-minute`, and the scenario or page set.
- **Cost appears with its unit:** total, and per page, per exchange or per call, whichever the phase's cost model uses. Compare it with PLAN.md § 6's estimate. If it's off by more than 2×, say so and update § 6.
- **The verdict is explicit:** "which meets PR NN's done-when", or what's missing.
- **Faults found are listed, not tuned away.** "Left to PR NN's scenarios" is a fine ending. One run is not a trend, so say when a number needs a second run (extraction precision swings from 0.78 to 1.00 run to run).
- **No third-party prose** (AGENTS.md § 1). Never quote a venue page or a GRAF description, even to show an error. Describe it instead.

## 4. Update what else the run changed

- **The phase's PR table:** nothing. It holds the plan, and the notes hold the outcome.
- **PLAN.md § 6:** if a measured cost replaces an estimate. **§ 9:** if a risk was confirmed or retired.
- **AGENTS.md Current state:** only if a fundamental fact changed (a model, a quota, a phase signed off).
- Commit as `Record <what>: <one-line result>`, for example `Record PR 38's live done-when: ...`.
