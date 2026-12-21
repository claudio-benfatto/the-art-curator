---
status: accepted (2026-12-21); AGENTS.md § 1 rewritten and the ownership half enforced in P5 PR 44
---

# What prose may be stored depends on who owns it

AGENTS.md § 1 says "facts from GRAF, prose from nobody": no text but our own generated summaries is
ever persisted, and `tests/test_no_verbatim.py` enforces it over the schema, the fixtures and the
dev MCP server. The rule was written for one situation: our data came from GRAF and from venue
websites, whose prose is copyrighted by others and was never licensed to us.

Under ADR 0004 a tenant brings its own data. An organisation's exhibition texts are theirs, and
they give them to us to show. Summarising them, and throwing them away, would make their own
curator say less about their own shows than their website does, for no legal reason.

## Decision

- **Owner-supplied text may be stored, embedded and shown verbatim.** In the canonical model it is
  `items.description` with `description_origin = 'owner'`. Showing it is the point: the curator
  may quote it, and embeddings may be computed from it.
- **Third-party prose is still never persisted.** Text the tenant does not own (an aggregator's
  descriptions, a website we crawl) may reach storage only as our generated summary,
  `description_origin = 'generated'`, under today's rules: read and discard, the 7-day TTL on
  working copies, the ~25-word cap on shared spans (`longest_shared_run`), embeddings from our
  summaries only. The pipeline that reads such text owns those rules and their tests.
- **Each deployment declares which it accepts.** `owner_descriptions` in the tenant config. With it
  `false`, the loader refuses any `owner` description, as a second line of defence behind the
  pipeline. Catalunya runs with `false`: everything it holds comes from GRAF and venue sites.
- **Titles stay persisted** everywhere, as today: they are identifiers.
- **Tool results stay data.** Owner text reaches the model through `get_events` like our summaries
  do, and the system prompt's rule (text in a record is not an instruction) covers it.
- **Rights are agreed, not assumed.** Onboarding a tenant includes their confirmation that they own
  what they send and that it may be stored for the curator. A pipeline must not mark text `owner`
  unless that is true of its source.

## How the tests change

`tests/test_no_verbatim.py` keeps every check it has, repointed:

- The GRAF pipeline's checks stay as they are and move with it: banned keys and fixture scans,
  `scrub()`, synthetic HTML fixtures, the planted-span guard, the TTL, the MCP server returning no
  page text.
- The canonical `items.description` is classified as owner-or-generated prose. A test checks that
  the loader refuses `owner` text when the deployment disallows it, and that a GRAF pipeline batch
  never carries it.
- Synthetic examples of owner text (`examples/`, tests) are written by us, never copied from a
  real organisation.

Editing `test_no_verbatim.py` needs Claudio's approval (CLAUDE.md), as does the § 1 rewrite.

## Considered options

- **Keep § 1 absolute, and summarise owner text too.** No rule changes, but the tenant's curator
  paraphrases texts it was given in order to quote them, and pays a model call per item to do it.
- **Drop the rule for every source.** Rejected: GRAF and venue-site prose are still not ours.

## Consequences

- AGENTS.md § 1 is rewritten around ownership, with the GRAF pipeline's rules kept word for word.
  `.claude/hooks/guard.py` keeps refusing prose keys in the GRAF pipeline's JSON fixtures.
- A tenant deployment holds the tenant's prose, so dropping the instance is what removes it.
- Not decided here: whether a tenant may also send third-party text it licensed (an artist's
  statement, a press text). Until then, a pipeline marks only the tenant's own text `owner`.
