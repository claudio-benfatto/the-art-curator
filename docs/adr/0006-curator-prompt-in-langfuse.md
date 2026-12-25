---
status: accepted (2026-12-25); to be built in P6a (PRs 54–56)
---

# The curator's system prompt is edited in Langfuse, and git keeps a copy

The curator's system prompt is a constant in `agent/prompt.py`, so changing a sentence takes a
checkout, a PR and a deploy. People who can judge the curator's voice and choices, but do not work
in this repository, cannot edit it. Langfuse already holds our traces and has prompt versions,
labels, diffs and a REST API.

## Decision

- **The running API reads the prompt from Langfuse, by label.** A saved version changes nothing.
  Moving the `production` label to it makes it live within about a minute, and moving the label
  back undoes it.
- **Only the curator's system prompt moves.** The tenant's text stays in its YAML file and fills
  the prompt's variables. Tool descriptions stay beside the code that runs them. The judge stays
  in git, since a changed judge makes scores incomparable. The GRAF pipeline's prompts stay in git:
  they carry AGENTS.md § 1's rules, and tests check their wording.
- **Any member of the Langfuse project may promote** (Claudio, 2026-12-25). Nothing technical
  stands between an edit and the live bot except the checks below.
- **One Langfuse project for prompts and traces.** Its members can read what people type to the bot
  and its replies, which Claudio accepted on 2026-12-25. In return, each trace links to the prompt
  version that produced it.
- **Git keeps a copy, used when Langfuse cannot serve.** With `PROMPT_LABEL` blank, the default, it
  is the only prompt, and nothing contacts Langfuse. CI and a new tenant run that way.
- **The app checks a version before using it.** It must be a text prompt, contain exactly the
  variables the code fills, and name every tool the curator has. A version that fails is refused
  and logged, and the one before it stays.
- **Every chat call records its prompt**, in `llm_calls` and on its span, the git copy included.

## Considered options

- **Edit in Langfuse, serve from git.** Each version becomes a PR, so CI and review stand before
  every change. Rejected: an edit would wait for a merge and a deploy, which is what this removes.
  It is the option to return to if open promotion goes badly.
- **The Langfuse SDK.** It brings caching and a fallback, and a second client beside our plain OTel
  export and `httpx2` calls. We need one GET and a loop.
- **Protected labels**, so that only an admin promotes. Not needed, and they need Langfuse's Pro
  plan with the Teams add-on, or Enterprise (pricing page, 2026-12-25).
- **A separate Langfuse organisation for prompts**, which would hide conversations from editors. Not
  needed, and it would lose the link from a trace to its prompt.
- **Keep one version for a whole conversation.** An open conversation would never see a promotion,
  at the price of a column and a fetch by version. Rejected: the only gain is one cache rewrite.

## Consequences

- **Project membership is now the right to change the live bot**, equal to merging to `main` for
  the prompt. Invite people on that basis.
- **The checks cover structure, not meaning.** A promoted edit can drop a rule, such as treating
  tool results as data or never inventing a price, and the app will serve it. `eval-curation`
  finds some of this, but it needs the database and AWS credentials, and nothing forces a run.
- **The git copy falls behind** until someone runs `prompt pull` and merges the result. Until then,
  an API that starts while Langfuse is down serves the older text.
- **A promotion rewrites the cached prefix** of each open conversation once (AGENTS.md § 6).
- **No model is connected to Langfuse's playground.** Its calls would reach a model without
  `llm/client.py`, so without an `llm_calls` row (AGENTS.md § 2).
