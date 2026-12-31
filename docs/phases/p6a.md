# P6a: the curator's prompt in Langfuse

Planned 2026-12-25. PRs 54 and 55 built 2026-12-31. In the breakdown, § N is a PLAN.md section. In the build notes, § N is a hard constraint in AGENTS.md.

## Breakdown

**Scope:** what ADR 0006 decides. The curator's system prompt is edited and versioned in Langfuse, and the running API serves the version labelled `production`, with the copy in git as the fallback. **Not in P6a:** any other prompt (tenant text, tool descriptions, the judge, the GRAF pipeline's), any change to what the prompt says, the Langfuse SDK, prompt experiments or a model connection in Langfuse, automatic PRs from Langfuse, and running the eval in CI.

**Done when:** all of these, as a **merge gate for PR 56**:

- **Nothing changes until it is switched on:** with `PROMPT_LABEL` blank, the model is sent the same bytes as before and no request goes to Langfuse for a prompt.
- **A real edit by a collaborator, end to end:** saved in Langfuse, scored with `eval-curation --prompt-label latest`, promoted, seen in a reply from the bot within 2 minutes with no deploy, rolled back the same way, and brought into git with `prompt pull`.
- **An outage goes unnoticed:** with Langfuse unreachable, the API starts and answers.
- **Evidence:** every `chat` and `eval_chat` row since the switch names its prompt, and a trace in Langfuse links to its version.

**Design decisions:**

| Area | Decision | Why |
|---|---|---|
| Template | `agent/system_prompt.md`, with Langfuse's `{{variable}}` syntax. The first sentence becomes text too: `{{name}}`, `{{guide}}` and `{{tenant_paragraph}}` replace `{intro}`; the coverage and place variables stay | One text for git and Langfuse, and editors see the opening sentence |
| Rendering | One pass of our own over the template. Text a variable brings in is never expanded again | Langfuse fills variables in its SDK, which we do not use |
| Checks | A text prompt, exactly the known variables, and the name of every tool in `TOOLS` | A typo would reach the model as `{{guide}}`. The tool check also refuses a Langfuse version older than a new tool, so the git copy that came with the code is served until Langfuse catches up |
| Setting | `PROMPT_LABEL`: blank is the git copy, otherwise the label to serve. Refused with `LANGFUSE=off`. It uses the instance and keys `LANGFUSE` already names | One switch. A collaborator needs a shared instance, so `cloud`; `local` is for trying it out |
| Fetch | `GET /api/public/v2/prompts/curator-system?label=…` through `langfuse_client`, with a 5 s timeout | The API reference, read 2026-12-25. No slash in the name, so no folder encoding |
| Refresh | Once before the API serves, then every 60 s in a background task. A turn reads the version in memory and keeps it to the end | A turn never waits on Langfuse. Prompt fetches are unlimited on every Cloud plan (pricing page, 2026-12-25) |
| Failure | Unreachable, a 404 or a refused version: keep the last good one, or the git copy if there is none, and log it | A label moved by mistake cannot stop the bot |
| Open conversations | They take the new version on their next turn | One cache rewrite each: $0.15–0.24 for such a turn (`p4.md`, Sign-off). See ADR 0006 |
| Trying a version | `--prompt-label` on `eval-curation` and in-process `cli chat`. It never falls back: if the version cannot be served, the command stops | A run that silently scored the git copy would be worse than no run. `latest` is the newest saved version, so no staging label is needed |
| Record | `llm_calls.prompt`, nullable: `curator-system@12`, or `curator-system@git-1a2b3c4d` (a hash of the template) | Feedback, cost and latency per version in SQL, with Langfuse off too |
| Trace link | `langfuse.observation.prompt.name` and `.version` on the generation span, never for the git copy | What Langfuse reads to link a generation to its prompt |
| Git and back | `cli prompt push` saves the git copy as a new version, without a label. `cli prompt pull` writes the `production` version to `agent/system_prompt.md` | A PR that changes the template has to reach Langfuse, and a promotion has to reach the fallback. The pull's PR updates `tests/snapshots/catalunya/` too |
| Who promotes | Any project member (Claudio, 2026-12-25) | ADR 0006 has what that means |

```
54 template file, checks, llm_calls.prompt ── 55 fetch, refresh, CLI ── 56 switch-on (after P6's PR 53)
```

| # | PR | Done when |
|---|---|---|
| 54 | `agent/system_prompt.md`, its rendering and checks; `prompt` on `LlmClient.request` and `stream`; `llm_calls.prompt` (migration `core_0004`); the span attributes | `tests/snapshots/catalunya/system_prompt.txt` is unchanged and still matches byte for byte; the template is in the built API image; planted versions with an unknown variable, a missing one and a missing tool are refused; a chat row names the git copy and an extraction row has NULL |
| 55 | `obs/prompt_store.py`; `PROMPT_LABEL`, blanked in `tests/conftest.py`; the refresh task; the prompt served, in `GET /health`; `cli prompt push` and `pull`; `--prompt-label`, and the version in the eval's report | With Langfuse stubbed: a moved label is served after a refresh, and a turn under way keeps its version; an outage, a 404 and a refused version each keep the last good one, and at startup the git copy; `--prompt-label` stops instead; blank makes no request; `push` then `pull` leaves the file unchanged |
| 56 | Switch-on: a new project key, the first `push`, collaborators invited, `PROMPT_LABEL=production`. AGENTS.md (commands, Current state), `.claude/rules/cache.md`, `.env.example`, and README.md with a page for editors: variables, checks, promoting, rolling back | The P6a done-when above, each line met or the failure stated |

**Order:** 54 and 55 may merge before or during P6, since neither changes what the model is sent. If P6's PR 52 merges first, 54 moves the template as it then stands. 56 waits for P6's sign-off: PR 52 is compared with PR 51's baseline, so the prompt must not move between them.

**Before promoting,** run `eval-curation --prompt-label latest` for both tenants, or ask Claudio to: it needs the database and AWS credentials. Nothing enforces it (ADR 0006).

**To do by hand in PR 56:**

- **A new Langfuse key with full access.** `prompt push` writes prompts and `/forget` deletes traces; the "Application" permission set is only for sending traces and fetching prompts. On 2026-12-23 the current key could not delete traces (`p5.md`). If that is still so, the new key also lets the six queued traces go.
- **The plan.** Hobby is free and allows 2 users. A third person needs Core, $29 a month (pricing page, 2026-12-25).

**Cost:** rates from `p5.md`, exchange counts as P6 plans them.

- PRs 54 and 55: no model call needed, $0.
- PR 56, the eval: example 12 × $0.050 + 7 × $0.030 ≈ $0.80; Catalunya 20 × $0.082 + 13 × $0.055 ≈ $2.40. An itinerary's extra call, ~$0.02 by P6's estimate, adds at most ~$0.65.
- PR 56, the bot session: ~8 exchanges × $0.10 ≈ $0.80.

**Total ≈ $4 to $4.70.** Running: ~$3.20 to $3.90 for each version scored before promotion, and $29 a month if there are more than 2 people.

## Build notes

PR 54 moves the prompt out of `agent/prompt.py` into `agent/system_prompt.md`. The file was generated from the old constant as PR 53 left it, so no word was retyped, and `tests/snapshots/catalunya/system_prompt.txt` is unchanged. The built image prints its version, `curator-system@git-dd284e70`; `api-image.yml` now checks that, and runs when the template changes. No model was called.

- **A checked type.** `SystemPrompt` runs the checks when it is made, so PR 55 cannot serve a version that skipped them. `PromptRefused` lists everything wrong at once, and also refuses a `{{` or `}}` without its pair.
- **`{{tenant_paragraph}}` brings its own blank line,** so it stands right after the first sentence with no space. Catalunya has no such paragraph, and a line of its own would leave it a gap. PR 56's page for editors should say so.
- **The tool check is weak for `remember`.** It looks for each tool's name as a word anywhere, and "remember" is also an ordinary word in the prompt, so a version that drops that tool's rules still passes. The other three names appear only as tools.
- **The hash ignores blank space at either end,** so a final newline is not a new version.
- **`prompt` is a required argument of `Curator`,** so a turn cannot leave it out. It is optional on `LlmClient`, where only the curator's calls have one. A failed call's row has it too.
- **Run `alembic upgrade heads` before the new code.** Without `core_0004` a call cannot be recorded, so it fails after it was paid for. The old code runs on the new schema.

PR 55 adds `obs/prompt_store.py`: `PromptStore` holds the version served, the API refreshes it before it serves and then every 60 s, and `/chat` hands `store.current` to `curator_for`, which now takes the prompt as a required argument. `GET /health` names the version, `eval-curation` and in-process `cli chat` take `--prompt-label`, and `cli prompt push` and `pull` move the text between git and Langfuse. Langfuse is stubbed in every test (`PromptStub` in `tests/langfuse_stub.py`), and the done-when's cases are in `tests/test_prompt_store.py` and `tests/test_api.py`. No model was called and no Langfuse was reached: $0.

- **The CLI serves the git copy unless `--prompt-label` says otherwise.** `PROMPT_LABEL` is the API's alone. With it set in `.env`, a run that scored `production` in place of the edited `system_prompt.md` would be the silent mix-up the strict flag exists to prevent.
- **A failure is logged once for each new reason,** not once a minute for as long as Langfuse is down, and its return is logged too.
- **`prompt push` saves nothing when the newest version already has the text,** so pushing twice, or pushing what was just pulled, makes no new version.
- **`prompt pull` writes the template only.** It prints that `tests/snapshots/catalunya/system_prompt.txt` now differs, and the PR writes the new rendering there by hand.
- **`langfuse_client` moves to `obs/telemetry.py`** and takes a timeout: 30 s for deleting traces, as before, and 5 s for prompts.
- **`.env.example` has `PROMPT_LABEL` already.** `test_config.py` fails on any undocumented setting. PR 56 still writes the editors' page.
- **Not yet checked against a real Langfuse:** that a label with no version answers 404, and that `labels: []` is taken on a create. Langfuse's spec lists a 404 but does not say when, and it does not mention an empty list. Any other refusal also keeps the last good version: only the log line differs. PR 56's first `push` checks both.
- **AGENTS.md lists `prompt push`, `pull` and `--prompt-label` already.** The plan gave them to PR 56, but AGENTS.md records a command in the PR that adds it (the review on PR 127). Current state waits for PR 56, which switches the label on.
- **The shared `.claude/settings.json` asks before `cli prompt`:** `push` writes to the Langfuse project, and `pull` fetches from it.
