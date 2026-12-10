---
name: plan-phase
description: Draft the plan for the next build phase (P4 onward) in the repo's house format, with scope, done-when, design decisions, a PR dependency sketch, a PR table with a done-when per PR, and a cost estimate, written to docs/phases/pN.md and PLAN.md § 8. Use when asked to plan a phase, break a phase into PRs, or start P4/P5/P6/P7.
argument-hint: "[phase, e.g. P4]"
---

# Plan a build phase

Plan phase $ARGUMENTS the way P2 and P3 were planned ("Plan P2: crawl, extract, gold-set eval (PRs 17–24)", "Plan P3: agent loop, /chat, curation eval (PRs 26-36)"). This produces a plan as a PR for Claudio to review. It writes no code.

## 1. Read before writing

- `PLAN.md`: § 1 Goal, § 2 Decisions, § 3 Architecture, § 5 Agent tools, § 6 Cost model, the § 8 build-order row for this phase (its deliverable and done-when are the contract), § 9 Open risks, § 10 Deferred.
- The previous phase's `docs/phases/pN.md`, especially its sign-off and what it left "open, not measured". Those are inputs to this phase.
- `docs/phases/p3.md` is the format reference. Copy its shape, not its content.
- `AGENTS.md` hard constraints. Every design decision must respect them. If one can't, say so as an open question rather than designing around it.

If the § 8 row is vague, or conflicts with what the last phase learned, stop and ask before planning against it.

## 2. Write `docs/phases/pN.md`

Use this structure. The headings and bold labels are fixed, so the files read alike.

```markdown
# PN: <deliverable, lower case>

Planned YYYY-MM-DD, not started. In the breakdown, § N is a PLAN.md section. In the build notes, § N is a hard constraint in AGENTS.md.

## Breakdown

**Scope:** what this phase covers and what it explicitly does not. **Done when:** the § 8 done-when made measurable: numbers, the command that shows them, who judges what. Say whether the first numbers are a merge gate or evidence for the next phase.

**Design decisions:**

| Area | Decision | Why |
|---|---|---|
| ... | the decision, concrete: names of tables, tools, settings | the reason, and the alternative it beats |

<dependency sketch: a fenced block, one line per track, ─┬─ / └─ joins, PR numbers and short names>

| # | PR | Done when |
|---|---|---|
| NN | what lands: modules, migration number, CLI command, tests | an observable check, live where it matters |

**Cost:** per run and per month, from § 6's measured numbers, with the arithmetic shown.

## Build notes
```

Rules for the content:

- **PR numbers continue the global sequence.** P3 ended at 36, so the next phase starts at 37. A late split gets a letter (21a), never a renumber.
- **Each PR is one reviewable unit** with its own done-when. A done-when is a check someone can run: "a second run makes zero calls", "a planted X fails the test", "live: ... meets the done-when". "Works" or "is implemented" doesn't count.
- **Order by what unblocks measurement.** Put the eval or harness that judges the phase early, not last, as P2 (gold set) and P3 (curation eval) did.
- **Name what each PR adds to the invariant tests.** A new table is classified in `test_no_verbatim.py`, a new MCP tool is listed there, and a new model call goes through `llm/client.py` with its purpose in `LLM_PURPOSES`.
- **Costs come from measurements**, `pricing.yaml` and § 6, never from memory. Label a guess as an estimate.
- **Anything you can't decide is an open question** under the PR table: one line each, with your recommendation.

## 3. Update PLAN.md

- § 8 build-order row: tighten the deliverable and done-when only if the plan made them measurable. Leave the scope as it is.
- The `**Status:**` and `**Last updated:**` lines at the top: add the plan and bump the revision.
- § 9 or § 10 only if the plan adds a risk or defers something.

Don't touch AGENTS.md unless a hard constraint changes. It won't for a plan.

## 4. Ship it

- Branch, then commit as `Plan PN: <deliverable> (PRs NN–MM)`.
- Open a PR whose body lists the open questions first. Claudio decides those before PR NN starts.
