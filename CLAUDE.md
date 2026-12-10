@AGENTS.md

## Claude Code

`.claude/settings.json` is the shared Claude Code setup. Tests, `ruff`, `uv sync` and read-only commands run without prompting. Anything that spends money or changes shared state asks first, even when a local allow rule would cover it: the model-calling and live-fetching CLI commands, `terraform apply`/`destroy`/`import`/`state`, `alembic downgrade`, `gh pr merge`, force pushes, and edits to `test_no_verbatim.py` and `test_boundaries.py`. Two hooks run on every edit. `hooks/guard.py` refuses an edit that CI would fail on § 1 (prose keys in JSON fixtures), § 2 or § 3, using the patterns imported from those tests. `hooks/format.py` runs `ruff format` on the edited file. The guard fails open, so CI stays the real check. `tests/test_claude_hooks.py` covers the guard's wiring.

`.github/workflows/claude-review.yml` runs Claude Code on every non-draft PR to review it against AGENTS.md and the rules below. It reads `.claude/`, CLAUDE.md and AGENTS.md from the base branch, so a change to them takes effect on the PRs after it merges.

Path-scoped rules in `.claude/rules/` load when Claude reads or edits a matching file: `venue-pages`, `bedrock`, `claude-api`, `cache`, `graf` and `terraform`. A rule that loads on demand is cut past 40,000 characters, so keep each well under that.

Project skills in `.claude/skills/`: `/plan-phase` drafts the next phase's plan in `docs/phases/`, `/record-run` writes a live run's `llm_calls` numbers into its phase file, and `/add-bedrock-model` wires a new model through Terraform, pricing, config and Smoke. Claude can use the first two unprompted; `/add-bedrock-model` runs only when typed, since it ends in an IAM apply and paid calls.
