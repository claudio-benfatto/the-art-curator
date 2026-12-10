---
paths:
  - "src/art_curator/llm/**"
  - "src/art_curator/agent/**"
  - "src/art_curator/eval/**"
---

# Current Claude API shape (AGENTS.md § 5)

Training priors on these are stale — several changed in 2025–26.

- **Opus 4.6 (chat today): `thinking: {type: "adaptive"}` must be set explicitly** — omitting it means no thinking, unlike Opus 5 where thinking is on by default. `budget_tokens` still works there but is deprecated; don't use it.
- **`effort` on Opus 4.6 is `low`/`medium`/`high`/`max`** — no `xhigh` (that arrived with Opus 4.7). Inside `output_config`, not top-level.
- Opus 5 (if access returns): `thinking: {type: "adaptive"}`, and **never `budget_tokens`** — removed, returns 400.
- **Haiku 4.5 is different:** no `effort` (errors), no adaptive thinking. Extraction runs Haiku with thinking off.
- **No assistant prefill** — 400 on Opus 5. Use tool schemas or system-prompt instructions.
- **No structured outputs / `strict: true` on Bedrock's Messages endpoint.** Validate every tool input and extraction output with pydantic; on failure return a `tool_result` with `is_error: true` (chat) or retry once (extraction).
- Parse tool inputs with `json.loads()`. Never string-match the serialized input.
- **A forced tool is not called exactly once.** Haiku 4.5 sometimes splits one answer over several calls in a reply, sends a list as its JSON text, or leaves an empty list out, and repeats it at temperature 0. `llm/tools.merged_input` reads the calls as one answer, and a retry must answer *every* call or Converse refuses it (`ValidationException`).
