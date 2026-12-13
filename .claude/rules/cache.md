---
paths:
  - "src/art_curator/llm/client.py"
  - "src/art_curator/agent/**"
  - "src/art_curator/db/**"
  - "migrations/**"
---

# Cache layout (AGENTS.md § 6)

**A breakpoint at the end of the conversation, moved every turn** — `cached_tail(messages)` in `llm/client.py`. Caching is a prefix match, so that one breakpoint covers tools, system prompt and every earlier turn.

```
tool definitions → system prompt → conversation … [breakpoint on the last block]
```

This replaces the original design (one breakpoint on the static prefix + top-level automatic caching), which the current transport and model rule out:

- **InvokeModel has no top-level `cache_control`** — it's a Mantle-only feature. `create_message` raises if you pass it with a profile model, because the alternative is a silently uncached conversation.
- **Opus 4.6's minimum cacheable prefix is 4096 tokens**, and our static prefix is ~2.5k. A breakpoint on the prefix alone would cache **nothing**. `static_prefix()` still marks it, which costs nothing and starts working if chat moves back to a 512-minimum model.

So caching begins only once a conversation passes 4096 tokens. Early turns pay full price — expected, not a bug.

Verified 2026-09-23 on Opus 4.6: a 7k-token prefix wrote 7015 tokens, and the next call read all 7015.

Never put `datetime.now()` or a per-request ID before the breakpoint. Verify with `usage.cache_read_input_tokens`; if it stays zero across turns, something in the prefix is varying.

Minimum cacheable prefix is model-dependent and **not monotonic across generations**: Opus 5 is 512; **Opus 4.6 and Haiku 4.5 are 4096**. The extraction prompt plus its tool schema is ~3.5k tokens (measured 2026-10-29), so it **silently never caches** — no error, just `cache_creation_input_tokens: 0`. Cost estimates already assume this; don't hunt for a hit that cannot exist.

TTL is 5 minutes by default. The 1-hour TTL costs 2× on write and needs three reads to pay off — measure the start-to-start gap before switching.

## What keeps the prefix byte-identical

- **`messages.content` is `json`, not `jsonb`**: `jsonb` reorders keys, a tool call's input would come back in another order, and the replayed request would stop matching the cached one.
- History is append-only: response blocks are replayed as `to_dict(exclude_none=True)` gave them. A profile fact remembered mid-conversation shows only through its tool result until the next conversation, since re-rendering the context block would edit the prefix.
- A shared location (P4) is a fixed `<location>` text block in the user turn, stored with it, and `near_me` is offered whether or not a point exists: neither the tools nor any earlier block changes when a client shares one.
- A streamed request body is byte-identical to the unstreamed one (InvokeModel moves `stream` into the URL), so either path reads the other's cache.
