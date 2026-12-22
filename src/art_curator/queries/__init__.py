"""Read-only queries over the canonical tables, shared by the dev MCP server and the agent tools.

Nothing here knows who is asking: no agent, transport or MCP types (CLAUDE.md § 3). Nothing here
knows a source either: every row came through the loader (ADR 0004).
"""
