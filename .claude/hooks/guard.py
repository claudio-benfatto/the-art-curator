"""PreToolUse guard: refuse an edit that CI would fail on CLAUDE.md § 1, § 2 or § 3.

CI is the real check (tests/test_boundaries.py, tests/test_no_verbatim.py). This catches the same
thing at the moment Claude writes it, with the same patterns, imported rather than copied, so the
two cannot drift. It reads only the text the edit adds:

- § 2: model-client construction or calls in src/art_curator/ outside llm/client.py.
- § 3: any mention of Telegram in api/ or agent/.
- § 1: a prose key (`description`, `content`, `desc_*`, ...) written into a JSON fixture, where
  third-party prose in a commit means a history rewrite.

It fails open: if it cannot run (environment not synced, a payload it does not understand), the
edit goes ahead and CI stays the backstop.
"""

import json
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SRC = PurePosixPath("src/art_curator")
MODEL_CLIENT = SRC / "llm" / "client.py"
TESTS = PurePosixPath("tests")


def added_text(tool_input: dict) -> str:
    """The text an Edit, MultiEdit or Write would put in the file."""
    if "content" in tool_input:
        return tool_input["content"]
    if "new_string" in tool_input:
        return tool_input["new_string"]
    return "\n".join(edit.get("new_string", "") for edit in tool_input.get("edits", []))


def relative(file_path: str) -> PurePosixPath | None:
    try:
        return PurePosixPath(Path(file_path).resolve().relative_to(ROOT).as_posix())
    except ValueError:
        return None  # outside the repository


def is_fixture(rel: PurePosixPath) -> bool:
    """A file under any `fixtures/` folder of the tests: `tests/pipelines/graf/fixtures/`, or a
    later pipeline's."""
    return rel.is_relative_to(TESTS) and "fixtures" in rel.parts[:-1]


def problems(rel: PurePosixPath, text: str) -> list[str]:
    found: list[str] = []
    if rel.is_relative_to(SRC) and rel.suffix == ".py":
        sys.path.insert(0, str(ROOT))
        from tests.test_boundaries import MODEL_ACCESS, TELEGRAM

        lines = text.splitlines()
        if rel != MODEL_CLIENT:
            found += [
                f"CLAUDE.md § 2: model access outside llm/client.py: {line.strip()}"
                for line in lines
                if MODEL_ACCESS.search(line)
            ]
        if rel.parts[2:3] in (("api",), ("agent",)):
            found += [
                f"CLAUDE.md § 3: {rel.parts[2]}/ must not reference Telegram: {line.strip()}"
                for line in lines
                if TELEGRAM.search(line)
            ]
    elif is_fixture(rel) and rel.suffix == ".json":
        sys.path.insert(0, str(ROOT / "src"))
        from art_curator.pipelines.graf.api import DROP_KEYS, DROP_PREFIXES

        names = [re.escape(k) for k in sorted(DROP_KEYS)]
        names += [re.escape(p) + r"\w*" for p in DROP_PREFIXES]
        key = re.compile(r"""["']?\b(""" + "|".join(names) + r""")\b["']?\s*:""")
        found += [
            f"CLAUDE.md § 1: prose key {m.group(1)!r} in a fixture; record with "
            "`pipeline graf sync --record`, which scrubs it"
            for m in key.finditer(text)
        ]
    return found


def main() -> None:
    event = json.load(sys.stdin)
    tool_input = event.get("tool_input") or {}
    rel = relative(tool_input.get("file_path", ""))
    if rel is None:
        return
    found = problems(rel, added_text(tool_input))
    if found:
        json.dump(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": f"{rel}: " + "; ".join(dict.fromkeys(found)),
                }
            },
            sys.stdout,
        )


if __name__ == "__main__":
    main()
