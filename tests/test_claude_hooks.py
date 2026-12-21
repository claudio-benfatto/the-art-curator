"""The Claude Code hooks in .claude/: the guard refuses what CI would fail on, and lets the rest by.

The guard imports its patterns from test_boundaries.py and pipelines/graf/api.py, so these tests
are about the wiring (which paths, which tools, the deny shape), not the patterns themselves.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOKS = ROOT / ".claude" / "hooks"
SETTINGS = ROOT / ".claude" / "settings.json"


def guard(tool_input: dict) -> str | None:
    """The guard's deny reason for an edit, or None if it lets the edit by."""
    done = subprocess.run(
        [sys.executable, str(HOOKS / "guard.py")],
        input=json.dumps({"tool_name": "Edit", "tool_input": tool_input}),
        capture_output=True,
        text=True,
        check=True,
    )
    if not done.stdout:
        return None
    output = json.loads(done.stdout)["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


def path(rel: str) -> str:
    return str(ROOT / rel)


@pytest.mark.parametrize(
    "tool_input",
    [
        {"file_path": path("src/art_curator/agent/new.py"), "content": "c = AnthropicBedrock()\n"},
        {"file_path": path("src/art_curator/ingest/x.py"), "new_string": "r = c.converse(**kw)"},
        {
            "file_path": path("src/art_curator/eval/x.py"),
            "edits": [{"new_string": "ok = 1"}, {"new_string": "client.messages.create("}],
        },
    ],
)
def test_model_access_outside_the_client_is_refused(tool_input):
    assert "§ 2" in guard(tool_input)


def test_model_access_in_the_client_is_allowed():
    assert (
        guard(
            {
                "file_path": path("src/art_curator/llm/client.py"),
                "new_string": "self._c = AnthropicBedrock()",
            }
        )
        is None
    )


@pytest.mark.parametrize("layer", ["api", "agent"])
def test_telegram_in_the_backend_is_refused(layer):
    reason = guard(
        {
            "file_path": path(f"src/art_curator/{layer}/x.py"),
            "new_string": "from telegram import Update",
        }
    )
    assert "§ 3" in reason


def test_telegram_in_a_client_is_allowed():
    assert (
        guard(
            {
                "file_path": path("src/art_curator/clients/bot.py"),
                "new_string": "from telegram import Update",
            }
        )
        is None
    )


@pytest.mark.parametrize("key", ["desc_ca", "content", "description", "excerpt"])
def test_prose_key_in_a_json_fixture_is_refused(key):
    reason = guard(
        {
            "file_path": path("tests/pipelines/graf/fixtures/graf/x.json"),
            "content": json.dumps({"id": 1, "acf": {key: "planted"}}),
        }
    )
    assert "§ 1" in reason and key in reason


def test_css_content_in_an_html_fixture_is_allowed():
    assert (
        guard(
            {
                "file_path": path("tests/pipelines/graf/fixtures/crawl/x.html"),
                "content": "<style>a::after { content: ''; }</style>",
            }
        )
        is None
    )


def test_files_outside_the_guarded_paths_are_allowed():
    assert guard({"file_path": path("tests/test_x.py"), "content": "AnthropicBedrock()"}) is None
    assert guard({"file_path": "/tmp/elsewhere.py", "content": "AnthropicBedrock()"}) is None


def test_settings_run_the_hooks_that_exist():
    hooks = json.loads(SETTINGS.read_text())["hooks"]
    commands = [h["command"] for event in hooks.values() for m in event for h in m["hooks"]]
    for name in ("guard.py", "format.py"):
        assert any(name in c for c in commands)
        assert (HOOKS / name).is_file()
