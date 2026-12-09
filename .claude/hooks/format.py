"""PostToolUse: `ruff format` the Python file Claude just edited, so the CI lint job's
`ruff format --check` never fails on whitespace.

Format only, not `ruff check --fix`: mid-change, an import added before its first use would be
removed as unused. Lint findings are left to the person or to `uv run ruff check .`.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    event = json.load(sys.stdin)
    path = Path((event.get("tool_input") or {}).get("file_path", ""))
    if path.suffix != ".py" or not path.is_file() or not path.resolve().is_relative_to(ROOT):
        return
    subprocess.run(["ruff", "format", "--quiet", str(path)], check=False)


if __name__ == "__main__":
    main()
