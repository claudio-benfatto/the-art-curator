"""Architecture invariants from CLAUDE.md, checked by scanning source text.

§2: model clients are constructed and called only in `llm/client.py`, and so is Pydantic AI's
model layer; its agent framework is used nowhere (ADR 0002).
§3: `api/` and `agent/` never reference Telegram, and `queries/` knows nothing of who asks: no
agent, API, client, MCP or CLI imports, so the dev MCP server and the agent tools share it as is.
The agent knows no transport (no web framework, API or client imports); the API knows no client;
and a client reaches the curator only over HTTP, never by importing the backend.
ADR 0004: a pipeline reaches the core only through the contract, the loader and the model client
(with the few modules they need, `PIPELINE_MAY_IMPORT`), and nothing outside `pipelines/` imports
a pipeline. The CLI finds the pipelines without naming one.
"""

import ast
import re
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "src" / "art_curator"
MODEL_CLIENT = PKG / "llm" / "client.py"

# `bedrock-runtime` is boto3's service name. Mantle is matched by its endpoint's host only
# (`bedrock-mantle.<region>…`): `bedrock-mantle` alone is also a provider in a model spec
# (`llm/spec.py`), which config and the CLI name.
MODEL_ACCESS = re.compile(
    r"AnthropicBedrock|AnthropicBedrockMantle|\bAnthropic\s*\("
    r"|bedrock-runtime|bedrock-mantle\."
    r"|\.messages\.(create|stream)\b|\.converse(_stream)?\s*\(|\.invoke_model\w*\s*\("
)
TELEGRAM = re.compile(r"telegram", re.IGNORECASE)

# ADR 0002: Pydantic AI's model layer reaches a model, so like the SDKs it is used only in
# `llm/client.py`. Its message, tool and exception types are allowed everywhere: callers speak
# them.
PYDANTIC_AI_FACADE = re.compile(
    r"\bpydantic_ai\.(direct|models|providers|embeddings)\b"
    r"|^\s*from\s+pydantic_ai\s+import\b.*\b(direct|models|providers|embeddings)\b"
    r"|\bEmbedder\b|\bmodel_request\w*"
)
# ADR 0002: the framework around that layer is used nowhere. The agent loop stays our own
# (§ 7), and its spans and costs stay `llm/client.py`'s (§ 2). `Agent` is matched where it is
# imported or built, not as a word: "User-Agent" is one.
PYDANTIC_AI_FRAMEWORK = re.compile(
    r"\bAgent\s*[(\[]|\bpydantic_ai\.(Agent|agent|toolsets|capabilities|durable_exec|ext)\b"
    r"|^\s*from\s+pydantic_ai\s+import\b.*\b(Agent|agent|toolsets|capabilities|durable_exec|ext)\b"
    r"|\bpydantic_graph\b|\bpydantic_evals\b|\binstrument_all\b|\blogfire\b"
)


def _imports(*, packages: tuple[str, ...] = (), ours: tuple[str, ...]) -> re.Pattern[str]:
    """An import of any of `packages`, or of any of `ours` (subpackages of art_curator), in either
    `import` form."""
    modules = [*packages, *(rf"art_curator\.{name}" for name in ours)]
    return re.compile(
        r"^\s*(from|import)\s+(" + "|".join(modules) + r")\b"
        r"|^\s*from\s+art_curator\s+import\b.*\b(" + "|".join(ours) + r")\b"
    )


TRANSPORT = _imports(
    packages=("fastapi", "starlette", "uvicorn", "mcp", "typer", "telegram"),
    ours=("api", "clients", "cli", "mcp_server"),
)
CLIENT = _imports(packages=("mcp", "typer", "telegram"), ours=("clients", "cli", "mcp_server"))
BACKEND = _imports(ours=("agent", "api", "queries", "db", "llm", "ingest", "eval", "config"))
CALLER = _imports(
    packages=("mcp", "fastapi", "starlette", "typer", "telegram"),
    ours=("agent", "api", "clients", "mcp_server", "cli"),
)


# What a pipeline may import from the core (ADR 0004): the contract, the loader and the model
# client, and what those need to be used: the model spec and tool helpers that go with the client,
# settings and sessions, the column helpers its own tables are built with (no table among them),
# the text comparisons the core shares, and the telemetry a command flushes.
PIPELINE_MAY_IMPORT = (
    "contract", "ingest.load", "llm.client", "llm.spec", "llm.tools", "config", "db.session",
    "db.columns", "text", "obs.telemetry",
)  # fmt: skip
PIPELINES = PKG / "pipelines"
# A named pipeline, in either import form; `from art_curator import pipelines`, the container the
# CLI searches, is not one.
A_PIPELINE = re.compile(
    r"^\s*(from|import)\s+art_curator\.pipelines\.\w"
    r"|^\s*from\s+art_curator\.pipelines\s+import\b"
)
# Core modules that still read GRAF's tables, until P5 PR 46 moves the queries and the embedder onto
# the canonical ones. PR 46 empties this; the test fails as soon as an entry stops importing.
READS_GRAF_UNTIL_PR_46 = ("queries/events.py", "ingest/embedding.py")


def _sources(root: Path) -> list[Path]:
    return sorted(root.rglob("*.py")) if root.exists() else []


def _violations(files: list[Path], pattern: re.Pattern[str]) -> list[str]:
    return [
        f"{path.relative_to(PKG.parent)}:{lineno}: {line.strip()}"
        for path in files
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]


def test_model_access_only_in_llm_client():
    files = [p for p in _sources(PKG) if p != MODEL_CLIENT]
    assert not _violations(files, MODEL_ACCESS), "model access outside llm/client.py"


def test_pydantic_ai_model_layer_only_in_llm_client():
    files = [p for p in _sources(PKG) if p != MODEL_CLIENT]
    assert not _violations(files, PYDANTIC_AI_FACADE), "Pydantic AI's model layer outside client"


def test_pydantic_ai_framework_is_used_nowhere():
    assert not _violations(_sources(PKG), PYDANTIC_AI_FRAMEWORK), "Pydantic AI's framework used"


@pytest.mark.parametrize("layer", ["api", "agent"])
def test_backend_does_not_know_telegram(layer):
    files = _sources(PKG / layer)
    assert files, f"{layer}/ moved: update this test"
    assert not _violations(files, TELEGRAM), f"{layer}/ references Telegram"


def test_the_agent_knows_no_transport():
    assert not _violations(_sources(PKG / "agent"), TRANSPORT), "agent/ imports a transport"


def test_the_api_knows_no_client():
    assert not _violations(_sources(PKG / "api"), CLIENT), "api/ imports a client or the CLI"


def test_clients_reach_the_curator_only_over_http():
    files = _sources(PKG / "clients")
    assert files, "clients/ moved: update this test"
    assert not _violations(files, BACKEND), "clients/ imports the backend"


def test_queries_know_nothing_of_their_callers():
    files = _sources(PKG / "queries")
    assert files, "queries/ moved: update this test"
    assert not _violations(files, CALLER), "queries/ imports an agent or transport concern"


def _core_sources() -> list[Path]:
    return [p for p in _sources(PKG) if not p.is_relative_to(PIPELINES)]


def test_the_core_imports_no_pipeline():
    files = [p for p in _core_sources() if str(p.relative_to(PKG)) not in READS_GRAF_UNTIL_PR_46]
    assert not _violations(files, A_PIPELINE), "the core imports a pipeline"


@pytest.mark.parametrize("module", READS_GRAF_UNTIL_PR_46)
def test_the_core_modules_that_still_read_graf_are_named_until_pr_46(module):
    """Each exception still needs to be one: an entry that no longer imports a pipeline comes off
    the list, so it cannot hide a new import later."""
    assert _violations([PKG / module], A_PIPELINE), f"{module} reads no pipeline: drop it"


def test_only_the_cli_searches_the_pipelines():
    container = re.compile(r"^\s*from\s+art_curator\s+import\b.*\bpipelines\b")
    found = {str(p.relative_to(PKG)) for p in _core_sources() if _violations([p], container)}
    assert found == {"cli.py"}


def _pipeline_imports(path: Path) -> list[str]:
    """What `path` imports of ours, as dotted names under art_curator: a module, or a name in one
    (`config.get_settings`). Read from the syntax tree, so an import over several lines counts."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found += [
                a.name.removeprefix("art_curator.")
                for a in node.names
                if a.name.startswith("art_curator.")
            ]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "art_curator":
                found += [a.name for a in node.names]
            elif node.module.startswith("art_curator."):
                package = node.module.removeprefix("art_curator.")
                found += [f"{package}.{a.name}" for a in node.names]
    return found


@pytest.mark.parametrize(
    "pipeline", sorted(p.name for p in PIPELINES.iterdir() if (p / "__init__.py").exists())
)
def test_a_pipeline_reaches_the_core_only_through_the_contract(pipeline):
    own = f"pipelines.{pipeline}"
    wrong = [
        f"{path.relative_to(PKG)}: art_curator.{name}"
        for path in _sources(PIPELINES / pipeline)
        for name in _pipeline_imports(path)
        if name != own
        and not name.startswith(f"{own}.")
        and not any(name == m or name.startswith(f"{m}.") for m in PIPELINE_MAY_IMPORT)
    ]
    assert not wrong, "a pipeline reaches past the contract"


def test_there_is_a_pipeline_to_check():
    assert (PIPELINES / "graf" / "__init__.py").exists(), "pipelines/ moved: update this test"


@pytest.mark.parametrize(
    ("line", "names"),
    [
        ("from art_curator.db.models import Item", ["db.models.Item"]),
        ("from art_curator import queries", ["queries"]),
        (
            "from art_curator.agent import (\n    loop,\n    tools,\n)",
            ["agent.loop", "agent.tools"],
        ),
        ("import art_curator.queries.events as q", ["queries.events"]),
        ("import json", []),
    ],
)
def test_pipeline_import_reader_sees(line, names, tmp_path):
    path = tmp_path / "planted.py"
    path.write_text(line + "\n")
    assert _pipeline_imports(path) == names


@pytest.mark.parametrize(
    "line",
    [
        "from art_curator.pipelines.graf.models import Venue",
        "from art_curator.pipelines import graf",
        "import art_curator.pipelines.graf.batch",
    ],
)
def test_a_pipeline_pattern_catches(line):
    assert A_PIPELINE.search(line)


def test_a_pipeline_pattern_lets_the_container_through():
    assert not A_PIPELINE.search("from art_curator import pipelines")


@pytest.mark.parametrize(
    "line",
    [
        "from mcp.server.mcpserver import MCPServer",
        "import typer",
        "from art_curator.agent.loop import run",
        "from art_curator import mcp_server",
        "from art_curator import config, cli",
    ],
)
def test_caller_pattern_catches(line):
    assert CALLER.search(line)


@pytest.mark.parametrize(
    ("pattern", "line"),
    [
        (TRANSPORT, "from fastapi import FastAPI"),
        (TRANSPORT, "from art_curator.api.main import app"),
        (TRANSPORT, "from art_curator import clients"),
        (CLIENT, "from art_curator.clients.api import CuratorApi"),
        (CLIENT, "from art_curator import cli"),
        (BACKEND, "from art_curator.agent.loop import Curator"),
        (BACKEND, "from art_curator import config"),
        (BACKEND, "import art_curator.db.models"),
    ],
)
def test_import_patterns_catch(pattern, line):
    assert pattern.search(line)


@pytest.mark.parametrize(
    ("pattern", "line"),
    [
        (TRANSPORT, "from art_curator.agent.tools import CuratorTools"),
        (CLIENT, "from art_curator.agent.loop import Curator"),
        (BACKEND, "import httpx2"),
        (BACKEND, "from art_curator.clients import api"),
    ],
)
def test_import_patterns_let_through(pattern, line):
    assert not pattern.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "chat = AnthropicBedrockMantle(aws_region=r)",
        "client = boto3.client('bedrock-runtime')",
        "resp = await chat.messages.create(model=m)",
        "brt.converse(modelId=m, messages=msgs)",
        "brt.invoke_model_with_response_stream(body=b)",
        'base_url = "https://bedrock-mantle.eu-west-1.api.aws/v1"',
    ],
)
def test_model_access_pattern_catches(line):
    assert MODEL_ACCESS.search(line)


@pytest.mark.parametrize(
    "line",
    [
        'CHAT_PROVIDERS = ("bedrock-invoke", "bedrock-mantle")',
        "chat_model = ModelSpec.parse('bedrock-mantle:anthropic.claude-opus-5')",
    ],
)
def test_model_access_pattern_lets_a_provider_name_through(line):
    assert not MODEL_ACCESS.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "from pydantic_ai.direct import model_request",
        "from pydantic_ai.models.anthropic import AnthropicModel",
        "from pydantic_ai.providers.bedrock import BedrockProvider",
        "from pydantic_ai import Embedder",
        "from pydantic_ai import models",
        "response = await model_request_stream(model, messages)",
        "import pydantic_ai.embeddings",
    ],
)
def test_pydantic_ai_facade_pattern_catches(line):
    assert PYDANTIC_AI_FACADE.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "from pydantic_ai import Agent",
        "agent = Agent('bedrock:x', tools=[t])",
        "agent = pydantic_ai.Agent(model)",
        "from pydantic_ai.toolsets import FunctionToolset",
        "from pydantic_ai.durable_exec.temporal import TemporalAgent",
        "from pydantic_graph import Graph",
        "from pydantic_evals import Dataset",
        "Agent.instrument_all()",
        "import logfire",
    ],
)
def test_pydantic_ai_framework_pattern_catches(line):
    assert PYDANTIC_AI_FRAMEWORK.search(line)


@pytest.mark.parametrize(
    ("pattern", "line"),
    [
        (PYDANTIC_AI_FACADE, "from pydantic_ai.messages import ModelRequest, UserPromptPart"),
        (PYDANTIC_AI_FACADE, "from pydantic_ai.tools import ToolDefinition"),
        (PYDANTIC_AI_FACADE, "from pydantic_ai.exceptions import ModelAPIError"),
        (PYDANTIC_AI_FACADE, "class QueryEmbedder:"),
        (PYDANTIC_AI_FRAMEWORK, 'headers={"User-Agent": policy.user_agent}'),
        (PYDANTIC_AI_FRAMEWORK, "from pydantic_ai.messages import ModelResponse"),
    ],
)
def test_pydantic_ai_patterns_let_through(pattern, line):
    assert not pattern.search(line)
