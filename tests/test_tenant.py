"""The tenant config (`tenant.py`, ADR 0004) and what is rendered from it: the system prompt and
the tool definitions. What Catalunya's file renders is kept byte for byte in
`tests/snapshots/catalunya/`, last changed for `closes_by` (P6, PR 53): a change to it is a
change to what the model is sent, and to its cache prefix (CLAUDE.md § 6).
No database, no model."""

import asyncio
from datetime import date
from pathlib import Path

import pydantic_core
import pytest
import yaml

from art_curator.agent.loop import Conversation, curator_for
from art_curator.agent.prompt import conversation_context, git_prompt
from art_curator.agent.tools import near_description, tool_definitions
from art_curator.config import get_settings
from art_curator.llm import curation_judge
from art_curator.tenant import Tenant, TenantConfigError, get_tenant, load_tenant
from tests.llm_stub import ChatStub
from tests.tenants import CATALUNYA, CATALUNYA_FILE, HARBOUR, HARBOUR_FILE, system_prompt
from tests.test_agent import CHAT_SPEC, NOBODY, NoDatabase, text

SNAPSHOTS = Path(__file__).resolve().parent / "snapshots" / "catalunya"
EXAMPLE = load_tenant(Path(__file__).resolve().parents[1] / "examples" / "tenant.yaml")
# What only Catalunya's text says: none of it may reach another tenant's curator.
CATALUNYA_WORDS = ("Catalunya", "Barcelona", "GRAF", "Poblenou", "MACBA", "barri", "Canyelles")


def _definitions_json(tenant: Tenant, *, ranked: bool) -> bytes:
    return pydantic_core.to_json(list(tool_definitions(tenant, ranked=ranked)), indent=2) + b"\n"


# --- Catalunya, byte for byte --------------------------------------------------------------------


def test_catalunya_renders_the_system_prompt_byte_for_byte():
    assert system_prompt(CATALUNYA) == (SNAPSHOTS / "system_prompt.txt").read_text("utf-8")


@pytest.mark.parametrize(
    ("ranked", "snapshot"), [(False, "tools.json"), (True, "ranked_tools.json")]
)
def test_catalunya_renders_the_tool_definitions_byte_for_byte(ranked, snapshot):
    """Key order included: the request is the bytes the cache matches on."""
    assert _definitions_json(CATALUNYA, ranked=ranked) == (SNAPSHOTS / snapshot).read_bytes()


def test_the_repository_runs_as_catalunya_in_tests():
    assert get_tenant() == CATALUNYA
    assert load_tenant(CATALUNYA_FILE).timezone == "Europe/Madrid"


# --- a second tenant -----------------------------------------------------------------------------


def test_a_second_tenant_renders_its_own_prompt():
    prompt = system_prompt(HARBOUR)

    assert prompt.startswith(
        "You are The Harbour Guide, a guide to the Portwick Maritime Museum: its galleries, talks "
        "and family days. You help one person decide what to go and see.\n\n"
        "The museum's own descriptions are its curators' words: quote them when they help.\n\n"
        "Each conversation opens with a context block"
    )
    assert f"- {HARBOUR.coverage.gaps} Do not offer to look up" in prompt
    assert f"- {HARBOUR.coverage.scope} When a search comes back thin" in prompt
    assert '("I\'m near the Old Quay", "I\'ll be near the Boat Hall")' in prompt
    assert [word for word in CATALUNYA_WORDS if word in prompt] == []
    assert "{" not in prompt  # every placeholder filled


def test_the_rest_of_the_prompt_is_every_tenants():
    """Only the tenant's pieces differ: the rules are the same for everyone."""
    catalunya, harbour = system_prompt(CATALUNYA), system_prompt(HARBOUR)
    rules = catalunya[catalunya.index("Rules:") :]
    assert harbour.endswith(rules)


def test_a_second_tenant_renders_its_own_tools():
    definitions = {d.name: d for d in tool_definitions(HARBOUR, ranked=True)}
    near = definitions["search_events"].parameters_json_schema["properties"]["near"]

    assert near["description"] == (
        "Where the user will be, as they named it: a gallery, a floor or a part of town. "
        "Distances are measured from it and the nearest come first. 'name, within' picks one of "
        "two places of a name."  # Harbour gives no example
    )
    sent = _definitions_json(HARBOUR, ranked=True).decode()
    assert [word for word in CATALUNYA_WORDS if word in sent] == []
    # Nothing but `near` differs from Catalunya's.
    for ranked in (False, True):
        theirs = tool_definitions(HARBOUR, ranked=ranked)
        ours = tool_definitions(CATALUNYA, ranked=ranked)
        for mine, catalan in zip(theirs, ours, strict=True):
            mine_schema = pydantic_core.to_json(mine.parameters_json_schema).replace(
                near_description(HARBOUR).encode(), near_description(CATALUNYA).encode()
            )
            assert (mine.name, mine.description) == (catalan.name, catalan.description)
            assert mine_schema == pydantic_core.to_json(catalan.parameters_json_schema)


@pytest.mark.parametrize("tenant", [CATALUNYA, HARBOUR, EXAMPLE], ids=lambda t: t.region)
def test_every_tenant_gets_the_itinerary_and_its_rules(tenant):
    """The tool needs only venues with points, so no tenant's file turns it on (P6)."""
    prompt = system_prompt(tenant)
    definitions = {d.name: d for d in tool_definitions(tenant)}
    build = definitions["build_itinerary"]

    assert "- build_itinerary turns the shows you chose for one day into a visit" in prompt
    assert "Never call it unasked." in prompt
    assert (
        "- When you built an itinerary, the reply is that itinerary: its stops in its order"
        in prompt
    )
    near = build.parameters_json_schema["properties"]["near"]
    assert near["description"] == near_description(tenant)
    if tenant is not CATALUNYA:
        sent = prompt + _definitions_json(tenant, ranked=False).decode()
        assert [word for word in CATALUNYA_WORDS if word in sent] == []


def test_the_curator_is_sent_its_tenants_prompt_and_tools():
    stub = ChatStub()
    stub.reply(content=[text("Hello.")])
    curator = curator_for(
        stub.client,
        NoDatabase(),
        NOBODY,
        tenant=HARBOUR,
        prompt=git_prompt(),
        model=CHAT_SPEC,
        effort="medium",
        embed_model=None,
        record_trace=None,
    )

    today = date(2026, 12, 23)
    conversation = Conversation(conversation_context(today, HARBOUR.timezone))
    asyncio.run(curator.turn(conversation, "Hi"))

    [request] = stub.requests
    assert request["system"][0]["text"] == system_prompt(HARBOUR)
    near = request["tools"][0]["input_schema"]["properties"]["near"]
    assert near["description"] == near_description(HARBOUR)
    first = request["messages"][0]["content"][0]["text"]
    assert "Today is Wednesday 2026-12-23, in America/Halifax." in first


def test_the_judge_reads_the_conversation_as_its_tenants():
    assert "The Harbour Guide" in curation_judge.system_prompt(HARBOUR)
    assert "art events in Portwick" in curation_judge.system_prompt(HARBOUR)
    assert "art events in Catalunya" in curation_judge.system_prompt(CATALUNYA)


# --- the config itself ---------------------------------------------------------------------------


def _harbour(**changes) -> dict:
    return {**yaml.safe_load(HARBOUR_FILE.read_text("utf-8")), **changes}


def test_the_safe_defaults():
    """A tenant takes no owner text and prices in euros unless its file says otherwise."""
    loose = _harbour()
    del loose["owner_descriptions"], loose["currency"]
    tenant = Tenant.model_validate(loose)
    assert (tenant.owner_descriptions, tenant.currency) == (False, "EUR")
    assert tenant.travel_times == "estimate"
    assert (HARBOUR.owner_descriptions, HARBOUR.currency) == (True, "CAD")
    # Commands a tenant does not describe keep the default words.
    assert HARBOUR.branding.commands.new == "Begin again"
    assert HARBOUR.branding.commands.forget == "Delete what I remember and every conversation"


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"timezone": "Europe/Barcelona"}, "not an IANA timezone"),
        ({"currency": "euros"}, "currency"),
        ({"travel_times": "my-router"}, "'my-router' is not one of: estimate"),
        ({"languages": []}, "languages"),
        ({"languages": ["english"]}, "languages"),
        ({"owner": "someone"}, "Extra inputs are not permitted"),
        ({"guide": "  "}, "guide"),
    ],
)
def test_a_tenant_file_that_cannot_work_is_refused(changes, problem):
    with pytest.raises(ValueError, match=problem):
        Tenant.model_validate(_harbour(**changes))


def test_branding_fits_a_chat_apps_profile():
    branding = _harbour()["branding"]
    for field, limit in (("short_description", 120), ("description", 512)):
        with pytest.raises(ValueError, match=field):
            Tenant.model_validate(_harbour(branding={**branding, field: "x" * (limit + 1)}))


@pytest.fixture
def tenant_config(monkeypatch):
    """Set TENANT_CONFIG for one test, and read settings afresh around it."""

    def _set(value: str) -> None:
        monkeypatch.setenv("TENANT_CONFIG", value)
        get_settings.cache_clear()

    yield _set
    get_settings.cache_clear()


def test_without_tenant_config_nothing_guesses_one(tenant_config):
    tenant_config("")
    with pytest.raises(TenantConfigError, match="TENANT_CONFIG is not set"):
        get_tenant()


def test_a_tenant_config_that_is_not_a_tenant_says_which_file(tenant_config, tmp_path):
    missing = tmp_path / "nowhere.yaml"
    tenant_config(str(missing))
    with pytest.raises(TenantConfigError, match="nowhere.yaml"):
        get_tenant()
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text("name: Somebody\n", encoding="utf-8")
    tenant_config(str(wrong))
    with pytest.raises(TenantConfigError, match="wrong.yaml is not a tenant file"):
        get_tenant()


def test_another_tenant_is_another_file(tenant_config):
    tenant_config(str(HARBOUR_FILE))
    assert get_tenant() == HARBOUR
