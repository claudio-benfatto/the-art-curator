"""The tenants tests run as. Catalunya's is the repository's own file, which `conftest.py` names in
TENANT_CONFIG for every test, and what it renders is what the model is sent in every test of the
curator. Harbour is made up for the tests (`tenant_harbour.yaml`): a second tenant, which must
render a prompt of its own."""

from pathlib import Path

from art_curator.agent.prompt import git_prompt
from art_curator.agent.tools import tool_definitions
from art_curator.tenant import Tenant, load_tenant


def system_prompt(tenant: Tenant) -> str:
    """What `tenant`'s curator is told: the prompt in git, rendered for it."""
    return git_prompt().render(tenant)


CATALUNYA_FILE = Path(__file__).resolve().parents[1] / "tenants" / "catalunya.yaml"
CATALUNYA = load_tenant(CATALUNYA_FILE)
TIMEZONE = CATALUNYA.timezone
SYSTEM_PROMPT = system_prompt(CATALUNYA)
TOOL_DEFINITIONS = tool_definitions(CATALUNYA)
RANKED_TOOL_DEFINITIONS = tool_definitions(CATALUNYA, ranked=True)

HARBOUR_FILE = Path(__file__).resolve().parent / "tenant_harbour.yaml"
HARBOUR = load_tenant(HARBOUR_FILE)

# What a `Curator` is made with to send what Catalunya's curator sends: `Curator(..., **this)`.
CATALUNYA_CURATOR = {
    "system": SYSTEM_PROMPT,
    "prompt": git_prompt().ref,
    "tool_definitions": TOOL_DEFINITIONS,
}
