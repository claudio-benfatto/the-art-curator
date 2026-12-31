"""What the curator is told: the system prompt, and the context each conversation opens with.

The system prompt is a template, `system_prompt.md`, whose `{{variables}}` the tenant (`tenant.py`)
fills. The syntax is Langfuse's, where the prompt is to be edited (ADR 0006). It is otherwise
static: nothing per user, per conversation or per day, so tools and system stay one shareable
cached prefix per deployment (CLAUDE.md § 6). What `tenants/catalunya.yaml` renders is kept in
`tests/snapshots/`, byte for byte (`tests/test_tenant.py`), so no change to it goes unseen.

A template is checked before it can be used (`SystemPrompt`): it has exactly the variables the
code fills, and it names every tool the curator has.

Everything that varies, today's date first, then the user's profile, goes in
`conversation_context`, which is the first block of the first user turn and is never edited
afterwards: an edit to history breaks the cache from that point on.
"""

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from art_curator.agent.profile import Fact
from art_curator.agent.tools import TOOLS
from art_curator.llm.client import PromptRef
from art_curator.tenant import Tenant

CALENDAR_DAYS = 14
# Spelled out rather than `%A`, which follows the process locale.
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

PROMPT_NAME = "curator-system"  # what the prompt is called in Langfuse (ADR 0006)
TEMPLATE_FILE = Path(__file__).with_name("system_prompt.md")

# A `{{variable}}`, in Langfuse's syntax. What is between the braces is checked, not matched, so
# that a name with a typo is refused rather than left in the text.
_VARIABLE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)


def _tenant_paragraph(tenant: Tenant) -> str:
    """The tenant's own paragraph with the blank line before it, so that a tenant without one
    leaves no gap."""
    return f"\n\n{tenant.prompt_paragraph}" if tenant.prompt_paragraph is not None else ""


# Every variable a template must use, and what a tenant fills it with.
VARIABLES: dict[str, Callable[[Tenant], str]] = {
    "name": lambda tenant: tenant.name,
    "guide": lambda tenant: tenant.guide,
    "tenant_paragraph": _tenant_paragraph,
    "coverage_gaps": lambda tenant: tenant.coverage.gaps,
    "coverage_scope": lambda tenant: tenant.coverage.scope,
    "area_example": lambda tenant: tenant.places.area_example,
    "venue_example": lambda tenant: tenant.places.venue_example,
}


class PromptRefused(ValueError):
    """A template the curator cannot be given. The message says everything that is wrong with it."""


@dataclass(frozen=True)
class SystemPrompt:
    """One version of the curator's system prompt: which one it is, and its template. A template
    that fails a check raises `PromptRefused`, so whoever holds a `SystemPrompt` may serve it."""

    ref: PromptRef
    template: str

    def __post_init__(self) -> None:
        if problems := _problems(self.template):
            raise PromptRefused(f"{self.ref}: {'; '.join(problems)}")

    def render(self, tenant: Tenant) -> str:
        """The prompt for `tenant`'s curator. One pass: braces in the tenant's own text are text,
        never a variable."""
        return _VARIABLE.sub(lambda match: VARIABLES[match[1].strip()](tenant), self.template)


def _problems(template: str) -> list[str]:
    """Why `template` cannot be served; nothing when it can. The checks are of structure, not of
    meaning (ADR 0006). A tool's name is looked for as a word anywhere in the text, so `remember`,
    an ordinary word too, is found even in a template that no longer explains that tool."""
    found = {name.strip() for name in _VARIABLE.findall(template)}
    problems = [f"unknown variable {{{{{name}}}}}" for name in sorted(found - VARIABLES.keys())]
    problems += [f"missing variable {{{{{name}}}}}" for name in sorted(VARIABLES.keys() - found)]
    rest = _VARIABLE.sub("", template)
    if "{{" in rest or "}}" in rest:
        problems.append("a {{ or }} without its pair")
    problems += [
        f"does not name the tool {tool.name}"
        for tool in TOOLS
        if not re.search(rf"\b{tool.name}\b", template)
    ]
    return problems


@lru_cache
def git_prompt() -> SystemPrompt:
    """The copy in git, `system_prompt.md`, known by a hash of its text."""
    template = TEMPLATE_FILE.read_text(encoding="utf-8").strip()
    digest = hashlib.sha256(template.encode()).hexdigest()[:8]
    return SystemPrompt(PromptRef(PROMPT_NAME, f"git-{digest}"), template)


# Opens the first turn after a client shares where the person is, ahead of their own words: the
# model learns that there is a point, never where it is (`agent/location.py`). Fixed, so a turn
# that carries it is as replayable as any other.
LOCATION_SHARED = (
    "<location>The person has shared where they are. search_events and build_itinerary with "
    "near_me measure from there.</location>"
)


def local_today(timezone: str) -> date:
    """Today at the venues, in the tenant's `timezone`: the day a conversation's calendar starts
    from."""
    return datetime.now(ZoneInfo(timezone)).date()


def conversation_context(today: date, timezone: str, profile: Sequence[Fact] = ()) -> str:
    """The block a conversation opens with: today, in the tenant's `timezone`, and the next
    CALENDAR_DAYS days, each with its weekday, so that a day the user names is looked up, never
    worked out; then the user's profile as it stood when the conversation opened, each fact with
    the id `remember` corrects it by."""
    days = [today + timedelta(days=offset) for offset in range(CALENDAR_DAYS)]
    calendar = "\n".join(
        f"{WEEKDAYS[day.weekday()]} {day.isoformat()}" + (" (today)" if day == today else "")
        for day in days
    )
    return (
        "<context>\n"
        f"Today is {WEEKDAYS[today.weekday()]} {today.isoformat()}, in {timezone}.\n"
        f"Calendar:\n{calendar}\n"
        f"{_render_profile(profile)}\n"
        "</context>"
    )


def _render_profile(profile: Sequence[Fact]) -> str:
    if not profile:
        return "Remembered about this person: nothing yet."
    facts = "\n".join(f"[{fact.id}] {fact.topic}: {fact.fact}" for fact in profile)
    return f"Remembered about this person ([id] topic: fact):\n{facts}"
