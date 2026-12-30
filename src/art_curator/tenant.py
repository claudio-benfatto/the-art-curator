"""Who this deployment serves: its tenant (ADR 0004). One tenant per deployment, so there is no
tenant column and no tenant filter anywhere: the database, the API and the bot are all this one's.

`TENANT_CONFIG` names a YAML file (`tenants/catalunya.yaml`, or a demo's own). It holds what a
deployment customises: the curator's name and region, the timezone its days are counted in, what
its records cover, how its people name places, the client's branding, and what a batch may carry
(`owner_descriptions`, ADR 0005; `currency`). Everything is read once and never changes while a
process runs: the system prompt and tool descriptions rendered from it stay one cached prefix
(CLAUDE.md § 6).

There is no default tenant. A deployment that forgot `TENANT_CONFIG` refuses to chat or load
rather than talk as Catalunya's curator: `get_tenant` raises `TenantConfigError`.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from art_curator.config import get_settings
from art_curator.queries.travel import TRAVEL_TIMES

_TENANT = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

Text = Annotated[str, StringConstraints(min_length=1)]


class Coverage(BaseModel):
    """What the records hold, in the curator's own words: two sentences of its system prompt."""

    model_config = _TENANT

    # Which venues or sources the records follow, and how closely. The prompt goes on: "When a
    # search comes back thin, say so rather than stretching what you found."
    scope: Text
    # What the records never hold. The prompt goes on: "Do not offer to look up anything the
    # tools do not return."
    gaps: Text


class Places(BaseModel):
    """How people here name where they will be: what a tool's `near` is described with,
    and the examples of a one-off whereabouts that `remember` must not keep."""

    model_config = _TENANT

    # The kinds of place `near` takes, as a phrase: "a barri, district, town or venue".
    kinds: Text
    # A "name, within" that tells two places of one name apart, if the tenant's places have one.
    within_example: Text | None = None
    # A neighbourhood and a venue, as a person would say they are near them.
    area_example: Text
    venue_example: Text


class Commands(BaseModel):
    """What each of a chat client's commands does, in the tenant's language."""

    model_config = _TENANT

    new: Annotated[str, StringConstraints(min_length=1, max_length=256)] = (
        "Start a new conversation"
    )
    profile: Annotated[str, StringConstraints(min_length=1, max_length=256)] = (
        "What I remember about you"
    )
    forget: Annotated[str, StringConstraints(min_length=1, max_length=256)] = (
        "Delete what I remember and every conversation"
    )


class Branding(BaseModel):
    """What a client shows of the tenant (`GET /about`). The lengths are the tightest a chat
    app's profile allows: a line, and a paragraph."""

    model_config = _TENANT

    short_description: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    description: Annotated[str, StringConstraints(min_length=1, max_length=512)]
    welcome: Text  # the first thing a person admitted is told, before `help`
    help: Text  # what to ask, and the commands
    commands: Commands = Commands()


class Tenant(BaseModel):
    model_config = _TENANT

    name: Text  # what the curator calls itself: "The Art Curator"
    region: Text  # where its venues are: "Catalunya"
    # Where the venues' days begin and end: the calendar, when a conversation ends, the daily
    # limits, and the local days every batch's dates are in (`contract.py`).
    timezone: Text
    # The languages the records and the people are in, most used first (ISO 639-1). The curator
    # answers in the person's own; clients may use them.
    languages: tuple[Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")], ...] = Field(
        min_length=1
    )
    # The rest of the prompt's first sentence after the name: "a guide to contemporary art in
    # Catalunya: …, mostly in Barcelona".
    guide: Text
    # A paragraph of the tenant's own for the system prompt, after the first. Optional.
    prompt_paragraph: Text | None = None
    coverage: Coverage
    places: Places
    branding: Branding
    # What a batch may carry (`ingest/load.py`). Whether the tenant's own texts may be stored and
    # shown (ADR 0005). False unless the tenant confirmed it owns what it sends.
    owner_descriptions: bool = False
    currency: str = Field(default="EUR", pattern=r"^[A-Z]{3}$")  # for a price without one
    # Where an itinerary's travel times come from: a name in `queries/travel.TRAVEL_TIMES`, whose
    # module says how to plug in a router.
    travel_times: Text = "estimate"

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"{value!r} is not an IANA timezone, such as Europe/Madrid") from exc
        return value

    @field_validator("travel_times")
    @classmethod
    def _known_travel_times(cls, value: str) -> str:
        if value not in TRAVEL_TIMES:
            raise ValueError(f"{value!r} is not one of: {', '.join(TRAVEL_TIMES)}")
        return value


class TenantConfigError(RuntimeError):
    """This deployment has no tenant it can use: TENANT_CONFIG is unset, or names a file that
    cannot be read or is not a tenant. The message says which."""


@lru_cache
def load_tenant(path: Path) -> Tenant:
    """The tenant `path` describes, read once."""
    try:
        with path.open(encoding="utf-8") as file:
            return Tenant.model_validate(yaml.safe_load(file) or {})
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise TenantConfigError(f"TENANT_CONFIG={path} is not a tenant file: {exc}") from exc


def get_tenant() -> Tenant:
    """This deployment's tenant, from TENANT_CONFIG."""
    path = get_settings().tenant_config
    if path is None:
        raise TenantConfigError(
            "TENANT_CONFIG is not set: name this deployment's tenant file, "
            "such as tenants/catalunya.yaml"
        )
    return load_tenant(path)
