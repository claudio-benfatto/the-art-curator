"""Embed the canonical items' descriptions, for `search_events(query=...)` (PLAN.md § 8, P3,
semantic ranking).

`embed_changed()` is the whole run, as `cli embed` and a load (`ingest/load.embed_after_load`)
make it, in this order:

1. `load_items()`: every item that has a description, with the text it would be embedded from and
   the markers its stored vector carries.
2. `plan()`: the items whose text or model moved since they were last embedded, and the rest.
3. `embed_items()`: model only, no database. One call an item: Titan takes one text a call,
   and a few hundred items do not need Cohere's batches.
4. `write_embeddings()`: in the caller's transaction, and **never commits**. `embed_changed`
   commits.

Rules the code encodes:

- **Only a description we may keep is embedded** (CLAUDE.md § 1, ADR 0005): `items.description`,
  which is the tenant's own text or our summary (for GRAF's venue sites, the one extraction wrote
  and the verbatim guard checked), plus themes and media. Never the title, never a page's text,
  never anything GRAF wrote. An item without a description has nothing to embed, so it has no
  vector and a search with a query ranks it last; GRAF's own events are all such items.
- **An unchanged item costs nothing.** An item is embedded only when the hash of its text, or the
  model, differs from what its stored vector was made with. A load that changes a description
  leaves the old vector until the next run replaces it.
- **A call the endpoint refuses stops the run**, as in `extract`: what was embedded before it is
  still written, since it is paid for, and the items after it wait for the next run.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from pydantic_ai.exceptions import ModelAPIError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.db.models import Item as ItemRow
from art_curator.db.models import Venue
from art_curator.llm.client import LlmClient, trace_spend
from art_curator.llm.spec import ModelSpec
from art_curator.obs import telemetry

ITEMS = ItemRow.__table__
VENUES = Venue.__table__


def document(description: str, themes: Sequence[str], media: Sequence[str]) -> str:
    """The text an item is embedded from: its description, then its themes and media as tags."""
    lines = [description.strip()]
    if themes:
        lines.append("Themes: " + ", ".join(themes) + ".")
    if media:
        lines.append("Media: " + ", ".join(m.replace("_", " ") for m in media) + ".")
    return "\n".join(lines)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Item:
    """One item with a description."""

    id: int  # items.id
    venue: str | None  # its venue's name; None for an item with no venue
    title: str  # to report and label it by; never embedded
    document: str  # what is embedded (`document()`)
    embed_model: str | None  # what made its stored vector; None when it has none
    embedded_hash: str | None  # the hash of the text it was made from

    @property
    def hash(self) -> str:
        return text_hash(self.document)

    def embedded_with(self, model: str) -> bool:
        """Its stored vector is of this text, by this model."""
        return (self.embed_model, self.embedded_hash) == (model, self.hash)


async def load_items(session: AsyncSession) -> list[Item]:
    """Every item that has a description, withdrawn ones too, venue by venue: a withdrawn item
    keeps its vector for the day its source carries it again."""
    rows = await session.execute(
        select(
            ITEMS.c.id,
            VENUES.c.name.label("venue"),
            ITEMS.c.title,
            ITEMS.c.description,
            ITEMS.c.themes,
            ITEMS.c.media,
            ITEMS.c.embed_model,
            ITEMS.c.embedded_hash,
        )
        .outerjoin(VENUES, VENUES.c.id == ITEMS.c.venue_id)
        .where(ITEMS.c.description.is_not(None))
        .order_by(VENUES.c.name, ITEMS.c.id)
    )
    return [
        Item(
            id=row.id,
            venue=row.venue,
            title=row.title,
            document=document(row.description, row.themes, row.media),
            embed_model=row.embed_model,
            embedded_hash=row.embedded_hash,
        )
        for row in rows
    ]


@dataclass(frozen=True)
class Plan:
    to_embed: tuple[Item, ...] = ()
    unchanged: tuple[Item, ...] = ()


def plan(items: Sequence[Item], model: str) -> Plan:
    return Plan(
        tuple(i for i in items if not i.embedded_with(model)),
        tuple(i for i in items if i.embedded_with(model)),
    )


@dataclass(frozen=True)
class Embedded:
    item: Item
    vector: list[float] = field(repr=False)


@dataclass(frozen=True)
class EmbedRun:
    embedded: list[Embedded]
    stopped: str = ""  # what the endpoint said when it refused a call; the items after it wait


async def embed_items(llm: LlmClient, model: ModelSpec, items: Sequence[Item]) -> EmbedRun:
    """One vector per item, as a document (`LlmClient.embed`'s `input_type`). The vectors are
    stored under `model.model_id`, the bare ID (`write_embeddings`)."""
    embedded = []
    for item in items:
        try:
            vector = await llm.embed(
                purpose="embed", model=model, text=item.document, input_type="document"
            )
        except ModelAPIError as exc:
            return EmbedRun(embedded, stopped=f"{type(exc).__name__}: {exc}")
        embedded.append(Embedded(item, vector))
    return EmbedRun(embedded)


async def write_embeddings(session: AsyncSession, model: str, embedded: Sequence[Embedded]) -> None:
    """Store each vector with its markers. Runs in the caller's transaction and never commits."""
    for done in embedded:
        await session.execute(
            update(ITEMS)
            .where(ITEMS.c.id == done.item.id)
            .values(embedding=done.vector, embed_model=model, embedded_hash=done.item.hash)
        )


@dataclass(frozen=True)
class EmbedOutcome:
    """One run of `embed_changed`: what was planned, what was embedded, and what it cost."""

    model: str
    planned: Plan
    run: EmbedRun
    calls: int
    cost: Decimal

    def report(self) -> list[str]:
        return [
            *report(self.model, self.planned, self.run),
            f"{'cost':<11} ${self.cost}   {self.calls} model calls",
        ]


async def embed_changed(
    sessionmaker: async_sessionmaker[AsyncSession], llm: LlmClient, model: ModelSpec
) -> EmbedOutcome:
    """Embed every item whose description, themes or media moved since it was last embedded, or
    that another model embedded, and commit the vectors, in one trace. The vectors are marked with
    the bare ID, which is what a query is matched by. Nothing is held open while the model is
    called: the items are read in one session and the vectors written in another."""
    async with sessionmaker() as session:
        planned = plan(await load_items(session), model.model_id)
    with llm.tracer.start_as_current_span("embed") as span:
        trace_id, _ = telemetry.span_ids(span)
        run = await embed_items(llm, model, planned.to_embed)
    async with sessionmaker() as session:
        await write_embeddings(session, model.model_id, run.embedded)
        await session.commit()
        calls, cost = await trace_spend(session, trace_id)
    return EmbedOutcome(model.model_id, planned, run, calls, cost)


def report(model: str, planned: Plan, run: EmbedRun) -> list[str]:
    """What `embed` prints."""
    lines: list[str] = []

    def block(label: str, *parts: str) -> None:
        lines.append(f"{label:<11} " + "   ".join(part for part in parts if part))

    left = len(planned.to_embed) - len(run.embedded)
    block("model", model)
    block(
        "items",
        f"{len(planned.to_embed) + len(planned.unchanged)} with a summary",
        f"{len(planned.to_embed)} to embed",
        f"{len(planned.unchanged)} unchanged",
    )
    block(
        "embedded",
        str(len(run.embedded)),
        f"{left} left for the next run" if left else "",
    )
    if run.stopped:
        block("stopped", f"the endpoint refused a call: {run.stopped}")
    return lines
