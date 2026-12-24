"""Load one batch of `contract.py` into the canonical tables (ADR 0004): the core's only way in.

`load()` runs in the caller's transaction and **never commits**. Its callers, `cli load` and
`POST /ingest/batches`, commit, or roll back for a dry run, so the dry run's report comes from the
same statements a real load executes. One load runs at a time: a second waits for the first's
transaction to end (`LOAD_LOCK`).

What a load does, in order:

1. **Refuses the batch** if it carries an `owner` description and the tenant takes none
   (ADR 0005, `tenant.owner_descriptions`): a second line of defence behind the pipeline, so
   nothing is written.
2. **Upserts venues and places** by `(source, external_id)`.
3. **Resolves references.** An item's venue may be this source's or any other's, in this batch or
   loaded before; its parent is an item of this source. A reference that resolves to nothing is
   reported, and the item is not loaded: the core never guesses.
4. **Upserts items**, mapping any `kind` or medium outside the product's vocabulary to `other`
   (reported), and a price without a currency to the tenant's. Each item's
   `content_hash` covers everything the batch said about it, occurrences included.
5. **Upserts each changed item's occurrences** by their `external_id`, and deletes the ones the
   batch no longer lists. An occurrence keeps its id while it exists: the model sees items by it.
6. **Withdraws**, for a `snapshot` batch, the source's items the batch does not carry.

After the caller commits, `embed_after_load` embeds the items whose description, themes or media
changed, when the deployment has an `EMBED_MODEL`: what `search_events(query=...)` ranks by.

Every upsert touches only a row whose values changed (`IS DISTINCT FROM`, or the item's hash), so
a second load of the same batch writes nothing and reports nothing changed, and `updated_at`
means "last changed", not "last loaded". `now()` is fixed at transaction start, so one load is one
timestamp.

Statements are Core, not ORM objects, in chunks well under asyncpg's 32,767 bind parameters.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import bindparam, delete, func, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from art_curator.contract import ITEM_KINDS, MEDIA, Batch, Item, VenueRef
from art_curator.db.models import Item as ItemRow
from art_curator.db.models import Occurrence, Place, Venue
from art_curator.ingest import embedding
from art_curator.ingest.embedding import EmbedOutcome
from art_curator.llm.client import RequestPacer, db_history, get_llm_client
from art_curator.llm.spec import ModelSpec

# Re-exported for a pipeline, which catches it from here: it does not import the tenant.
from art_curator.tenant import TenantConfigError as TenantConfigError
from art_curator.tenant import get_tenant

VENUES = Venue.__table__
ITEMS = ItemRow.__table__
OCCURRENCES = Occurrence.__table__
PLACES = Place.__table__

# The advisory lock a load holds until its transaction ends. Two loads at once could deadlock on
# each other's rows, and each would report what is new against tables the other is changing. Any
# number no other advisory lock in this database uses.
LOAD_LOCK = 4_004_001

# Rows a statement carries: ~30 columns each stays far below asyncpg's bind parameter limit.
CHUNK = 500
# An owner description past this many words is loaded, and reported: `get_events` returns it
# whole, and each hydrated item costs its length on every later turn of a conversation.
LONG_DESCRIPTION_WORDS = 300

VENUE_COLUMNS = (
    "name", "address", "city", "region", "postcode", "country", "geom", "website_url", "attributes",
)  # fmt: skip
PLACE_COLUMNS = ("name", "aliases", "kind", "rank", "within", "geom")
ITEM_COLUMNS = (
    "venue_id", "kind", "category", "title", "title_en", "artists", "media", "themes",
    "description", "description_origin", "is_free", "price_min", "price_max", "currency", "url",
    "source_url", "at_venue", "is_online", "attributes", "content_hash",
)  # fmt: skip
OCCURRENCE_COLUMNS = ("starts_on", "ends_on", "start_time")


class ContentPolicyError(ValueError):
    """The batch carries text the deployment does not accept. Nothing was written."""


@dataclass(frozen=True)
class LoadPolicy:
    """What a deployment accepts: its tenant's (`tenant_policy`)."""

    owner_descriptions: bool  # ADR 0005: whether the tenant's own texts may be stored
    currency: str  # ISO 4217: what a price without a currency is in


def tenant_policy() -> LoadPolicy:
    """What this deployment's tenant (TENANT_CONFIG) accepts. Raises `TenantConfigError` without
    one: a load must not guess whose texts it may keep. A pipeline asks here, since it does not
    read the tenant itself."""
    tenant = get_tenant()
    return LoadPolicy(owner_descriptions=tenant.owner_descriptions, currency=tenant.currency)


@dataclass(frozen=True)
class LoadReport:
    source: str
    mode: str
    venues_new: int = 0
    venues_changed: int = 0
    places_new: int = 0
    places_changed: int = 0
    items_new: int = 0
    items_changed: int = 0
    items_restored: int = 0  # withdrawn before, carried again
    items_withdrawn: int = 0
    items_unchanged: int = 0
    occurrences_written: int = 0  # inserted or changed
    occurrences_deleted: int = 0
    # Loaded, but worth a look: external ids.
    venues_without_point: tuple[str, ...] = ()
    items_without_occurrences: tuple[str, ...] = ()
    long_descriptions: tuple[str, ...] = ()
    # Values outside the product's vocabulary, mapped to `other`: field -> value -> items.
    unknown_vocabulary: dict[str, dict[str, int]] = field(default_factory=dict)
    # Items not loaded, each with why.
    errors: tuple[str, ...] = ()

    @property
    def rows_changed(self) -> int:
        """Every row this load inserted, changed, withdrew or deleted."""
        return (
            self.venues_new
            + self.venues_changed
            + self.places_new
            + self.places_changed
            + self.items_new
            + self.items_changed
            + self.items_restored
            + self.items_withdrawn
            + self.occurrences_written
            + self.occurrences_deleted
        )


async def load(session: AsyncSession, batch: Batch, policy: LoadPolicy) -> LoadReport:
    """Write one batch. Runs in the caller's transaction and never commits."""
    check_policy(batch, policy)
    await session.execute(select(func.pg_advisory_xact_lock(LOAD_LOCK)))

    venues_new, venues_changed = await _upsert_venues(session, batch)
    places_new, places_changed = await _upsert_places(session, batch)

    known = await _known_items(session, batch.source)
    venue_ids = await _venue_ids(session, batch)
    loadable, errors = _resolvable(batch, venue_ids, set(known))

    vocabulary: dict[str, Counter[str]] = {"kind": Counter(), "media": Counter()}
    rows = [_item_row(batch.source, item, venue_ids, policy, vocabulary) for item in loadable]
    touched = dict(await _upsert_items(session, rows))  # external_id -> id, of rows written

    item_ids = {external_id: id_ for external_id, (id_, _) in known.items()} | touched
    written_items = [item for item in loadable if item.external_id in touched]
    await _set_parents(session, written_items, item_ids)
    occurrences_written, occurrences_deleted = await _write_occurrences(
        session, written_items, item_ids
    )

    withdrawn = await _withdraw(session, batch) if batch.mode == "snapshot" else 0

    new = [i for i in touched if i not in known]
    restored = [i for i in touched if i in known and known[i][1]]
    return LoadReport(
        source=batch.source,
        mode=batch.mode,
        venues_new=venues_new,
        venues_changed=venues_changed,
        places_new=places_new,
        places_changed=places_changed,
        items_new=len(new),
        items_changed=len(touched) - len(new) - len(restored),
        items_restored=len(restored),
        items_withdrawn=withdrawn,
        items_unchanged=len(loadable) - len(touched),
        occurrences_written=occurrences_written,
        occurrences_deleted=occurrences_deleted,
        venues_without_point=tuple(v.external_id for v in batch.venues if v.latitude is None),
        items_without_occurrences=tuple(i.external_id for i in loadable if not i.occurrences),
        long_descriptions=tuple(
            i.external_id
            for i in loadable
            if i.description and len(i.description.split()) > LONG_DESCRIPTION_WORDS
        ),
        unknown_vocabulary={k: dict(v) for k, v in vocabulary.items() if v},
        errors=tuple(errors),
    )


async def embed_after_load(
    sessionmaker: async_sessionmaker[AsyncSession], model: ModelSpec, per_minute: int
) -> EmbedOutcome:
    """After a load is committed: embed the items whose description, themes or media changed
    with `model`, the deployment's EMBED_MODEL, paced to `per_minute` calls (0: not paced). An
    item no load changed is not sent again, so an unchanged load calls no model. A load command
    calls this only when EMBED_MODEL is set, and never for a dry run."""
    llm = get_llm_client()
    if per_minute:
        llm.pacer = RequestPacer(per_minute, history=db_history(sessionmaker))
    return await embedding.embed_changed(sessionmaker, llm, model)


def report_lines(report: LoadReport) -> list[str]:
    """What `cli load` prints, one fact a line."""
    lines = [
        f"source {report.source} ({report.mode})",
        f"venues: {report.venues_new} new, {report.venues_changed} changed",
        f"places: {report.places_new} new, {report.places_changed} changed",
        f"items: {report.items_new} new, {report.items_changed} changed, "
        f"{report.items_restored} restored, {report.items_withdrawn} withdrawn, "
        f"{report.items_unchanged} unchanged",
        f"occurrences: {report.occurrences_written} written, {report.occurrences_deleted} deleted",
    ]
    if report.venues_without_point:
        lines.append(
            f"venues without a point ({len(report.venues_without_point)}), "
            f"which `near` cannot measure from: {_some(report.venues_without_point)}"
        )
    if report.items_without_occurrences:
        lines.append(
            f"items without occurrences ({len(report.items_without_occurrences)}), "
            f"which no date search finds: {_some(report.items_without_occurrences)}"
        )
    if report.long_descriptions:
        lines.append(
            f"descriptions over {LONG_DESCRIPTION_WORDS} words ({len(report.long_descriptions)}), "
            f"each costing tokens on every later turn: {_some(report.long_descriptions)}"
        )
    for name, values in report.unknown_vocabulary.items():
        counted = ", ".join(f"{value} ({n})" for value, n in sorted(values.items()))
        lines.append(f"{name} outside the vocabulary, loaded as other: {counted}")
    lines.extend(f"NOT LOADED: {error}" for error in report.errors)
    return lines


def _some(ids: Sequence[str], shown: int = 5) -> str:
    more = f" and {len(ids) - shown} more" if len(ids) > shown else ""
    return ", ".join(ids[:shown]) + more


# --- Policy --------------------------------------------------------------------------------------


def check_policy(batch: Batch, policy: LoadPolicy) -> None:
    """Refuse a batch whose text the deployment does not accept (ADR 0005)."""
    if policy.owner_descriptions:
        return
    owned = [i.external_id for i in batch.items if i.description_origin == "owner"]
    if owned:
        raise ContentPolicyError(
            f"{len(owned)} items carry an owner description, and this deployment takes none "
            f"(owner_descriptions is false, ADR 0005): {_some(owned)}. Nothing was loaded."
        )


# --- Venues and places ---------------------------------------------------------------------------


def _point(latitude: float | None, longitude: float | None) -> str | None:
    """EWKT, longitude first. None for a venue the source has no point for."""
    if latitude is None or longitude is None:
        return None
    return f"SRID=4326;POINT({longitude} {latitude})"


def _chunks[T](rows: Sequence[T]) -> Iterator[Sequence[T]]:
    for start in range(0, len(rows), CHUNK):
        yield rows[start : start + CHUNK]


def _changed(table, stmt, columns: Sequence[str]):
    """Whether an upsert's new values differ from the row's. A point is compared as bytes: `=` on
    geography may compare bounding boxes only, which would miss a small move."""
    return or_(
        *(table.c[c].is_distinct_from(stmt.excluded[c]) for c in columns if c != "geom"),
        func.ST_AsBinary(table.c.geom).is_distinct_from(func.ST_AsBinary(stmt.excluded.geom)),
    )


async def _upsert(
    session: AsyncSession, table, source: str, rows: list[dict[str, Any]], columns: Sequence[str]
) -> tuple[int, int]:
    """Insert or change `rows` of one source; (inserted, changed)."""
    if not rows:
        return 0, 0
    existing = set(
        (
            await session.scalars(
                select(table.c.external_id).where(
                    table.c.source == source,
                    table.c.external_id.in_([r["external_id"] for r in rows]),
                )
            )
        ).all()
    )
    touched: list[str] = []
    for chunk in _chunks(rows):
        stmt = insert(table).values([{"source": source, **row} for row in chunk])
        result = await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[table.c.source, table.c.external_id],
                set_={c: stmt.excluded[c] for c in columns} | {"updated_at": func.now()},
                where=_changed(table, stmt, columns),
            ).returning(table.c.external_id)
        )
        touched.extend(result.scalars().all())
    inserted = sum(1 for external_id in touched if external_id not in existing)
    return inserted, len(touched) - inserted


async def _upsert_venues(session: AsyncSession, batch: Batch) -> tuple[int, int]:
    rows = [
        {
            "external_id": v.external_id,
            "name": v.name,
            "address": v.address,
            "city": v.city,
            "region": v.region,
            "postcode": v.postcode,
            "country": v.country,
            "geom": _point(v.latitude, v.longitude),
            "website_url": v.website_url,
            "attributes": v.attributes,
        }
        for v in batch.venues
    ]
    return await _upsert(session, VENUES, batch.source, rows, VENUE_COLUMNS)


async def _upsert_places(session: AsyncSession, batch: Batch) -> tuple[int, int]:
    rows = [
        {
            "external_id": p.external_id,
            "name": p.name,
            "aliases": p.aliases,
            "kind": p.kind,
            "rank": p.rank,
            "within": p.within,
            "geom": _point(p.latitude, p.longitude),
        }
        for p in batch.places
    ]
    return await _upsert(session, PLACES, batch.source, rows, PLACE_COLUMNS)


# --- References ----------------------------------------------------------------------------------


def _venue_key(source: str, item: Item) -> tuple[str, str] | None:
    """The (source, external_id) an item's venue reference names."""
    if item.venue is None:
        return None
    if isinstance(item.venue, VenueRef):
        return item.venue.source, item.venue.external_id
    return source, item.venue


async def _venue_ids(session: AsyncSession, batch: Batch) -> dict[tuple[str, str], int]:
    """Our id for every venue the batch's items name, wherever it was loaded from."""
    wanted = {key for item in batch.items if (key := _venue_key(batch.source, item))}
    if not wanted:
        return {}
    rows = await session.execute(
        select(VENUES.c.source, VENUES.c.external_id, VENUES.c.id).where(
            tuple_(VENUES.c.source, VENUES.c.external_id).in_(sorted(wanted))
        )
    )
    return {(source, external_id): id_ for source, external_id, id_ in rows}


async def _known_items(session: AsyncSession, source: str) -> dict[str, tuple[int, bool]]:
    """Every item the source loaded before: external_id -> (id, whether it is withdrawn)."""
    rows = await session.execute(
        select(ITEMS.c.external_id, ITEMS.c.id, ITEMS.c.withdrawn_at.is_not(None)).where(
            ITEMS.c.source == source
        )
    )
    return {external_id: (id_, withdrawn) for external_id, id_, withdrawn in rows}


def _resolvable(
    batch: Batch, venue_ids: dict[tuple[str, str], int], known_items: set[str]
) -> tuple[list[Item], list[str]]:
    """The items whose references all resolve, and why each other one does not load.

    A parent resolves to an item of this source loaded before, or to one of this batch that
    loads, so leaving out one item can leave out its children too: hence the loop."""
    errors: list[str] = []
    loadable: list[Item] = []
    for item in batch.items:
        key = _venue_key(batch.source, item)
        if key is not None and key not in venue_ids:
            errors.append(f"item {item.external_id}: venue {'/'.join(key)} is not loaded")
        else:
            loadable.append(item)

    while True:
        present = known_items | {item.external_id for item in loadable}
        orphans = [i for i in loadable if i.parent is not None and i.parent not in present]
        if not orphans:
            return loadable, errors
        for item in orphans:
            errors.append(f"item {item.external_id}: parent {item.parent} is not loaded")
            loadable.remove(item)


# --- Items ---------------------------------------------------------------------------------------


def _vocabulary(item: Item, vocabulary: dict[str, Counter[str]]) -> tuple[str, list[str]]:
    """The item's kind and media in the product's vocabulary; anything else becomes `other` and
    is counted. Media keep their order, without repeats."""
    kind = item.kind
    if kind not in ITEM_KINDS:
        vocabulary["kind"][kind] += 1
        kind = "other"
    media: list[str] = []
    for medium in item.media:
        if medium not in MEDIA:
            vocabulary["media"][medium] += 1
            medium = "other"
        if medium not in media:
            media.append(medium)
    return kind, media


def _item_row(
    source: str,
    item: Item,
    venue_ids: dict[tuple[str, str], int],
    policy: LoadPolicy,
    vocabulary: dict[str, Counter[str]],
) -> dict[str, Any]:
    kind, media = _vocabulary(item, vocabulary)
    has_price = item.price_min is not None or item.price_max is not None
    currency = item.currency or (policy.currency if has_price else None)
    key = _venue_key(source, item)
    loaded = item.model_dump(mode="json") | {"kind": kind, "media": media, "currency": currency}
    return {
        "source": source,
        "external_id": item.external_id,
        "venue_id": venue_ids[key] if key else None,
        "kind": kind,
        "category": item.category,
        "title": item.title,
        "title_en": item.title_en,
        "artists": item.artists,
        "media": media,
        "themes": item.themes,
        "description": item.description,
        "description_origin": item.description_origin,
        "is_free": item.is_free,
        "price_min": item.price_min,
        "price_max": item.price_max,
        "currency": currency,
        "url": item.url,
        "source_url": item.source_url,
        "at_venue": item.at_venue,
        "is_online": item.is_online,
        "attributes": item.attributes,
        # Everything the batch said, as loaded: occurrences, the venue and the parent included.
        "content_hash": hashlib.sha256(
            json.dumps(loaded, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
    }


async def _upsert_items(session: AsyncSession, rows: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Insert or change items; (external_id, id) of each row written. One unchanged in content and
    not withdrawn is left alone. Writing one clears `withdrawn_at`: the batch carries it again."""
    touched: list[tuple[str, int]] = []
    for chunk in _chunks(rows):
        stmt = insert(ITEMS).values(list(chunk))
        result = await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[ITEMS.c.source, ITEMS.c.external_id],
                set_={c: stmt.excluded[c] for c in ITEM_COLUMNS}
                | {"withdrawn_at": None, "updated_at": func.now()},
                where=or_(
                    ITEMS.c.content_hash.is_distinct_from(stmt.excluded.content_hash),
                    ITEMS.c.withdrawn_at.is_not(None),
                ),
            ).returning(ITEMS.c.external_id, ITEMS.c.id)
        )
        touched.extend(result.tuples().all())
    return touched


async def _set_parents(session: AsyncSession, items: list[Item], item_ids: dict[str, int]) -> None:
    """Point each written item at its parent, now that every parent of the batch has an id."""
    if not items:
        return
    await session.execute(
        update(ITEMS)
        .where(ITEMS.c.id == bindparam("b_id"))
        .values(parent_item_id=bindparam("b_parent")),
        [
            {"b_id": item_ids[i.external_id], "b_parent": item_ids.get(i.parent or "")}
            for i in items
        ],
    )


async def _write_occurrences(
    session: AsyncSession, items: list[Item], item_ids: dict[str, int]
) -> tuple[int, int]:
    """Make each written item's occurrences what the batch lists; (written, deleted)."""
    if not items:
        return 0, 0
    listed = [(item_ids[i.external_id], o.external_id) for i in items for o in i.occurrences]
    stale = delete(OCCURRENCES).where(
        OCCURRENCES.c.item_id.in_([item_ids[i.external_id] for i in items])
    )
    if listed:
        stale = stale.where(tuple_(OCCURRENCES.c.item_id, OCCURRENCES.c.external_id).not_in(listed))
    deleted = (await session.execute(stale)).rowcount

    rows = [
        {
            "item_id": item_ids[i.external_id],
            "external_id": o.external_id,
            "starts_on": o.starts_on,
            "ends_on": o.ends_on,
            "start_time": o.start_time,
        }
        for i in items
        for o in i.occurrences
    ]
    written = 0
    for chunk in _chunks(rows):
        stmt = insert(OCCURRENCES).values(list(chunk))
        result = await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[OCCURRENCES.c.item_id, OCCURRENCES.c.external_id],
                set_={c: stmt.excluded[c] for c in OCCURRENCE_COLUMNS},
                where=or_(
                    *(
                        OCCURRENCES.c[c].is_distinct_from(stmt.excluded[c])
                        for c in OCCURRENCE_COLUMNS
                    )
                ),
            ).returning(OCCURRENCES.c.id)
        )
        written += len(result.all())
    return written, deleted


async def _withdraw(session: AsyncSession, batch: Batch) -> int:
    """Withdraw this source's items the snapshot does not carry. Items left out for an unresolved
    reference are carried, so they are not withdrawn for it: their last good state stays."""
    carried = [item.external_id for item in batch.items]
    result = await session.execute(
        update(ITEMS)
        .where(
            ITEMS.c.source == batch.source,
            ITEMS.c.withdrawn_at.is_(None),
            ITEMS.c.external_id.not_in(carried),
        )
        .values(withdrawn_at=func.now(), updated_at=func.now())
    )
    return result.rowcount
