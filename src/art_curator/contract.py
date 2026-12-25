"""The load contract (ADR 0004): what a pipeline hands the core, and the only way data gets in.

A batch is one source's venues, items with their occurrences, and places. Rows refer to each other
by the source's own `external_id`, never by our ids, so the tables behind `ingest/load.py` can
change without breaking any pipeline. `contract_version` says which shape a batch is in; a change
a pipeline would notice gets a new version.

    {"contract_version": 1, "source": "crm", "mode": "upsert",
     "venues": [{"external_id": "v1", "name": "...", "latitude": 41.38, "longitude": 2.17}],
     "items": [{"external_id": "i1", "venue": "v1", "kind": "exhibition", "title": "...",
                "occurrences": [{"external_id": "o1", "starts_on": "2027-01-10"}]}]}

What the contract decides, and the loader then relies on:

- **One source a batch.** `mode: snapshot` says the batch is everything that source has now, so
  the loader withdraws that source's items the batch does not carry, and touches no other source.
  `upsert` adds and changes, and withdraws nothing.
- **A venue reference names a venue of this batch's source by its `external_id`, or one of any
  source as `{source, external_id}`**: a ticketing source's items may hang off a CRM's venues.
  The core never matches venues across sources; merging is the pipeline's job.
- **Dates are local days and times in the tenant's timezone.** The pipeline converts, so the core
  never does (CLAUDE.md § 8). A day the source does not know is left out, never guessed
  (`Occurrence`).
- **Prose has an owner** (ADR 0005). `description` comes with `description_origin`: `owner` for
  the tenant's own text, `generated` for a summary we wrote of text we do not own. A pipeline
  never marks third-party text `owner`, and a deployment that takes no owner text refuses it.
- **`attributes` are facts**: a source's own short values, such as an Instagram handle. Anything
  longer than a short label is refused, since a sentence there would be prose with no owner.
- **Vocabulary is the product's, loosely.** `kind` and `media` should be values of `ITEM_KINDS` and
  `MEDIA`; the loader maps any other to `other` and reports it, and the source's own label for
  what an item is belongs in `category`.

Every model forbids unknown fields: a misspelt field is an error, not a silent gap.
"""

from datetime import date, time
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

CONTRACT_VERSION = 1

# The product's vocabulary (ADR 0004): a source maps onto it, and keeps its own label in
# `category`. The canonical tables hold every column to it with a CHECK, so a new value needs a
# migration.
MEDIA = (
    "painting", "drawing", "sculpture", "installation", "photography", "video", "film", "sound",
    "performance", "print", "textile", "ceramics", "digital", "architecture", "design",
    "mixed_media", "other",
)  # fmt: skip
EVENT_KINDS = (
    "opening", "talk", "workshop", "performance", "screening", "guided_tour", "concert", "fair",
    "other",
)  # fmt: skip
# What an item is: an exhibition, or an event of one of EVENT_KINDS.
ITEM_KINDS = ("exhibition", *EVENT_KINDS)

# A source's name: what `source` columns hold, and what a cross-source reference names.
SourceName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=40)]
ExternalId = Annotated[str, StringConstraints(min_length=1, max_length=200)]
# A name, a title, an address line: never a paragraph.
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Url = Annotated[str, StringConstraints(pattern=r"^https?://", max_length=2000)]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]  # ISO 4217
Price = Annotated[Decimal, Field(ge=0, max_digits=8, decimal_places=2)]

# What an attribute may hold: a short value, or a short list of them.
MAX_ATTRIBUTE_LENGTH = 200
AttributeScalar = (
    Annotated[str, StringConstraints(max_length=MAX_ATTRIBUTE_LENGTH)] | int | float | bool | None
)
AttributeValue = AttributeScalar | Annotated[list[AttributeScalar], Field(max_length=50)]
Attributes = Annotated[dict[ExternalId, AttributeValue], Field(max_length=50)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _unique(ids: list[str], what: str) -> None:
    seen: set[str] = set()
    repeated = sorted({i for i in ids if i in seen or seen.add(i)})
    if repeated:
        raise ValueError(f"{what} repeated in one batch: {', '.join(repeated[:5])}")


class _Located(_Strict):
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def _both_or_neither(self) -> Self:
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude come together, or not at all")
        if self.latitude == 0 and self.longitude == 0:
            raise ValueError("0, 0 is a missing point, not a place: leave both out")
        return self


class Venue(_Located):
    """A place items happen at. Without a point it is loaded and reported: `near` cannot measure
    from it, and geocoding is the pipeline's job."""

    external_id: ExternalId
    name: Label
    address: Label | None = None
    city: Label | None = None
    region: Label | None = None
    postcode: Label | None = None
    country: Label | None = None
    website_url: Url | None = None
    attributes: Attributes = {}


class VenueRef(_Strict):
    """A venue of another source, already loaded."""

    source: SourceName
    external_id: ExternalId


class Occurrence(_Strict):
    """When an item happens: local days, and the local time it starts, if it has one.

    A source does not always know both days, and a missing one is carried as missing, never
    guessed. A missing start may have passed: the item runs from some day before its end. A
    missing end means one day for an event (its start day), and for an exhibition that it may
    still be on, open-ended. An item with no date at all has no occurrence.

    An event's `start_time` is an appointment on its first day: an itinerary gets the person there
    by then (`queries/itinerary.py`). An exhibition's never is, since it can be seen at any time
    it is open, so a source may leave it out."""

    external_id: ExternalId
    starts_on: date | None = None  # None: some day before `ends_on`
    ends_on: date | None = None  # None: an event's start day; an exhibition open-ended
    start_time: time | None = None

    @model_validator(mode="after")
    def _a_day_in_order(self) -> Self:
        if self.starts_on is None and self.ends_on is None:
            raise ValueError("an occurrence has a start day, an end day or both")
        if self.starts_on and self.ends_on and self.ends_on < self.starts_on:
            raise ValueError(f"ends on {self.ends_on}, before it starts on {self.starts_on}")
        return self


class Item(_Strict):
    """An exhibition or an event."""

    external_id: ExternalId
    # This batch's source's venue by `external_id`, or another source's as a VenueRef.
    venue: ExternalId | VenueRef | None = None
    kind: Annotated[str, StringConstraints(min_length=1, max_length=40)]  # ITEM_KINDS, loosely
    category: Label | None = None
    title: Label
    title_en: Label | None = None
    artists: list[Label] = []
    media: list[Annotated[str, StringConstraints(min_length=1, max_length=40)]] = []
    themes: list[Label] = []
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = (
        None
    )
    description_origin: Literal["owner", "generated"] | None = None
    is_free: bool | None = None
    price_min: Price | None = None
    price_max: Price | None = None
    currency: Currency | None = None  # None with a price: the deployment's own currency
    url: Url | None = None
    source_url: Url | None = None
    at_venue: bool = True
    is_online: bool = False
    # An exhibition of this source this event belongs to, by its `external_id`.
    parent: ExternalId | None = None
    attributes: Attributes = {}
    occurrences: list[Occurrence] = []

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.description is None) != (self.description_origin is None):
            raise ValueError("description and description_origin come together")
        if (
            self.price_min is not None
            and self.price_max is not None
            and self.price_min > self.price_max
        ):
            raise ValueError(f"price_min {self.price_min} is over price_max {self.price_max}")
        if self.parent == self.external_id:
            raise ValueError("an item cannot be its own parent")
        _unique([o.external_id for o in self.occurrences], "occurrence external_id")
        return self


class Place(_Located):
    """A named area `near` can measure from. `rank` is how specific it is (0 the most):
    `resolve_place` prefers the lowest when one name means several places."""

    external_id: ExternalId
    name: Label
    aliases: list[Label] = []
    kind: Label
    rank: int = Field(ge=0)
    within: Label | None = None
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class Batch(_Strict):
    contract_version: Literal[1]
    source: SourceName
    mode: Literal["upsert", "snapshot"]
    venues: list[Venue] = []
    items: list[Item] = []
    places: list[Place] = []

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        _unique([v.external_id for v in self.venues], "venue external_id")
        _unique([i.external_id for i in self.items], "item external_id")
        _unique([p.external_id for p in self.places], "place external_id")
        if self.mode == "snapshot" and not self.items:
            # An empty snapshot would withdraw every item the source has: a failed export, not an
            # empty catalogue.
            raise ValueError("a snapshot batch with no items would withdraw everything")
        return self
