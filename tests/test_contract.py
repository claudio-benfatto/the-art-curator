"""The load contract (`contract.py`, ADR 0004): what a batch may say, checked before anything is
written. Pure: no database."""

from datetime import date
from typing import get_args

import pytest
from pydantic import ValidationError

from art_curator.contract import CONTRACT_VERSION, MAX_ATTRIBUTE_LENGTH, Batch, Item
from art_curator.db.models import DESCRIPTION_ORIGINS


def _batch(**overrides) -> dict:
    return {
        "contract_version": CONTRACT_VERSION,
        "source": "crm",
        "mode": "upsert",
        "venues": [
            {"external_id": "v1", "name": "Sala Exemple", "latitude": 41.4, "longitude": 2.2}
        ],
        "items": [
            {
                "external_id": "i1",
                "venue": "v1",
                "kind": "exhibition",
                "title": "Prova U",
                "occurrences": [{"external_id": "o1", "starts_on": "2027-01-10"}],
            }
        ],
        **overrides,
    }


def _item(**fields) -> dict:
    return {"external_id": "i1", "kind": "talk", "title": "Prova U", **fields}


def test_a_whole_batch_parses():
    batch = Batch.model_validate(_batch())
    [item] = batch.items
    assert (item.venue, item.at_venue, item.is_online, item.attributes) == ("v1", True, False, {})


def test_a_venue_of_another_source_is_named_with_its_source():
    batch = Batch.model_validate(
        _batch(items=[_item(venue={"source": "tickets", "external_id": "hall-3"})])
    )
    assert batch.items[0].venue.source == "tickets"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"contract_version": 2}, "contract_version"),
        ({"source": "CRM export"}, "source"),
        ({"mode": "replace"}, "mode"),
        ({"stray": 1}, "Extra inputs are not permitted"),
        ({"items": [_item(), _item()]}, "item external_id repeated"),
        (
            {"venues": [{"external_id": "v", "name": "A"}, {"external_id": "v", "name": "B"}]},
            "venue external_id repeated",
        ),
        ({"mode": "snapshot", "items": []}, "would withdraw everything"),
    ],
)
def test_a_malformed_batch_is_refused(overrides, message):
    with pytest.raises(ValidationError, match=message):
        Batch.model_validate(_batch(**overrides))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"description": "Our words."}, "come together"),
        ({"description_origin": "owner"}, "come together"),
        ({"description": "Their words.", "description_origin": "licensed"}, "description_origin"),
        ({"price_min": "12", "price_max": "5"}, "is over price_max"),
        ({"price_min": "-1"}, "greater than or equal"),
        ({"currency": "euro"}, "currency"),
        ({"parent": "i1"}, "its own parent"),
        ({"url": "javascript:alert(1)"}, "url"),
        ({"title": "x" * 301}, "title"),
        ({"summary": "A sentence with no owner."}, "Extra inputs are not permitted"),
        (
            {"occurrences": [{"external_id": "o", "starts_on": "2027-01-10"}] * 2},
            "occurrence external_id repeated",
        ),
        (
            {
                "occurrences": [
                    {"external_id": "o", "starts_on": "2027-01-10", "ends_on": "2027-01-09"}
                ]
            },
            "before it starts",
        ),
        ({"occurrences": [{"external_id": "o"}]}, "a start day, an end day or both"),
    ],
)
def test_a_malformed_item_is_refused(fields, message):
    with pytest.raises(ValidationError, match=message):
        Item.model_validate(_item(**fields))


def test_a_day_the_source_does_not_know_is_left_out():
    """A run whose start may have passed, and one that may not have ended: carried as missing,
    never guessed (P5, PR 45)."""
    item = Item.model_validate(
        _item(
            occurrences=[
                {"external_id": "until", "ends_on": "2027-02-01"},
                {"external_id": "from", "starts_on": "2027-01-10"},
            ]
        )
    )
    assert [(o.starts_on, o.ends_on) for o in item.occurrences] == [
        (None, date(2027, 2, 1)),
        (date(2027, 1, 10), None),
    ]


@pytest.mark.parametrize(
    "point",
    [
        {"latitude": 41.4},
        {"longitude": 2.2},
        {"latitude": 0, "longitude": 0},
        {"latitude": 91, "longitude": 0},
    ],
)
def test_a_venue_point_is_whole_and_real(point):
    with pytest.raises(ValidationError):
        Batch.model_validate(_batch(venues=[{"external_id": "v1", "name": "Sala", **point}]))


def test_a_place_must_have_a_point_and_a_rank():
    place = {"external_id": "p1", "name": "Gràcia", "kind": "district", "rank": 1}
    with pytest.raises(ValidationError, match="latitude"):
        Batch.model_validate(_batch(places=[place]))
    with pytest.raises(ValidationError, match="rank"):
        Batch.model_validate(
            _batch(places=[place | {"rank": -1, "latitude": 41.4, "longitude": 2.15}])
        )


def test_attributes_hold_short_facts_not_sentences():
    """CLAUDE.md § 1: a sentence in `attributes` would be prose nobody vouched for."""
    short = {"instagram": "@sala", "floor": 2, "step_free": True, "rooms": ["A", "B"]}
    assert Batch.model_validate(_batch(venues=[_venue(short)])).venues[0].attributes == short
    with pytest.raises(ValidationError):
        Batch.model_validate(_batch(venues=[_venue({"about": "x" * (MAX_ATTRIBUTE_LENGTH + 1)})]))
    with pytest.raises(ValidationError):
        Batch.model_validate(_batch(venues=[_venue({"nested": {"about": "a"}})]))


def _venue(attributes: dict) -> dict:
    return {"external_id": "v1", "name": "Sala", "attributes": attributes}


def test_an_unknown_kind_or_medium_parses_for_the_loader_to_map():
    item = Item.model_validate(_item(kind="lecture", media=["oil"]))
    assert (item.kind, item.media) == ("lecture", ["oil"])


def test_the_description_origins_are_the_schemas():
    annotation = Item.model_fields["description_origin"].annotation
    [literal, _none] = get_args(annotation)
    assert get_args(literal) == DESCRIPTION_ORIGINS
