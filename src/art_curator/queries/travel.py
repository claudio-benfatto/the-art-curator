"""How long it takes to get from one stop of an itinerary to the next (docs/phases/p6.md).

A deployment gets its travel times from the one of `TRAVEL_TIMES` its tenant file names
(`travel_times`). There is one today, `estimate`, which calls no service, costs nothing and works
wherever the venues are.

**To plug in a router** (Google Routes, MOTIS, a city's own), write a `TravelTimes` for it, add it
to `TRAVEL_TIMES` and name it in the tenant file. Nothing else changes: the order of the stops, the
suggested times and what the curator is told all follow from the `Travel` it returns. Three things
to settle first:

- **It is sent coordinates**, and one of them can be the point a person shared. No name, user or
  conversation goes with them.
- **What it returns is kept**: a reply and its tool results are stored in `messages`. Check that
  its terms allow that.
- **It must answer for every pair, even when the service is down**: fall back to `estimate`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

# Measured against a real router (Transitous) on 13 pairs of Barcelona's museums, 2026-12-30:
# walking distances within about 20%, rides within 8 minutes. How much longer the streets are than
# the straight line, and the pace its walking times assume.
STREETS_PER_STRAIGHT_LINE = 1.2
WALK_KMH = 4.3
# A ride, over the straight line: the walks and the wait at both ends, then the way itself.
RIDE_WAIT_MINUTES = 10
RIDE_KMH = 15

MAX_WALK_MINUTES = 30  # a longer way is planned by public transport
SAME_PLACE_METRES = 50  # one building, or its neighbour
ROUND_MINUTES = 5  # what an estimate is good to

Pair = tuple[int, int]  # from one place to another, by their ids
Coordinates = tuple[float, float]  # latitude, longitude


@dataclass(frozen=True)
class Travel:
    """The way from one place to another."""

    metres: float  # in a straight line
    walk_km: float
    walk_minutes: int
    transit_minutes: int | None = None  # None: not known, so nobody is told a figure

    @property
    def by(self) -> Literal["walk", "transit"]:
        """How the plan has them go."""
        return "walk" if self.walk_minutes <= MAX_WALK_MINUTES else "transit"

    @property
    def minutes(self) -> int:
        """What the plan allows for it."""
        if self.by == "walk":
            return self.walk_minutes
        if self.transit_minutes is not None:
            return self.transit_minutes
        return _rounded(RIDE_WAIT_MINUTES + _minutes(self.metres, RIDE_KMH))

    @property
    def same_place(self) -> bool:
        return self.metres < SAME_PLACE_METRES


class TravelTimes(Protocol):
    """Where travel times come from."""

    async def __call__(
        self, metres: Mapping[Pair, float], places: Mapping[int, Coordinates]
    ) -> dict[Pair, Travel]:
        """The way for every pair of `metres`, which holds their straight lines. `places` says
        where each id is."""
        ...


def estimate(metres: float) -> Travel:
    """The way over a straight line of `metres`: about how far and how long on foot."""
    if metres < SAME_PLACE_METRES:
        return Travel(metres, walk_km=0.0, walk_minutes=0)
    streets = metres * STREETS_PER_STRAIGHT_LINE
    return Travel(
        metres,
        walk_km=round(streets / 1000, 1),
        walk_minutes=_rounded(_minutes(streets, WALK_KMH)),
    )


async def estimated(
    metres: Mapping[Pair, float], places: Mapping[int, Coordinates]
) -> dict[Pair, Travel]:
    """`estimate` for every pair: a `TravelTimes` that asks nobody."""
    return {pair: estimate(line) for pair, line in metres.items()}


TRAVEL_TIMES: dict[str, TravelTimes] = {"estimate": estimated}


def _minutes(metres: float, kmh: float) -> float:
    return metres / 1000 / kmh * 60


def _rounded(minutes: float) -> int:
    return max(ROUND_MINUTES, round(minutes / ROUND_MINUTES) * ROUND_MINUTES)
