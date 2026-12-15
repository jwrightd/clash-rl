"""Scoring a parsed layout against the true one.

A predicted building counts only when it sits on exactly the right tile:

* tile match      - same top-left tile and same footprint size (so the same
                    tiles are covered), whatever the name
* building match  - tile match and the same name
* exact match     - building match and the same level

From these: precision and recall per level of strictness, type accuracy (of
the tile matches, how many have the right name), level accuracy (of the
building matches, how many have the right level) and whether the whole layout
was recovered perfectly. Milestone M3 in PLAN.md is "at least 95% of buildings
on the right tile", which is `building.recall` here (with `building.precision`
alongside, because inventing buildings must not be free).

Walls are most of the pieces in a base and the easiest to get right or wrong
in bulk, so every report also splits walls from everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..world import Placement
from .catalog import Catalog, building_catalog


@dataclass
class PR:
    hits: int = 0
    predicted: int = 0
    actual: int = 0

    @property
    def precision(self) -> float:
        return self.hits / self.predicted if self.predicted else 1.0

    @property
    def recall(self) -> float:
        return self.hits / self.actual if self.actual else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __add__(self, other: "PR") -> "PR":
        return PR(self.hits + other.hits, self.predicted + other.predicted, self.actual + other.actual)

    def __str__(self) -> str:
        return f"P {self.precision:6.1%}  R {self.recall:6.1%}  ({self.hits}/{self.predicted} predicted, {self.actual} actual)"


@dataclass
class LayoutScore:
    tile: PR = field(default_factory=PR)
    building: PR = field(default_factory=PR)
    exact: PR = field(default_factory=PR)
    walls: PR = field(default_factory=PR)          # building match, walls only
    others: PR = field(default_factory=PR)         # building match, everything else
    layouts: int = 0
    perfect: int = 0                               # every building right (name and tile), nothing extra
    perfect_exact: int = 0                         # ... and every level right
    missed: list = field(default_factory=list)     # true placements with no building match
    extra: list = field(default_factory=list)      # predicted placements with no building match

    @property
    def type_accuracy(self) -> float:
        return self.building.hits / self.tile.hits if self.tile.hits else 1.0

    @property
    def level_accuracy(self) -> float:
        return self.exact.hits / self.building.hits if self.building.hits else 1.0

    @property
    def perfect_fraction(self) -> float:
        return self.perfect / self.layouts if self.layouts else 0.0

    def __add__(self, other: "LayoutScore") -> "LayoutScore":
        return LayoutScore(self.tile + other.tile, self.building + other.building, self.exact + other.exact,
                           self.walls + other.walls, self.others + other.others,
                           self.layouts + other.layouts, self.perfect + other.perfect,
                           self.perfect_exact + other.perfect_exact,
                           self.missed + other.missed, self.extra + other.extra)

    def summary(self) -> str:
        lines = [
            f"buildings on the right tile, right type:  {self.building}",
            f"  walls only:                             {self.walls}",
            f"  everything except walls:                {self.others}",
            f"right tile, any type:                     {self.tile}",
            f"right tile, type and level:               {self.exact}",
            f"type accuracy {self.type_accuracy:.1%}, level accuracy {self.level_accuracy:.1%}",
        ]
        if self.layouts > 1:
            lines.append(f"layouts recovered perfectly: {self.perfect}/{self.layouts} "
                         f"({self.perfect_exact} with every level right)")
        else:
            lines.append("layout recovered perfectly: " + ("yes" if self.perfect else "no"))
        return "\n".join(lines)


def score_layout(predicted: list[Placement], actual: list[Placement],
                 catalog: Catalog | None = None) -> LayoutScore:
    catalog = catalog or building_catalog()

    def size(p: Placement) -> int:
        return catalog.size(p.name) if p.name in catalog else 1

    truth = {(p.x, p.y): p for p in actual}
    s = LayoutScore(layouts=1)
    for pr in (s.tile, s.building, s.exact):
        pr.predicted, pr.actual = len(predicted), len(actual)
    s.walls.predicted = sum(p.name == "wall" for p in predicted)
    s.walls.actual = sum(p.name == "wall" for p in actual)
    s.others.predicted = len(predicted) - s.walls.predicted
    s.others.actual = len(actual) - s.walls.actual
    matched = set()
    for p in predicted:
        t = truth.get((p.x, p.y))
        if t is None or (p.x, p.y) in matched or size(t) != size(p):
            s.extra.append(p)
            continue
        s.tile.hits += 1
        if t.name != p.name:
            s.extra.append(p)
            continue
        matched.add((p.x, p.y))
        s.building.hits += 1
        (s.walls if p.name == "wall" else s.others).hits += 1
        if t.level == p.level:
            s.exact.hits += 1
    s.missed = [t for key, t in truth.items() if key not in matched]
    s.perfect = int(s.building.hits == len(actual) == len(predicted))
    s.perfect_exact = int(s.exact.hits == len(actual) == len(predicted))
    return s


def score_layouts(pairs, catalog: Catalog | None = None) -> LayoutScore:
    """Total over (predicted, actual) pairs."""
    total = LayoutScore()
    for predicted, actual in pairs:
        total = total + score_layout(predicted, actual, catalog)
    return total
