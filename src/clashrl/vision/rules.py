"""The game's rules as a prior on what a screenshot can contain.

A town hall level fixes how many of each building, trap and wall piece a
village may have and how high each can be upgraded (`clashrl.layouts`). The
decode uses that in four ways:

* counts never exceed the cap: of the candidates for one building type only
  the best-scoring `cap` are kept, and a site that loses its first reading
  falls back to its next-best type that still has room;
* levels never exceed the town hall's maximum: exemplars of higher levels are
  not even considered;
* a shortfall is a hint. Real bases place every building they own, so when a
  type is short of its cap the threshold is lowered for that type only and the
  picture is searched again (`second pass`). What is still missing afterwards
  is reported;
* the town hall level itself is cross-checked. The town hall sprite gives a
  first reading; a level is rejected when it cannot explain what else stands
  on the map (a third cannon, gold walls) or when it would leave most of its
  own buildings missing.

Walls get one more rule of their own: they are built as closed runs. A free
tile that continues a run (wall pieces on opposite sides, or the missing
corner of a ring) is accepted with weaker evidence than an isolated piece,
and with none at all when a taller building stands in front of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import layouts
from ..world import MAP_SIZE, Placement
from .exemplar import SIZE_BONUS, Candidate, ExemplarLibrary, MatchMaps

N = MAP_SIZE

# Types a complete base does not have to show at its cap: most villages own
# fewer builder huts than the game's limit, traps are often left out of a
# shared layout, and the hero hall only exists in recent game versions.
OPTIONAL = frozenset({"builder_hut", "bob_hut", "hero_hall", "helper_hut", "blacksmith",
                      "bomb", "spring_trap", "air_bomb", "giant_bomb", "seeking_air_mine", "skeleton_trap"})
SECOND_PASS = 0.7        # threshold factor for a type that is short of its cap
STRONG = 0.10            # margin above the threshold that makes a candidate "strong" evidence
TH_WEIGHT = 3.0          # weight of the town hall sprite's score when choosing the level
MISSING_BUILDING = 0.25  # cost of one expected building a level would leave missing
MISSING_WALL = 0.02      # ... and of one wall piece


@dataclass(frozen=True)
class TownHallRules:
    """Caps and maximum levels at one town hall level (None = no rules known)."""

    th: int | None
    caps: dict[str, int] = field(default_factory=dict)
    max_levels: dict[str, int] = field(default_factory=dict)

    @classmethod
    def for_level(cls, th: int | None) -> "TownHallRules":
        if th is None or not layouts.MIN_TH <= th <= layouts.MAX_TH:
            return cls(None)
        caps = layouts.building_caps(th)
        return cls(int(th), caps, {n: layouts.max_building_level(n, th) or 0 for n in caps})

    def cap(self, name: str) -> int:
        if self.th is None:
            return 10 ** 6
        if name == "town_hall":
            return 1
        return self.caps.get(name, 10 ** 6)          # a name the tables do not know is not limited

    def max_level(self, name: str) -> int:
        if self.th is None:
            return 10 ** 6
        if name == "town_hall":
            return self.th
        return self.max_levels.get(name) or (10 ** 6 if name not in self.caps else 0)

    def allows(self, name: str, level: int) -> bool:
        if name == "town_hall":
            return self.th is None or level == self.th
        return self.cap(name) > 0 and level <= self.max_level(name)

    def expected(self, name: str) -> int:
        """How many of `name` a complete base at this level shows."""
        if self.th is None or name in OPTIONAL:
            return 0
        return self.caps.get(name, 0) if name != "town_hall" else 1


@dataclass
class Decoded:
    layout: list[Placement]
    scores: list[float]
    rules: TownHallRules
    notes: list[str] = field(default_factory=list)          # how each unusual placement was decided
    shortfalls: dict[str, tuple[int, int]] = field(default_factory=dict)   # name -> (found, expected)

    def count(self, name: str) -> int:
        return sum(p.name == name for p in self.layout)


def _free(occ: np.ndarray, c: Candidate) -> bool:
    return (c.x >= 0 and c.y >= 0 and c.x + c.size <= N and c.y + c.size <= N
            and not occ[c.x:c.x + c.size, c.y:c.y + c.size].any())


def decode_with_rules(cands: list[Candidate], rules: TownHallRules, thresholds: dict[int, float],
                      size_bonus: float = SIZE_BONUS, second_pass: float = SECOND_PASS) -> Decoded:
    """Greedy decode under a town hall's caps.

    `cands` may hold several candidates per anchor (one per building name).
    First pass: best first, above the size's threshold, tiles free, count
    below the cap. Second pass: for every type still short of what a complete
    base shows, candidates down to `second_pass` x threshold."""
    occ = np.zeros((N, N), dtype=bool)
    counts: dict[str, int] = {}
    out = Decoded([], [], rules)

    def take(c: Candidate) -> None:
        occ[c.x:c.x + c.size, c.y:c.y + c.size] = True
        counts[c.name] = counts.get(c.name, 0) + 1
        out.layout.append(Placement(c.name, c.x, c.y, c.level))
        out.scores.append(c.score)

    order = sorted((c for c in cands if rules.allows(c.name, c.level)),
                   key=lambda c: -(c.score + size_bonus * c.size))
    for c in order:
        if c.score >= thresholds.get(c.size, 0.45) and counts.get(c.name, 0) < rules.cap(c.name) and _free(occ, c):
            take(c)
    if rules.th is not None and second_pass < 1.0:
        for c in order:
            thr = thresholds.get(c.size, 0.45)
            if c.name != "wall" and c.score >= second_pass * thr \
                    and counts.get(c.name, 0) < rules.expected(c.name) and _free(occ, c):
                take(c)
                out.notes.append(f"{c.name} at ({c.x}, {c.y}): weak match ({c.score:.2f}) accepted because "
                                 f"TH{rules.th} has {rules.expected(c.name)} and fewer were found")
    if rules.th is not None:
        names = set(rules.caps) | {"town_hall"}
        for name in sorted(names):
            want = rules.expected(name)
            if counts.get(name, 0) < want:
                out.shortfalls[name] = (counts.get(name, 0), want)
    return out


def choose_town_hall(maps: MatchMaps, thresholds: dict[int, float], levels: list[int] | None = None) -> tuple[int | None, dict]:
    """The town hall level that best explains the picture.

    For every level the library has a town hall exemplar of: the score of the
    best town hall sprite of that level, minus the strong candidates the
    level's caps would force us to throw away, minus a cost for every
    building a complete base of that level would still be missing."""
    levels = levels if levels is not None else maps.levels("town_hall")
    levels = [th for th in levels if layouts.MIN_TH <= th <= layouts.MAX_TH]
    if not levels:
        return None, {}
    floor = min(thresholds.values(), default=0.3) * SECOND_PASS
    free = TownHallRules(None)
    strong = decode_with_rules([c for c in maps.candidates(floor) if c.name != "town_hall"], free,
                               {s: t + STRONG for s, t in thresholds.items()})
    report = {}
    for th in levels:
        rules = TownHallRules.for_level(th)
        cands = maps.candidates(floor, rules.allows)
        dec = decode_with_rules(cands, rules, thresholds, second_pass=1.0)
        sprite = max((c.score for c in cands if c.name == "town_hall"), default=0.0)
        kept = {(p.name, p.x, p.y) for p in dec.layout}
        lost = sum(s for p, s in zip(strong.layout, strong.scores) if (p.name, p.x, p.y) not in kept)
        missing = sum((want - got) * (MISSING_WALL if name == "wall" else MISSING_BUILDING)
                      for name, (got, want) in dec.shortfalls.items() if name != "town_hall")
        report[th] = {"sprite": sprite, "lost": lost, "missing": missing,
                      "total": TH_WEIGHT * sprite - lost - missing}
    best = max(levels, key=lambda th: (report[th]["total"], -th))
    return best, report


def parse_with_rules(library: ExemplarLibrary, image, corners, th: int | None = None,
                     thresholds: dict[int, float] | None = None) -> Decoded:
    """Screenshot + map corners -> layout that respects the town hall's caps.
    `th` fixes the town hall level; by default it is read from the picture."""
    thr = library.all_thresholds(thresholds)
    maps = library.match_groups(image, corners)
    report = {}
    if th is None:
        th, report = choose_town_hall(maps, thr)
    rules = TownHallRules.for_level(th)
    floor = min(thr.values(), default=0.3) * SECOND_PASS
    dec = decode_with_rules(maps.candidates(floor, rules.allows), rules, thr)
    if report:
        dec.notes.insert(0, "town hall level: " + ", ".join(
            f"TH{k} {v['total']:.2f} (sprite {v['sprite']:.2f}, lost {v['lost']:.1f}, missing {v['missing']:.1f})"
            for k, v in sorted(report.items())))
    return dec


def check_layout(layout: list[Placement], th: int | None = None) -> list[str]:
    """`clashrl.layouts.validate_layout`'s problems for a parsed layout."""
    return layouts.validate_layout(layout, th)
