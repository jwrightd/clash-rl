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

Walls get three more rules of their own. They stand among the buildings: a
piece far outside the box the buildings span is scenery. The pieces of one village look alike,
so each is judged against the picture's typical piece rather than against a
fixed threshold. And walls are built as closed runs: a gap of a tile or two
in a straight run is taken to be wall when a taller sprite stands in front of
it and hides whatever is there (`Decoded.assumed` lists those pieces).

A match alone does not prove a piece. After the decode every piece is looked
at again in the picture (`not_seen`, `decode_seen`): one whose match lies on
bare ground (a sandy template on dry grass, a dark trap on the dark border of
the map) is left out, so is a one-tile trap "seen" on the sprite of the
building in front of it, and a wall assumed in a gap that no sprite really
hides and where nothing like a wall shows. The layout is then decoded again
without them, so the next-best reading of the place can take it.

The picture's edge: a wide screenshot cuts the map's top and bottom corners
off. A building it leaves only a part of is matched on that part
(`MatchMaps.part`) and believed when the part matches very well
(`PART_SCORE`); tiles outside the picture are reported with the parse
(`pipeline.ParseResult.out_of_view`).

Levels: where the library knows several levels of a building that the town
hall allows, the best-matching one is used when it clearly beats the others.
Where it does not (the sprites of neighbouring levels can differ by a few
pixels only) or where the library knows a single level, the level is not
guessed: the highest level the library's pictures of that town hall show is
used (art that does not change at a town hall keeps its old level in the
labels; the town hall's maximum where they show none) and the piece is
listed in `Decoded.level_flags`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from .. import layouts, stats
from ..world import MAP_SIZE, Placement
from .catalog import building_catalog
from .geometry import MapGeometry, shift_corners
from .grid import (best_frame, holds_base, lattice_grids, lattice_support, lawn_grids, rescue_readings, rim_tiles,
                   whole_tiles)
from .exemplar import (BEYOND, MIN_IN_VIEW, Candidate, ExemplarLibrary, MatchMaps, colour_signature, extract, ground_colours,
                       sprite_map)

N = MAP_SIZE

# Types a complete base does not have to show at its cap: most villages own
# fewer builder huts than the game's limit, traps are often left out of a
# shared layout, the hero hall only exists in recent game versions, and few
# layouts show a squad barracks (7 of the 37 labelled pictures of Town Hall 8
# and up; none at Town Hall 14 and 15): looked for as if it had to be there,
# it was "found" on a patch of grass in six of them.
OPTIONAL = frozenset({"builder_hut", "bob_hut", "hero_hall", "helper_hut", "blacksmith", "hero_banner", "squad_barracks",
                      "bomb", "spring_trap", "air_bomb", "giant_bomb", "seeking_air_mine", "skeleton_trap"})
SECOND_PASS = 0.9        # threshold factor for a type that is short of its cap
STRONG = 0.10            # margin above the threshold that makes a candidate "strong" evidence
TH_WEIGHT = 3.0          # weight of the town hall sprite's score when choosing the level
MISSING_BUILDING = 0.25  # cost of one expected building a level would leave missing
MISSING_WALL = 0.02      # ... and of one wall piece
WALL_OVER_CAP = 0.25     # weight of a strong wall candidate that only the count cap rejects
WALL_SPREAD = 0.3        # a wall piece may score this much below the picture's typical wall piece
TRAP_IN_RUN = 0.8        # ... taking the place of a trap of a level far below the town hall's that matches less well than this
WALL_JOINED = 0.4        # ... and only this much is asked of a piece that carries on a run of wall already seen
REACH_OUT = 3            # a weak match, and any wall piece, is only believed this close (tiles) to the buildings found
RUN_GAP = 2              # longest hidden gap in a straight wall run that is closed
HALF_HIDDEN = 0.3        # wall score that closes a gap whose piece is hidden only at the foot
HIDDEN_BEHIND = 0.2      # a wall piece assumed in a gap stays when this share of it lies behind the sprite of a
                         # building in front (`ExemplarLibrary.evidence`) ...
HIDDEN_FAINT = 0.35      # ... or something like a wall shows there after all (its best wall match). On the Town Hall
                         # 11-15 labels 208 of 349 assumed pieces were walls; of the 255 passing this, 201
ON_GROUND = 0.9          # a building or trap whose match lies this much on the picture's bare ground is not there
                         # (TH11-15 labels: 10 placed pieces, none of them right: a training yard on dry grass,
                         # a skeleton trap on the dark border; right ones reach 0.84)
STANDS_OUT = 0.1         # ... unless it is a one-tile piece that matches this much better than nearly all (`STANDS_OVER`)
STANDS_OVER = 0.99       # of the picture's free tiles do for its name: there the template does not match this picture's
                         # ground at all, and what `sprite_map` took for ground is the piece (th18_defence_103: seven
                         # spring traps of 0.70-0.96, wooden boards on a cream chequered ground that 99% of the free
                         # tiles match at 0.50 or less; th18_war_214: sixteen "spring traps" of 0.78-0.81 on bare sand
                         # that 99% of the free tiles match at up to 0.80)
ON_GROUND_WALL = 0.6     # ... a wall piece (TH11-15 labels: 6 right and 39 wrong at 0.6 or more) ...
ON_GROUND_OVER = 0.35    # ... when that is also this much above what the picture's wall pieces usually show: where the
                         # walls have a colour of the ground themselves (dark walls on a war base's dark earth) every
                         # piece lies half "on ground" (a Town Hall 9 picture: median 0.37, 13 right pieces over 0.6)
WALL_GROUND_LEVEL = 8    # ... compared with the pieces of its own level where so many are seen: the olive stone of level 20
                         # has the colour of a war map's sand, the purple of level 19 beside it has not (th19_war_46)
WALL_GROUND_MOST = 0.2   # ... and not when that would take out more than this share of the picture's seen wall pieces at
                         # once: then it is the ground that looks like the walls, and the check says nothing
STANDS_THERE = 0.6       # a defense the base is short of is taken from a weaker match (`find_missing`) where this much of its
                         # crop is not bare ground and nothing placed explains it ...
STANDS_WALLS = 1         # ... no more of its tiles than this read as walls ...
STANDS_SCORE = 0.35      # ... and it matches at least this well, this many tiles or more from the map's edge ...
STANDS_DEEP = 10
STANDS_SCORE_EDGE = 0.6  # ... or this well nearer to it, where trees and decorations stand too (TH14-19 labels, each picture's
                         # own sprites left out: 9 such places right, none wrong; with 0.25 everywhere 11 right, 9 wrong,
                         # 7 of those within 4 tiles of the edge. On 64 TH14-19 pictures no limit was set on:
                         # 14 right, 3 wrong, 1 too hidden to tell)
TRAP_BEHIND = 0.5        # a one-tile trap whose sprite lies this much behind a building in front is that building
                         # (TH11-15 labels: 9 placed, none right)
SEEN_ROUNDS = 8          # times at most the layout is decoded again without the pieces found not to be there
TALL = frozenset({"air_bomb"})   # one-tile pieces that hide what stands behind them (balloons)
EDGE = 1                 # tiles along the map's border where a piece must match well to be placed. Buildings, traps and
                         # walls do stand on the outermost ring, but there trees, stumps and the war base's edge
                         # decorations look like huts, mortars and walls: allowing the ring outright cost more
                         # than it gained ...
EDGE_SCORE = 0.6         # ... so a piece stands there only when it matches this well
EDGE_TRAP = 0.73         # ... a trap this well: the stones around the field pass for skeleton traps (wrong ones on Town
                         # Hall 10-19 labels: 0.60-0.71, right ones of all traps: 0.74-0.91), and each takes a real one's
                         # place under the cap
EDGE_MISSING = 0.5       # ... a building this well when the base is short of its kind,
PART_MISSING = 0.66      # and this well when the picture's edge leaves little of it
FOOTPRINT_BONUS = 0.08   # decoding head start per tile of footprint side: a building's match is spread over many
                         # more pixels than a wall's or a trap's, so the same score says more (0.04, the matcher's
                         # own `SIZE_BONUS`, left crafting stations and corner buildings to walls and bombs at 0.5-0.66)
PART_SCORE = 0.74        # a building the picture's edge leaves little of (`MatchMaps.part`) is believed when it matches
                         # this well (on the labelled pictures such buildings match 0.75-0.95 where they are, bar one
                         # with a third in view at 0.67; look-alikes on a sliver 0.72 at most. Three placed above it
                         # are not in the labels: an elixir collector that is plainly there, a collector whose label
                         # lies one tile off, and a mortar read at 0.94 from the foot of something else)
WALL_SAMPLE = 0.6        # share of the wall cap: how many of the best wall matches tell the picture's wall levels
WALL_LEVEL_SHARE = 0.15  # ... a level is one of them when it leads at this share of those
WALL_OTHER = 0.1         # taken off the score of walls of other levels
LOW_LEVEL = 0.03         # taken off a building's score per level below the town hall's highest ...
LOW_LEVEL_FREE = 2       # ... beyond the first two
LOW_LEVEL_MOST = 0.2     # ... at most
REREAD = 0.3             # a grid moved by more than this share of a tile has its whole tiles read again
GRID_GAIN = 1.4          # a second reading of the grid is taken when the buildings answer this much better on it
GRID_CLEAR = 2.0         # ... at once when they answer this much better
GRID_FAR = 3.0           # ... but only when they answer this much better if its tiles differ in size by more than
GRID_FAR_SIZE = 0.15     # this share (where such a reading was right: 12 times better and more; th4_war_34's half-size
                         # lattice reading, wrong, 1.9 times: chance matches of sprites at half scale)
GRID_SIZE = 0.005        # ... and none is looked at when the likeliest agrees in size this closely and in place to half a tile
STAND_SILENT = 2.0       # below this on every reading the buildings say nothing (0.6-1.0 on Town Hall 14 pictures, whose
                         # sprites the library has none of; 3.4 and more where a reading won on the labelled pictures) ...
GRID_AGREE = 0.01        # ... and a reading is taken only where the lawn's outline and the lattice agree on the size this closely
OFF_FIELD = 3            # buildings standing outside the grid's field from which it is moved by whole tiles
OFF_FIELD_UNSURE = 1     # ... and from which a grid is whose place the grid stage was not sure of, when the move takes none
                         # of the buildings on the field off it
WELL_MATCHED = 0.6       # a building is seen well when it scores this ...
GRID_DOUBT = 0.4         # ... and the parse is in doubt when fewer than this share of those the town hall has are (on
                         # the labelled pictures: 0.76 and more, 0.09 on a wrong grid)
RESCUE_SHARE = 0.6       # a parse on a detected grid with fewer well-matched buildings than this share tries other
                         # readings of the grid (`rescue_grid`; 0.76 and more on right grids of the labelled pictures)
RESCUE_GAIN = 2.0        # ... those on which the buildings stand this much better than on the grid used ...
RESCUE_FLOOR = 1.0       # ... (counted from at least this: 0-2 on wrong grids, 10 and more on right ones)
RESCUE_TRIES = 2         # ... the best this many of them, each parsed in full ...
RESCUE_BETTER = 1.5      # ... and one is taken when it has this many times as many well-matched buildings
RESCUE_MORE = 10         # ... and this many more
RESCUE_EVERY = 4         # anchors step of the quick look at each reading (`ExemplarLibrary.stand`)
GRID_SUPPORT = 0.6       # ... unless the base looks above the library and the picture's strong edges back the grid's size
                         # this well (`grid.lattice_support`: 0.86-1.0 on right grids, 0.07-0.30 on wrong ones)
LEVEL_MARGIN = 0.05      # a level is "read" when it beats every other allowed level by this much
TH_SPREAD = 0.2          # town hall levels whose sprite matches within this of the best one stay in question
TH_SEEN = 0.6            # a town hall sprite is seen when its best match reaches this ...
TH_CONTRAST = 0.24       # ... or rises this far above the same template's 99th percentile elsewhere in the
                         # picture (on the 141 screenshots: every TH11-14 picture, with no template of its
                         # level, stays below 0.23; a town hall the library knows is above 0.25 where seen)
TH_WEAK, TH_WEAK_CONTRAST = 0.5, 0.15   # a faint sprite of the level the rest of the base points to is taken
ABOVE_MARGIN = 1.0       # a level above every one the library knows "fits better" by at least this
ABOVE_NEAR = 2           # ... or, with no town hall in view, the guess is this close to the library's top (TH13-14
                         # screenshots read as TH10 to 12 with a library up to TH12)


# Caps for the vision catalog's own buildings, for names the simulator's
# tables do not list (none at the moment: the hero banner is the simulator's now).
EXTRA_CAPS: dict = {}


def simulated(layout: list[Placement]) -> list[Placement]:
    """The placements the simulator can load (drops the vision catalog's own types)."""
    known = set(_simulator_names())
    return [p for p in layout if p.name in known]


def _simulator_names() -> list[str]:
    from .catalog import _all_building_names
    return _all_building_names()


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
        levels = {n: layouts.max_building_level(n, th) or 0 for n in caps}
        for name, cap in EXTRA_CAPS.items():
            if name not in caps:
                caps[name], levels[name] = cap(th), 1
        return cls(int(th), caps, levels)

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
    assumed: list[Placement] = field(default_factory=list)  # pieces placed without having been seen
    level_flags: dict[tuple[str, int, int], str] = field(default_factory=dict)   # (name, x, y) -> why its level is not a reading
    shift: tuple[int, int] = (0, 0)                         # how far matching moved the map's centre, frame pixels
    corners: np.ndarray | None = field(default=None, repr=False)   # the grid the layout stands on, picture pixels
    maps: MatchMaps | None = field(default=None, repr=False)
    th_guess: "TownHallGuess | None" = None                 # set when the town hall was looked for and not recognised
    shortfalls: dict[str, tuple[int, int]] = field(default_factory=dict)   # name -> (found, expected)
    mode_flags: dict[tuple[str, int, int], str] = field(default_factory=dict)  # (name, x, y) -> why its mode is not a reading
    left_out: dict[tuple[str, int, int], str] = field(default_factory=dict)    # (name, x, y) -> why a matched piece is not in the layout (`decode_seen`)

    def count(self, name: str) -> int:
        return sum(p.name == name for p in self.layout)

    def well_matched(self) -> tuple[int, int]:
        """How many of the buildings (2x2 and larger) a complete base of this
        town hall shows were found with a good match, and how many there are
        to find. On a right grid most are; on a wrong one next to none is,
        however full the layout looks after the second pass."""
        catalog = building_catalog()
        want = {n: self.rules.expected(n) for n in {*self.rules.caps, "town_hall"} if n in catalog and catalog.size(n) > 1}
        good = Counter(p.name for p, s in zip(self.layout, self.scores) if s >= WELL_MATCHED)
        return sum(min(good[n], k) for n, k in want.items()), sum(want.values())


def _free(occ: np.ndarray, c: Candidate) -> bool:
    return (c.x >= 0 and c.y >= 0 and c.x + c.size <= N and c.y + c.size <= N
            and not occ[c.x:c.x + c.size, c.y:c.y + c.size].any())


def unlikely_levels(maps: MatchMaps, rules: TownHallRules):
    """`discount(name, level)` for `MatchMaps.candidates`: what to take off
    the score of levels this base is unlikely to have.

    Walls: a village's walls are of one level or two. Those that lead at the
    best-matching anchors (as many as `WALL_SAMPLE` of the wall cap) are the
    picture's; templates of the others match the foot of a storage or a cannon
    as often as a wall, and a neighbouring level that looks much the same
    would lead at some of those anchors too.

    Everything else: a little per level below what the town hall allows, for
    the same reason (a level 2 bomb's few pixels fit many tiles)."""
    walls: set[int] = set()
    groups = maps.groups.get(1, [])
    index = [g for g, (name, level) in enumerate(groups) if name == "wall" and rules.allows(name, level)]
    if index and rules.th is not None:
        sub = maps.scores[1][:, :, index].reshape(-1, len(index))
        top = np.argsort(-sub.max(axis=1), kind="stable")[:max(int(rules.cap("wall") * WALL_SAMPLE), 1)]
        lead = np.bincount(sub[top].argmax(axis=1), minlength=len(index))
        walls = {groups[g][1] for g, n in zip(index, lead) if n >= WALL_LEVEL_SHARE * len(top)}

    def discount(name: str, level: int) -> float:
        if name == "wall":
            return WALL_OTHER if walls and level not in walls else 0.0
        if name == "town_hall" or rules.th is None or name not in rules.max_levels:
            return 0.0
        return min(LOW_LEVEL_MOST, LOW_LEVEL * max(0, rules.max_levels[name] - level - LOW_LEVEL_FREE))

    return discount


def decode_with_rules(cands: list[Candidate], rules: TownHallRules, thresholds: dict[int, float],
                      size_bonus: float = FOOTPRINT_BONUS, second_pass: float = SECOND_PASS,
                      barred: frozenset = frozenset()) -> Decoded:
    """Greedy decode under a town hall's caps.

    `cands` may hold several candidates per anchor (one per building name).
    First pass: best first, above the size's threshold, tiles free, count
    below the cap. Second pass: for every type still short of what a complete
    base shows, candidates down to `second_pass` x threshold. `barred`: tiles
    on which no wall is assumed unseen (`decode_seen`)."""
    occ = np.zeros((N, N), dtype=bool)
    counts: dict[str, int] = {}
    out = Decoded([], [], rules)

    def take(c: Candidate) -> None:
        occ[c.x:c.x + c.size, c.y:c.y + c.size] = True
        counts[c.name] = counts.get(c.name, 0) + 1
        out.layout.append(Placement(c.name, c.x, c.y, c.level))
        out.scores.append(c.score)

    walls = [c for c in cands if c.name == "wall" and rules.allows(c.name, c.level) and c.part >= MIN_IN_VIEW]

    def inside(c: Candidate) -> bool:
        return min(c.x, c.y, N - c.x - c.size, N - c.y - c.size) >= EDGE

    def believed(c: Candidate) -> bool:
        border = EDGE_TRAP if c.size == 1 and c.name != "wall" else EDGE_SCORE
        return (inside(c) or c.score >= border) and (c.part >= MIN_IN_VIEW or c.score >= PART_SCORE)

    def for_the_missing(c: Candidate) -> bool:
        return believed(c) or (c.size > 1 and (inside(c) or c.score >= EDGE_MISSING)
                               and (c.part >= MIN_IN_VIEW or c.score >= PART_MISSING))

    allowed = sorted((c for c in cands if rules.allows(c.name, c.level)), key=lambda c: -(c.score + size_bonus * c.size))
    order = [c for c in allowed if believed(c)]
    if rules.th is not None:                 # a village has exactly one town hall: place the best first
        halls = [c for c in order if c.name == "town_hall"]
        if halls:
            best = max(halls, key=lambda c: c.score)
            take(best)
            if best.score < thresholds.get(best.size, 0.45):
                out.notes.append(f"town_hall at ({best.x}, {best.y}): weak match ({best.score:.2f}), "
                                 f"placed because every village has one")
    # walls stand among the buildings: none far outside the box the buildings span
    spans, taken, room = [], np.zeros((N, N), dtype=bool), {}
    for c in order:
        if c.size >= 2 and c.score >= thresholds.get(c.size, 0.45) and room.get(c.name, 0) < rules.cap(c.name) \
                and _free(taken, c):
            taken[c.x:c.x + c.size, c.y:c.y + c.size] = True
            room[c.name] = room.get(c.name, 0) + 1
            spans.append((c.x, c.y, c.x + c.size - 1, c.y + c.size - 1))
    if spans:
        bx0, by0 = min(t[0] for t in spans) - REACH_OUT, min(t[1] for t in spans) - REACH_OUT
        bx1, by1 = max(t[2] for t in spans) + REACH_OUT, max(t[3] for t in spans) + REACH_OUT
        order = [c for c in order if c.name != "wall" or (bx0 <= c.x <= bx1 and by0 <= c.y <= by1)]
        walls = [c for c in walls if bx0 <= c.x <= bx1 and by0 <= c.y <= by1]
    # the wall pieces of one village look alike: judge each against the typical one
    wall_thr = thresholds.get(1, 0.45)
    sure = [c.score for c in order if c.name == "wall" and c.score >= wall_thr]
    if sure:
        wall_thr = max(wall_thr, float(np.median(sure)) - WALL_SPREAD)
    for c in order:
        thr = wall_thr if c.name == "wall" else thresholds.get(c.size, 0.45)
        if c.score >= thr and counts.get(c.name, 0) < rules.cap(c.name) and _free(occ, c):
            take(c)
    _join_walls(out, walls, occ, counts, rules, take, {c.name for c in order if c.size == 1 and c.name != "wall"})
    if rules.th is not None and second_pass < 1.0 and out.layout:
        xs = [p.x for p in out.layout]
        ys = [p.y for p in out.layout]
        x0, x1, y0, y1 = min(xs) - REACH_OUT, max(xs) + REACH_OUT, min(ys) - REACH_OUT, max(ys) + REACH_OUT
        for c in filter(for_the_missing, allowed):
            thr = thresholds.get(c.size, 0.45)
            if c.name != "wall" and c.score >= second_pass * thr and x0 <= c.x <= x1 and y0 <= c.y <= y1 \
                    and counts.get(c.name, 0) < rules.expected(c.name) and _free(occ, c):
                take(c)
                out.notes.append(f"{c.name} at ({c.x}, {c.y}): weak match ({c.score:.2f}) accepted because "
                                 f"TH{rules.th} has {rules.expected(c.name)} and fewer were found")
    _close_wall_runs(out, order, occ, counts, rules, barred)
    if rules.th is not None:
        names = set(rules.caps) | {"town_hall"}
        for name in sorted(names):
            want = rules.expected(name)
            if counts.get(name, 0) < want:
                out.shortfalls[name] = (counts.get(name, 0), want)
    return out


def _join_walls(out: Decoded, walls: list[Candidate], occ: np.ndarray, counts: dict[str, int],
                rules: TownHallRules, take, traps: set[str]) -> None:
    """Wall pieces that carry on a run of wall already seen: between two
    pieces, or next to two in a row. For those `WALL_JOINED` is enough, on
    the map's border too: a piece half behind a tower, or of a level whose
    template is weak, scores less than one in plain view, and where the run
    points at it a wall is what is to be expected. (Free tiles matching a
    wall at 0.4 or more on thirteen labelled Town Hall 10-19 pictures: 139 of
    the 164 that carry on a run are one, 105 of the 234 with no wall beside
    them.) Not where it would fill a 2x2 block of wall. Best first, and a
    piece taken carries the run on for the next.

    One of the `traps` that matches less well than `TRAP_IN_RUN`, of a level
    far below the town hall's highest, gives way: the small dark templates of
    low-level bombs and skeleton traps match a wall's shadow, and cut the run
    in two."""
    best: dict[tuple[int, int], Candidate] = {}
    for c in walls:
        if c.score >= WALL_JOINED and ((c.x, c.y) not in best or c.score > best[(c.x, c.y)].score):
            best[(c.x, c.y)] = c
    stand = {(p.x, p.y) for p in out.layout if p.name == "wall"}

    def carries_on(x: int, y: int) -> bool:
        if any({(x + i, y), (x, y + j), (x + i, y + j)} <= stand for i in (1, -1) for j in (1, -1)):
            return False                     # beside a run, not on one: what matches is the front of the pieces next to it
        return any((x + dx, y + dy) in stand and ((x - dx, y - dy) in stand or (x + 2 * dx, y + 2 * dy) in stand)
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))

    weak = {(p.x, p.y): p for p, s in zip(out.layout, out.scores)
            if rules.th is not None and p.name in traps and s < TRAP_IN_RUN
            and p.level < rules.max_level(p.name) - LOW_LEVEL_FREE}
    left = sorted(best.values(), key=lambda c: -c.score)
    while counts.get("wall", 0) < rules.cap("wall"):
        c = next((c for c in left if (_free(occ, c) or (c.x, c.y) in weak) and carries_on(c.x, c.y)), None)
        if c is None:
            return
        trap = weak.pop((c.x, c.y), None)
        if trap is not None:
            i = out.layout.index(trap)
            del out.layout[i], out.scores[i]
            counts[trap.name] -= 1
        take(c)
        stand.add((c.x, c.y))
        left.remove(c)


def _close_wall_runs(out: Decoded, order: list[Candidate], occ: np.ndarray, counts: dict[str, int],
                     rules: TownHallRules, barred: frozenset = frozenset()) -> None:
    """Wall continuity: a gap of at most `RUN_GAP` tiles in a straight run of
    wall, where a taller sprite in front hides whatever stands there, is
    taken to be wall. (Archer towers and storages stand in the corners of
    their compartments and cover the pieces right behind them.) A gap that is
    only hidden at the foot needs a faint match as well. Never beyond the cap."""
    walls = {(p.x, p.y): p.level for p in out.layout if p.name == "wall"}
    if not walls:
        return
    level = max(set(walls.values()), key=list(walls.values()).count)
    tall = np.zeros((N, N), dtype=bool)
    sizes = {c.name: c.size for c in order}
    for p in out.layout:
        size = sizes.get(p.name, 1)
        if size > 1 or p.name in TALL:
            tall[p.x:p.x + size, p.y:p.y + size] = True
    seen = {}
    for c in order:
        if c.name == "wall":
            seen[(c.x, c.y)] = max(seen.get((c.x, c.y), 0.0), c.score)

    def at(x: int, y: int) -> bool:
        return 0 <= x < N and 0 <= y < N and bool(tall[x, y])

    def hidden(x: int, y: int) -> bool:
        if at(x + 1, y + 1) or at(x + 2, y + 2) or at(x + 1, y + 2) or at(x + 2, y + 1):
            return True
        return (at(x + 1, y) or at(x, y + 1)) and seen.get((x, y), 0.0) >= HALF_HIDDEN

    real = set(walls)                        # only pieces that were seen can vouch for a hidden one
    for (x, y) in sorted(real):
        for dx, dy in ((1, 0), (0, 1)):
            for gap in range(1, RUN_GAP + 1):
                tiles = [(x + dx * k, y + dy * k) for k in range(1, gap + 1)]
                end = (x + dx * (gap + 1), y + dy * (gap + 1))
                if end not in real or any(t in walls for t in tiles):
                    continue
                if not all(0 <= tx < N and 0 <= ty < N and not occ[tx, ty] and (tx, ty) not in barred and hidden(tx, ty)
                           for tx, ty in tiles):
                    continue
                if counts.get("wall", 0) + len(tiles) > rules.cap("wall"):
                    continue
                for tx, ty in tiles:
                    piece = Placement("wall", tx, ty, level)
                    occ[tx, ty] = True
                    walls[(tx, ty)] = level
                    counts["wall"] = counts.get("wall", 0) + 1
                    out.layout.append(piece)
                    out.scores.append(seen.get((tx, ty), 0.0))
                    out.assumed.append(piece)
                    out.notes.append(f"wall at ({tx}, {ty}): not seen (hidden behind the sprite in front); "
                                     f"assumed because the run of wall continues on both sides")


def not_seen(dec: Decoded, library: ExemplarLibrary, maps: MatchMaps, sprites=None,
             known: dict | None = None, walls_on_ground: bool = True) -> dict[tuple[str, int, int], str]:
    """The pieces of a decoded layout that the picture does not really show
    (`ExemplarLibrary.evidence`), (name, x, y) -> why:

    * a building or trap whose match lies on bare ground (`ON_GROUND`; not a
      one-tile piece that matches far better than the picture's free tiles
      do, `STANDS_OUT`), and a wall piece (`ON_GROUND_WALL`, and `ON_GROUND_OVER` more than the
      picture's wall pieces of that level usually do): the template's colours are close
      to this picture's ground, so it matched an empty tile;
    * a one-tile trap seen on the sprite of a building in front (`TRAP_BEHIND`);
    * a wall piece assumed in a gap of a run that no sprite in front hides
      (`HIDDEN_BEHIND`) and where nothing like a wall shows (`HIDDEN_FAINT`):
      the gap is a gap.

    `sprites`: the picture's bare ground (`ExemplarLibrary.bare_ground`);
    that of `dec.layout` if not given. `known`: see `ExemplarLibrary.evidence`.
    `walls_on_ground` off: no wall piece is left out for lying on bare ground
    (`decode_seen` turns it off where the ground has the walls' colour)."""
    assumed = {(p.x, p.y) for p in dec.assumed}
    out = {}
    evidence = library.evidence(maps, dec.layout, sprites=sprites, known=known)
    shares: dict[int | None, list[float]] = {}                  # per wall level, and of all of them (None)
    for i, (ground, _) in evidence.items():
        p = dec.layout[i]
        if p.name == "wall" and (p.x, p.y) not in assumed:
            shares.setdefault(p.level, []).append(ground)
            shares.setdefault(None, []).append(ground)
    wall_ground = {level: max(ON_GROUND_WALL, float(np.median(g)) + ON_GROUND_OVER)
                   for level, g in shares.items() if level is None or len(g) >= WALL_GROUND_LEVEL}
    taken = np.zeros((N, N), dtype=bool)
    for p in dec.layout:
        size = library.sizes.get(p.name, 1)
        taken[max(p.x, 0):p.x + size, max(p.y, 0):p.y + size] = True
    usual: dict[str, tuple[np.ndarray, float]] = {}

    def stands_out(p: Placement) -> bool:
        """A one-tile piece that matches far better than this picture's free tiles do for its name (`STANDS_OUT`)."""
        if library.sizes.get(p.name, 1) != 1 or 1 not in maps.scores:
            return False
        if p.name not in usual:
            groups = [g for g, (name, level) in enumerate(maps.groups.get(1, [])) if name == p.name and dec.rules.allows(name, level)]
            best = np.asarray(maps.scores[1])[:, :, groups].max(axis=2) if groups else np.zeros((N, N))
            free = best[~taken & (best > 0)]
            usual[p.name] = best, (float(np.quantile(free, STANDS_OVER)) if len(free) >= 100 else 1.0)
        best, top = usual[p.name]
        return float(best[p.x, p.y]) >= top + STANDS_OUT

    for i, (ground, behind) in evidence.items():
        p = dec.layout[i]
        if p.name == "town_hall":
            continue
        why = None
        if p.name == "wall" and (p.x, p.y) in assumed:
            faint = max(level_scores(maps, "wall", p.x, p.y, 1, dec.rules.allows).values(), default=0.0)
            if behind < HIDDEN_BEHIND and faint < HIDDEN_FAINT:
                why = f"assumed in a gap, but no sprite in front hides it ({behind:.0%} of it) and no wall shows ({faint:.2f})"
        elif ground >= (wall_ground.get(p.level, wall_ground.get(None, ON_GROUND_WALL)) if p.name == "wall" else ON_GROUND):
            if (walls_on_ground if p.name == "wall" else not stands_out(p)):
                why = f"{ground:.0%} of its match is bare ground"
        elif p.name != "wall" and library.sizes.get(p.name, 1) == 1 and behind >= TRAP_BEHIND:
            why = f"{behind:.0%} of it lies on the sprite of the building in front"
        if why:
            out[(p.name, p.x, p.y)] = why
    return out


def decode_seen(library: ExemplarLibrary, maps: MatchMaps, rules: TownHallRules, thresholds: dict[int, float],
                floor: float, keep=None) -> Decoded:
    """`decode_with_rules` on a picture's matches, decoded again (up to
    `SEEN_ROUNDS` times) without the pieces the picture does not really show
    (`not_seen`): what they stood on is free for the next-best reading.
    `keep(candidate)` limits the candidates."""
    cands = [c for c in maps.candidates(floor, rules.allows, unlikely_levels(maps, rules)) if keep is None or keep(c)]
    gone: dict[tuple[str, int, int], str] = {}

    def decode() -> Decoded:
        return decode_with_rules([c for c in cands if (c.name, c.x, c.y) not in gone], rules, thresholds,
                                 barred=frozenset((x, y) for name, x, y in gone if name == "wall"))

    dec = decode()
    # the ground is judged once, with the first reading on it: a piece left out must not become ground itself
    sprites, known = library.bare_ground(maps, dec.layout), {}
    walls_on_ground, alike = True, None
    seen = sum(p.name == "wall" for p in dec.layout) - sum(p.name == "wall" for p in dec.assumed)
    for _ in range(SEEN_ROUNDS if sprites is not None else 0):
        more = {k: why for k, why in not_seen(dec, library, maps, sprites, known, walls_on_ground).items() if k not in gone}
        on_ground = [k for k, why in {**gone, **more}.items() if k[0] == "wall" and why.endswith("bare ground")]
        if walls_on_ground and len(on_ground) > WALL_GROUND_MOST * max(seen, 1):
            # walls on dark earth of their own colour all lie "on ground" (th18_war_213: 96 of the 325 pieces of the
            # first reading and 118 over the rounds, 85 of those labelled walls in plain view, while 80 pieces
            # the label does not have passed)
            walls_on_ground, alike = False, (len(on_ground), seen)
            for k in on_ground:
                gone.pop(k, None), more.pop(k, None)
            if not more:
                dec = decode()
                continue
        if not more:
            break
        gone.update(more)
        dec = decode()
    dec.left_out = dict(gone)
    find_missing(dec, library, maps, sprites)
    walls = sum(name == "wall" for name, _, _ in gone)
    for (name, x, y), why in sorted(gone.items()):
        if name != "wall":
            dec.notes.append(f"{name} at ({x}, {y}): matched, but left out: {why}")
    if walls:
        dec.notes.append(f"{walls} wall pieces left out: their match is bare ground, or they were assumed in a gap that "
                         f"nothing hides: " + " ".join(f"{x},{y}" for name, x, y in sorted(gone) if name == "wall"))
    if alike:
        dec.notes.append(f"walls: {alike[0]} of the {alike[1]} wall pieces seen match what this picture's ground looks like: "
                         f"here the ground has the walls' colour, so no wall piece was left out for that")
    return dec


def find_missing(dec: Decoded, library: ExemplarLibrary, maps: MatchMaps, sprites: torch.Tensor | None) -> None:
    """Place the defenses a base is still short of where something stands that
    nothing placed explains. A base has all its defenses (on the labels 25 of
    31 a parse lacked were there, of other buildings 31 of 110), and one half
    hidden behind what stands in front matches too little for the thresholds
    while nothing else in the picture matches better: a spell tower of
    th16_defence_87 at 0.447 for 0.45, the only free place for one. So for
    every kind short of its cap the best free place is taken where the
    picture shows more than bare ground (`STANDS_THERE`), hardly any wall
    (`STANDS_WALLS`; a piece there gives way) and some likeness
    (`STANDS_SCORE`; `STANDS_SCORE_EDGE` near the map's edge), one after
    the other. `sprites`: the ground as `decode_seen` judged it, None
    without the picture."""
    short = [name for name, (have, want) in dec.shortfalls.items() if name not in OPTIONAL and name in _simulator_names()
             and library.sizes.get(name, 1) > 1 and stats.building(name).is_defense
             and not stats.building(name).hidden]
    if sprites is None or not short:
        return
    solid, walls = np.zeros((N, N), dtype=bool), np.zeros((N, N), dtype=bool)
    for p in dec.layout:
        size = library.sizes.get(p.name, 1)
        if size > 1 or p.name == "wall":
            (walls if p.name == "wall" else solid)[p.x:p.x + size, p.y:p.y + size] = True
    found = []
    for name in short:
        size, groups = library.sizes[name], maps.groups.get(library.sizes[name], [])
        of = [g for g, (other, level) in enumerate(groups) if other == name and dec.rules.allows(name, level)]
        if not of:
            continue
        scores = np.asarray(maps.scores[size])[:, :, of]
        best = scores.max(axis=2)
        for x, y in np.argwhere(best >= STANDS_SCORE):
            x, y = int(x), int(y)
            if x + size > N or y + size > N or walls[x:x + size, y:y + size].sum() > STANDS_WALLS:
                continue
            if min(x, y, N - x - size, N - y - size) < STANDS_DEEP and best[x, y] < STANDS_SCORE_EDGE:
                continue
            found.append((float(best[x, y]), name, x, y, groups[of[int(scores[x, y].argmax())]][1]))
    for score, name, x, y, level in sorted(found, reverse=True):
        size = library.sizes[name]
        have, want = dec.shortfalls.get(name, (0, 0))
        if have >= want or solid[x:x + size, y:y + size].any():
            continue
        stands = float(extract(sprites, library.frame, size, [x], [y], maps.shift).mean())
        if stands < STANDS_THERE:
            continue
        solid[x:x + size, y:y + size] = True
        under = [i for i, p in enumerate(dec.layout) if library.sizes.get(p.name, 1) == 1
                 and x <= p.x < x + size and y <= p.y < y + size]
        for i in reversed(under):
            del dec.layout[i], dec.scores[i]
        dec.assumed = [p for p in dec.assumed if not (x <= p.x < x + size and y <= p.y < y + size)]
        dec.layout.append(Placement(name, x, y, level))
        dec.scores.append(score)
        dec.shortfalls[name] = (have + 1, want)
        if have + 1 >= want:
            del dec.shortfalls[name]
        dec.notes.append(f"{name} at ({x}, {y}): weak match ({score:.2f}) accepted because TH{dec.rules.th} has {want}, "
                         f"something stands there ({stands:.0%} of it) and nothing placed explains it")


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
        cands = maps.candidates(floor, rules.allows, unlikely_levels(maps, rules))
        dec = decode_with_rules(cands, rules, thresholds, second_pass=1.0)
        sprite = max((c.score for c in cands if c.name == "town_hall"), default=0.0)
        kept = {(p.name, p.x, p.y) for p in dec.layout}
        guessed = {(p.x, p.y) for p in strong.assumed}
        lost = 0.0
        for p, score in zip(strong.layout, strong.scores):
            if (p.name, p.x, p.y) not in kept and not (p.name == "wall" and (p.x, p.y) in guessed):
                # a wall piece too many is weak evidence (a tile beside a wall can look like one);
                # a piece whose level or type the town hall does not have is strong evidence
                over_cap_wall = p.name == "wall" and rules.allows(p.name, p.level)
                lost += score * (WALL_OVER_CAP if over_cap_wall else 1.0)
        missing = sum((want - got) * (MISSING_WALL if name == "wall" else MISSING_BUILDING)
                      for name, (got, want) in dec.shortfalls.items() if name != "town_hall")
        report[th] = {"sprite": sprite, "lost": lost, "missing": missing,
                      "total": TH_WEIGHT * sprite - lost - missing}
    best = max(levels, key=lambda th: (report[th]["total"], -th))
    return best, report


FIT_SHARE = 0.95         # a town hall level "fits" when this share of the recognised pieces can stand in its base
GUESS_TEMPERATURE = 1.0  # spread of the guess's confidence over the levels' totals (one missing building: 0.25)


@dataclass
class TownHallGuess:
    """What the rest of a base says about its town hall level, for a picture
    whose town hall sprite was not recognised."""
    level: int | None                  # the best guess (None: nothing to go on)
    confidence: float                  # 0..1
    at_least: int | None               # lowest level nearly every recognised piece fits, sprite levels
                                       # read without caps (evidence only: those readings are noisy)
    evidence: list[str] = field(default_factory=list)
    totals: dict[int, float] = field(default_factory=dict)   # level -> how well its counts fit (higher is better)
    library_top: int | None = None     # highest town hall level the parser has seen
    above: int | None = None           # set when the base may be above `library_top` (a higher level fits the counts
                                       # clearly better, or they point to `library_top` itself with no town hall
                                       # of it in view): the lowest level it may be

    def text(self) -> str:
        if self.level is None:
            return "no guess: " + "; ".join(self.evidence)
        out = f"TH{self.level} (confidence {self.confidence:.2f})"
        if self.above is not None:
            out += (f"; but the base may well be TH{self.above} or higher, above TH{self.library_top}, the "
                    f"highest level the parser has sprites of")
        elif self.library_top is not None and self.library_top < layouts.MAX_TH and self.level >= self.library_top:
            out += (f"; the parser has seen nothing above TH{self.library_top}, "
                    f"so the base may well be higher")
        return out + ". Evidence: " + "; ".join(self.evidence)

    def to_dict(self) -> dict:
        return {"level": self.level, "confidence": round(self.confidence, 3), "at_least": self.at_least,
                "evidence": list(self.evidence), "library_top": self.library_top, "above": self.above,
                "totals": {str(k): round(v, 2) for k, v in sorted(self.totals.items())}}


def min_town_hall(name: str, level: int) -> int | None:
    """Lowest town hall level whose base can have `name` at `level` (None: none can)."""
    for th in range(layouts.MIN_TH, layouts.MAX_TH + 1):
        if TownHallRules.for_level(th).allows(name, level):
            return th
    return None


def guess_town_hall(maps: MatchMaps, thresholds: dict[int, float], library_top: int | None = None,
                    known: list[int] | None = None) -> TownHallGuess:
    """The town hall level of a base whose town hall sprite was not recognised,
    from everything else in the picture: the levels of the walls (their
    colour) and of the other buildings (each sets a lowest town hall level
    that can have it), which buildings are there at all, and how their
    counts fit each level's caps (what `choose_town_hall` weighs, without
    the town hall sprite; that decides). Only pieces that match strongly count.

    The guess is one of the `known` levels (those the library has a town
    hall of; default: the library's highest and below): the parser has no
    sprites of anything above, so a higher level could only be read from
    look-alikes. Every level is still weighed, and when one above
    `library_top` fits the counts better than every known level by
    `ABOVE_MARGIN`, or the best known level is within `ABOVE_NEAR` of `library_top`, the
    guess says the base may be higher than anything the parser knows
    (`TownHallGuess.above`: that level, or `library_top` + 1). A library that
    knows the game's highest town hall (`layouts.MAX_TH`) has nothing above
    it, so it never says that: a base that fits nothing is then in doubt
    (`pipeline.ParseResult.in_doubt`)."""
    floor = min(thresholds.values(), default=0.3) * SECOND_PASS
    strong = decode_with_rules([c for c in maps.candidates(floor) if c.name != "town_hall"], TownHallRules(None),
                               {s: t + STRONG for s, t in thresholds.items()})
    pieces = [p for p in strong.layout if (p.x, p.y) not in {(a.x, a.y) for a in strong.assumed}]
    if not pieces:
        return TownHallGuess(None, 0.0, None, ["nothing else in the picture was recognised either"],
                             library_top=library_top)
    need = [min_town_hall(p.name, p.level) for p in pieces]
    levels = list(range(layouts.MIN_TH, layouts.MAX_TH + 1))
    fits = {th: sum(n is not None and n <= th for n in need) / len(need) for th in levels}
    at_least = next((th for th in levels if fits[th] >= FIT_SHARE), max(levels, key=lambda th: fits[th]))
    # Every level is weighed, not only those `at_least` allows: read without a
    # town hall's caps, single sprites' levels are noisy (one gold mine read
    # as level 13 would rule out everything below TH10), while the counts
    # against each level's caps hold up (on the 48 unlabelled pictures with a
    # usable grid, with the town hall sprite ignored: the right level 33
    # times, within one level 42 times; the `at_least` floor got 17 and 26).
    report = choose_town_hall(maps, thresholds, levels)[1]
    every = {th: -r["lost"] - r["missing"] for th, r in report.items()}
    if known is None:
        known = [th for th in levels if library_top is None or th <= library_top]
    totals = {th: t for th, t in every.items() if th in known}
    if not totals:
        return TownHallGuess(None, 0.0, at_least, ["no town hall level fits what was recognised"],
                             library_top=library_top)
    best = max(totals, key=lambda th: (totals[th], -th))
    higher = {th: t for th, t in every.items() if library_top is not None and th > library_top}
    above = None
    if higher:
        top_higher = max(higher, key=lambda th: (higher[th], -th))
        if higher[top_higher] >= totals[best] + ABOVE_MARGIN:
            above = top_higher
        elif best >= library_top - ABOVE_NEAR:
            # What was recognised fits the top of what the parser knows, and no town hall it knows is in
            # view. Up there the counts cannot tell levels apart (what is new at the higher levels is not
            # recognised at all: with a library up to TH10 or TH11, every TH11-14 screenshot reads TH10,
            # and every level from 10 up comes within a point or two), so the base may as well be
            # higher: say so rather than read it as TH{best}.
            above = library_top + 1
    top = max(totals.values())
    weights = {th: float(np.exp((t - top) / GUESS_TEMPERATURE)) for th, t in totals.items()}
    confidence = weights[best] / sum(weights.values())
    evidence = []
    walls = [p.level for p in pieces if p.name == "wall"]
    if walls:
        common = max(set(walls), key=walls.count)
        evidence.append(f"{len(walls)} wall pieces, most of level {common} "
                        f"(walls of that level first stand at TH{min_town_hall('wall', common)})")
    others = sorted({(n, p.name, p.level) for n, p in zip(need, pieces) if p.name != "wall" and n is not None},
                    reverse=True)
    if others:
        evidence.append("highest buildings (levels read without a town hall's limits, so rough): "
                        + ", ".join(f"{name} level {level} (TH{n}+)" for n, name, level in others[:4]))
    evidence.append(f"{fits[best]:.0%} of the {len(pieces)} pieces recognised can stand in a TH{best} base")
    ranked = sorted(every, key=lambda th: -every[th])
    if len(ranked) > 1:
        evidence.append("counts against each level's limits: " + ", ".join(
            f"TH{th} {every[th]:.1f}" for th in ranked[:3]) + " (higher fits better)")
    if above is not None and above in every and every[above] >= totals[best] + ABOVE_MARGIN:
        evidence.append(f"TH{above} fits the counts better than any level the parser has sprites of "
                        f"({every[above]:.1f} against TH{best}'s {totals[best]:.1f})")
    return TownHallGuess(best, confidence, at_least, evidence, every, library_top, above=above)


def town_hall_sprites(library: ExemplarLibrary, image, corners) -> dict[int, tuple[float, float]]:
    """Per town hall level the library has a sprite of: its best match in
    the picture and how far that rises above the same template's 99th
    percentile at anchors more than 4 tiles away (a template that matches
    a little everywhere is not seen just because its best is fair).

    The picture is matched at the small offset its best matches vote for
    (`ExemplarLibrary.match_groups`). Here only town hall templates vote:
    one real sprite at most, among the chance matches of every other
    level's. Where those outvote it the offset is noise and takes the
    picture off the sprite (th18_war_209 and th18_war_211: a town hall in
    plain view, 0.67 and 0.66 in place, below 0.3 at the offset voted for).
    So when no town hall is seen at that offset, the picture is looked at in
    place as well, and each level keeps the better of its two matches."""
    xx, yy = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    def look(align: bool) -> dict[int, tuple[float, float]]:
        maps = library.match_groups(image, corners, align=align, allowed=lambda name, level: name == "town_hall")
        per: dict[int, tuple[float, float]] = {}
        for size, groups in maps.groups.items():
            for g, (name, level) in enumerate(groups):
                s = maps.scores[size][:, :, g]
                bx, by = np.unravel_index(int(s.argmax()), s.shape)
                rest = s[((np.abs(xx - bx) > 4) | (np.abs(yy - by) > 4)) & (s > -1)]
                background = float(np.quantile(rest, 0.99)) if rest.size else 0.0
                best = float(s.max())
                if best > per.get(level, (-1.0, 0.0))[0]:
                    per[level] = (best, best - background)
        return per

    per = look(True)
    if not town_hall_seen(per):
        for level, found in look(False).items():
            if found[0] > per.get(level, (-1.0, 0.0))[0]:
                per[level] = found
    return per


def town_hall_seen(sprites: dict[int, tuple[float, float]]) -> bool:
    return any(best >= TH_SEEN or contrast >= TH_CONTRAST for best, contrast in sprites.values())


def town_hall_levels(library: ExemplarLibrary, image, corners, spread: float = TH_SPREAD,
                     sprites: dict[int, tuple[float, float]] | None = None) -> list[int] | None:
    """The town hall levels worth considering for a picture: those whose
    town hall sprite matches within `spread` of the best-matching one (the
    sprites of neighbouring levels can look alike, so the final choice is
    `choose_town_hall`'s). None when no town hall sprite is seen
    (`town_hall_seen`: the town hall is out of view, of a level the library
    has no sprite of, or the library has none)."""
    sprites = town_hall_sprites(library, image, corners) if sprites is None else sprites
    if not town_hall_seen(sprites):
        return None
    best = max(score for score, _ in sprites.values())
    return sorted(level for level, (score, _) in sprites.items() if score >= best - spread)


def allowed_at(levels: list[int] | None):
    """`allowed(name, level)` for templates: what any of these town hall
    levels permits (None = everything)."""
    if levels is None:
        return None
    rules = [TownHallRules.for_level(th) for th in levels]
    return lambda name, level: any(r.allows(name, level) for r in rules)


def settle_phase(library: ExemplarLibrary, image, corners, reread: bool = True) -> tuple[tuple[int, int], list[float]]:
    """`ExemplarLibrary.grid_phase`, as the nearest place of that phase (at
    most half a tile along x and along y), with the whole tiles read again
    when the grid moves far (unless `reread` is off: then the grid moves by
    less than a tile). Returns the move (frame pixels) and the totals."""
    phase, totals = library.grid_phase(image, corners)
    hw, hh = library.frame.tile_w // 2, library.frame.tile_h // 2
    # The scan names a phase somewhere within one tile, not the nearest place that has it: more than half a tile
    # along x or y is the same phase as less than half a tile the other way, and the grid found is likelier to be
    # that near. Where the field's outline then says nothing (dark war scenery, th18_war_213), the far one left
    # every piece one tile off.
    x, y = (phase[0] / hw + phase[1] / hh) / 2, (-phase[0] / hw + phase[1] / hh) / 2
    du, dv = (-round(x) if abs(x) > 0.5 + 1e-6 else 0), (-round(y) if abs(y) > 0.5 + 1e-6 else 0)
    phase = (phase[0] + hw * (du - dv), phase[1] + hh * (du + dv))
    along = phase[0] / library.frame.tile_w, phase[1] / library.frame.tile_h
    if reread and abs(along[0]) + abs(along[1]) > REREAD and isinstance(image, Image.Image):
        # the grid's whole tiles were read at quite another phase: read them again
        du, dv = whole_tiles(image, shift_corners(corners, phase, library.frame))
        phase = (phase[0] + hw * (du - dv), phase[1] + hh * (du + dv))
    return phase, totals


def settle_grid(library: ExemplarLibrary, image: Image.Image, corners) -> tuple[np.ndarray, str | None]:
    """The best of several readings of a picture's grid: `corners`
    (`grid.detect_grid`'s), `grid.lawn_grids`' and `grid.lattice_grids`', by
    how well the buildings stand on their tiles once each is in phase.
    Another reading is taken when it wins by `GRID_GAIN`. Returns the corners
    and a note (None when nothing changed). Each source's readings are looked
    at until one wins by `GRID_CLEAR`, but every source is: in th13_war_318
    the lawn's reading won clearly against a grid 13% too small, and was
    itself 7% too small.

    The lawn's readings are looked at only when the likeliest of them
    disagrees with `corners`; the lattice's always (they are a few percent or
    more off `corners` in size, or there are none). A reading whose tiles are
    far from `corners`' in size (`GRID_FAR_SIZE`) must win by `GRID_FAR`: at
    half the size, chance matches of sprites a quarter as large can add up
    (th4_war_34, round 11). Both of the first two
    read the size from the field's outline, and on scenery where the bright
    ground is not the field they agree on the same wrong size
    (th13_war_322: tiles 17% too small in both)."""
    corners = np.asarray(corners, dtype=np.float64)
    wide, tile = np.ptp(corners[:, 0]), np.ptp(corners[:, 1]) / N
    lawn = outline = lawn_grids(image)
    if lawn and abs(np.ptp(lawn[0][:, 0]) / wide - 1) < GRID_SIZE and np.abs(lawn[0].mean(0) - corners.mean(0)).max() < tile / 2:
        lawn = []                                 # the likeliest agrees: one grid only; its phase is settled later
    lattice = lattice_grids(image, corners)
    others = [("the lawn's outline and the lattice of strong edges", lawn),
              ("the lattice of strong edges over all tile sizes", lattice)]
    if not any(readings for _, readings in others):
        return corners, None
    _, first = library.stand(image, corners)
    found = []
    for how, readings in others:          # each source's readings, likeliest first, until one wins clearly
        for c in readings:
            phase, answer = library.stand(image, c)
            found.append((answer, -len(found), how, shift_corners(c, phase, library.frame)))
            if answer >= GRID_CLEAR * first:
                break
    second, _, how, best = max(found, key=lambda f: f[:2])
    if max(first, second) < STAND_SILENT:
        # The buildings say nothing on any reading: a base above the library, whose sprites it has none of. A
        # ratio of such answers is noise (th14_war_246: 0.7 against 0.1 for a grid 2.5 times too large). The
        # edges decide instead: a grid they do not back is replaced by a reading two sources agree on.
        agreed = [c for c in lattice if any(abs(np.ptp(c[:, 0]) / np.ptp(o[:, 0]) - 1) < GRID_AGREE for o in outline)]
        if not agreed or lattice_support(image, corners) >= GRID_SUPPORT:
            return corners, None
        best = agreed[0]
        why = (f"the buildings answer on no reading (at most {max(first, second):.1f}), and the lawn's outline "
               f"and the lattice of strong edges agree on it")
        how = "the lattice of strong edges over all tile sizes"
    elif second <= GRID_GAIN * first or (abs(np.ptp(best[:, 0]) / wide - 1) > GRID_FAR_SIZE and second <= GRID_FAR * first):
        return corners, None
    else:
        why = f"the buildings fit it better ({second:.1f} against {first:.1f})"
    move = whole_tiles(image, best)
    geometry = MapGeometry(best)
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=np.float64)
    best = geometry.tile_to_pixel(field + np.array(move))
    return best, f"grid read again from {how}: tiles {np.ptp(best[:, 0]) / N:.1f} px wide instead of {wide / N:.1f}; {why}"


def rescue_grid(library: ExemplarLibrary, image: Image.Image, corners) -> list[tuple[float, np.ndarray, str]]:
    """Other readings of the grid (`grid.rescue_readings`) for a parse that
    did not fit, the likeliest first: (how well the buildings stand on it,
    corners in phase, where it came from), at most `RESCUE_TRIES`, only
    those on which they stand `RESCUE_GAIN` times as well as on `corners`.
    A detected grid can be confident (four plain edges) and wrong: the
    buildings are the judge."""
    corners = np.asarray(corners, dtype=np.float64)
    _, first = library.stand(image, corners, every=RESCUE_EVERY)
    own = np.ptp(corners[:, 0])
    found = []
    for c, how in rescue_readings(image, corners):
        if abs(np.ptp(c[:, 0]) / own - 1) < 0.005 and np.abs(c.mean(axis=0) - corners.mean(axis=0)).max() < own / N / 2:
            continue                                       # the grid already tried
        phase, answer = library.stand(image, c, every=RESCUE_EVERY)
        if answer >= RESCUE_GAIN * max(first, RESCUE_FLOOR):
            found.append((answer, shift_corners(c, phase, library.frame), how))
    return sorted(found, key=lambda f: -f[0])[:RESCUE_TRIES]


def move_onto_field(library: ExemplarLibrary, image, corners, sure: bool = True) -> tuple[np.ndarray, str | None]:
    """A grid moved by whole tiles so that the buildings stand on its field.
    The outline of the smooth ground can take a clearing in the forest for
    part of the field (th13_war_320: the field 9 tiles along, half the base
    outside it, and all four edges plain enough). Buildings settle that:
    when `OFF_FIELD` or more stand outside, the field goes where it holds the
    most of them, and among such places where the ground frames it best.

    `sure` off: the grid stage was not sure where the field lies
    (`GridEstimate.confident`: the ground does not frame it plainly, or the
    base's ends and the ground disagree). A whole-tile move leaves every
    match as it was, so nothing later in the parse notices; and a base that
    fills the field puts few of its buildings beyond a field one tile out.
    There one building beyond (`OFF_FIELD_UNSURE`) moves the grid, when the
    move takes none of those on the field off it: the map is 44 tiles and
    the base stands on it (th17_defence_85: one building past a field one
    tile along; th18_defence_99: two past a field four tiles along)."""
    if not isinstance(image, Image.Image):
        return corners, None
    on, off = library.beyond(image, corners)
    need = OFF_FIELD if sure else OFF_FIELD_UNSURE
    if len(off) < need:
        return corners, None
    xy = np.array([k[:2] for k in on + off])
    reach = range(-BEYOND, BEYOND + 1)
    held = {(du, dv): int(((xy >= (du, dv)) & (xy + 3 <= (du + N, dv + N))).all(axis=1).sum()) for du in reach for dv in reach}
    most = max(held.values())
    if most < len(on) + need:
        return corners, None
    du, dv = best_frame(image, corners, [m for m, n in held.items() if n == most])
    tiles = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=np.float64)
    moved = MapGeometry(corners).tile_to_pixel(tiles + (du, dv))
    here = np.array([k[:2] for k in on]).reshape(-1, 2)
    kept = int(((here >= (du, dv)) & (here + 3 <= (du + N, dv + N))).all(axis=1).sum())
    if most < len(on) + OFF_FIELD and kept < len(on):
        return corners, None               # one or two buildings beyond, and the move would put others off the field
    if holds_base(image, corners) and not holds_base(image, moved) and not kept == len(on) > len(off):
        # The move would leave the base itself outside: those were not its buildings. Unless it takes none of the
        # buildings on the field off it and they outnumber those beyond: then the buildings show where the base
        # ends, and what the strong edges found past the moved field's lower edges is scenery (th18_defence_101:
        # a base two tiles and one beyond the field's upper edges, trees along the lower ones).
        return corners, None
    return moved, (
        f"grid moved by whole tiles ({du:+d}, {dv:+d}): {len(off)} buildings stood outside its field, "
        f"{len(xy) - most} do now")


def off_the_surroundings(image, corners) -> tuple[np.ndarray, str | None]:
    """A grid moved one tile up when its last rows inside both lower edges
    lie on the surroundings (`grid.rim_tiles`). The outline of the field is
    read a tile too low where a wall ring one tile inside the field's upper
    edges hides its outermost rows (th16_defence_87: every piece of a base
    that fills the field, one tile off)."""
    if not isinstance(image, Image.Image):
        return corners, None
    du, dv = rim_tiles(image, corners)
    if (du, dv) == (0, 0):
        return corners, None
    tiles = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=np.float64)
    return MapGeometry(corners).tile_to_pixel(tiles + (du, dv)), (
        f"grid moved by whole tiles ({du:+d}, {dv:+d}): the last tile row inside both of its lower edges lay on "
        f"the surroundings, and the field's ground ends one row further in")


def parse_with_rules(library: ExemplarLibrary, image, corners, th: int | None = None,
                     thresholds: dict[int, float] | None = None, find_phase: bool = True,
                     corners_given: bool = False, sure: bool = True) -> Decoded:
    """Screenshot + map corners -> layout that respects the town hall's caps.
    `th` fixes the town hall level; by default it is read from the picture.

    Only the templates the town hall level permits are matched: with `th`
    given, those of that level; otherwise the town hall sprite is matched
    first and the levels it leaves open (`town_hall_levels`) decide. That
    saves time (a Town Hall 4 picture is not searched for Town Hall 10
    sprites) and keeps sprites of higher levels from claiming look-alikes.

    First the grid's phase within a tile is checked (`ExemplarLibrary.grid_phase`,
    unless `find_phase` is off): a grid half a tile off is moved before
    anything is matched, to the whole tile at which it frames the smooth
    field (`grid.whole_tiles`). Then its size and place are fitted to the
    buildings (`ExemplarLibrary.fit_grid`). `Decoded.corners` is the outcome.

    `corners_given`: the corners are the user's (`--corners`, a label's). They are
    refined within a tile (phase, size) but never moved by whole tiles: the
    whole-tile readings (`grid.whole_tiles`, `move_onto_field`,
    `off_the_surroundings`) are for a detected grid, and on a base whose
    sprites the library lacks they can move a right grid a dozen tiles
    (th14_war_246, round 11). `sure` off: the grid stage was not sure of the
    field's place (see `move_onto_field`)."""
    thr = library.all_thresholds(thresholds)
    given = th is not None
    phase, given_corners, fitted, moved_on, lifted = (0, 0), np.asarray(corners, dtype=np.float64), None, None, None
    if find_phase:
        phase, totals = settle_phase(library, image, corners, reread=not corners_given)
        corners = shift_corners(corners, phase, library.frame)
        corners, fitted = library.fit_grid(image, corners)
        if not corners_given:
            corners, moved_on = move_onto_field(library, image, corners, sure=sure)
            corners, lifted = off_the_surroundings(image, corners)
    sprites = {} if given else town_hall_sprites(library, image, corners)
    levels = [th] if given else town_hall_levels(library, image, corners, sprites=sprites)
    maps = library.match_groups(image, corners, allowed=allowed_at(levels))
    report = {}
    floor = min(thr.values(), default=0.3) * SECOND_PASS
    if not given and levels is not None:
        th, report = choose_town_hall(maps, thr, levels)
    if given or levels is not None:
        rules = TownHallRules.for_level(th)
        dec = decode_seen(library, maps, rules, thr, floor)
    if not given and (levels is None or not dec.count("town_hall")):
        # The town hall sprite is not one the parser knows (a level it has not
        # seen, or out of view): say so, and judge the rest against the level
        # everything else points to rather than against a level the town hall
        # sprite did not really pick.
        if levels is not None:            # look again with every template: the base may be above those levels
            maps = library.match_groups(image, corners)
        known = sorted({k.level for ks in library.keys.values() for k in ks if k.name == "town_hall"})
        guess = guess_town_hall(maps, thr, max(known) if known else None, known=known)
        rules = TownHallRules.for_level(guess.level)
        th = guess.level
        weak = sprites.get(guess.level) if guess.level is not None and guess.above is None else None
        if weak is not None and weak[0] >= TH_WEAK and weak[1] >= TH_WEAK_CONTRAST:
            # the rest of the base points to a level whose town hall sprite is there, if faintly: take it
            dec = decode_seen(library, maps, rules, thr, floor)
            dec.notes.insert(0, f"town hall: its sprite is faint (TH{guess.level} matches {weak[0]:.2f}, "
                                f"{weak[1]:.2f} above its background); TH{guess.level} because the rest of the "
                                f"base points there too: {guess.text()}")
        else:
            dec = decode_seen(library, maps, rules, thr, floor, keep=lambda c: c.name != "town_hall")
            dec.th_guess = guess
            dec.shortfalls.pop("town_hall", None)
            dec.notes.insert(0, "town hall NOT RECOGNISED; best guess from the rest of the base: " + guess.text())
        report = {}
    dec.maps, dec.corners = maps, shift_corners(corners, maps.shift, library.frame)
    moved = MapGeometry(given_corners).pixel_to_tile(dec.corners.mean(axis=0)) - N / 2      # of the map's centre
    dec.shift = (int(round((moved[0] - moved[1]) * library.frame.tile_w / 2)),
                 int(round((moved[0] + moved[1]) * library.frame.tile_h / 2)))
    if fitted is not None and fitted["after"] > fitted["before"]:
        dec.notes.insert(0, f"grid fitted to {fitted['buildings']} buildings: tiles {fitted['size'] - 1:+.2%} in size "
                            f"(their matches rise from {fitted['before']:.1f} to {fitted['after']:.1f})")
    if phase != (0, 0):
        dec.notes.insert(0, f"grid moved ({phase[0]:+d}, {phase[1]:+d} px of the frame) before matching: "
                            f"the buildings match better there ({totals[1]:.1f} against {totals[0]:.1f})")
    if lifted:
        dec.notes.insert(0, lifted)
    if moved_on:
        dec.notes.insert(0, moved_on)
    judge_levels(dec, maps, library.sizes, library=library)
    read_modes(dec, library, maps)
    if report:
        dec.notes.insert(0, "town hall level: " + ", ".join(
            f"TH{k} {v['total']:.2f} (sprite {v['sprite']:.2f}, lost {v['lost']:.1f}, missing {v['missing']:.1f})"
            for k, v in sorted(report.items())))
    return dec


def read_modes(dec: Decoded, library: ExemplarLibrary, maps: MatchMaps) -> None:
    """Set the mode of every building with modes (`exemplar.MODES`) whose sprite shows it
    (`ExemplarLibrary.read_modes`); the others keep None (the simulator's
    default) and are listed in `Decoded.mode_flags`."""
    for i, (mode, why) in library.read_modes(maps, dec.layout).items():
        p = dec.layout[i]
        if mode is None:
            dec.mode_flags[(p.name, p.x, p.y)] = why
        else:
            dec.layout[i] = Placement(p.name, p.x, p.y, p.level, mode=mode)
    if dec.mode_flags:
        dec.notes.append("modes not read from the sprite (the simulator's default assumed): "
                         + "; ".join(f"{n} at ({x}, {y}): {why}" for (n, x, y), why in sorted(dec.mode_flags.items())))


def level_scores(maps: MatchMaps, name: str, x: int, y: int, size: int, allows=None) -> dict[int, float]:
    """Score of every level of `name` the library knows, at one anchor."""
    out = {}
    for g, (n, level) in enumerate(maps.groups.get(size, [])):
        if n == name and (allows is None or allows(n, level)):
            out[level] = float(maps.scores[size][x, y, g])
    return out


WALL_PICTURE_MIN = 12    # wall pieces from which the picture's wall level is decided for all of them together
WALL_COLOUR = 1.0        # weight of the colour signature's distance (L1, 0..2) against the mean template score
WALL_TIE = 0.06          # levels whose total comes this close to the best count as tied: the highest of them is taken


def picture_wall_level(dec: Decoded, maps: MatchMaps, library: ExemplarLibrary) -> tuple[int | None, dict]:
    """The one wall level of the whole picture, from all its wall pieces
    together: per level the town hall allows, the mean template score of the
    pieces less the distance between the colours of the picture's walls and
    of the library's walls of that level (`colour_signature`). A base's walls
    are almost always of one level, and one piece's sprite tells level 8, 9
    and 10 apart far less surely than a few hundred pieces' colours."""
    rules = dec.rules
    assumed = {(p.x, p.y) for p in dec.assumed}
    walls = [p for p in dec.layout if p.name == "wall" and (p.x, p.y) not in assumed]
    signatures = {lv: sig for lv, sig in library.colour_signatures("wall").items() if rules.allows("wall", lv)}
    if len(walls) < WALL_PICTURE_MIN or not signatures or maps.frame_img is None:
        return None, {}
    img = maps.frame_img
    full = torch.cat([img, sprite_map(img, ground_colours(img, library.frame, dec.layout, building_catalog()))])
    crops = extract(full, library.frame, 1, [p.x for p in walls], [p.y for p in walls], maps.shift)
    seen = colour_signature(crops[:, :3], crops[:, 3])
    report = {}
    for level, sig in signatures.items():
        scores = [level_scores(maps, "wall", p.x, p.y, 1).get(level) for p in walls]
        scores = [v for v in scores if v is not None]
        mean = float(np.mean(scores)) if scores else 0.0
        dist = float((seen - sig).abs().sum())
        report[level] = {"template": mean, "colour": dist, "total": mean - WALL_COLOUR * dist}
    # Levels 8 and 9 (black stone, the latter with gold trim) come out
    # within a few hundredths of each other; layout pictures show bases
    # built up to their town hall, so a near tie goes to the higher level.
    top = max(report[lv]["total"] for lv in report)
    best = max(lv for lv in report if report[lv]["total"] >= top - WALL_TIE)
    return best, report


WALL_SECOND = 0.07       # a picture's walls are of two levels when this share of its pieces read clearly (by
                         # `LEVEL_MARGIN` over every other level) as the second of them ...
WALL_SECOND_ANY = 0.2    # ... (a smaller share than this only as a level next to the first) ...
WALL_SECOND_COLOUR = 0.3 # ... and the two groups' colours are this far apart (L1 of their `colour_signature`s)


def two_wall_levels(dec: Decoded, maps: MatchMaps, library: ExemplarLibrary) -> tuple[dict, dict]:
    """The level of every wall piece in a picture whose walls are of two
    levels: (x, y) -> level, empty for a base of one level; and what was
    weighed: "shares", level -> share of the pieces that read clearly as it
    (the three largest), and "apart", how far apart the colours of the two
    largest groups are.

    A base half-way through its wall upgrades shows two levels (four of the
    six Town Hall 18 labels: some 125 gold walls of level 18 among 197 dark
    ones of level 19; the sprites read 32-34% of the pieces clearly as the
    one and 54-59% as the other). One piece's sprite does not tell: on
    pictures of one wall level up to 7% of the pieces read clearly as another
    (level 9 on Town Hall 16 and 17 pictures of level 17 and 18), and a base
    that has just begun shows few of the new one (a sixth on the six Town Hall
    19 labels: some 55 of level 20 among 295 of 19, of which 9-16% of all
    pieces read clearly). So a second level needs 7% of the pieces
    (`WALL_SECOND`) and, below a fifth of them (`WALL_SECOND_ANY`), to be next
    to the first: walls go up one level at a time. And the two groups
    must differ in colour as two looks do (0.41-0.64 on those four labels;
    any fifth of one level's pieces against the rest, or the left half against
    the right, 0.07-0.25). Each piece then takes whichever of the two levels
    its sprite matches better; a piece that was not seen (assumed in a gap),
    the level of the pieces beside it, else the larger group's."""
    rules = dec.rules
    assumed = {(p.x, p.y) for p in dec.assumed}
    walls = [p for p in dec.layout if p.name == "wall" and (p.x, p.y) not in assumed]
    if len(walls) < WALL_PICTURE_MIN or maps.frame_img is None:
        return {}, {}
    scores = [level_scores(maps, "wall", p.x, p.y, 1, rules.allows) for p in walls]
    clear: dict[int, list[int]] = {}
    for i, seen in enumerate(scores):
        ranked = sorted(seen, key=seen.get, reverse=True)
        if len(ranked) >= 2 and seen[ranked[0]] - seen[ranked[1]] >= LEVEL_MARGIN:
            clear.setdefault(ranked[0], []).append(i)
    order = sorted(clear, key=lambda lv: (-len(clear[lv]), -lv))
    weighed = {"shares": {lv: len(clear[lv]) / len(walls) for lv in order[:3]}, "apart": 0.0}
    second = next((lv for lv in order[1:] if len(clear[lv]) >= WALL_SECOND * len(walls)
                   and (abs(lv - order[0]) == 1 or len(clear[lv]) >= WALL_SECOND_ANY * len(walls))), None)
    if second is None:
        return {}, weighed
    first = order[0]
    img = maps.frame_img
    full = torch.cat([img, sprite_map(img, ground_colours(img, library.frame, dec.layout, building_catalog()))])
    crops = extract(full, library.frame, 1, [p.x for p in walls], [p.y for p in walls], maps.shift)
    colours = [colour_signature(crops[clear[lv], :3], crops[clear[lv], 3]) for lv in (first, second)]
    weighed["apart"] = float((colours[0] - colours[1]).abs().sum())
    if weighed["apart"] < WALL_SECOND_COLOUR:
        return {}, weighed
    levels = {(p.x, p.y): (second if seen.get(second, -1.0) > seen.get(first, -1.0) else first) for p, seen in zip(walls, scores)}
    for p in dec.layout:                    # the pieces not seen: what the seen pieces beside them are
        if p.name == "wall" and (p.x, p.y) in assumed:
            beside = [levels[k] for k in ((p.x - 1, p.y), (p.x + 1, p.y), (p.x, p.y - 1), (p.x, p.y + 1)) if k in levels]
            levels[(p.x, p.y)] = second if beside and 2 * beside.count(second) > len(beside) else first
    return levels, weighed


def judge_levels(dec: Decoded, maps: MatchMaps, sizes: dict[str, int], margin: float = LEVEL_MARGIN,
                 library: ExemplarLibrary | None = None) -> None:
    """Replace levels that were not really read and flag them: by the highest
    level the library's pictures of this town hall show of the piece
    (`ExemplarLibrary.levels_shown`), or by the town hall's maximum where
    they show none of it (or no library is given). Walls all take the picture's wall level
    (`picture_wall_level`) when there are enough of them, or each one of the
    two levels the picture shows (`two_wall_levels`), else the level
    most of the picture's walls show where a piece's own is unclear."""
    rules = dec.rules
    if rules.th is None:
        return
    assumed = {(p.x, p.y) for p in dec.assumed}
    wall_levels = [p.level for p in dec.layout if p.name == "wall" and (p.x, p.y) not in assumed]
    common_wall = max(set(wall_levels), key=wall_levels.count) if wall_levels else rules.max_level("wall")
    picture_level, report = picture_wall_level(dec, maps, library) if library is not None else (None, {})
    if picture_level is not None:
        changed = 0
        both, weighed = two_wall_levels(dec, maps, library)
        for i, p in enumerate(dec.layout):
            level = both.get((p.x, p.y), picture_level) if p.name == "wall" else p.level
            if p.level != level:
                dec.layout[i] = Placement(p.name, p.x, p.y, int(level))
                changed += 1
        shares = ", ".join(f"L{lv} {share:.0%}" for lv, share in weighed.get("shares", {}).items())
        if both:
            count = {lv: list(both.values()).count(lv) for lv in sorted(set(both.values()))}
            dec.notes.append(
                "walls: two levels in this picture, each piece the one of them its sprite matches better ("
                + ", ".join(f"{n} of level {lv}" for lv, n in count.items()) + f"; {changed} pieces changed): "
                f"pieces that read clearly as one level: {shares}; the colours of the two largest groups are "
                f"{weighed['apart']:.2f} apart")
        else:
            dec.notes.append(f"walls: level {picture_level} for the whole picture, from all its pieces' colours and "
                             f"matches together ({changed} pieces changed); "
                             + ", ".join(f"L{lv} {v['total']:.2f}" for lv, v in sorted(report.items()))
                             + (f"; pieces that read clearly as one level: {shares}" if shares else ""))
    shown = library.levels_shown(rules.th) if library is not None else {}

    def usual(name: str) -> int:
        """The level assumed for a piece whose own could not be read: the highest the library's pictures of this
        town hall show (art that did not change at this town hall keeps its old level there), else the maximum."""
        levels = [lv for lv in shown.get(name, ()) if rules.allows(name, lv)]
        return max(levels) if levels else rules.max_level(name)

    for i, p in enumerate(dec.layout):
        if p.name == "town_hall" or (p.name == "wall" and picture_level is not None):
            continue
        fallback = common_wall if p.name == "wall" else usual(p.name)
        if p.name == "wall" and (p.x, p.y) in assumed:
            dec.level_flags[(p.name, p.x, p.y)] = "not seen"
            continue
        seen = level_scores(maps, p.name, p.x, p.y, sizes.get(p.name, 1))     # every level the library knows
        allowed = {lv: v for lv, v in seen.items() if rules.allows(p.name, lv)}
        if len(seen) < 2 or not allowed:
            why = f"the library knows a single level of it ({next(iter(seen), p.level)})"
        else:
            best = max(allowed, key=allowed.get)
            lead = allowed[best] - max(v for lv, v in seen.items() if lv != best)
            if lead >= margin:
                continue                                        # a clear reading
            other = max((lv for lv in seen if lv != best), key=seen.get)
            if other not in allowed and lead < 0:
                why = f"looks most like level {other}, which TH{rules.th} does not allow"
            else:
                why = f"levels {best} and {other} look alike here (scores within {abs(lead):.2f})"
        dec.level_flags[(p.name, p.x, p.y)] = why
        if fallback and fallback != p.level:
            dec.layout[i] = Placement(p.name, p.x, p.y, int(fallback))
    by_name: dict[str, int] = {}
    for (name, _, _) in dec.level_flags:
        by_name[name] = by_name.get(name, 0) + 1
    if by_name:
        dec.notes.append("levels not read from the sprite (assumed: the highest level the labelled pictures of this town hall "
                         "show, else the town hall maximum; walls: the picture's usual wall level): "
                         + ", ".join(f"{n} x{k}" for n, k in sorted(by_name.items())))


def check_layout(layout: list[Placement], th: int | None = None) -> list[str]:
    """`clashrl.layouts.validate_layout`'s problems for the part of a parsed
    layout the simulator knows (see `simulated`)."""
    return layouts.validate_layout(simulated(layout), th)
