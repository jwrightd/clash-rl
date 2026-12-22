"""Random base layouts.

Training on many different bases is what forces the agent to learn general
attack strategy instead of memorizing one base. The generator builds a
"core" (town hall + defenses) wrapped in a wall ring with optional gaps,
scatters the remaining buildings outside the ring, then hides the traps.

How many of each building, wall and trap a town hall level gets, and their
levels, come from the data files (data/town_halls.toml, data/buildings.toml):
a generated base is a fully built, fully upgraded village of that level.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats
from .world import MAP_SIZE, Placement


def _preset(th: int) -> dict:
    counts = stats.building_counts(th)
    # Buildings that are defenses at every level (a builder's hut, armed only
    # from level 2, stays with the outer buildings).
    defenses = set(stats.building_names("defense"))
    return {
        "core": {n: c for n, c in counts.items() if n in defenses},
        "outer": {n: c for n, c in counts.items()
                  if n not in defenses and n not in ("town_hall", "wall")},
        "walls": counts.get("wall", 0),
        "traps": stats.trap_counts(th),
    }


# Building counts per town hall level (the real caps).
TH_PRESETS: dict[int, dict] = {th: _preset(th) for th in stats.th_levels()}

# Buildings must sit inside this border so there is always room to deploy.
EDGE = 3


def _tower_ok(mode: str, level: int) -> bool:
    """Can a spell tower of this level hold this spell (DEF-28)?"""
    try:
        stats.building("spell_tower", level, mode)
    except ValueError:
        return False
    return True


class _Grid:
    def __init__(self):
        self.occ = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)

    def fits(self, x: int, y: int, s: int, pad: int = 0) -> bool:
        lo, hi = EDGE, MAP_SIZE - EDGE
        if x < lo or y < lo or x + s > hi or y + s > hi:
            return False
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        return not self.occ[x0:x + s + pad, y0:y + s + pad].any()

    def take(self, x: int, y: int, s: int) -> None:
        self.occ[x:x + s, y:y + s] = True


def _ring(boxes: list[tuple[int, int, int]], margin: int) -> list[tuple[int, int]]:
    """Tiles of the rectangle `margin` tiles outside the bounding box of `boxes`."""
    x0 = min(x for x, _, _ in boxes) - margin
    y0 = min(y for _, y, _ in boxes) - margin
    x1 = max(x + s for x, _, s in boxes) - 1 + margin
    y1 = max(y + s for _, y, s in boxes) - 1 + margin
    ring = [(x, y) for x in range(x0, x1 + 1) for y in (y0, y1)]
    ring += [(x, y) for y in range(y0 + 1, y1) for x in (x0, x1)]
    return ring


def generate_base(
    th_level: int = 3,
    rng: np.random.Generator | None = None,
    wall_gap_prob: float = 0.15,
    building_level: int | None = None,
    traps: bool = True,
) -> list[Placement]:
    """Random layout for a given town hall level.

    Every building is at the highest level that town hall allows, unless
    `building_level` sets one level for everything (clipped to each building's
    max level in the data). `traps=False` leaves the traps out.
    """
    rng = rng or np.random.default_rng()
    # From town hall 8 the map is so full that a draw now and then leaves no
    # room for the last big building: draw again (with the same generator, so
    # the result still depends on its state alone).
    for attempt in range(20):
        try:
            return _generate(th_level, rng, wall_gap_prob, building_level, traps)
        except RuntimeError:
            if attempt == 19:
                raise
    raise AssertionError("unreachable")


def _generate(th_level: int, rng: np.random.Generator, wall_gap_prob: float,
              building_level: int | None, traps: bool) -> list[Placement]:
    preset = TH_PRESETS[th_level]
    grid = _Grid()
    out: list[Placement] = []
    boxes: dict[str, list[tuple[int, int, int]]] = {}

    def level(name: str) -> int:
        if building_level is not None:
            return max(1, min(building_level, stats.max_level("building", name)))
        return max(1, stats.building_level_at_th(name, th_level))

    def place(name: str, x: int, y: int) -> None:
        s = stats.building(name).size
        grid.take(x, y, s)
        boxes.setdefault(name, []).append((x, y, s))
        p = Placement(name, x, y, level(name))
        if name == "x_bow":
            # Every second X-Bow hits air too.
            p.mode = "ground_and_air" if sum(q.name == name for q in out) % 2 else "ground"
        elif name == "inferno_tower":
            # Every second inferno tower is set to multi mode (DEF-16).
            p.mode = "multi" if sum(q.name == name for q in out) % 2 else "single"
        elif name == "spell_tower":
            # DEF-28: invisibility, rage, then poison, as far as the level allows
            # (the layouts' rule).
            k = sum(q.name == name for q in out)
            allowed = [m for m in ("invisibility", "rage", "poison") if _tower_ok(m, p.level)] or ["rage"]
            p.mode = allowed[k % len(allowed)]
        out.append(p)

    def place_near(name: str, cx: float, cy: float, spread: float, pad: int) -> None:
        """Random spot near (cx, cy); looks further out until one is free."""
        s = stats.building(name).size
        while True:
            for _ in range(200):
                x = int(round(cx + rng.normal(0, spread) - s / 2))
                y = int(round(cy + rng.normal(0, spread) - s / 2))
                if grid.fits(x, y, s, pad):
                    place(name, x, y)
                    return
            spread *= 1.5
            if spread > MAP_SIZE:
                pad = 0
            if spread > 8 * MAP_SIZE:
                # Random tries found nothing (a crowded map, from town hall 6
                # on): take any free spot, one tile clear of the rest if possible.
                lo, hi = EDGE, MAP_SIZE - EDGE - s
                for gap in (1, 0):
                    free = [(x, y) for x in range(lo, hi + 1) for y in range(lo, hi + 1) if grid.fits(x, y, s, gap)]
                    if free:
                        x, y = free[int(rng.integers(len(free)))]
                        place(name, x, y)
                        return
                raise RuntimeError(f"no room left on the map for {name}")

    # Town hall near the middle.
    mid = MAP_SIZE / 2
    th_cx = mid + rng.uniform(-3, 3)
    th_cy = mid + rng.uniform(-3, 3)
    place_near("town_hall", th_cx, th_cy, 0.5, pad=1)

    # Defenses packed around it, a tile apart.
    for name, n in preset["core"].items():
        for _ in range(n):
            place_near(name, th_cx, th_cy, 3.5, pad=1)

    # Wall ring around as much of the core as the wall count allows: the town
    # hall first, then the defenses closest to it.
    budget = preset["walls"]
    if budget > 0:
        core = [b for name in ("town_hall", *preset["core"]) for b in boxes.get(name, [])]
        core.sort(key=lambda b: (b[0] + b[2] / 2 - th_cx) ** 2 + (b[1] + b[2] / 2 - th_cy) ** 2)
        ring: list[tuple[int, int]] = []
        for k in range(len(core), 0, -1):
            for margin in (2, 1):
                cand = [(x, y) for x, y in _ring(core[:k], margin) if grid.fits(x, y, 1)]
                if len(cand) <= budget:
                    ring = cand
                    break
            if ring:
                break
        if rng.random() < 0.5 and ring:
            # Some bases leave gaps in the wall: pathing should exploit them.
            ring = [p for p in ring if rng.random() > wall_gap_prob]
        for x, y in ring:
            place("wall", int(x), int(y))

    # Everything else scattered around the outside. From town hall 11 the map
    # is so full that the big buildings go first (smaller ones fill the gaps);
    # below that the order of the table is kept, so those bases do not change.
    outer = list(preset["outer"].items())
    if th_level >= 11:
        outer.sort(key=lambda item: -stats.building(item[0]).size)
    for name, n in outer:
        for _ in range(n):
            place_near(name, mid, mid, 9.0, pad=1)

    # Traps go last, on empty tiles: ground traps around the core, air bombs
    # near the air defense. They are part of the layout but hidden in a battle.
    if traps:
        taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
        for name, n in preset["traps"].items():
            st = stats.building(name)
            size = st.size                   # a giant bomb is 2x2
            anchors = boxes.get("air_defense") if st.hits_air else None
            for _ in range(n):
                if anchors:
                    ax, ay, s = anchors[int(rng.integers(len(anchors)))]
                    cx, cy, spread = ax + s / 2, ay + s / 2, 3.0
                else:
                    cx, cy, spread = th_cx, th_cy, 5.0
                while True:
                    x = int(round(cx + rng.normal(0, spread) - size / 2))
                    y = int(round(cy + rng.normal(0, spread) - size / 2))
                    if grid.fits(x, y, size) and not taken[x:x + size, y:y + size].any():
                        break
                taken[x:x + size, y:y + size] = True
                p = Placement(name, x, y, level(name))
                if name == "skeleton_trap":
                    # Every second skeleton trap is set to air mode.
                    p.mode = "air" if sum(q.name == name for q in out) % 2 else "ground"
                out.append(p)

    return out


def placement_dict(p: Placement) -> dict:
    """A placement as plain data: name, x, y, level, and its options (an air
    sweeper's facing, a clan castle's troops, a skeleton trap's mode) only
    when they are set."""
    d = {"name": p.name, "x": p.x, "y": p.y, "level": p.level}
    for key in ("facing", "troops", "mode"):
        if getattr(p, key, None) is not None:
            d[key] = getattr(p, key)
    return d


def save_layout(layout: list[Placement], path: str | Path) -> None:
    Path(path).write_text(json.dumps([placement_dict(p) for p in layout], indent=1))


def load_layout(path: str | Path) -> list[Placement]:
    """A layout file: a list of placements, or a label file (a dict whose "layout" is that list)."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data["layout"]
    return [Placement(**d) for d in data]
