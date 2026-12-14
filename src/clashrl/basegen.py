"""Random base layouts.

Training on many different bases is what forces the agent to learn general
attack strategy instead of memorizing one base. The generator builds a
"core" (town hall + defenses) wrapped in a wall ring with optional gaps,
then scatters the remaining buildings outside the ring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import stats
from .world import MAP_SIZE, Placement

# Building counts per town hall level (roughly the real caps).
TH_PRESETS: dict[int, dict] = {
    1: {"core": {"cannon": 1},
        "outer": {"gold_mine": 1, "elixir_collector": 1, "gold_storage": 1,
                  "elixir_storage": 1, "army_camp": 1, "barracks": 1, "builder_hut": 2},
        "walls": 0},
    2: {"core": {"cannon": 2, "archer_tower": 1},
        "outer": {"gold_mine": 2, "elixir_collector": 2, "gold_storage": 1,
                  "elixir_storage": 1, "army_camp": 1, "barracks": 1, "builder_hut": 2},
        "walls": 25},
    3: {"core": {"cannon": 2, "archer_tower": 1, "mortar": 1},
        "outer": {"gold_mine": 3, "elixir_collector": 3, "gold_storage": 2,
                  "elixir_storage": 2, "army_camp": 2, "barracks": 2, "builder_hut": 3,
                  "laboratory": 1, "clan_castle": 1},
        "walls": 50},
    4: {"core": {"cannon": 2, "archer_tower": 2, "mortar": 1},
        "outer": {"gold_mine": 4, "elixir_collector": 4, "gold_storage": 2,
                  "elixir_storage": 2, "army_camp": 2, "barracks": 2, "builder_hut": 4,
                  "laboratory": 1, "clan_castle": 1},
        "walls": 75},
}

# Buildings must sit inside this border so there is always room to deploy.
EDGE = 3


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


def generate_base(
    th_level: int = 3,
    rng: np.random.Generator | None = None,
    wall_gap_prob: float = 0.15,
    building_level: int | None = None,
) -> list[Placement]:
    """Random layout for a given town hall level.

    `building_level` sets every building's level (defaults to th_level,
    clipped to each building's max level).
    """
    rng = rng or np.random.default_rng()
    preset = TH_PRESETS[th_level]
    lvl = building_level or th_level
    grid = _Grid()
    out: list[Placement] = []

    def place(name: str, x: int, y: int) -> None:
        s = stats.building(name).size
        grid.take(x, y, s)
        out.append(Placement(name, x, y, min(lvl, stats.max_level("building", name))))

    def place_near(name: str, cx: float, cy: float, spread: float, pad: int) -> bool:
        s = stats.building(name).size
        for _ in range(200):
            x = int(round(cx + rng.normal(0, spread) - s / 2))
            y = int(round(cy + rng.normal(0, spread) - s / 2))
            if grid.fits(x, y, s, pad):
                place(name, x, y)
                return True
        return False

    # Town hall near the middle.
    mid = MAP_SIZE / 2
    th_cx = mid + rng.uniform(-3, 3)
    th_cy = mid + rng.uniform(-3, 3)
    place_near("town_hall", th_cx, th_cy, 0.5, pad=1)

    # Defenses packed around it (pad 1 so troops can walk between them).
    for name, n in preset["core"].items():
        for _ in range(n):
            place_near(name, th_cx, th_cy, 3.5, pad=1)

    # Wall ring around the core's bounding box.
    if preset["walls"] > 0:
        core = np.argwhere(grid.occ)
        # Plain ints (not numpy) so layouts stay JSON-serializable.
        x0, y0 = (int(v) for v in core.min(0) - 2)
        x1, y1 = (int(v) for v in core.max(0) + 2)
        ring = [(x, y) for x in range(x0, x1 + 1) for y in (y0, y1)]
        ring += [(x, y) for y in range(y0 + 1, y1) for x in (x0, x1)]
        ring = [(x, y) for x, y in ring if grid.fits(x, y, 1)]
        if rng.random() < 0.5 and ring:
            # Some bases leave gaps in the wall: pathing should exploit them.
            ring = [p for p in ring if rng.random() > wall_gap_prob]
        # TODO(fidelity): enforce the real per-TH wall count cap.
        for x, y in ring:
            place("wall", x, y)

    # Everything else scattered around the outside.
    for name, n in preset["outer"].items():
        for _ in range(n):
            if not place_near(name, mid, mid, 9.0, pad=1):
                place_near(name, mid, mid, 14.0, pad=0)

    return out


def save_layout(layout: list[Placement], path: str | Path) -> None:
    Path(path).write_text(json.dumps([p.__dict__ for p in layout], indent=1))


def load_layout(path: str | Path) -> list[Placement]:
    return [Placement(**d) for d in json.loads(Path(path).read_text())]
