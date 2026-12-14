"""The attack simulation: a fixed-timestep world of buildings and troops.

This module knows nothing about reinforcement learning. It is a game engine
you can drive by hand (see scripts/watch.py), and the RL environment in
env.py is a thin wrapper around it.

Coordinates: tile (x, y) covers [x, x+1) x [y, y+1). A building at (x, y)
with size s covers tiles x..x+s-1, y..y+s-1. Troops have float positions.
Grids are indexed [x, y].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import pathing, stats
from .stats import BuildingStats, TroopStats

MAP_SIZE = 44          # the real village is 44x44 tiles
TICK = 0.1             # seconds per simulation step
ATTACK_DURATION = 180.0  # a real attack lasts 3 minutes


@dataclass(eq=False)
class Building:
    id: int
    stats: BuildingStats
    x: int
    y: int
    hp: float
    # Defense state.
    cooldown: float = 0.0
    target: Troop | None = None

    @property
    def size(self) -> int:
        return self.stats.size

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def center(self) -> tuple[float, float]:
        half = self.size / 2
        return self.x + half, self.y + half

    def tiles(self) -> list[tuple[int, int]]:
        s = self.size
        return [(self.x + i, self.y + j) for i in range(s) for j in range(s)]

    def dist_to(self, px: float, py: float) -> float:
        """Distance from a point to the nearest edge of this footprint."""
        dx = max(self.x - px, 0.0, px - (self.x + self.size))
        dy = max(self.y - py, 0.0, py - (self.y + self.size))
        return math.hypot(dx, dy)


@dataclass(eq=False)
class Troop:
    id: int
    stats: TroopStats
    x: float
    y: float
    hp: float
    target: Building | None = None
    cooldown: float = 0.0
    blocking_wall: Building | None = None  # wall in our path we are breaking
    waypoint: tuple[float, float] | None = None
    deployed_at: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0


@dataclass
class Placement:
    """One building in a base layout. Layouts are plain data so they can be
    saved as JSON, generated randomly, or (eventually) imported from real bases."""
    name: str
    x: int
    y: int
    level: int = 1


@dataclass
class AttackResult:
    destruction: float
    stars: int
    town_hall_destroyed: bool
    time_used: float
    troops_deployed: int
    troops_lost: int


class World:
    def __init__(
        self,
        layout: list[Placement],
        army: dict[str, int],
        troop_levels: dict[str, int] | None = None,
        seed: int | None = None,
    ):
        self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.buildings: list[Building] = []
        self.troops: list[Troop] = []
        self.army_left: dict[str, int] = dict(army)
        self.army_total: dict[str, int] = dict(army)
        self.troop_levels = troop_levels or {}

        # Per-tile grids.
        self.occupant = np.full((MAP_SIZE, MAP_SIZE), -1, dtype=np.int32)
        self.terrain = np.full((MAP_SIZE, MAP_SIZE), pathing.FREE, dtype=np.int8)
        # How many live buildings forbid deploying on each tile (the red zone).
        self.no_deploy = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.int32)

        for p in layout:
            self._add_building(p)

        self.total_scored = sum(1 for b in self.buildings if not b.stats.is_wall)
        self.destroyed_scored = 0
        self.town_hall_destroyed = False
        self.troops_lost = 0

        # Flow-field cache: building id -> (terrain_version, dist grid).
        self._fields: dict[int, tuple[int, np.ndarray]] = {}
        self._terrain_version = 0

    # ------------------------------------------------------------------ setup

    def _add_building(self, p: Placement) -> None:
        st = stats.building(p.name, p.level)
        s = st.size
        if p.x < 0 or p.y < 0 or p.x + s > MAP_SIZE or p.y + s > MAP_SIZE:
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) is off the map")
        if (self.occupant[p.x:p.x + s, p.y:p.y + s] != -1).any():
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps another building")
        b = Building(id=len(self.buildings), stats=st, x=p.x, y=p.y, hp=st.hp)
        self.buildings.append(b)
        self.occupant[p.x:p.x + s, p.y:p.y + s] = b.id
        self.terrain[p.x:p.x + s, p.y:p.y + s] = pathing.WALL if st.is_wall else pathing.BLOCKED
        self._red_zone(b, +1)

    def _red_zone(self, b: Building, delta: int) -> None:
        # You cannot deploy on a building or within 1 tile of it.
        # ASSUMPTION: walls create a red zone too. Check against the real game.
        x0, y0 = max(b.x - 1, 0), max(b.y - 1, 0)
        x1, y1 = min(b.x + b.size + 1, MAP_SIZE), min(b.y + b.size + 1, MAP_SIZE)
        self.no_deploy[x0:x1, y0:y1] += delta

    # ------------------------------------------------------------- queries

    @property
    def destruction(self) -> float:
        return self.destroyed_scored / max(self.total_scored, 1)

    @property
    def stars(self) -> int:
        s = 0
        if self.destruction >= 0.5:
            s += 1
        if self.town_hall_destroyed:
            s += 1
        if self.destroyed_scored == self.total_scored:
            s += 1
        return s

    @property
    def troops_remaining_to_deploy(self) -> int:
        return sum(self.army_left.values())

    @property
    def done(self) -> bool:
        if self.time >= ATTACK_DURATION - 1e-9:
            return True
        if self.destroyed_scored == self.total_scored:
            return True
        if self.troops_remaining_to_deploy == 0 and not any(t.alive for t in self.troops):
            return True
        return False

    def deploy_mask(self) -> np.ndarray:
        """Bool grid [x, y] of tiles where a troop may be deployed right now."""
        return self.no_deploy == 0

    def can_deploy(self, name: str, x: int, y: int) -> bool:
        return (
            self.army_left.get(name, 0) > 0
            and 0 <= x < MAP_SIZE
            and 0 <= y < MAP_SIZE
            and self.no_deploy[x, y] == 0
        )

    def result(self) -> AttackResult:
        return AttackResult(
            destruction=self.destruction,
            stars=self.stars,
            town_hall_destroyed=self.town_hall_destroyed,
            time_used=self.time,
            troops_deployed=len(self.troops),
            troops_lost=self.troops_lost,
        )

    # ------------------------------------------------------------- actions

    def deploy(self, name: str, x: int, y: int) -> bool:
        """Drop one troop on tile (x, y). Returns False if not allowed."""
        if not self.can_deploy(name, x, y):
            return False
        self.army_left[name] -= 1
        st = stats.troop(name, self.troop_levels.get(name, 1))
        # Small jitter so stacked troops are visually distinct.
        jx, jy = self.rng.uniform(0.3, 0.7, size=2)
        self.troops.append(
            Troop(id=len(self.troops), stats=st, x=x + jx, y=y + jy, hp=st.hp,
                  deployed_at=self.time)
        )
        return True

    def step(self) -> None:
        """Advance the simulation by one tick."""
        if self.done:
            return
        for t in self.troops:
            if t.alive:
                self._update_troop(t)
        for b in self.buildings:
            if b.alive and b.stats.is_defense:
                self._update_defense(b)
        self.time = round(self.time + TICK, 6)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / TICK))):
            if self.done:
                break
            self.step()

    # ----------------------------------------------------------- troops

    def _pick_target(self, t: Troop) -> Building | None:
        pref = t.stats.targets
        pool: list[Building] = []
        if pref == "defenses":
            pool = [b for b in self.buildings if b.alive and b.stats.is_defense]
        elif pref == "walls":
            pool = [b for b in self.buildings if b.alive and b.stats.is_wall]
        if not pool:
            pool = [b for b in self.buildings if b.alive and not b.stats.is_wall]
        if not pool:
            return None
        # ASSUMPTION: "nearest" = straight-line distance to footprint edge.
        return min(pool, key=lambda b: b.dist_to(t.x, t.y))

    def _update_troop(self, t: Troop) -> None:
        if t.target is None or not t.target.alive:
            t.target = self._pick_target(t)
            t.waypoint = None
            if t.target is None:
                return
        if t.blocking_wall is not None and not t.blocking_wall.alive:
            t.blocking_wall = None

        t.cooldown = max(0.0, t.cooldown - TICK)

        victim = None
        if t.blocking_wall is not None:
            victim = t.blocking_wall
        elif t.target.dist_to(t.x, t.y) <= t.stats.range:
            victim = t.target

        if victim is not None:
            t.waypoint = None
            if t.cooldown <= 0:
                self._troop_attack(t, victim)
                t.cooldown = t.stats.attack_speed
            return

        self._move(t)

    def _field(self, b: Building) -> np.ndarray:
        cached = self._fields.get(b.id)
        if cached is not None and cached[0] == self._terrain_version:
            return cached[1]
        dist = pathing.compute_flow_field(self.terrain, b.tiles())
        self._fields[b.id] = (self._terrain_version, dist)
        return dist

    def _move(self, t: Troop) -> None:
        budget = t.stats.speed * TICK
        while budget > 1e-9:
            if t.waypoint is None:
                tx = min(max(int(t.x), 0), MAP_SIZE - 1)
                ty = min(max(int(t.y), 0), MAP_SIZE - 1)
                nxt = pathing.next_tile(self._field(t.target), self.terrain, tx, ty)
                if nxt is None or self.occupant[nxt] == t.target.id:
                    # Adjacent to (or no path to) the target: walk straight at it.
                    cx, cy = t.target.center
                    self._step_toward(t, cx, cy, budget)
                    return
                if self.terrain[nxt] == pathing.WALL:
                    t.blocking_wall = self.buildings[self.occupant[nxt]]
                    return
                t.waypoint = (nxt[0] + 0.5, nxt[1] + 0.5)

            wx, wy = t.waypoint
            d = math.hypot(wx - t.x, wy - t.y)
            if d <= budget:
                t.x, t.y = wx, wy
                budget -= d
                t.waypoint = None
                if t.target.dist_to(t.x, t.y) <= t.stats.range:
                    return
            else:
                self._step_toward(t, wx, wy, budget)
                return

    @staticmethod
    def _step_toward(t: Troop, gx: float, gy: float, dist: float) -> None:
        dx, dy = gx - t.x, gy - t.y
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return
        f = min(dist / d, 1.0)
        t.x += dx * f
        t.y += dy * f

    def _troop_attack(self, t: Troop, victim: Building) -> None:
        dmg = t.stats.damage_per_hit
        if t.stats.splash_radius > 0:
            for b in self.buildings:
                if b.alive and b.dist_to(t.x, t.y) <= t.stats.splash_radius:
                    mult = t.stats.wall_damage_mult if b.stats.is_wall else 1.0
                    self._damage_building(b, dmg * mult)
        else:
            mult = t.stats.wall_damage_mult if victim.stats.is_wall else 1.0
            self._damage_building(victim, dmg * mult)
        if t.stats.suicide:
            t.hp = 0.0
            self.troops_lost += 1

    def _damage_building(self, b: Building, dmg: float) -> None:
        if not b.alive:
            return
        b.hp -= dmg
        if b.hp <= 0:
            b.hp = 0.0
            self._destroy(b)

    def _destroy(self, b: Building) -> None:
        b.target = None
        for tx, ty in b.tiles():
            self.terrain[tx, ty] = pathing.FREE
        self._red_zone(b, -1)
        if b.stats.is_wall:
            # Only wall breaks invalidate paths. A destroyed building also opens
            # space, but the old paths stay valid (just slightly longer), and
            # recomputing on every kill would dominate the runtime.
            self._terrain_version += 1
        else:
            self.destroyed_scored += 1
            if b.stats.category == "town_hall":
                self.town_hall_destroyed = True

    # ----------------------------------------------------------- defenses

    def _update_defense(self, b: Building) -> None:
        st = b.stats
        b.cooldown = max(0.0, b.cooldown - TICK)
        cx, cy = b.center

        def in_range(t: Troop) -> bool:
            d = math.hypot(t.x - cx, t.y - cy)
            return st.min_range <= d <= st.range

        # Defenses stick to their target until it dies or leaves range.
        if b.target is None or not b.target.alive or not in_range(b.target):
            b.target = None
            best_d = math.inf
            for t in self.troops:
                if not t.alive:
                    continue
                d = math.hypot(t.x - cx, t.y - cy)
                if st.min_range <= d <= st.range and d < best_d:
                    best_d, b.target = d, t

        if b.target is not None and b.cooldown <= 0:
            # ASSUMPTION: instant hits. The real game has projectile travel time.
            dmg = st.damage_per_hit
            if st.splash_radius > 0:
                px, py = b.target.x, b.target.y
                for t in self.troops:
                    if t.alive and math.hypot(t.x - px, t.y - py) <= st.splash_radius:
                        self._damage_troop(t, dmg)
            else:
                self._damage_troop(b.target, dmg)
            b.cooldown = st.attack_speed

    def _damage_troop(self, t: Troop, dmg: float) -> None:
        if not t.alive:
            return
        t.hp -= dmg
        if t.hp <= 0:
            t.hp = 0.0
            self.troops_lost += 1
