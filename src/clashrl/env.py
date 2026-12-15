"""Gymnasium environment: the RL agent's view of an attack.

Each episode is one attack on a freshly generated base.

Observation (dict):
  grid  float32 [C, 44, 44]   image-like map layers (see GRID_CHANNELS)
  vec   float32 [V]           troops left per type, time left, destruction, stars

Action: Discrete(1 + n_troop_types * G * G)
  0                 wait (sim advances `wait_seconds`)
  1 + k*G*G + cell  deploy one troop of type k into deploy-grid cell `cell`
                    (sim advances one tick, roughly the speed of a human tap)
The map is divided into a G x G deploy grid (default 22 -> 2x2 tile cells) to
keep the action space small. Invalid actions are masked out via
`action_masks()`, which sb3-contrib's MaskablePPO uses automatically.

Reward: change in destruction (0..1 over the episode) plus a bonus per star.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import stats
from .basegen import generate_base
from .world import MAP_SIZE, TICK, Placement, World

GRID_CHANNELS = [
    "wall",
    "town_hall_hp",
    "cannon_hp",
    "archer_tower_hp",
    "mortar_hp",
    "other_hp",
    "deployable",
    "threat",  # summed defense DPS covering each tile (normalized)
    "barbarian",
    "archer",
    "giant",
    "wall_breaker",
]
TROOP_TYPES = ["barbarian", "archer", "giant", "wall_breaker"]

FULL_ARMIES = {
    # Roughly fills the army camp space for each TH level.
    1: {"barbarian": 10, "archer": 10},
    2: {"barbarian": 12, "archer": 12, "giant": 1},
    3: {"barbarian": 20, "archer": 20, "giant": 4, "wall_breaker": 4},
    4: {"barbarian": 20, "archer": 24, "giant": 6, "wall_breaker": 4},
}
# Deliberately under-strength so that *how* you attack matters. With a full
# TH3 army even random deployment 3-stars; with this one random averages ~1 star.
# Only TH3 is tuned so far.
CHALLENGE_ARMIES = {
    1: {"barbarian": 5, "archer": 5},
    2: {"barbarian": 6, "archer": 6, "giant": 1},
    3: {"barbarian": 8, "archer": 8, "giant": 1, "wall_breaker": 2},
    4: {"barbarian": 10, "archer": 12, "giant": 2, "wall_breaker": 2},
}


class ClashAttackEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        th_level: int = 3,
        army: dict[str, int] | None = None,
        troop_level: int | None = None,
        deploy_grid: int = 22,
        wait_seconds: float = 1.0,
        star_bonus: float = 0.25,
        fixed_layout: list[Placement] | None = None,
        base_pool: int | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        assert MAP_SIZE % deploy_grid == 0
        self.th_level = th_level
        self.army = {k: v for k, v in (army or CHALLENGE_ARMIES[th_level]).items() if v > 0}
        lvl = troop_level or th_level
        self.troop_levels = {t: min(lvl, stats.max_level("troop", t)) for t in TROOP_TYPES}
        self.G = deploy_grid
        self.cell = MAP_SIZE // deploy_grid
        self.wait_ticks = int(round(wait_seconds / TICK))
        self.star_bonus = star_bonus
        self.fixed_layout = fixed_layout
        # Train on a finite set of bases: layouts from seeds 0..base_pool-1.
        # (Evaluation uses seeds 10000+, so these never overlap.)
        self.base_pool = base_pool
        self._pool_cache: dict[int, list[Placement]] = {}
        self.render_mode = render_mode
        self._renderer = None
        # Optional fn(world) called after every sim tick (used by the viewer).
        self.on_tick = None

        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, (len(GRID_CHANNELS), MAP_SIZE, MAP_SIZE), np.float32),
            "vec": spaces.Box(0.0, 1.0, (len(TROOP_TYPES) + 3,), np.float32),
        })
        self.action_space = spaces.Discrete(1 + len(TROOP_TYPES) * self.G * self.G)
        self.world: World | None = None

    # ------------------------------------------------------------ gym API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.fixed_layout is not None:
            layout = self.fixed_layout
        elif self.base_pool:
            s = int(self.np_random.integers(self.base_pool))
            if s not in self._pool_cache:
                self._pool_cache[s] = generate_base(self.th_level, np.random.default_rng(s))
            layout = self._pool_cache[s]
        else:
            layout = generate_base(self.th_level, self.np_random)
        self.world = World(layout, self.army, self.troop_levels,
                           seed=int(self.np_random.integers(1 << 31)))
        self._threat = None
        self._prev_destruction = 0.0
        self._prev_stars = 0
        return self._obs(), self._info()

    def step(self, action: int):
        w = self.world
        action = int(action)
        if action == 0:
            self._advance(self.wait_ticks)
        else:
            k, cell = divmod(action - 1, self.G * self.G)
            name = TROOP_TYPES[k]
            tile = self._cell_tile(cell)
            if tile is None or not w.deploy(name, *tile):
                # Masking should prevent this; treat as a wait if it happens.
                self._advance(self.wait_ticks)
            else:
                self._advance(1)

        # Nothing left to decide once the army is fully deployed: play it out.
        if w.troops_remaining_to_deploy == 0:
            self._advance(None)

        reward = (w.destruction - self._prev_destruction) + self.star_bonus * (w.stars - self._prev_stars)
        self._prev_destruction, self._prev_stars = w.destruction, w.stars

        terminated = w.done
        if self.render_mode == "human" and self.on_tick is None:
            self.render()
        return self._obs(), float(reward), terminated, False, self._info()

    def action_masks(self) -> np.ndarray:
        w = self.world
        cells = self._cell_mask()
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True
        for k, name in enumerate(TROOP_TYPES):
            if w.army_left.get(name, 0) > 0:
                start = 1 + k * self.G * self.G
                mask[start:start + self.G * self.G] = cells
        return mask

    def render(self):
        from .render import Renderer
        if self._renderer is None:
            self._renderer = Renderer(headless=self.render_mode != "human",
                                      fps=self.metadata["render_fps"])
        self._renderer.draw(self.world)
        if self.render_mode == "human":
            self._renderer.show()
            return None
        import pygame
        return np.transpose(pygame.surfarray.array3d(self._renderer.screen), (1, 0, 2))

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------ helpers

    def _advance(self, ticks: int | None) -> None:
        """Run the sim for `ticks` ticks, or until the attack ends if None."""
        w = self.world
        n = 0
        while not w.done and (ticks is None or n < ticks):
            w.step()
            n += 1
            if self.on_tick is not None:
                self.on_tick(w)

    def _cell_mask(self) -> np.ndarray:
        """Bool [G*G]: cells containing at least one deployable tile."""
        c = self.cell
        ok = self.world.deploy_mask().reshape(self.G, c, self.G, c).any(axis=(1, 3))
        return ok.reshape(-1)

    def _cell_tile(self, cell: int) -> tuple[int, int] | None:
        """A deployable tile inside a deploy cell (closest to the cell center)."""
        gx, gy = divmod(cell, self.G)
        c = self.cell
        mask = self.world.deploy_mask()
        best, best_d = None, np.inf
        for i in range(c):
            for j in range(c):
                x, y = gx * c + i, gy * c + j
                if mask[x, y]:
                    d = (i - (c - 1) / 2) ** 2 + (j - (c - 1) / 2) ** 2
                    if d < best_d:
                        best, best_d = (x, y), d
        return best

    def _threat_map(self) -> np.ndarray:
        # Cached per number of live defenses (it only changes when one dies).
        alive = tuple(b.id for b in self.world.buildings if b.alive and b.stats.is_defense)
        if self._threat is not None and self._threat[0] == alive:
            return self._threat[1]
        xs = np.arange(MAP_SIZE) + 0.5
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        threat = np.zeros((MAP_SIZE, MAP_SIZE), np.float32)
        for b in self.world.buildings:
            if b.alive and b.stats.is_defense:
                cx, cy = b.center
                d = np.hypot(gx - cx, gy - cy)
                threat += ((d >= b.stats.min_range) & (d <= b.stats.range)) * b.stats.dps
        threat = np.clip(threat / 60.0, 0.0, 1.0)
        self._threat = (alive, threat)
        return threat

    def _obs(self) -> dict:
        w = self.world
        grid = np.zeros((len(GRID_CHANNELS), MAP_SIZE, MAP_SIZE), np.float32)
        ch = {name: i for i, name in enumerate(GRID_CHANNELS)}
        for b in w.buildings:
            if not b.alive:
                continue
            s = b.size
            name = b.stats.name
            if b.stats.is_wall:
                layer = "wall"
            elif name == "town_hall":
                layer = "town_hall_hp"
            elif name in ("cannon", "archer_tower", "mortar"):
                layer = f"{name}_hp"
            else:
                layer = "other_hp"
            grid[ch[layer], b.x:b.x + s, b.y:b.y + s] = b.hp / b.stats.hp
        grid[ch["deployable"]] = w.deploy_mask()
        grid[ch["threat"]] = self._threat_map()
        for t in w.troops:
            if t.alive and t.stats.name in ch:
                x = min(int(t.x), MAP_SIZE - 1)
                y = min(int(t.y), MAP_SIZE - 1)
                grid[ch[t.stats.name], x, y] += 0.2
        np.clip(grid, 0.0, 1.0, out=grid)

        vec = np.zeros(len(TROOP_TYPES) + 3, np.float32)
        for k, name in enumerate(TROOP_TYPES):
            total = w.army_total.get(name, 0)
            vec[k] = w.army_left.get(name, 0) / total if total else 0.0
        vec[-3] = 1.0 - w.time / 180.0
        vec[-2] = w.destruction
        vec[-1] = w.stars / 3.0
        return {"grid": grid, "vec": vec}

    def _info(self) -> dict:
        w = self.world
        return {"destruction": w.destruction, "stars": w.stars, "time": w.time,
                "th_destroyed": w.town_hall_destroyed}
