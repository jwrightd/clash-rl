"""Non-learning agents. A trained agent is only interesting if it beats these."""

from __future__ import annotations

import numpy as np

from .env import TROOP_TYPES, ClashAttackEnv


class RandomAgent:
    """Picks uniformly among valid actions."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, env: ClashAttackEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class FunnelAgent:
    """A simple human-like plan: pick the deploy cell closest to the town hall,
    send giants and wall breakers first, wait a bit, then the rest."""

    ORDER = ["giant", "wall_breaker", "barbarian", "archer"]

    def __init__(self, pause_seconds: int = 3):
        self.pause = pause_seconds
        self._waits = 0
        self._phase_done = False

    def act(self, env: ClashAttackEnv) -> int:
        w = env.world
        G = env.G
        th = next(b for b in w.buildings if b.stats.category == "town_hall")
        tx, ty = th.center
        cells = np.flatnonzero(env._cell_mask())
        gx, gy = np.divmod(cells, G)
        d = (gx * env.cell + env.cell / 2 - tx) ** 2 + (gy * env.cell + env.cell / 2 - ty) ** 2
        cell = int(cells[np.argmin(d)])

        tanks_left = w.army_left.get("giant", 0) + w.army_left.get("wall_breaker", 0)
        if tanks_left == 0 and not self._phase_done:
            if self._waits < self.pause:
                self._waits += 1
                return 0
            self._phase_done = True

        for name in self.ORDER:
            if w.army_left.get(name, 0) > 0:
                k = TROOP_TYPES.index(name)
                return 1 + k * G * G + cell
        return 0


def run_episode(env: ClashAttackEnv, agent, seed: int | None = None) -> dict:
    env.reset(seed=seed)
    if hasattr(agent, "_waits"):
        agent._waits, agent._phase_done = 0, False
    total, done = 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(agent.act(env))
        total += r
        done = term or trunc
    return {"reward": total, **info}
