"""Non-learning agents. A trained agent is only interesting if it beats these."""

from __future__ import annotations

import numpy as np

from .env import DEPLOY_TYPES, SPELL_TYPES, TROOP_TYPES, ClashAttackEnv


class RandomAgent:
    """Picks uniformly among valid actions."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, env: ClashAttackEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class FunnelAgent:
    """A simple human-like plan: pick the deploy cell closest to the town hall,
    send the tanks and wall breakers first, wait a bit, then the rest. Spells
    are dropped on the strongest defense still standing."""

    TANKS = ["giant", "balloon", "wall_breaker"]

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
        ring = getattr(env, "ring", 0)   # tiles the deploy grid starts before tile 0
        d = ((gx * env.cell + env.cell / 2 - ring - tx) ** 2
             + (gy * env.cell + env.cell / 2 - ring - ty) ** 2)
        cell = int(cells[np.argmin(d)])

        tanks_left = sum(w.army_left.get(name, 0) for name in self.TANKS)
        if tanks_left == 0 and not self._phase_done:
            if self._waits < self.pause:
                self._waits += 1
                return 0
            self._phase_done = True

        order = self.TANKS + [name for name in TROOP_TYPES if name not in self.TANKS]
        for name in order:
            if w.army_left.get(name, 0) > 0:
                return 1 + DEPLOY_TYPES.index(name) * G * G + cell
        for name in SPELL_TYPES:
            if w.army_left.get(name, 0) > 0:
                defenses = [b for b in w.buildings if b.alive and b.stats.is_defense]
                if not defenses:
                    break
                cx, cy = max(defenses, key=lambda b: b.stats.dps).center
                cell = int((cx + ring) // env.cell) * G + int((cy + ring) // env.cell)
                return 1 + DEPLOY_TYPES.index(name) * G * G + cell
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
