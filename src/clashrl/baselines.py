"""Non-learning agents. A trained agent is only interesting if it beats these."""

from __future__ import annotations

import numpy as np

from . import stats
from .env import DEPLOY_TYPES, SPELL_TYPES, TROOP_TYPES, ClashAttackEnv
from .world import MAP_SIZE


class RandomAgent:
    """Picks uniformly among valid actions."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, env: ClashAttackEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class FunnelAgent:
    """A simple human-like plan: pick the deploy cell closest to the town hall,
    send the tanks and wall breakers first, wait a bit, then the rest. Spells
    are dropped on the strongest defense still standing. A hero uses his
    ability once he is down to half his hit points."""

    # Tanks go first. Golem and P.E.K.K.A (town hall 8) and the lava hound
    # (town hall 9) are listed so that armies without them deploy exactly as before.
    TANKS = ["golem", "giant", "balloon", "wall_breaker", "pekka", "lava_hound"]

    def __init__(self, pause_seconds: int = 3):
        self.pause = pause_seconds
        self._waits = 0
        self._phase_done = False

    def act(self, env: ClashAttackEnv) -> int:
        w = env.world
        G = env.G
        for name in w.abilities_ready():
            hero = w._heroes[name]
            if hero.hp < 0.5 * hero.stats.hp:
                return 1 + DEPLOY_TYPES.index(name) * G * G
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
                if stats.spell(name).heal > 0:
                    # A healing spell goes on the most hurt troop, once a
                    # quarter of the army is hurt.
                    live = w.live_troops()
                    hurt = [t for t in live if t.hp < t.stats.hp]
                    if not hurt or 4 * len(hurt) < len(live):
                        continue
                    worst = max(hurt, key=lambda t: t.stats.hp - t.hp)
                    cx, cy = worst.x, worst.y
                elif stats.spell(name).damage_mult > 1.0:
                    # A rage spell goes where most of the army is, once it fights.
                    live = [t for t in w.live_troops() if t.stats.dps > 0]
                    if not live or w.destroyed_scored == 0:
                        continue
                    mx = float(np.median([t.x for t in live]))
                    my = float(np.median([t.y for t in live]))
                    near = min(live, key=lambda t: (t.x - mx) ** 2 + (t.y - my) ** 2)
                    cx, cy = near.x, near.y
                elif stats.spell(name).effect == "poison":
                    # A poison goes on the defending units once some are out.
                    out = [d for d in w.defenders if d.alive]
                    if not out:
                        continue
                    mx = float(np.median([d.x for d in out]))
                    my = float(np.median([d.y for d in out]))
                    near = min(out, key=lambda d: (d.x - mx) ** 2 + (d.y - my) ** 2)
                    cx, cy = near.x, near.y
                else:
                    defenses = [b for b in w.buildings if b.alive and b.stats.is_defense and not b.hidden]
                    if not defenses:
                        continue
                    cx, cy = max(defenses, key=lambda b: b.stats.dps).center
                cx = min(max(cx, -ring), MAP_SIZE + ring - 1e-6)
                cy = min(max(cy, -ring), MAP_SIZE + ring - 1e-6)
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


# ------------------------------------------------------------ scripted attacks
#
# Attacks that need no environment and no agent: a fixed list of drops made
# from the layout, the army and a seed alone. They are what the speed benchmark
# (scripts/bench_sim.py) times and what the regression test replays to prove
# that a change to the simulator did not change any result.

SCRIPT_PATTERNS = ("line", "point", "random")


def scripted_deploys(world, army: dict[str, int], pattern: str = "line",
                     seed: int = 0) -> list[tuple[int, str, float, float]]:
    """(tick, unit, x, y) drops for one attack on `world`'s base.

    line    troops one per tick along one edge of the map (the edge is chosen
            by the seed), tanks first; spells on the strongest defense at 10 s
    point   everything on the deployable tile nearest the town hall
    random  random deployable tiles at random times
    """
    from . import stats
    from .world import MAP_SIZE

    if pattern not in SCRIPT_PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}; choose from {SCRIPT_PATTERNS}")
    rng = np.random.default_rng(seed)
    order = FunnelAgent.TANKS + [n for n in stats.troop_names() if n not in FunnelAgent.TANKS]
    troops = [n for n in order for _ in range(army.get(n, 0))]
    spells = [n for n in stats.spell_names() for _ in range(army.get(n, 0))]
    mask = world.deploy_mask()
    free = np.argwhere(mask)
    defenses = [b for b in world.buildings if b.stats.is_defense]
    aim = max(defenses, key=lambda b: (b.stats.dps, -b.id)).center if defenses else (MAP_SIZE / 2,) * 2
    th = next((b for b in world.buildings if b.stats.category == "town_hall"), None)
    tx, ty = th.center if th is not None else (MAP_SIZE / 2, MAP_SIZE / 2)
    out: list[tuple[int, str, float, float]] = []
    if pattern == "random":
        units = troops + spells
        tick = 0
        for i in rng.permutation(len(units)):
            name = units[int(i)]
            if stats.is_spell(name):
                x, y = (float(v) for v in rng.uniform(4.0, MAP_SIZE - 4.0, size=2))
            else:
                x, y = (float(v) + 0.5 for v in free[int(rng.integers(len(free)))])
            out.append((tick, name, x, y))
            tick += int(rng.integers(0, 5))
        return out
    if pattern == "point":
        d = (free[:, 0] + 0.5 - tx) ** 2 + (free[:, 1] + 0.5 - ty) ** 2
        px, py = (float(v) + 0.5 for v in free[int(np.argmin(d))])
        out = [(i, name, px, py) for i, name in enumerate(troops)]
    else:
        side = seed % 4
        n = max(len(troops), 1)
        for i, name in enumerate(troops):
            # Spread over the middle 36 tiles of the edge, in a fixed zigzag.
            along = 4.0 + 36.0 * ((i * 7) % n + 0.5) / n
            x, y = ((0.5, along), (MAP_SIZE - 0.5, along), (along, 0.5), (along, MAP_SIZE - 0.5))[side]
            if not mask[int(x), int(y)]:
                d = (free[:, 0] + 0.5 - x) ** 2 + (free[:, 1] + 0.5 - y) ** 2
                x, y = (float(v) + 0.5 for v in free[int(np.argmin(d))])
            out.append((i, name, x, y))
    out += [(100 + i, name, float(aim[0]), float(aim[1])) for i, name in enumerate(spells)]
    return sorted(out, key=lambda e: e[0])


def scripted_attack(layout, army: dict[str, int], th_level: int, pattern: str = "line",
                    seed: int = 0, on_tick=None):
    """Play one scripted attack to the end and return the world."""
    from . import stats
    from .world import World

    levels = {n: max(1, stats.max_level_at_th("spell" if stats.is_spell(n) else "troop", n, th_level))
              for n in army}
    for n in army:
        if stats.is_hero(n):
            for piece in stats.equipment_names(n):
                levels[piece] = stats.equipment_level_at_th(piece, th_level)
    w = World(layout, dict(army), levels, seed=seed)
    tick = 0
    for at, name, x, y in scripted_deploys(w, army, pattern, seed):
        while tick < at and not w.done:
            w.step()
            tick += 1
            if on_tick is not None:
                on_tick(w)
        w.deploy(name, x, y)
    while not w.done:
        w.step()
        tick += 1
        if on_tick is not None:
            on_tick(w)
    return w


def world_digest(w) -> tuple:
    """Numbers that pin down how an attack went, exactly (floats are not
    rounded): equal digests mean the same attack to the last bit."""
    return (
        w.destroyed_scored, w.stars, w.time, w.troops_lost, len(w.troops),
        float(sum(b.hp for b in w.buildings)),
        float(sum(t.hp for t in w.troops)),
        float(sum(t.x + 2.0 * t.y for t in w.troops)),
    )
