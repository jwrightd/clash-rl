"""Solve one base: find an attack that 3-stars it and write it down as a plan.

The deliverable is a *plan*, not a policy: a list of "drop this troop (or
spell) at this point at this time". On a fixed base the simulator is
deterministic given the deploys and the sim seed (the seed drives the random
parts of the rules: what a wall costs a path, how long a troop pauses between
targets). So any 3-star attack seen at any point, whether in a PPO rollout or
in a search, is already a complete answer. Every method here records the
deploys of each attack it tries and keeps the best.

A real attack never replays exactly, and the defender's traps are hidden. So
after a 3-star is found the plan is tuned to hold up under several sim seeds
(and, on request, several random trap placements), and the final plan is
checked on seeds it was never tuned on.

Two ways to look for a plan:

search  No neural net. An evolutionary search over small sets of unit
        groups ("8 archers along this line, starting at 4.0 s"), seeded with
        openers a person would try and scored by running the simulator
        directly, in parallel.
ppo     A per-base MaskablePPO agent (optionally warm-started from a general
        model). Training stops at the first 3-star episode.

Plan format (see PLAN.md):

    {"army": {"giant": 4, "archer": 20}, "troop_level": 3, "sim_seed": 0,
     "deploys": [{"t": 0.0, "troop": "giant", "x": 5.5, "y": 21.5}, ...],
     "result": {"destruction": 1.0, "stars": 3, "time_used": 141.2}}

A deploy's x, y is a point on the map in tiles; a whole number names a tile
and means its center. A spell is a deploy like any other, with the spell's
name as "troop". "troop_level" is either one number for the whole army
(clipped to what each unit has) or a dict of unit name -> level; the solver
writes the dict when it used the env's default levels, which differ per unit.
`solve` adds one extra key, "solver", with how the plan was found.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import env as env_mod
from . import stats
from .env import ClashAttackEnv
from .world import ATTACK_DURATION, MAP_SIZE, RING, TICK, AttackResult, Placement, World

# ------------------------------------------------------------------ plans


def _tick(t: float) -> int:
    return int(round(t / TICK))


def _seconds(tick: int) -> float:
    return round(tick * TICK, 6)


def result_dict(r: AttackResult) -> dict:
    return {"destruction": float(r.destruction), "stars": int(r.stars),
            "time_used": float(r.time_used)}


Levels = int | dict[str, int]   # one level for every unit, or one per unit


def make_plan(army: dict[str, int], troop_level: Levels, sim_seed: int,
              deploys: Iterable[dict], result: AttackResult | dict | None = None) -> dict:
    """Build a plan dict in the shared format, with plain JSON types."""
    if isinstance(result, AttackResult):
        result = result_dict(result)
    if isinstance(troop_level, dict):
        troop_level = {str(k): int(v) for k, v in troop_level.items()}
    else:
        troop_level = int(troop_level)
    return {
        "army": {str(k): int(v) for k, v in army.items()},
        "troop_level": troop_level,
        "sim_seed": int(sim_seed),
        "deploys": [{"t": _seconds(_tick(d["t"])), "troop": str(d["troop"]),
                     "x": _coord(d["x"]), "y": _coord(d["y"])} for d in deploys],
        "result": result,
    }


def save_plan(plan: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(plan, indent=1))


def load_plan(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _on_a_line(tiles: list[tuple[int, int]]) -> bool:
    """True if the tiles are evenly spread along the segment first -> last."""
    (x0, y0), (x1, y1) = tiles[0], tiles[-1]
    n = len(tiles) - 1
    return all(abs(x - (x0 + (x1 - x0) * i / n)) <= 1 and abs(y - (y0 + (y1 - y0) * i / n)) <= 1
               for i, (x, y) in enumerate(tiles))


def describe_plan(plan: dict) -> list[str]:
    """The deploy list as lines a person can follow. Consecutive drops of the
    same troop are merged: "5x giant at (5, 21)", or "along the line (a, b)
    to (c, d)" when they are spread evenly between two tiles."""
    lines = []
    deploys = plan["deploys"]
    i = 0
    while i < len(deploys):
        j = i
        while (j + 1 < len(deploys) and deploys[j + 1]["troop"] == deploys[i]["troop"]
               and _tick(deploys[j + 1]["t"]) - _tick(deploys[j]["t"]) <= 10):
            j += 1
        run = deploys[i:j + 1]
        first, last = run[0], run[-1]
        tiles = [(d["x"], d["y"]) for d in run]
        when = f"{first['t']:6.1f}s"
        if len(run) > 1 and last["t"] > first["t"]:
            when += f" to {last['t']:.1f}s"
        if len(set(tiles)) == 1:
            where = f"at ({first['x']}, {first['y']})"
        elif _on_a_line(tiles):
            where = f"along the line ({first['x']}, {first['y']}) to ({last['x']}, {last['y']})"
        else:
            where = "at " + ", ".join(f"({x}, {y})" for x, y in tiles)
        lines.append(f"{when}  {len(run)}x {first['troop']} {where}")
        i = j + 1
    return lines


# ------------------------------------------------------------- replaying


def th_level_of(layout: list[Placement]) -> int | None:
    """Town hall level of a layout (None if it does not have exactly one)."""
    from .layouts import infer_th
    try:
        return int(infer_th(layout))
    except ValueError:
        return None


def unit_levels(army: dict[str, int], troop_level: Levels) -> dict[str, int]:
    """The level of each unit in the army: a dict is taken as written, a
    single number applies to everything, clipped per unit (as the env does)."""
    out = {}
    for name in army:
        top = stats.max_level("spell" if stats.is_spell(name) else "troop", name)
        level = troop_level.get(name, 1) if isinstance(troop_level, dict) else troop_level
        out[name] = max(1, min(int(level), top))
    return out


def default_levels(th_level: int, army: dict[str, int]) -> dict[str, int]:
    """The levels the env gives this army at a town hall when none are asked for."""
    levels = ClashAttackEnv(th_level=th_level, army=dict(army)).troop_levels
    return {name: int(levels.get(name, 1)) for name in army}


def new_world(layout: list[Placement], army: dict[str, int], troop_level: Levels,
              sim_seed: int) -> World:
    army = {k: v for k, v in army.items() if v > 0}
    return World(layout, army, unit_levels(army, troop_level), seed=sim_seed)


def _run_deploys(w: World, deploys: Iterable[tuple[int, str, int, int]],
                 strict: bool = False) -> World:
    """Drive a fresh world through (tick, troop, x, y) deploys, then play out."""
    for n, (tick, troop, x, y) in enumerate(deploys):
        while _tick(w.time) < tick and not w.done:
            w.step()
        if w.done:
            break  # the attack ended before this deploy; the rest never happen
        if not w.deploy(troop, x, y) and strict:
            raise ValueError(f"deploy #{n} ({troop} on tile ({x}, {y}) at "
                             f"{_seconds(tick)}s) is not allowed")
    while not w.done:
        w.step()
    return w


def _coord(v):
    """A deploy coordinate as the sim reads it: a whole number names a tile
    (its center), a float is the exact point."""
    return int(v) if isinstance(v, (int, np.integer)) else float(v)


def _plan_events(plan: dict) -> list[tuple[int, str, float, float]]:
    events = [(_tick(d["t"]), d["troop"], _coord(d["x"]), _coord(d["y"])) for d in plan["deploys"]]
    # Stable: deploys on the same tick keep the order they were written in.
    return sorted(events, key=lambda e: e[0])


def replay_plan(layout: list[Placement], plan: dict, sim_seed: int | None = None,
                strict: bool = True) -> AttackResult:
    """Run a plan in the simulator: no env, no model, just `World`.

    Deploys happen at the plan's times with the plan's sim seed (or `sim_seed`
    to try the same deploys under a different one). With `strict`, a deploy
    the sim refuses (red zone, unit not in the army) raises ValueError.
    """
    seed = plan["sim_seed"] if sim_seed is None else sim_seed
    w = new_world(layout, plan["army"], plan["troop_level"], seed)
    return _run_deploys(w, _plan_events(plan), strict=strict).result()


class PlanAgent:
    """Plays a plan back inside an env from `plan_env`, for `record_episode`.

    The env's own deploy actions cannot place a troop on an arbitrary tile at
    an arbitrary tick, so this agent drops the troops on `env.world` itself
    and then tells the env to wait (one tick per step in a `plan_env`).
    """

    def __init__(self, plan: dict):
        self.events = _plan_events(plan)
        self._next = 0

    def act(self, env: ClashAttackEnv) -> int:
        w = env.world
        now = _tick(w.time)
        if now == 0 and not w.troops:
            self._next = 0  # a fresh episode
        while self._next < len(self.events) and self.events[self._next][0] <= now:
            _, troop, x, y = self.events[self._next]
            w.deploy(troop, x, y)
            self._next += 1
        return 0  # wait


class PlanRecordingEnv(ClashAttackEnv):
    """`ClashAttackEnv` that knows its sim seed and writes down every deploy.

    When an episode ends, `info["plan"]` holds that episode as a plan, so the
    plan survives the trip back from a subprocess env. Spells are deploys too.
    `sim_seed=None` draws a new sim seed every episode; a number pins it.
    """

    def __init__(self, *args, sim_seed: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_sim_seed = sim_seed
        self.sim_seed: int | None = None
        self.deploys: list[dict] = []

    def _world_seed(self) -> int:
        self.sim_seed = (super()._world_seed() if self._pinned_sim_seed is None
                         else int(self._pinned_sim_seed))
        return self.sim_seed

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        out = super().reset(seed=seed, options=options)
        w = self.world
        self.deploys = deploys = []
        inner = w.deploy

        def deploy(name: str, x: float, y: float) -> bool:
            ok = inner(name, x, y)
            if ok:
                deploys.append({"t": _seconds(_tick(w.time)), "troop": name,
                                "x": _coord(x), "y": _coord(y)})
            return ok

        w.deploy = deploy
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            info = dict(info)
            info["plan"] = self.plan()
        return obs, reward, terminated, truncated, info

    def plan(self) -> dict:
        """The current episode so far, as a plan."""
        levels = {name: self.troop_levels.get(name, 1) for name in self.army}
        return make_plan(self.army, levels, self.sim_seed, self.deploys, self.world.result())


def _make_env(layout: list[Placement], army: dict[str, int], troop_level: Levels,
              sim_seed: int | None = None, **kwargs) -> PlanRecordingEnv:
    army = {k: v for k, v in army.items() if v > 0}
    e = PlanRecordingEnv(th_level=th_level_of(layout) or 1, army=army, troop_level=1,
                         fixed_layout=layout, sim_seed=sim_seed, **kwargs)
    # The same levels `new_world` uses, so env episodes and replays agree.
    e.troop_levels = {**e.troop_levels, **unit_levels(army, troop_level)}
    return e


def plan_env(layout: list[Placement], plan: dict) -> PlanRecordingEnv:
    """An env set up to play `plan` back with a `PlanAgent`: the plan's army,
    levels and sim seed, and one sim tick per wait action."""
    return _make_env(layout, plan["army"], plan["troop_level"], sim_seed=plan["sim_seed"],
                     wait_seconds=TICK)


def record_plan(layout: list[Placement], plan: dict, label: str = "plan") -> dict:
    """Play a plan through the env and return a replay dict for the viewer."""
    from .replay import record_episode
    return record_episode(plan_env(layout, plan), PlanAgent(plan), 0, label)


# ------------------------------------------------------------ hidden traps
#
# An attacker never sees the defender's traps, so a plan that was tuned on
# the traps of a layout file knows something a player could not. The solver
# can instead score a plan on bases whose traps were placed at random.


def strip_traps(layout: list[Placement]) -> list[Placement]:
    """The layout without its traps."""
    return [p for p in layout if not stats.building(p.name, p.level).is_trap]


def trap_caps(th_level: int) -> dict[str, tuple[int, int]]:
    """Trap name -> (how many, at what level) a town hall may own, for the
    traps the simulator models."""
    from .layouts import building_caps, max_building_level
    try:
        caps = building_caps(th_level)
    except ValueError:
        return {}
    out = {}
    for name in stats.trap_names():
        n = int(caps.get(name, 0))
        if n > 0:
            top = max_building_level(name, th_level) or 1
            out[name] = (n, max(1, min(int(top), stats.max_level("building", name))))
    return out


def _trap_weights(base: list[Placement]) -> np.ndarray:
    """How likely a defender is to hide a trap on each tile of a base without
    traps: 0 where something stands or nothing is near, more next to
    buildings, in the lanes troops are squeezed through, and close to the
    defenses and the town hall."""
    n = MAP_SIZE
    taken = np.zeros((n, n), dtype=bool)   # buildings and walls
    solid = np.zeros((n, n), dtype=bool)   # buildings only
    hot = np.zeros((n, n), dtype=bool)     # within three tiles of a defense or the town hall
    for p in base:
        st = stats.building(p.name, p.level)
        x1, y1 = p.x + st.size, p.y + st.size
        taken[p.x:x1, p.y:y1] = True
        if not st.is_wall:
            solid[p.x:x1, p.y:y1] = True
        if st.is_defense or st.category == "town_hall":
            hot[max(p.x - 3, 0):x1 + 3, max(p.y - 3, 0):y1 + 3] = True
    weight = 1.0 * _grow(solid, 1) + 0.5 * _grow(solid, 2) + 0.5 * _grow(taken, 1)
    # A lane: something solid on two opposite sides of the tile.
    lane = np.zeros((n, n), dtype=bool)
    lane[1:-1, :] |= taken[:-2, :] & taken[2:, :]
    lane[:, 1:-1] |= taken[:, :-2] & taken[:, 2:]
    weight = weight * (1.0 + 2.0 * lane) * (1.0 + 2.0 * hot)
    weight[taken] = 0.0
    if not weight.any():
        weight = (~taken).astype(float)
    return weight


def sample_traps(layout: list[Placement], seed: int, th_level: int | None = None) -> list[Placement]:
    """The layout with its own traps replaced by a random plausible set.

    Every trap the town hall level allows is placed (a defender has no reason
    to leave one out), at its highest level, where a defender would hide it
    (`_trap_weights`), no two side by side. The same seed gives the same
    placement.
    """
    base = strip_traps(layout)
    th = th_level if th_level is not None else th_level_of(base)
    caps = trap_caps(th) if th is not None else {}
    if not caps:
        return base
    weight = _trap_weights(base)
    rng = np.random.default_rng([int(seed), 7919])
    out = list(base)
    # Larger traps first, while there is still room for them.
    order = sorted(caps.items(), key=lambda kv: (-stats.building(kv[0]).size, kv[0]))
    for name, (count, level) in order:
        size = stats.building(name).size
        for _ in range(count):
            w = _footprint_weights(weight, size)
            total = w.sum()
            if total <= 0:
                break
            i = int(rng.choice(w.size, p=w.ravel() / total))
            x, y = divmod(i, MAP_SIZE)
            out.append(Placement(name, x, y, level))
            weight[max(x - 1, 0):x + size + 1, max(y - 1, 0):y + size + 1] = 0.0
    return out


def _footprint_weights(weight: np.ndarray, size: int) -> np.ndarray:
    """Weight of each top-left tile for a size x size trap: the mean over its
    footprint, or 0 where any tile of the footprint is taken or off the map."""
    if size == 1:
        return weight
    n = weight.shape[0] - size + 1
    free = np.ones((n, n), dtype=bool)
    total = np.zeros((n, n))
    for dx in range(size):
        for dy in range(size):
            part = weight[dx:dx + n, dy:dy + n]
            free &= part > 0
            total += part
    out = np.zeros_like(weight, dtype=float)
    out[:n, :n] = np.where(free, total / (size * size), 0.0)
    return out


# A scenario is one world a plan is tried in: (traps, sim seed). `traps` is
# None for the traps written in the layout, or the seed of a random placement
# (`sample_traps`).
Scenario = tuple[int | None, int]


# ------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Outcome:
    """What one simulated attack achieved."""
    stars: int
    destruction: float
    time_used: float
    damage: float  # mean fraction of hit points removed from scored buildings
    army_left: float = 0.0   # share of the troops' housing space alive at the end
    standing: tuple = ()     # centers of (some of) the buildings still standing
    cut: bool = False        # stopped early: it could no longer reach 3 stars

    @property
    def score(self) -> float:
        """Higher is better. Stars dominate, then destruction, then partial
        damage (a smooth signal between kills); 3-star attacks are ranked by
        their margin: how early they finish and how much of the army lives."""
        s = 10.0 * self.stars + 5.0 * self.destruction + self.damage
        if self.stars == 3:
            s += 1.0 - self.time_used / ATTACK_DURATION + 0.5 * self.army_left
        return s


def _outcome(w: World, cut: bool = False) -> Outcome:
    scored = [b for b in w.buildings if not b.stats.is_wall]
    damage = sum(1.0 - b.hp / b.stats.hp for b in scored) / max(len(scored), 1)
    housing = alive = 0
    for t in w.troops:
        housing += t.stats.housing
        if t.hp > 0:
            alive += t.stats.housing
    standing = tuple((round(b.x + b.stats.size / 2, 1), round(b.y + b.stats.size / 2, 1))
                     for b in scored if b.hp > 0)[:12]
    return Outcome(int(w.stars), float(w.destruction), float(w.time), float(damage),
                   alive / housing if housing else 0.0, standing, cut)


# How often a search rollout checks whether 3 stars are still possible.
_GIVE_UP_FROM, _GIVE_UP_EVERY = 100, 25   # ticks


def _potential(army: dict[str, int], troop_level: Levels) -> dict[str, tuple[float, float]]:
    """Unit name -> (damage per second, one-off damage): generous upper
    bounds on what one unit can still take off the base's hit points."""
    out = {}
    for name, level in unit_levels(army, troop_level).items():
        if stats.is_spell(name):
            sp = stats.spell(name, level)
            out[name] = (0.0, 8.0 * max(sp.damage, 0.0))   # a bolt may hit several buildings
            continue
        st = stats.troop(name, level)
        area = 1.0 if st.splash_radius <= 0 else (2.0 if st.splash_radius < 1.0 else 4.0)
        mult = area * max(st.favorite_damage_mult if st.targets != "walls" else 1.0, 1.0)
        once = 4.0 * st.death_damage + st.damage_per_hit * mult
        out[name] = (0.0 if st.suicide else st.dps * mult, once)
    return out


def _hopeless(w: World, scored: list, potential: dict[str, tuple[float, float]]) -> bool:
    """True when the hit points left on the base are more than the army,
    hitting without pause for the rest of the attack, could remove."""
    left = ATTACK_DURATION - w.time
    can = 0.0
    for name, n in w.army_left.items():
        if n > 0:
            rate, once = potential[name]
            can += n * (rate * left + once)
    for t in w.troops:
        if t.hp > 0:
            rate, once = potential[t.stats.name]
            can += rate * left + once
    need = 0.0
    for b in scored:
        if b.hp > 0:
            need += b.hp
            if need > can:
                return True
    return False


def _play(w: World, events: Iterable[tuple], potential: dict | None = None) -> bool:
    """`_run_deploys` for the search: the same attack, but with `potential`
    it stops as soon as 3 stars are out of reach. Returns True if it stopped."""
    step = w.step
    tick = _tick(w.time)
    check = _GIVE_UP_FROM if potential is not None else 1 << 30
    scored = [b for b in w.buildings if not b.stats.is_wall]
    for when, troop, x, y in events:
        while tick < when and not w.done:
            step()
            tick += 1
            if tick >= check:
                if _hopeless(w, scored, potential):
                    return True
                check = tick + _GIVE_UP_EVERY
        if w.done:
            break
        w.deploy(troop, x, y)
    while not w.done:
        step()
        tick += 1
        if tick >= check:
            if _hopeless(w, scored, potential):
                return True
            check = tick + _GIVE_UP_EVERY
    return False


class _Sim:
    """One base and one army, ready to run plans on in this process."""

    def __init__(self, layout: list[Placement], army: dict[str, int], troop_level: Levels):
        self.layout = layout
        self.army = {k: v for k, v in army.items() if v > 0}
        self.troop_level = troop_level
        self.potential = _potential(self.army, troop_level)
        self._layouts: dict[int | None, list[Placement]] = {None: layout}

    def layout_for(self, traps: int | None) -> list[Placement]:
        if traps not in self._layouts:
            self._layouts[traps] = sample_traps(self.layout, traps)
        return self._layouts[traps]

    def world(self, scenario: Scenario) -> World:
        traps, sim_seed = scenario
        return new_world(self.layout_for(traps), self.army, self.troop_level, sim_seed)

    def run(self, task: tuple) -> list[Outcome]:
        """One plan (as deploy events) in each of the given scenarios."""
        events, scenarios, give_up = task
        out = []
        for sc in scenarios:
            w = self.world(sc)
            out.append(_outcome(w, _play(w, events, self.potential if give_up else None)))
        return out


# The pool worker's own `_Sim`.
_SIM: _Sim | None = None


def _init_worker(layout, army, troop_level) -> None:
    global _SIM
    _SIM = _Sim(layout, army, troop_level)


def _eval_task(task: tuple) -> list[Outcome]:
    return _SIM.run(task)


class _Evaluator:
    """Runs plans in the simulator, in a process pool when workers > 1.

    One evaluator serves a whole `solve`: starting the worker processes
    costs about as much as a few hundred attacks.
    """

    def __init__(self, layout, army, troop_level, workers: int):
        self.sim = _Sim(layout, army, troop_level)
        self.workers = max(int(workers), 1)
        self.pool = None
        if self.workers > 1:
            self.pool = mp.get_context("spawn").Pool(
                self.workers, _init_worker, (layout, self.sim.army, troop_level))

    def map(self, tasks: list) -> Iterable[list[Outcome]]:
        """Results in task order, lazily (so the caller can stop early)."""
        if self.pool is None or len(tasks) == 1:
            return (self.sim.run(t) for t in tasks)
        return self.pool.imap(_eval_task, tasks)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def robustness(layout: list[Placement], plan: dict, n_seeds: int = 20,
               workers: int = 1, first_seed: int = 1000, random_traps: bool = False,
               evaluator: _Evaluator | None = None) -> dict:
    """Replay the plan's deploys under `n_seeds` other sim seeds.

    The sim seed drives the random parts of the rules (what a wall costs a
    path, how long a troop pauses between targets), which is enough to change
    targets and timing: a plan can 3-star under one seed and fall short under
    another. With `random_traps` every run also gets its own random trap
    placement (`sample_traps`) instead of the traps in the layout.
    """
    seeds = range(first_seed, first_seed + n_seeds)
    scenarios = [(s if random_traps else None, s) for s in seeds]
    events = tuple(_plan_events(plan))
    ev = evaluator or _Evaluator(layout, plan["army"], plan["troop_level"], min(workers, n_seeds))
    try:
        outs = [o[0] for o in ev.map([(events, (sc,), False) for sc in scenarios])]
    finally:
        if evaluator is None:
            ev.close()
    return {
        "seeds": n_seeds,
        "traps": "random" if random_traps else "layout",
        "three_star_rate": sum(o.stars == 3 for o in outs) / n_seeds,
        "mean_stars": sum(o.stars for o in outs) / n_seeds,
        "mean_destruction": sum(o.destruction for o in outs) / n_seeds,
        "min_destruction": min(o.destruction for o in outs),
    }


# -------------------------------------------------------------- search


@dataclass(frozen=True)
class Group:
    """`n` troops of one type dropped along the line a -> b (a point if a == b),
    one every `gap` ticks starting at `tick`. Coordinates are points on the
    map, in tiles. A `pinned` group is dropped exactly where it says (a plan
    that came from elsewhere); the others are moved to the nearest spot at
    the edge of the base where the unit may be dropped."""
    troop: str
    n: int
    ax: float
    ay: float
    bx: float
    by: float
    tick: int
    gap: int = 1
    pinned: bool = False


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    """The mask with every True spread to the tiles within `r` (a square)."""
    n = mask.shape[0]
    out = np.zeros_like(mask)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            src = mask[max(-dx, 0):n - max(dx, 0), max(-dy, 0):n - max(dy, 0)]
            out[max(dx, 0):n - max(-dx, 0), max(dy, 0):n - max(-dy, 0)] |= src
    return out


class _Zone:
    """Where one kind of unit is dropped. `ok` is the sim's deploy mask over
    the whole level (the map and the ring around it)."""

    def __init__(self, ok: np.ndarray, spots: np.ndarray, ring: int):
        self.free = bool(ok.all())
        if self.free:
            # Goes anywhere (a spell): start on buildings.
            self.start = spots
            self.band = ok
            self.nearest = None
            return
        # The band of allowed tiles within `ring` of the red zone: further
        # out only adds walking. Every drop is moved into it.
        band = ok & _grow(~ok, ring)
        self.band = band if band.any() else ok
        tiles = np.argwhere(self.band)
        self.start = tiles - RING + 0.5   # tile centers, in map coordinates
        size = ok.shape[0]
        xs, ys = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        d = (xs[..., None] - tiles[:, 0]) ** 2 + (ys[..., None] - tiles[:, 1]) ** 2
        self.nearest = tiles[d.argmin(-1)]  # [size, size, 2]


class _Tiles:
    """Where the search may drop each unit.

    Any point that is allowed at the start of the attack can be used (it
    stays allowed: the red zone only shrinks). The sim says which tiles those
    are per unit, so spells, which go anywhere, need no special case. Drops
    are exact points, a tenth of a tile apart at the finest.
    """

    def __init__(self, world: World, names: Iterable[str], ring: int = 2):
        scored = [b for b in world.buildings if not b.stats.is_wall]
        centers = [(b.x + b.stats.size / 2, b.y + b.stats.size / 2) for b in scored]
        self.buildings = np.array(centers, dtype=float).reshape(-1, 2)
        if len(centers):
            self.center = (float(self.buildings[:, 0].mean()), float(self.buildings[:, 1].mean()))
        else:
            self.center = (MAP_SIZE / 2, MAP_SIZE / 2)
        # Spells start on buildings, defenses twice as often.
        picks = centers + 2 * [c for c, b in zip(centers, scored) if b.stats.is_defense]
        spots = np.array(picks or [self.center], dtype=float)
        zones: dict[bytes, _Zone] = {}
        self.zone: dict[str, _Zone] = {}
        for name in names:
            ok = np.asarray(world.deploy_mask(name, ring=True), dtype=bool)
            if not ok.any():
                raise ValueError("this layout leaves no tile to deploy on")
            key = ok.tobytes()
            if key not in zones:
                zones[key] = _Zone(ok, spots, ring)
            self.zone[name] = zones[key]

    def place(self, name: str, x: float, y: float) -> tuple[float, float]:
        """The point nearest (x, y) where `name` is dropped."""
        zone = self.zone[name]
        lo, hi = -RING + 0.1, MAP_SIZE + RING - 0.1
        x = round(min(max(float(x), lo), hi), 1)
        y = round(min(max(float(y), lo), hi), 1)
        if zone.free:
            return x, y
        i, j = int(math.floor(x)) + RING, int(math.floor(y)) + RING
        if not zone.band[i, j]:
            ti, tj = zone.nearest[i, j]
            ti, tj = int(ti) - RING, int(tj) - RING
            x = round(min(max(x, ti + 0.1), ti + 0.9), 1)
            y = round(min(max(y, tj + 0.1), tj + 0.9), 1)
        return x, y

    def random(self, name: str, rng: np.random.Generator) -> tuple[float, float]:
        start = self.zone[name].start
        t = start[rng.integers(len(start))]
        return float(t[0]), float(t[1])

    def entry(self, name: str, theta: float) -> tuple[float, float]:
        """Where `name` is dropped to come at the base from direction `theta`
        (an angle around the middle of the base)."""
        cx, cy = self.center
        far = 2.0 * MAP_SIZE
        return self.place(name, cx + far * math.cos(theta), cy + far * math.sin(theta))

    def rotate(self, x: float, y: float, angle: float) -> tuple[float, float]:
        """(x, y) turned by `angle` around the middle of the base."""
        cx, cy = self.center
        c, s = math.cos(angle), math.sin(angle)
        dx, dy = x - cx, y - cy
        return cx + c * dx - s * dy, cy + s * dx + c * dy


def _decode(groups: list[Group], tiles: _Tiles) -> tuple[tuple[int, str, float, float], ...]:
    """Groups -> (tick, troop, x, y) deploys, at most one per tick (the pace
    of the env, and about what a person can tap).

    When two groups want the same tick, the one that started first goes on
    and the other waits, so a group is dropped in one go where it can be.
    """
    order = sorted(range(len(groups)), key=lambda gi: (groups[gi].tick, gi))
    sent = {gi: 0 for gi in order}
    left = sum(g.n for g in groups)
    if not left:
        return ()
    start = now = groups[order[0]].tick
    out = []
    while left:
        for gi in order:
            g = groups[gi]
            i = sent[gi]
            if i < g.n and g.tick + i * g.gap <= now:
                if (g.ax, g.ay) == (g.bx, g.by):
                    x, y = g.ax, g.ay
                else:
                    f = i / (g.n - 1) if g.n > 1 else 0.0
                    x, y = g.ax + f * (g.bx - g.ax), g.ay + f * (g.by - g.ay)
                if not g.pinned:
                    x, y = tiles.place(g.troop, x, y)
                out.append((now - start, g.troop, x, y))
                sent[gi] += 1
                left -= 1
                now += 1
                break
        else:
            # Nobody is due yet: skip ahead to the next drop.
            now = min(groups[gi].tick + sent[gi] * groups[gi].gap
                      for gi in order if sent[gi] < groups[gi].n)
    return tuple(out)


def _random_groups(army: dict[str, int], tiles: _Tiles, rng: np.random.Generator) -> list[Group]:
    """A random but plausible attack: a few entry points, each unit type
    split over one or two of them, groups sent one after another."""
    n_anchors = int(rng.choice([1, 1, 2, 2, 3, 4]))
    # Units that share a deploy zone share the entry points.
    anchors: dict[int, list[tuple[float, float]]] = {}
    groups = []
    for troop in rng.permutation(list(army)):
        troop = str(troop)
        zone = tiles.zone[troop]
        if id(zone) not in anchors:
            anchors[id(zone)] = [tiles.random(troop, rng) for _ in range(n_anchors)]
        n = army[troop]
        parts = [n]
        if n > 1 and n_anchors > 1 and rng.random() < 0.5:
            k = int(rng.integers(1, n))
            parts = [k, n - k]
        for part in parts:
            ax, ay = anchors[id(zone)][rng.integers(n_anchors)]
            bx, by = ax, ay
            if part > 1 and not zone.free and rng.random() < 0.5:
                bx, by = tiles.place(troop, ax + rng.normal(0, 4), ay + rng.normal(0, 4))
            groups.append(Group(troop, int(part), ax, ay, bx, by, 0, 1))
    order = rng.permutation(len(groups))
    tick, out = 0, []
    for i in order:
        g = groups[i]
        out.append(replace(g, tick=tick))
        pause = rng.choice([0, 0, 10, 30, 60, 120])
        tick += g.n * g.gap + int(pause * rng.random())
    return out


# ------------------------------------------------- openers a person would try


def _roles(army: dict[str, int], troop_level: Levels) -> dict[str, str]:
    """What each unit is for, read off its stats: spell, air, breaker (goes
    for walls), tank (goes for defenses), ranged or melee."""
    out = {}
    for name, level in unit_levels(army, troop_level).items():
        if stats.is_spell(name):
            out[name] = "spell"
            continue
        st = stats.troop(name, level)
        if st.flying:
            out[name] = "air"
        elif st.targets == "walls":
            out[name] = "breaker"
        elif st.targets == "defenses":
            out[name] = "tank"
        else:
            out[name] = "ranged" if st.range >= 2.0 else "melee"
    return out


def _spell_spots(world: World, army: dict[str, int], troop_level: Levels,
                 roles: dict[str, str]) -> dict[str, list[tuple[float, float]]]:
    """For each spell, the best few places to open with: defenses it can
    damage, the dangerous ones first (splash, and anti-air if the army
    flies), and before all others one that the army's spells can destroy."""
    flies = any(r == "air" for r in roles.values())
    levels = unit_levels(army, troop_level)
    out = {}
    for name, role in roles.items():
        if role != "spell":
            continue
        sp = stats.spell(name, levels[name])
        ranked = []
        for b in world.buildings:
            st = b.stats
            if not st.is_defense or (sp.damage > 0 and st.lightning_immune):
                continue
            value = st.dps * (2.0 if st.splash_radius > 0 else 1.0)
            if flies and st.hits_air:
                value *= 2.0
            if sp.damage > 0 and army[name] * sp.damage >= b.hp:
                value *= 3.0
            ranked.append((-value, b.id, (b.x + st.size / 2, b.y + st.size / 2)))
        ranked.sort()
        out[name] = [c for _, _, c in ranked[:3]]
    return out


def _openers(army: dict[str, int], troop_level: Levels, tiles: _Tiles, world: World,
             rng: np.random.Generator) -> list[list[Group]]:
    """Attacks the way a person would open, from every side of the base.

    push       tanks first at one point, wall breakers just behind them, then
               melee and ranged troops spread in an arc behind
    funnel     the same, after a few troops on both flanks have started to
               clear the buildings that would pull the main group sideways
    surround   tanks at one point, everything else spread around the base
    two sides  half the army from one side, half from the opposite one

    Spells open on the most dangerous defense they can hurt.
    """
    roles = _roles(army, troop_level)
    spots = _spell_spots(world, army, troop_level, roles)

    def of(role: str) -> list[str]:
        return [n for n in army if roles[n] == role]

    def line(name: str, n: int, theta: float, half: float, tick: int, gap: int = 1) -> Group:
        ex, ey = tiles.entry(name, theta)
        tx, ty = -math.sin(theta), math.cos(theta)
        ax, ay = tiles.place(name, ex - tx * half, ey - ty * half)
        bx, by = tiles.place(name, ex + tx * half, ey + ty * half)
        return Group(name, n, ax, ay, bx, by, int(tick), gap)

    def wave(counts: dict[str, int], theta: float, t0: int, funnel: bool, wide: bool) -> list[Group]:
        """Send `counts` at the base from one direction."""
        counts = dict(counts)
        groups = []
        t = t0
        if funnel:
            flankers = [n for n in of("ranged") + of("melee") if counts.get(n, 0) >= 4]
            for name in flankers[:1]:
                k = max(1, round(0.15 * counts[name]))
                for side in (-0.7, 0.7):
                    groups.append(line(name, k, theta + side, 1.5, t))
                counts[name] -= 2 * k
                t += 40
        for name in of("tank") + of("air"):
            if counts.get(name, 0):
                groups.append(line(name, counts[name], theta, min(2.0, counts[name] / 2), t, 2))
        lead = any(counts.get(n, 0) for n in of("tank") + of("air"))
        t += 15 if lead else 0
        for name in of("breaker"):
            if counts.get(name, 0):
                groups.append(line(name, counts[name], theta, 0.0, t + 10, 10))
        for name in of("melee"):
            if counts.get(name, 0):
                half = min(max(counts[name] / 3, 2.0), 6.0) * (2.0 if wide else 1.0)
                groups.append(line(name, counts[name], theta, half, t + 5))
        for name in of("ranged"):
            if counts.get(name, 0):
                half = min(max(counts[name] / 3, 2.0), 8.0) * (2.0 if wide else 1.0)
                groups.append(line(name, counts[name], theta, half, t + 20))
        return groups

    def spells(k: int) -> list[Group]:
        out = []
        for name in of("spell"):
            where = spots.get(name) or [tiles.center]
            x, y = where[k % len(where)]
            out.append(Group(name, army[name], x, y, x, y, 0, 1))
        return out

    plans = []
    dirs = 8
    turn = float(rng.uniform(0, 2 * math.pi / dirs))
    k = 0
    for funnel, wide in ((False, False), (True, False), (False, True)):
        for d in range(dirs):
            theta = turn + 2 * math.pi * d / dirs
            plans.append(wave(army, theta, 0, funnel, wide) + spells(k))
            k += 1
    spread = of("melee") + of("ranged")
    for d in range(dirs // 2):
        theta = turn + 2 * math.pi * d / dirs
        # Surround: the tanks' wave at theta, the rest in six arcs around the base.
        lead = {n: c for n, c in army.items() if n not in spread and roles[n] != "spell"}
        groups = wave(lead, theta, 0, False, False)
        for name in spread:
            parts = [army[name] // 6 + (1 if i < army[name] % 6 else 0) for i in range(6)]
            for i, part in enumerate(parts):
                if part:
                    groups.append(line(name, part, theta + i * math.pi / 3, 5.0, 10))
        plans.append(groups + spells(k))
        # Two sides: half and half, from opposite directions.
        half = {n: c // 2 for n, c in army.items() if roles[n] != "spell"}
        rest = {n: c - half[n] for n, c in army.items() if roles[n] != "spell"}
        plans.append(wave(rest, theta, 0, False, False)
                     + wave(half, theta + math.pi, 0, False, False) + spells(k + 1))
        k += 2
    return [[g for g in plan if g.n > 0] for plan in plans]


# ------------------------------------------------------------- mutation


def _moved(g: Group, tiles: _Tiles, ax: float, ay: float) -> Group:
    """The group with its first point moved to (ax, ay), keeping its shape."""
    ax, ay = tiles.place(g.troop, ax, ay)
    return replace(g, ax=ax, ay=ay, bx=g.bx + ax - g.ax, by=g.by + ay - g.ay, pinned=False)


_OPS = ["nudge", "nudge", "jump", "join", "stretch", "widen", "slide", "slide", "turn_all",
        "retime", "retime", "delay_rest", "gap", "split", "give", "merge", "swap_time"]


def _mutate(groups: list[Group], tiles: _Tiles, rng: np.random.Generator,
            standing: tuple = ()) -> list[Group]:
    """A copy of the plan with one change (sometimes two).

    `standing` are the centers of buildings the plan left standing; when
    there are some, one of the possible changes is to send a few troops (or a
    spell) straight at one of them.
    """
    groups = list(groups)
    ops = _OPS + (["help"] * 4 if standing else [])
    for _ in range(1 + int(rng.random() < 0.3)):
        i = int(rng.integers(len(groups)))
        g = groups[i]
        free = tiles.zone[g.troop].free
        op = rng.choice(ops)
        if op == "nudge":      # slide the whole group a little
            s = rng.choice([1.5, 4.0])
            dx, dy = rng.normal(0, s, 2)
            groups[i] = _moved(g, tiles, g.ax + dx, g.ay + dy)
        elif op == "jump":     # move it somewhere else entirely
            groups[i] = _moved(g, tiles, *tiles.random(g.troop, rng))
        elif op == "join":     # move it to where another group goes in
            o = groups[int(rng.integers(len(groups)))]
            groups[i] = _moved(g, tiles, o.ax, o.ay)
        elif op == "stretch":  # point <-> line, or a different line
            if (g.ax, g.ay) != (g.bx, g.by) and rng.random() < 0.4:
                groups[i] = replace(g, bx=g.ax, by=g.ay)
            else:
                bx, by = tiles.place(g.troop, g.bx + rng.normal(0, 4), g.by + rng.normal(0, 4))
                groups[i] = replace(g, bx=bx, by=by, pinned=False)
        elif op == "widen" and not free:   # a longer or shorter line around the same middle
            mx, my = (g.ax + g.bx) / 2, (g.ay + g.by) / 2
            hx, hy = (g.bx - g.ax) / 2, (g.by - g.ay) / 2
            if abs(hx) + abs(hy) < 0.5:
                # A point: open it into a line across the way to the base.
                cx, cy = tiles.center
                d = math.hypot(mx - cx, my - cy) or 1.0
                hx, hy = -(my - cy) / d, (mx - cx) / d
            f = float(rng.choice([0.5, 1.5, 2.0, 3.0]))
            ax, ay = tiles.place(g.troop, mx - f * hx, my - f * hy)
            bx, by = tiles.place(g.troop, mx + f * hx, my + f * hy)
            groups[i] = replace(g, ax=ax, ay=ay, bx=bx, by=by, pinned=False)
        elif op == "slide" and not free:   # along the edge of the base
            angle = rng.normal(0, rng.choice([0.15, 0.5]))
            ax, ay = tiles.place(g.troop, *tiles.rotate(g.ax, g.ay, angle))
            bx, by = tiles.place(g.troop, *tiles.rotate(g.bx, g.by, angle))
            groups[i] = replace(g, ax=ax, ay=ay, bx=bx, by=by, pinned=False)
        elif op == "turn_all":  # the same attack from another side
            angle = rng.normal(0, 0.3) if rng.random() < 0.5 else rng.uniform(0, 2 * math.pi)
            for j, o in enumerate(groups):
                if not tiles.zone[o.troop].free:
                    ax, ay = tiles.place(o.troop, *tiles.rotate(o.ax, o.ay, angle))
                    bx, by = tiles.place(o.troop, *tiles.rotate(o.bx, o.by, angle))
                    groups[j] = replace(o, ax=ax, ay=ay, bx=bx, by=by, pinned=False)
        elif op == "retime":
            d = int(round(rng.normal(0, rng.choice([5, 30, 100]))))
            groups[i] = replace(g, tick=max(g.tick + d, 0))
        elif op == "delay_rest":  # shift this group and everything after it
            d = int(round(rng.normal(0, 30)))
            groups = [replace(o, tick=max(o.tick + d, 0)) if o.tick >= g.tick else o
                      for o in groups]
        elif op == "gap":
            groups[i] = replace(g, gap=int(rng.choice([1, 1, 2, 3, 5, 10])))
        elif op == "split" and g.n > 1:
            k = int(rng.integers(1, g.n))
            groups[i] = replace(g, n=k)
            moved = _moved(g, tiles, g.ax + rng.normal(0, 4), g.ay + rng.normal(0, 4))
            groups.append(replace(moved, n=g.n - k,
                                  tick=max(g.tick + int(round(rng.normal(0, 20))), 0)))
        elif op in ("give", "merge"):  # hand some (or all) troops to another group of the type
            same = [j for j, o in enumerate(groups) if o.troop == g.troop and j != i]
            if same:
                j = int(rng.choice(same))
                k = g.n if op == "merge" else int(rng.integers(1, g.n + 1))
                groups[j] = replace(groups[j], n=groups[j].n + k)
                groups[i] = replace(g, n=g.n - k)
                groups = [o for o in groups if o.n > 0]
        elif op == "swap_time":
            j = int(rng.integers(len(groups)))
            groups[i], groups[j] = replace(g, tick=groups[j].tick), replace(groups[j], tick=g.tick)
        elif op == "help":
            # Send something straight at a building that was left standing.
            x, y = standing[int(rng.integers(len(standing)))]
            when = int(rng.choice([0, g.tick, g.tick + 50, int(rng.integers(0, 900))]))
            if free:
                k = int(rng.integers(1, g.n + 1))
            else:
                k = int(rng.integers(1, min(g.n, 4) + 1))
            x, y = tiles.place(g.troop, x, y)
            groups[i] = replace(g, n=g.n - k)
            groups.append(Group(g.troop, k, x, y, x, y, when, g.gap))
            groups = [o for o in groups if o.n > 0]
    return groups


def _crossover(a: list[Group], b: list[Group], army: dict[str, int],
               rng: np.random.Generator) -> list[Group]:
    """Each troop type's groups come from one parent or the other."""
    out = []
    for troop in army:
        src = a if rng.random() < 0.5 else b
        out += [g for g in src if g.troop == troop]
    return out


def _groups_from_events(events: Iterable[tuple[int, str, float, float]]) -> list[Group]:
    """Turn a plain deploy list (e.g. from a policy rollout) into groups the
    search can mutate: runs of one troop on one point at a steady pace. They
    are pinned, so they decode back to exactly the same deploys."""
    groups: list[Group] = []
    last_tick = None
    for tick, troop, x, y in events:
        g = groups[-1] if groups else None
        if (g is not None and g.troop == troop and (g.ax, g.ay) == (x, y) == (g.bx, g.by)
                and (g.n == 1 or tick - last_tick == g.gap) and 1 <= tick - last_tick <= 10):
            groups[-1] = replace(g, n=g.n + 1, gap=tick - last_tick)
        else:
            groups.append(Group(troop, 1, x, y, x, y, tick, 1, pinned=True))
        last_tick = tick
    return groups


@dataclass
class SearchResult:
    events: tuple | None           # best deploys found, as (tick, troop, x, y)
    outcomes: list[Outcome] | None  # of that plan, one per scenario, in the order given
    solved: bool                   # 3 stars in every scenario
    evaluations: int               # simulated attacks
    seconds: float
    seconds_to_solved: float | None
    history: list[tuple[float, int, float]]  # (seconds, evaluations, best score)
    population: list[list[Group]]  # the best plans at the end, for a follow-up search

    @property
    def outcome(self) -> Outcome | None:
        """Outcome in the first (primary) scenario."""
        return self.outcomes[0] if self.outcomes else None


# The smallest gain in mean score that counts as progress for `patience`.
_STEP_FORWARD = 0.02


def _rank(outs: list[Outcome]) -> tuple[int, int, float]:
    """Sort key for a plan tried in several scenarios: keeping 3 stars in the
    primary one comes first, then in how many it 3-stars, then the mean score."""
    return (int(outs[0].stars == 3), sum(o.stars == 3 for o in outs),
            sum(o.score for o in outs) / len(outs))


def search(layout: list[Placement], army: dict[str, int], troop_level: Levels, *,
           budget_s: float = 60.0, max_evals: int | None = None,
           sim_seeds: Iterable[int] = (0,), scenarios: Iterable[Scenario] | None = None,
           workers: int = 1, seed: int = 0,
           population: int = 16, children: int | None = None,
           stop_when_solved: bool = True, patience: int | None = None,
           start_from: list[list[Group]] | None = None, n_random: int | None = None,
           openers: bool = True, give_up: bool = False, evaluator: _Evaluator | None = None,
           on_progress: Callable[[float, int, list[Outcome]], None] | None = None,
           ) -> SearchResult:
    """Evolutionary search for a 3-star plan. No neural net.

    Starts from `start_from` (plans from elsewhere), openers a person would
    try (`_openers`) and random plausible attacks, then repeatedly mutates
    and recombines the best ones.

    A plan is scored in every scenario: `scenarios` is a list of (traps, sim
    seed), see `Scenario`; by default the layout's own traps under each of
    `sim_seeds`. One scenario: find any 3-star. Several: find a plan that
    holds up when the dice fall differently. A plan counts as solved when it
    3-stars in all of them. The first scenario is the primary one: a plan
    that fails there is not tried in the others, and one that can no longer
    make it into the population is dropped part-way.

    Stops when solved (unless `stop_when_solved` is off, in which case it
    keeps going to find a faster or more reliable plan), after `patience`
    generations without a real step forward, or when the time or evaluation
    budget runs out. With `give_up` a rollout ends as soon as 3 stars are out of
    reach; that saves time but scores a failed attack by where it stood at that
    moment, not at the end, so it is for when only 3 stars matter. `evaluator`
    reuses a running process pool (and leaves it open).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    army = {k: v for k, v in army.items() if v > 0}
    if not army:
        raise ValueError("the army is empty")
    if scenarios is None:
        scenarios = [(None, int(s)) for s in sim_seeds]
    scenarios = [(None if tr is None else int(tr), int(s)) for tr, s in scenarios]
    n_sc = len(scenarios)
    ev = evaluator or _Evaluator(layout, army, troop_level, workers)
    world = ev.sim.world(scenarios[0])
    tiles = _Tiles(world, army)
    children = children or max(4 * max(ev.workers, 1), 24)

    # Population entries: (rank, groups, events, outcomes).
    pop: list[tuple[tuple, list[Group], tuple, list[Outcome]]] = []
    seen: set = set()
    evals = 0
    solved_at: float | None = None
    best: tuple[tuple, tuple, list[Outcome]] | None = None
    history: list[tuple[float, int, float]] = []
    stale = 0

    def out_of_budget() -> bool:
        return (time.time() - t0 >= budget_s
                or (max_evals is not None and evals >= max_evals))

    def run(cands: list[list[Group]]) -> bool:
        """Evaluate candidates and fold them into the population.
        Returns True if the search should stop."""
        nonlocal evals, solved_at, best, pop, stale
        fresh = []
        for groups in cands:
            events = _decode(groups, tiles)
            if events and events not in seen:
                seen.add(events)
                fresh.append((groups, events))
        outs: list[list[Outcome]] = [[] for _ in fresh]
        # A plan needs this many 3-star scenarios to get into a full population.
        full = len(pop) >= population and pop[-1][0][0] == 1
        bar = pop[-1][0][1] if full else 0
        active = list(range(len(fresh)))
        improved, stop = False, False
        for r, sc in enumerate(scenarios):
            if max_evals is not None:
                active = active[:max(max_evals - evals, 0)]
            if not active or stop:
                break
            still = []
            results = ev.map([(fresh[i][1], (sc,), give_up) for i in active])
            for i, res in zip(active, results):
                evals += 1
                outs[i].append(res[0])
                fails = sum(o.stars < 3 for o in outs[i])
                if outs[i][0].stars == 3 and n_sc - fails >= bar:
                    still.append(i)
                if len(outs[i]) == n_sc and fails == 0:
                    if solved_at is None:
                        solved_at = time.time() - t0
                    # Stop, but let the plans tried alongside finish this
                    # scenario: one of them may be the better answer.
                    stop = stop or stop_when_solved
                if time.time() - t0 >= budget_s:
                    stop = True
                    break
            active = still
        for (groups, events), o in zip(fresh, outs):
            if not o:
                continue
            key = _rank(o)
            pop.append((key, groups, events, o))
            if best is None or key > best[0]:
                # Patience is for real steps forward: 3 stars in more
                # scenarios, or a clearly better score.
                if best is None or key[:2] > best[0][:2] or key[2] > best[0][2] + _STEP_FORWARD:
                    improved = True
                best = (key, events, o)
                history.append((time.time() - t0, evals, key[2]))
                if on_progress:
                    on_progress(time.time() - t0, evals, o)
        pop.sort(key=lambda p: p[0], reverse=True)
        pop = pop[:population]
        stale = 0 if improved else stale + 1
        if patience is not None and stale >= patience:
            stop = True
        return stop or out_of_budget()

    def fresh_plans(n: int) -> list[list[Group]]:
        return [_random_groups(army, tiles, rng) for _ in range(n)]

    def failed(outs: list[Outcome]) -> tuple:
        """What a plan left standing, in the first scenario it failed."""
        for o in outs:
            if o.stars < 3:
                return o.standing
        return ()

    try:
        first = list(start_from or [])
        if openers:
            first += _openers(army, troop_level, tiles, world, rng)
        if n_random is None:
            n_random = max(4 * children - len(first), children)
        first += fresh_plans(n_random)
        done = False
        for i in range(0, len(first), children):
            done = run(first[i:i + children])
            if done:
                break
        while not done:
            if stale and stale % 25 == 0 and patience is None:
                # Stuck: keep the best plan, replace the rest with new blood.
                pop = pop[:1]
                cands = fresh_plans(children)
            else:
                cands = fresh_plans(max(children // 10, 1))
            while pop and len(cands) < children + max(children // 10, 1):
                # Rank-biased choice: better plans get more children.
                parent = pop[int(len(pop) * rng.random() ** 2)]
                a = parent[1]
                if rng.random() < 0.2 and len(pop) > 1:
                    a = _crossover(a, pop[int(rng.integers(len(pop)))][1], army, rng)
                cands.append(_mutate(a, tiles, rng, failed(parent[3])))
            done = run(cands)
        outcomes = best[2] if best else None
        if best and (len(outcomes) < n_sc or any(o.cut for o in outcomes)):
            # Report the best plan as a full replay shows it, in every scenario.
            outcomes = list(ev.map([(best[1], tuple(scenarios), False)]))[0]
    finally:
        if evaluator is None:
            ev.close()

    return SearchResult(
        events=best[1] if best else None, outcomes=outcomes,
        solved=bool(best) and all(o.stars == 3 for o in outcomes),
        evaluations=evals, seconds=time.time() - t0, seconds_to_solved=solved_at,
        history=history, population=[p[1] for p in pop])


def _events_to_deploys(events: Iterable[tuple[int, str, float, float]]) -> list[dict]:
    return [{"t": _seconds(tick), "troop": troop, "x": x, "y": y} for tick, troop, x, y in events]


# ----------------------------------------------------------------- ppo


@dataclass
class PpoResult:
    plan: dict | None          # best episode seen, as a plan
    seconds: float
    seconds_to_3_star: float | None
    episodes: int
    timesteps: int
    replay_mismatches: int     # 3-star episodes that did not replay exactly (should be 0)


def _plan_rank(result: dict) -> tuple:
    return (result["stars"], result["destruction"], -result["time_used"])


def ppo_search(layout: list[Placement], army: dict[str, int], troop_level: Levels, *,
               budget_s: float = 180.0, max_steps: int | None = None, init: str | None = None,
               n_envs: int = 5, device: str = "auto", seed: int = 0,
               sim_seed: int | None = None, stop_at_3_star: bool = True,
               on_progress: Callable[[float, int, dict], None] | None = None) -> PpoResult:
    """Train a MaskablePPO agent on this one base and keep its best episode.

    The agent is a means, not the result: training stops at the first episode
    that 3-stars (checked by replaying its deploys outside the env). `init`
    warm-starts from a saved model, e.g. a general agent. Hyperparameters are
    the ones scripts/train.py uses.
    """
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from .policy import SpatialPolicy

    t0 = time.time()
    army = {k: v for k, v in army.items() if v > 0}
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    def make(i: int):
        def _init():
            e = _make_env(layout, army, troop_level, sim_seed=sim_seed)
            e.reset(seed=seed * 1000 + i)
            return e
        return _init

    fns = [make(i) for i in range(n_envs)]
    venv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)

    class Watch(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best: dict | None = None
            self.first_3: float | None = None
            self.episodes = 0
            self.mismatches = 0

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if not done or "plan" not in info:
                    continue
                self.episodes += 1
                plan = info["plan"]
                if self.best is not None and _plan_rank(plan["result"]) <= _plan_rank(self.best["result"]):
                    continue
                # Only trust an episode whose deploys replay to the same result.
                if result_dict(replay_plan(layout, plan, strict=False)) != plan["result"]:
                    self.mismatches += 1
                    continue
                self.best = plan
                if on_progress:
                    on_progress(time.time() - t0, self.num_timesteps, plan["result"])
                if plan["result"]["stars"] == 3 and self.first_3 is None:
                    self.first_3 = time.time() - t0
            if self.first_3 is not None and stop_at_3_star:
                return False
            if max_steps is not None and self.num_timesteps >= max_steps:
                return False
            return time.time() - t0 < budget_s

    watch = Watch()
    try:
        if init:
            model = MaskablePPO.load(init, env=venv, device=device)
            model.verbose = 0
            model.tensorboard_log = None
        else:
            model = MaskablePPO(
                SpatialPolicy,
                venv,
                n_steps=max(2560 // n_envs, 16),  # 2560 samples per rollout
                batch_size=512,
                n_epochs=4,
                learning_rate=2.5e-4,
                gamma=0.995,
                gae_lambda=0.95,
                ent_coef=0.01,
                clip_range=0.2,
                seed=seed,
                device=device,
                verbose=0,
            )
        model.learn(total_timesteps=1_000_000_000, callback=watch,
                    reset_num_timesteps=True)
        steps = int(model.num_timesteps)
    finally:
        venv.close()
    return PpoResult(plan=watch.best, seconds=time.time() - t0,
                     seconds_to_3_star=watch.first_3, episodes=watch.episodes,
                     timesteps=steps, replay_mismatches=watch.mismatches)


# --------------------------------------------------------------- solve


def default_army(th_level: int) -> dict[str, int]:
    """The env's default army for a town hall level, read from the env. It is
    deliberately under-strength (see `env.CHALLENGE_ARMIES`)."""
    try:
        return dict(ClashAttackEnv(th_level=th_level).army)
    except KeyError:
        raise ValueError(f"the env has no default army for TH{th_level}; pass one") from None


def full_army(th_level: int) -> dict[str, int]:
    """The army that fills the camps (and the spell factory) of a town hall
    level: what a real attacker brings. Read from the env."""
    full = getattr(env_mod, "FULL_ARMIES", {})
    if th_level not in full:
        raise ValueError(f"the env has no full army for TH{th_level}; pass one")
    return {k: int(v) for k, v in full[th_level].items() if v > 0}


def solve(layout: list[Placement], army: dict[str, int] | None = None,
          troop_level: Levels | None = None, method: str = "auto", budget_s: float = 120.0, *,
          sim_seed: int = 0, workers: int = 5, seed: int = 0, init: str | None = None,
          device: str = "auto", refine_s: float = 30.0, refine_seeds: int = 6,
          check_seeds: int = 20, hidden_traps: bool = False, max_evals: int | None = None,
          log: Callable[[str], None] | None = None) -> dict:
    """Find a plan that 3-stars `layout` with `army`. Returns a plan dict.

    army     unit name -> count, spells included. Default: the full army for
             the layout's town hall (`full_army`).
    troop_level  one level for every unit, or a dict per unit. Default: the
             env's default levels for the layout's town hall.
    method   "search": evolutionary plan search in the simulator.
             "ppo": per-base MaskablePPO (`init` = model to warm-start from).
             "auto": search first; if it has not found 3 stars after half the
             budget, PPO gets the rest. (Measured so far, the search found a
             3-star wherever PPO did and much sooner, so the PPO half is a
             fallback that has yet to pay off.)
    budget_s wall-clock limit for finding a 3-star plan.
    refine_s once a 3-star plan exists, spend up to this long making it hold
             up in `refine_seeds` scenarios (other sim seeds and, with
             `hidden_traps`, other trap placements). When a plan holds up in
             all of them the number of scenarios is doubled, and refining
             ends when one holds up in eight times `refine_seeds`. 0 to skip.
    check_seeds  replay the final plan under this many further sim seeds and
             report the 3-star rate, once with the layout's own traps and
             once with random ones. 0 to skip.
    hidden_traps  the attacker cannot see traps: search and refine on random
             plausible trap placements (`sample_traps`) instead of the traps
             in the layout, so the plan cannot lean on knowing them.
    max_evals  stop the search for a 3-star after this many simulated attacks
             (and the refining after as many again). For repeatable runs.

    The returned plan always carries the result of replaying it on `layout`
    with `replay_plan`; check `plan["result"]["stars"]` to see whether it
    worked. Its "solver" entry says how it was found.
    """
    if method not in ("auto", "search", "ppo"):
        raise ValueError(f"unknown method {method!r}")
    th = th_level_of(layout)
    if army is None:
        if th is None:
            raise ValueError("the layout has no town hall, so there is no default army; pass one")
        army = full_army(th)
    army = {k: int(v) for k, v in army.items() if v > 0}
    if not army:
        raise ValueError("the army is empty")
    known = getattr(env_mod, "DEPLOY_TYPES", None) or getattr(env_mod, "TROOP_TYPES", None)
    for name in army:
        if known is not None and name not in known:
            raise ValueError(f"unknown unit {name!r} (the env knows: {', '.join(known)})")
    if troop_level is None:
        if th is None:
            raise ValueError("the layout has no town hall, so there are no default "
                             "troop levels; pass troop_level")
        troop_level = default_levels(th, army)
    say = log or (lambda msg: None)
    t0 = time.time()
    workers = max(int(workers), 1)

    def scenario(i: int) -> Scenario:
        """The i-th world the plan is tuned on; 0 is the one it is found in."""
        return (sim_seed + 1 + i if hidden_traps else None, sim_seed + i)

    attempts: list[dict] = []
    # Best attack so far: (rank, deploys, the sim seed it was run under, method).
    best: tuple[tuple, list[tuple], int, str] | None = None
    found_at: float | None = None
    population: list[list[Group]] = []
    refine = None
    checks: dict[str, dict | None] = {"robustness": None, "robustness_random_traps": None}

    with _Evaluator(layout, army, troop_level, workers) as ev:
        if method in ("auto", "search"):
            r = search(layout, army, troop_level,
                       budget_s=budget_s if method == "search" else budget_s / 2,
                       max_evals=max_evals, scenarios=[scenario(0)], seed=seed, evaluator=ev,
                       on_progress=lambda t, n, outs: say(
                           f"  search {t:6.1f}s  {n:6d} attacks  best: {outs[0].stars} stars, "
                           f"{outs[0].destruction * 100:.0f}%"))
            o = r.outcome
            found = {"stars": o.stars, "destruction": o.destruction, "time_used": o.time_used}
            attempts.append({
                "method": "search", "seconds": r.seconds, "solved": r.solved,
                "seconds_to_3_star": r.seconds_to_solved, "attacks_simulated": r.evaluations,
                "best": found})
            best = (_plan_rank(found), list(r.events), sim_seed, "search")
            population = r.population
            found_at = r.seconds_to_solved

        if found_at is None and method in ("auto", "ppo"):
            before = time.time() - t0
            r = ppo_search(ev.sim.layout_for(scenario(0)[0]), army, troop_level,
                           budget_s=max(budget_s - before, 1.0),
                           init=init, n_envs=workers, device=device, seed=seed,
                           on_progress=lambda t, n, res: say(
                               f"  ppo {t:6.1f}s  {n:7d} steps  best: {res['stars']} stars, "
                               f"{res['destruction'] * 100:.0f}%"))
            attempts.append({
                "method": "ppo", "init": init, "seconds": r.seconds,
                "solved": r.seconds_to_3_star is not None,
                "seconds_to_3_star": r.seconds_to_3_star, "episodes": r.episodes,
                "timesteps": r.timesteps, "replay_mismatches": r.replay_mismatches,
                "best": r.plan["result"] if r.plan else None})
            if r.plan and (best is None or _plan_rank(r.plan["result"]) > best[0]):
                # An episode is only known to work under the sim seed it ran with.
                events = _plan_events(r.plan)
                best = (_plan_rank(r.plan["result"]), events, r.plan["sim_seed"], "ppo")
                population = [_groups_from_events(events)]
            if r.seconds_to_3_star is not None:
                found_at = before + r.seconds_to_3_star

        if best is None:
            raise RuntimeError("no attack was simulated; is the budget zero?")
        _, events, sim_seed, found_by = best
        if found_at is not None and refine_s > 0 and refine_seeds > 0:
            # Try the plans at hand in a handful of scenarios and evolve them
            # until one holds up in all; then double the scenarios and repeat.
            t_refine = time.time()
            n_sc, used, attacks = refine_seeds, False, 0
            while True:
                tuned_on = [scenario(i) for i in range(n_sc)]
                tuned_on[0] = (tuned_on[0][0], sim_seed)   # the seed the plan is known to work under
                r = search(layout, army, troop_level,
                           budget_s=refine_s - (time.time() - t_refine), max_evals=max_evals,
                           scenarios=tuned_on, seed=seed + n_sc, evaluator=ev,
                           start_from=population, n_random=0, openers=False, give_up=True,
                           on_progress=lambda t, n, outs: say(
                               f"  refine {t:6.1f}s  {n:6d} attacks  3 stars in "
                               f"{sum(o.stars == 3 for o in outs)}/{len(tuned_on)} scenarios"))
                attacks += r.evaluations
                if r.events is not None and r.outcomes[0].stars == 3:
                    events, used = list(r.events), True
                    population = r.population
                refine = {"seconds": time.time() - t_refine, "sim_seeds": [s for _, s in tuned_on],
                          "trap_seeds": [tr for tr, _ in tuned_on] if hidden_traps else None,
                          "attacks_simulated": attacks, "used": used,
                          "three_star_on": (sum(o.stars == 3 for o in r.outcomes)
                                            if r.outcomes else 0)}
                if (not r.solved or max_evals is not None or n_sc >= 8 * refine_seeds
                        or time.time() - t_refine > refine_s - 1.0):
                    break
                n_sc *= 2

        plan = make_plan(army, troop_level, sim_seed, _events_to_deploys(events))
        plan["result"] = result_dict(replay_plan(layout, plan, strict=False))
        if check_seeds > 0:
            checks["robustness"] = robustness(
                layout, plan, check_seeds, first_seed=sim_seed + 1000, evaluator=ev)
            if th is not None and trap_caps(th):
                checks["robustness_random_traps"] = robustness(
                    layout, plan, check_seeds, first_seed=sim_seed + 1000, random_traps=True,
                    evaluator=ev)

    plan["solver"] = {
        "requested": method, "found_by": found_by,
        "solved": plan["result"]["stars"] == 3,
        "seconds_to_3_star": found_at, "hidden_traps": bool(hidden_traps),
        "attempts": attempts, "refine": refine, **checks,
        "seconds": time.time() - t0,
    }
    return plan
