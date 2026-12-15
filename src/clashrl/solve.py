"""Solve one base: find an attack that 3-stars it and write it down as a plan.

The deliverable is a *plan*, not a policy: a list of "drop this troop (or
spell) on this tile at this time". On a fixed base the simulator is
deterministic given the deploys and the sim seed (the seed only decides where
inside its tile each troop lands, see `World.deploy`). So any 3-star attack
seen at any point, whether in a PPO rollout or in a search, is already a
complete answer. Every method here records the deploys of each attack it tries
and keeps the best.

Two ways to look for a plan:

search  No neural net. An evolutionary search over small sets of unit
        groups ("8 archers along this line, starting at 4.0 s"), scored by
        running the simulator directly, in parallel.
ppo     A per-base MaskablePPO agent (optionally warm-started from a general
        model). Training stops at the first 3-star episode.

Plan format (see PLAN.md):

    {"army": {"giant": 4, "archer": 20}, "troop_level": 3, "sim_seed": 0,
     "deploys": [{"t": 0.0, "troop": "giant", "x": 5, "y": 21}, ...],
     "result": {"destruction": 1.0, "stars": 3, "time_used": 141.2}}

A spell is a deploy like any other, with the spell's name as "troop".
"troop_level" is either one number for the whole army (clipped to what each
unit has) or a dict of unit name -> level; the solver writes the dict when it
used the env's default levels, which differ per unit. `solve` adds one extra
key, "solver", with how the plan was found.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import env as env_mod
from . import stats
from .env import ClashAttackEnv
from .world import ATTACK_DURATION, MAP_SIZE, TICK, AttackResult, Placement, World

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


# ------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Outcome:
    """What one simulated attack achieved."""
    stars: int
    destruction: float
    time_used: float
    damage: float  # mean fraction of hit points removed from scored buildings

    @property
    def score(self) -> float:
        """Higher is better. Stars dominate, then destruction, then partial
        damage (a smooth signal between kills); 3-star attacks are ranked by
        how fast they finish."""
        s = 10.0 * self.stars + 5.0 * self.destruction + self.damage
        if self.stars == 3:
            s += 1.0 - self.time_used / ATTACK_DURATION
        return s


def _outcome(w: World) -> Outcome:
    scored = [b for b in w.buildings if not b.stats.is_wall]
    damage = sum(1.0 - b.hp / b.stats.hp for b in scored) / max(len(scored), 1)
    return Outcome(int(w.stars), float(w.destruction), float(w.time), float(damage))


# Per-process context for pool workers: (layout, army, troop_level).
_CTX: tuple | None = None


def _init_worker(layout, army, troop_level) -> None:
    global _CTX
    _CTX = (layout, army, troop_level)


def _simulate(ctx: tuple, task: tuple[tuple, tuple[int, ...]]) -> list[Outcome]:
    """One plan (as deploy events) under each of the given sim seeds."""
    layout, army, troop_level = ctx
    events, seeds = task
    return [_outcome(_run_deploys(new_world(layout, army, troop_level, s), events))
            for s in seeds]


def _eval_task(task: tuple[tuple, tuple[int, ...]]) -> list[Outcome]:
    return _simulate(_CTX, task)


class _Evaluator:
    """Runs plans in the simulator, in a process pool when workers > 1."""

    def __init__(self, layout, army, troop_level, workers: int):
        self.args = (layout, army, troop_level)
        self.workers = max(int(workers), 1)
        self.pool = None
        if self.workers > 1:
            self.pool = mp.get_context("spawn").Pool(self.workers, _init_worker, self.args)

    def map(self, tasks: list) -> Iterable[list[Outcome]]:
        """Results in task order, lazily (so the caller can stop early)."""
        if self.pool is None:
            return (_simulate(self.args, t) for t in tasks)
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
               workers: int = 1, first_seed: int = 1000) -> dict:
    """Replay the plan's deploys under `n_seeds` other sim seeds.

    The sim seed only moves each troop's landing spot inside its tile, but
    that is enough to change targets and timing, so a plan can 3-star under
    one seed and fall short under another.
    """
    seeds = tuple(range(first_seed, first_seed + n_seeds))
    events = tuple(_plan_events(plan))
    with _Evaluator(layout, plan["army"], plan["troop_level"], min(workers, n_seeds)) as ev:
        outs = [o[0] for o in ev.map([(events, (s,)) for s in seeds])]
    return {
        "seeds": n_seeds,
        "three_star_rate": sum(o.stars == 3 for o in outs) / n_seeds,
        "mean_stars": sum(o.stars for o in outs) / n_seeds,
        "mean_destruction": sum(o.destruction for o in outs) / n_seeds,
        "min_destruction": min(o.destruction for o in outs),
    }


# -------------------------------------------------------------- search


@dataclass(frozen=True)
class Group:
    """`n` troops of one type dropped along the line a -> b (a point if a == b),
    one every `gap` ticks starting at `tick`."""
    troop: str
    n: int
    ax: float
    ay: float
    bx: float
    by: float
    tick: int
    gap: int = 1


class _Zone:
    """The tiles one kind of unit may be dropped on, and where to start looking."""

    def __init__(self, world: World, ok: np.ndarray, ring: int):
        if not ok.any():
            raise ValueError("this layout leaves no tile to deploy on")
        self.free = bool(ok.all())
        if self.free:
            # Goes anywhere (a spell): start on buildings, defenses first.
            scored = [b for b in world.buildings if not b.stats.is_wall]
            picks = scored + 2 * [b for b in scored if b.stats.is_defense]
            start = [(int(b.center[0]), int(b.center[1])) for b in picks]
            self.start_tiles = np.array(start) if start else np.argwhere(ok)
        else:
            # Tiles within `ring` of the red zone: further out only adds walking.
            near = np.zeros_like(ok)
            blocked = ~ok
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    src = blocked[max(-dx, 0):MAP_SIZE - max(dx, 0),
                                  max(-dy, 0):MAP_SIZE - max(dy, 0)]
                    near[max(dx, 0):MAP_SIZE - max(-dx, 0),
                         max(dy, 0):MAP_SIZE - max(-dy, 0)] |= src
            self.start_tiles = np.argwhere(ok & near if (ok & near).any() else ok)  # [K, 2]
        # Nearest allowed tile for every map tile.
        allowed = np.argwhere(ok)
        xs, ys = np.meshgrid(np.arange(MAP_SIZE), np.arange(MAP_SIZE), indexing="ij")
        d = (xs[..., None] - allowed[:, 0]) ** 2 + (ys[..., None] - allowed[:, 1]) ** 2
        self.nearest = allowed[d.argmin(-1)]  # [MAP, MAP, 2]


class _Tiles:
    """Where the search may drop each unit.

    Any tile that is allowed at the start of the attack can be used (such a
    tile stays allowed: the red zone only shrinks). The sim says which tiles
    those are per unit, so spells, which go anywhere, need no special case.
    """

    def __init__(self, world: World, names: Iterable[str], ring: int = 3):
        zones: dict[bytes, _Zone] = {}
        self.zone: dict[str, _Zone] = {}
        for name in names:
            ok = np.asarray(world.deploy_mask(name), dtype=bool)
            key = ok.tobytes()
            if key not in zones:
                zones[key] = _Zone(world, ok, ring)
            self.zone[name] = zones[key]

    def snap(self, name: str, x: float, y: float) -> tuple[int, int]:
        i = min(max(int(round(x)), 0), MAP_SIZE - 1)
        j = min(max(int(round(y)), 0), MAP_SIZE - 1)
        t = self.zone[name].nearest[i, j]
        return int(t[0]), int(t[1])

    def random(self, name: str, rng: np.random.Generator) -> tuple[int, int]:
        start = self.zone[name].start_tiles
        t = start[rng.integers(len(start))]
        return int(t[0]), int(t[1])


def _decode(groups: list[Group], tiles: _Tiles) -> tuple[tuple[int, str, int, int], ...]:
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
                f = i / (g.n - 1) if g.n > 1 else 0.0
                x, y = tiles.snap(g.troop, g.ax + f * (g.bx - g.ax), g.ay + f * (g.by - g.ay))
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
    anchors: dict[int, list[tuple[int, int]]] = {}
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
                bx, by = tiles.snap(troop, ax + rng.normal(0, 4), ay + rng.normal(0, 4))
            groups.append(Group(troop, int(part), ax, ay, bx, by, 0, 1))
    order = rng.permutation(len(groups))
    tick, out = 0, []
    for i in order:
        g = groups[i]
        out.append(replace(g, tick=tick))
        pause = rng.choice([0, 0, 10, 30, 60, 120])
        tick += g.n * g.gap + int(pause * rng.random())
    return out


def _mutate(groups: list[Group], tiles: _Tiles, rng: np.random.Generator) -> list[Group]:
    """A copy of the plan with one change (sometimes two)."""
    groups = list(groups)
    for _ in range(1 + int(rng.random() < 0.3)):
        i = int(rng.integers(len(groups)))
        g = groups[i]
        op = rng.choice(["nudge", "nudge", "jump", "join", "stretch", "retime", "retime",
                         "delay_rest", "gap", "split", "give", "swap_time"])
        if op == "nudge":      # slide the whole group a little
            s = rng.choice([1.5, 4.0])
            dx, dy = rng.normal(0, s, 2)
            ax, ay = tiles.snap(g.troop, g.ax + dx, g.ay + dy)
            groups[i] = replace(g, ax=ax, ay=ay, bx=g.bx + ax - g.ax, by=g.by + ay - g.ay)
        elif op == "jump":     # move it somewhere else entirely
            ax, ay = tiles.random(g.troop, rng)
            groups[i] = replace(g, ax=ax, ay=ay, bx=g.bx + ax - g.ax, by=g.by + ay - g.ay)
        elif op == "join":     # move it to where another group goes in
            o = groups[int(rng.integers(len(groups)))]
            groups[i] = replace(g, ax=o.ax, ay=o.ay, bx=o.ax + g.bx - g.ax, by=o.ay + g.by - g.ay)
        elif op == "stretch":  # point <-> line, or a different line
            if (g.ax, g.ay) != (g.bx, g.by) and rng.random() < 0.4:
                groups[i] = replace(g, bx=g.ax, by=g.ay)
            else:
                bx, by = tiles.snap(g.troop, g.bx + rng.normal(0, 4), g.by + rng.normal(0, 4))
                groups[i] = replace(g, bx=bx, by=by)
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
            ax, ay = tiles.snap(g.troop, g.ax + rng.normal(0, 4), g.ay + rng.normal(0, 4))
            groups.append(replace(g, n=g.n - k, ax=ax, ay=ay, bx=g.bx + ax - g.ax,
                                  by=g.by + ay - g.ay,
                                  tick=max(g.tick + int(round(rng.normal(0, 20))), 0)))
        elif op == "give":     # hand some troops to another group of the same type
            same = [j for j, o in enumerate(groups) if o.troop == g.troop and j != i]
            if same:
                j = int(rng.choice(same))
                k = int(rng.integers(1, g.n + 1))
                groups[j] = replace(groups[j], n=groups[j].n + k)
                groups[i] = replace(g, n=g.n - k)
                groups = [o for o in groups if o.n > 0]
        elif op == "swap_time":
            j = int(rng.integers(len(groups)))
            groups[i], groups[j] = replace(g, tick=groups[j].tick), replace(groups[j], tick=g.tick)
    return groups


def _crossover(a: list[Group], b: list[Group], army: dict[str, int],
               rng: np.random.Generator) -> list[Group]:
    """Each troop type's groups come from one parent or the other."""
    out = []
    for troop in army:
        src = a if rng.random() < 0.5 else b
        out += [g for g in src if g.troop == troop]
    return out


def _groups_from_events(events: Iterable[tuple[int, str, int, int]]) -> list[Group]:
    """Turn a plain deploy list (e.g. from a policy rollout) into groups the
    search can mutate: runs of one troop on one tile at a steady pace."""
    groups: list[Group] = []
    last_tick = None
    for tick, troop, x, y in events:
        g = groups[-1] if groups else None
        if (g is not None and g.troop == troop and (g.ax, g.ay) == (x, y) == (g.bx, g.by)
                and (g.n == 1 or tick - last_tick == g.gap) and 1 <= tick - last_tick <= 10):
            groups[-1] = replace(g, n=g.n + 1, gap=tick - last_tick)
        else:
            groups.append(Group(troop, 1, x, y, x, y, tick, 1))
        last_tick = tick
    return groups


@dataclass
class SearchResult:
    events: tuple | None           # best deploys found, as (tick, troop, x, y)
    outcomes: list[Outcome] | None  # one per sim seed, in the order given
    solved: bool                   # 3 stars on every sim seed
    evaluations: int               # simulated attacks
    seconds: float
    seconds_to_solved: float | None
    history: list[tuple[float, int, float]]  # (seconds, evaluations, best score)
    population: list[list[Group]]  # the best plans at the end, for a follow-up search

    @property
    def outcome(self) -> Outcome | None:
        """Outcome on the first (primary) sim seed."""
        return self.outcomes[0] if self.outcomes else None


def _rank(outs: list[Outcome]) -> tuple[int, float]:
    """Sort key for a plan scored on several sim seeds: keeping 3 stars on the
    primary seed comes first, then the mean score over all seeds."""
    return (int(outs[0].stars == 3), sum(o.score for o in outs) / len(outs))


def search(layout: list[Placement], army: dict[str, int], troop_level: Levels, *,
           budget_s: float = 60.0, max_evals: int | None = None,
           sim_seeds: Iterable[int] = (0,), workers: int = 1, seed: int = 0,
           population: int = 16, children: int | None = None,
           stop_when_solved: bool = True, patience: int | None = None,
           start_from: list[list[Group]] | None = None, n_random: int | None = None,
           on_progress: Callable[[float, int, list[Outcome]], None] | None = None,
           ) -> SearchResult:
    """Evolutionary search for a 3-star plan. No neural net.

    Starts from random plausible attacks (plus `start_from`, plans from
    elsewhere), then repeatedly mutates and recombines the best ones. A plan
    is scored on every seed in `sim_seeds` (one seed: find any 3-star; several:
    find one that holds up when troops land slightly differently), and counts
    as solved when it 3-stars on all of them.

    Stops when solved (unless `stop_when_solved` is off, in which case it
    keeps going to find a faster or more reliable plan), after `patience`
    generations without improvement, or when the time or evaluation budget
    runs out.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    army = {k: v for k, v in army.items() if v > 0}
    if not army:
        raise ValueError("the army is empty")
    sim_seeds = tuple(int(s) for s in sim_seeds)
    tiles = _Tiles(new_world(layout, army, troop_level, sim_seeds[0]), army)
    children = children or max(4 * max(workers, 1), 24)
    ev = _Evaluator(layout, army, troop_level, workers)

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
        if max_evals is not None:
            fresh = fresh[:max((max_evals - evals) // len(sim_seeds), 0)]
        improved, stop = False, False
        for (groups, events), outs in zip(fresh, ev.map([(e, sim_seeds) for _, e in fresh])):
            evals += len(outs)
            key = _rank(outs)
            pop.append((key, groups, events, outs))
            if best is None or key > best[0]:
                best, improved = (key, events, outs), True
                history.append((time.time() - t0, evals, key[1]))
                if on_progress:
                    on_progress(time.time() - t0, evals, outs)
            if solved_at is None and all(o.stars == 3 for o in outs):
                solved_at = time.time() - t0
                if stop_when_solved:
                    stop = True
                    break
            if time.time() - t0 >= budget_s:
                stop = True
                break
        pop.sort(key=lambda p: p[0], reverse=True)
        pop = pop[:population]
        stale = 0 if improved else stale + 1
        if patience is not None and stale >= patience:
            stop = True
        return stop or out_of_budget()

    def fresh_plans(n: int) -> list[list[Group]]:
        return [_random_groups(army, tiles, rng) for _ in range(n)]

    try:
        start = list(start_from or [])
        if n_random is None:
            n_random = max(4 * children - len(start), children)
        done = run(start + fresh_plans(n_random))
        while not done:
            if stale and stale % 25 == 0 and patience is None:
                # Stuck: keep the best plan, replace the rest with new blood.
                pop = pop[:1]
                cands = fresh_plans(children)
            else:
                cands = fresh_plans(max(children // 10, 1))
            while pop and len(cands) < children + max(children // 10, 1):
                # Rank-biased choice: better plans get more children.
                a = pop[int(len(pop) * rng.random() ** 2)][1]
                if rng.random() < 0.2 and len(pop) > 1:
                    a = _crossover(a, pop[int(rng.integers(len(pop)))][1], army, rng)
                cands.append(_mutate(a, tiles, rng))
            done = run(cands)
    finally:
        ev.close()

    return SearchResult(
        events=best[1] if best else None, outcomes=best[2] if best else None,
        solved=bool(best) and all(o.stars == 3 for o in best[2]),
        evaluations=evals, seconds=time.time() - t0, seconds_to_solved=solved_at,
        history=history, population=[p[1] for p in pop])


def _events_to_deploys(events: Iterable[tuple[int, str, int, int]]) -> list[dict]:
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
    """The env's default army for a town hall level, read from the env."""
    try:
        return dict(ClashAttackEnv(th_level=th_level).army)
    except KeyError:
        raise ValueError(f"the env has no default army for TH{th_level}; pass one") from None


def solve(layout: list[Placement], army: dict[str, int] | None = None,
          troop_level: Levels | None = None, method: str = "auto", budget_s: float = 300.0, *,
          sim_seed: int = 0, workers: int = 5, seed: int = 0, init: str | None = None,
          device: str = "auto", refine_s: float = 15.0, refine_seeds: int = 5,
          check_seeds: int = 20, log: Callable[[str], None] | None = None) -> dict:
    """Find a plan that 3-stars `layout` with `army`. Returns a plan dict.

    army     unit name -> count, spells included. Default: the env's default
             army for the layout's town hall.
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
             up under `refine_seeds` sim seeds and finish sooner. 0 to skip.
    check_seeds  replay the final plan under this many further sim seeds and
             report the 3-star rate. 0 to skip.

    The returned plan always carries the result of replaying it with
    `replay_plan`; check `plan["result"]["stars"]` to see whether it worked.
    Its "solver" entry says how it was found.
    """
    if method not in ("auto", "search", "ppo"):
        raise ValueError(f"unknown method {method!r}")
    th = th_level_of(layout)
    if army is None:
        if th is None:
            raise ValueError("the layout has no town hall, so there is no default army; pass one")
        army = default_army(th)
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

    attempts: list[dict] = []
    # Best attack so far: (rank, deploys, the sim seed it was run under, method).
    best: tuple[tuple, list[tuple], int, str] | None = None
    found_at: float | None = None
    population: list[list[Group]] = []

    if method in ("auto", "search"):
        r = search(layout, army, troop_level,
                   budget_s=budget_s if method == "search" else budget_s / 2,
                   sim_seeds=(sim_seed,), seed=seed, workers=workers,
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
        r = ppo_search(layout, army, troop_level, budget_s=max(budget_s - before, 1.0),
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
    refine = None
    if found_at is not None and refine_s > 0 and refine_seeds > 0:
        seeds = tuple(sim_seed + i for i in range(refine_seeds))
        r = search(layout, army, troop_level, budget_s=refine_s, sim_seeds=seeds,
                   seed=seed + 1, workers=workers, stop_when_solved=False,
                   patience=8, start_from=population, n_random=0)
        ok = r.events is not None and r.outcomes[0].stars == 3
        refine = {"seconds": r.seconds, "sim_seeds": list(seeds),
                  "attacks_simulated": r.evaluations, "used": ok,
                  "three_star_on": sum(o.stars == 3 for o in r.outcomes) if r.outcomes else 0}
        if ok:
            events = list(r.events)

    plan = make_plan(army, troop_level, sim_seed, _events_to_deploys(events))
    plan["result"] = result_dict(replay_plan(layout, plan, strict=False))
    plan["solver"] = {
        "requested": method, "found_by": found_by,
        "solved": plan["result"]["stars"] == 3,
        "seconds_to_3_star": found_at,
        "attempts": attempts, "refine": refine, "robustness": None,
    }
    if check_seeds > 0:
        plan["solver"]["robustness"] = robustness(
            layout, plan, check_seeds, workers=workers, first_seed=sim_seed + 1000)
    plan["solver"]["seconds"] = time.time() - t0
    return plan
