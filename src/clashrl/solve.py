"""Solve one base: find an attack that 3-stars it and write it down as a plan.

The deliverable is a *plan*, not a policy: a list of "drop this troop (or
spell) at this point at this time". On a fixed base the simulator is
deterministic given the deploys and the sim seed (the seed drives the random
parts of the rules: what a wall costs a path, how long a troop pauses between
targets). So any 3-star attack seen at any point, whether in a PPO rollout or
in a search, is already a complete answer. Every method here records the
deploys of each attack it tries and keeps the best.

A real attack never replays exactly, and part of the base cannot be seen: the
traps, the hidden teslas and what waits in the clan castle. A person's taps
are not exact either. So after a 3-star is found the plan is tuned to hold up
in several *scenarios* (see `Scenario`: another sim seed and, on request,
another random placement of the traps and hidden buildings, another set of
castle defenders, taps that are a little off). A plan picked as the best of
many on a few scenarios is seldom as good elsewhere as it was there, so the
tuning draws new scenarios as it goes, and the plan that is kept is picked
among the best few on scenarios none of them was tuned on. The final plan is
then checked in yet other scenarios; each rate comes with a 90 % interval,
because 20 runs pin a rate down to about +-10 points only.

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
`solve` adds one extra key, "solver", with how the plan was found: among
others "army" (the label of the army it chose, e.g. "air" or "mixed +1" for
one change to the mixed army), "armies" (every army it tried), the flags for
what it was not allowed to look at ("hidden_traps", "hidden_teslas",
"unknown_castle", "tap_error"), and the checks on further sim seeds
"robustness" (the layout as it is), "robustness_random_traps",
"robustness_random_hidden", "robustness_castle", "robustness_taps" and
"robustness_everything", each with its "three_star_rate", its 90 % interval
"three_star_interval", the stars run by run and the slowest 3-star; "pick"
says how the plan was picked among the best few.

Hero abilities are a second list, "abilities", left out when it is empty:

    "abilities": [{"t": 31.5, "hero": "barbarian_king", "hp_below": 0.5}]

"Use this hero's ability at `t` seconds, or as soon as his hit points fall
below the share `hp_below` of his full hit points, whichever comes first"
(`hp_below` 0 or absent: at `t` only). A hero who is not on the field yet uses
it as soon as he is; one who has fallen already never does (the simulator's
own rule then decides what his unused ability still does).

A hero who can be set to another mode is named in a third entry,
"hero_modes", left out when every hero is in his usual one:

    "hero_modes": {"grand_warden": "air"}

(the Grand Warden flies with the army instead of walking; the solver sets
him to air with an army of fliers, `default_hero_modes`).

The attacker's own clan castle troops are a fourth entry, "castle_troops",
as [name, level] pairs (left out when there are none). The army's siege
machine carries them and lets them out where it breaks apart; "castle_release"
says when to open it sooner (the game's button), at `t` seconds or as soon as
the machine falls below the share `hp_below` of its hit points:

    "castle_troops": [["electro_dragon", 3], ["balloon", 8], ["balloon", 8]],
    "castle_release": {"t": 41.5, "hp_below": 0.0}

Without a siege machine in the army they are put down with a drop of their
own, a deploy whose "troop" is "clan_castle". From town hall 10 on the
solver asks for the troops `castle_for` picks for its army (`solve`'s
castle_troops).

A drop the game refuses, because the point turned out to be too close to a
building nobody could see, goes to the nearest point where it is allowed
(what a person does when a tap is refused). `replay_plan(strict=True)` raises
instead.

A deploy may name no point but say "cleanup" instead:

    {"t": 45.0, "troop": "electro_dragon", "cleanup": true}

"At 45 s, drop it next to the biggest group of buildings still standing" (of
defenses, for a unit that only goes for defenses), at the edge point nearest
them (`cleanup_spot`). A person holds such troops back and looks at the base
before dropping them; the point is worked out in each replay, so the same
plan sends them wherever that attack left buildings up.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import numpy as np

from . import env as env_mod
from . import stats
from .env import ClashAttackEnv
from .world import ATTACK_DURATION, MAP_SIZE, RING, TICK, AttackResult, Placement, World

# The solver's clock. Budgets and reported seconds count the time the machine
# was awake: a laptop that sleeps in the middle of a solve does not use up a
# stage's budget (the wall clock would), and the time slept is reported on its
# own (`solve`'s "slept_s"). The same clock in every process, so a worker can
# tell when a task's deadline has passed.
_now = time.monotonic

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
              deploys: Iterable[dict], result: AttackResult | dict | None = None,
              abilities: Iterable[dict] | None = None,
              hero_modes: dict[str, str] | None = None,
              castle_troops: Iterable | None = None,
              castle_release: dict | None = None, pets: dict[str, str] | None = None) -> dict:
    """Build a plan dict in the shared format, with plain JSON types."""
    if isinstance(result, AttackResult):
        result = result_dict(result)
    if isinstance(troop_level, dict):
        troop_level = {str(k): int(v) for k, v in troop_level.items()}
    else:
        troop_level = int(troop_level)
    plan = {
        "army": {str(k): int(v) for k, v in army.items()},
        "troop_level": troop_level,
        "sim_seed": int(sim_seed),
        "deploys": [_deploy_dict(d) for d in deploys],
    }
    abilities = [{"t": _seconds(_tick(a["t"])), "hero": str(a["hero"]),
                  "hp_below": round(float(a.get("hp_below", 0.0)), 3)} for a in abilities or ()]
    if abilities:
        plan["abilities"] = abilities
    if hero_modes:
        plan["hero_modes"] = {str(k): str(v) for k, v in hero_modes.items()}
    if pets:
        plan["pets"] = {str(k): str(v) for k, v in pets.items()}
    castle = _castle_list(castle_troops)
    if castle:
        plan["castle_troops"] = [list(item) for item in castle]
        if castle_release is not None:
            plan["castle_release"] = {"t": _seconds(_tick(castle_release["t"])),
                                      "hp_below": round(float(castle_release.get("hp_below", 0.0)), 3)}
    plan["result"] = result
    return plan


def _deploy_dict(d: dict) -> dict:
    """A deploy in plain JSON types: a point, or "cleanup" (see the module's
    docstring)."""
    out = {"t": _seconds(_tick(d["t"])), "troop": str(d["troop"])}
    if d.get("cleanup") or isinstance(d.get("x"), str):
        out["cleanup"] = True
    else:
        out["x"], out["y"] = _coord(d["x"]), _coord(d["y"])
    return out


def _castle_list(items: Iterable | None) -> tuple:
    """Clan castle troops as a tuple of (name, level) pairs, from names,
    [name, level] pairs or {"name", "level"} dicts (a missing level: 0, the
    best the attacker's town hall allows)."""
    out = []
    for item in items or ():
        if isinstance(item, str):
            out.append((item, 0))
        elif isinstance(item, dict):
            out.append((str(item["name"]), int(item.get("level") or 0)))
        else:
            out.append((str(item[0]), int(item[1]) if len(item) > 1 and item[1] else 0))
    return tuple(out)


def _castle_for_world(castle: Iterable | None) -> list:
    """The castle troops as `World(castle_troops=...)` takes them."""
    return [name if not level else [name, level] for name, level in _castle_list(castle)]


def plan_from_events(army: dict[str, int], troop_level: Levels, sim_seed: int,
                     events: Iterable[tuple], result: AttackResult | dict | None = None,
                     hero_modes: dict[str, str] | None = None,
                     castle_troops: Iterable | None = None, pets: dict[str, str] | None = None) -> dict:
    """A plan from the search's events: drops (tick, unit, x, y), ability
    uses (tick, hero, None, share of hit points) and the opening of the siege
    machine that carries the clan castle troops (tick, "clan_castle", None,
    share of its hit points)."""
    events = list(events)
    release = next(({"t": _seconds(e[0]), "hp_below": float(e[3] or 0.0)} for e in events
                    if e[2] is None and e[1] == CASTLE), None)
    return make_plan(army, troop_level, sim_seed, _events_to_deploys(events), result,
                     _events_to_abilities(events), hero_modes, castle_troops, release, pets)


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
    lines = []          # (seconds, order written, text)
    deploys = plan["deploys"]
    for hero, mode in plan.get("hero_modes", {}).items():
        lines.append((-1.0, -1, f"before:  set {hero} to {mode} mode"))
    for hero, pet in plan.get("pets", {}).items():
        lines.append((-1.0, -1, f"before:  {hero} brings the pet {pet}"))
    if plan.get("castle_troops"):
        lines.append((-1.0, -1, f"before:  clan castle troops: {castle_text(plan['castle_troops'])}"))
    rel = plan.get("castle_release")
    if rel:
        text = f"{rel['t']:6.1f}s  open the siege machine: the clan castle troops come out"
        if rel.get("hp_below", 0) > 0:
            text += f" (sooner if it is below {rel['hp_below'] * 100:.0f}% of its hit points)"
        lines.append((rel["t"], len(deploys), text))
    for a in plan.get("abilities", ()):
        text = f"{a['t']:6.1f}s  {a['hero']}: use the ability"
        if a.get("hp_below", 0) > 0:
            text += f" (sooner if the hero is below {a['hp_below'] * 100:.0f}% of full hit points)"
        lines.append((a["t"], len(deploys), text))
    i = 0
    while i < len(deploys):
        j = i
        while (j + 1 < len(deploys) and deploys[j + 1]["troop"] == deploys[i]["troop"]
               and bool(deploys[j + 1].get("cleanup")) == bool(deploys[i].get("cleanup"))
               and _tick(deploys[j + 1]["t"]) - _tick(deploys[j]["t"]) <= 10):
            j += 1
        run = deploys[i:j + 1]
        first, last = run[0], run[-1]
        when = f"{first['t']:6.1f}s"
        if len(run) > 1 and last["t"] > first["t"]:
            when += f" to {last['t']:.1f}s"
        if first.get("cleanup"):
            lines.append((first["t"], i, f"{when}  {len(run)}x {first['troop']} next to the biggest group "
                                         "of buildings still standing (at the edge nearest them)"))
            i = j + 1
            continue
        tiles = [(d["x"], d["y"]) for d in run]
        if len(set(tiles)) == 1:
            where = f"at ({first['x']}, {first['y']})"
        elif _on_a_line(tiles):
            where = f"along the line ({first['x']}, {first['y']}) to ({last['x']}, {last['y']})"
        else:
            where = "at " + ", ".join(f"({x}, {y})" for x, y in tiles)
        lines.append((first["t"], i, f"{when}  {len(run)}x {first['troop']} {where}"))
        i = j + 1
    return [text for _, _, text in sorted(lines, key=lambda row: row[:2])]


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


def gear_levels(army: dict[str, int], troop_level: Levels, th_level: int | None) -> dict[str, int]:
    """The levels of the equipment the army's heroes carry: as written in a
    `troop_level` dict under each piece's name, else the best the blacksmith
    of `th_level` allows (what the env gives them)."""
    out = {}
    for name in army:
        if not stats.is_hero(name):
            continue
        for piece in stats.equipment_names(name):
            if isinstance(troop_level, dict) and piece in troop_level:
                out[piece] = int(troop_level[piece])
            elif th_level is not None:
                out[piece] = int(stats.equipment_level_at_th(piece, th_level))
    return out


_TH_OF: dict[int, tuple[list, int | None]] = {}


def _th_of(layout: list[Placement]) -> int | None:
    """`th_level_of`, remembered for the layouts a search keeps using."""
    hit = _TH_OF.get(id(layout))
    if hit is not None and hit[0] is layout:
        return hit[1]
    if len(_TH_OF) > 256:
        _TH_OF.clear()
    th = th_level_of(layout)
    _TH_OF[id(layout)] = (layout, th)
    return th


def new_world(layout: list[Placement], army: dict[str, int], troop_level: Levels,
              sim_seed: int, hero_modes: dict[str, str] | None = None,
              castle_troops: Iterable | None = None, pets: dict[str, str] | None = None) -> World:
    """A world for one attack. Heroes carry the equipment the env gives them
    at the layout's town hall unless `troop_level` names its levels.
    `hero_modes` sets a hero's mode ({"grand_warden": "air"}: he flies).
    `castle_troops` are the attacker's clan castle troops (names or
    [name, level]; without a level, the best his town hall allows): the
    army's siege machine carries them, else a "clan_castle" drop puts them
    down. `pets` pairs heroes with pets ({"archer_queen": "unicorn"});
    left out, each hero brings the one `stats.default_pets` gives him (town
    hall 14 on)."""
    army = {k: v for k, v in army.items() if v > 0}
    levels = unit_levels(army, troop_level)
    if any(stats.is_hero(n) for n in army):
        levels.update(gear_levels(army, troop_level, _th_of(layout)))
    modes = {k: v for k, v in (hero_modes or {}).items() if army.get(k)}
    extra = {}
    if modes:
        extra["hero_modes"] = modes
    if castle_troops:
        extra["castle_troops"] = _castle_for_world(castle_troops)
    if pets is not None:
        extra["pets"] = {k: v for k, v in pets.items() if army.get(k)}
    return World(layout, army, levels, seed=sim_seed, **extra)


def default_hero_modes(army: dict[str, int], troop_level: Levels = 1) -> dict[str, str]:
    """The modes to set the army's heroes to: a hero that can fly (the Grand
    Warden) flies with an army that is mostly fliers, so that he keeps up
    with them and his aura covers them; he walks with the others."""
    modes = {}
    air = ground = 0
    for name, n in army.items():
        if n <= 0 or stats.is_spell(name) or stats.is_hero(name):
            continue
        st = stats.troop(name)
        if st.flying:
            air += n * st.housing
        else:
            ground += n * st.housing
    for name, n in army.items():
        if n > 0 and stats.is_hero(name) and "air" in stats.hero_modes(name) and air > ground:
            modes[name] = "air"
    return modes


def _coord(v):
    """A deploy coordinate as the sim reads it: a whole number names a tile
    (its center), a float is the exact point."""
    return int(v) if isinstance(v, (int, np.integer)) else float(v)


# An event is one thing the attacker does, as the search and the replays pass
# it around: a drop (tick, unit, x, y), or the use of a hero's ability
# (tick, hero, None, share): at that tick, or sooner if his hit points fall
# below that share of his full hit points. A cleanup drop is (tick, unit,
# CLEANUP, None): the point is worked out when it is due (`cleanup_spot`);
# a tap error on it is (tick, unit, CLEANUP, (dx, dy)).
Event = tuple
CLEANUP = "cleanup"


def _plan_events(plan: dict) -> list[Event]:
    events = [(_tick(d["t"]), d["troop"], CLEANUP, None) if d.get("cleanup") else
              (_tick(d["t"]), d["troop"], _coord(d["x"]), _coord(d["y"])) for d in plan["deploys"]]
    events += [(_tick(a["t"]), a["hero"], None, float(a.get("hp_below", 0.0)))
               for a in plan.get("abilities", ())]
    rel = plan.get("castle_release")
    if rel and plan.get("castle_troops"):
        events.append((_tick(rel["t"]), CASTLE, None, float(rel.get("hp_below", 0.0))))
    # Stable: events on the same tick keep the order they were written in,
    # drops before abilities.
    return sorted(events, key=lambda e: e[0])


def _events_to_deploys(events: Iterable[Event]) -> list[dict]:
    return [{"t": _seconds(tick), "troop": troop, "cleanup": True} if isinstance(x, str) else
            {"t": _seconds(tick), "troop": troop, "x": x, "y": y}
            for tick, troop, x, y in events if x is not None]


def _events_to_abilities(events: Iterable[Event]) -> list[dict]:
    return [{"t": _seconds(tick), "hero": hero, "hp_below": float(share or 0.0)}
            for tick, hero, x, share in events if x is None and hero != CASTLE]


def _nearest_allowed(w: World, name: str, x, y, reach: float = 10.0) -> tuple[float, float] | None:
    """The point nearest (x, y) where `name` may be dropped right now (None
    if there is none within `reach` tiles)."""
    fx = x + 0.5 if isinstance(x, (int, np.integer)) else float(x)
    fy = y + 0.5 if isinstance(y, (int, np.integer)) else float(y)
    ok = np.argwhere(w.deploy_mask(name, ring=True))
    if not len(ok):
        return None
    d = (ok[:, 0] - RING + 0.5 - fx) ** 2 + (ok[:, 1] - RING + 0.5 - fy) ** 2
    k = int(d.argmin())
    if d[k] > reach * reach:
        return None
    ti, tj = int(ok[k, 0]) - RING, int(ok[k, 1]) - RING
    return min(max(fx, ti + 0.1), ti + 0.9), min(max(fy, tj + 0.1), tj + 0.9)


def _drop(w: World, name: str, x, y) -> bool:
    """Drop one unit. A point the game refuses (too close to a building that
    was not known, or a tap that slipped) becomes the nearest allowed one."""
    if w.deploy(name, x, y):
        return True
    if name != CASTLE and w.army_left.get(name, 0) <= 0:
        return False
    spot = _nearest_allowed(w, name, x, y)
    return spot is not None and w.deploy(name, *spot)


# Buildings this near one another count as one group for a cleanup drop
# (`cleanup_spot`), in tiles.
CLEANUP_GROUP = 8.0


def cleanup_spot(w: World, name: str) -> tuple[float, float] | None:
    """Where a person drops `name` to clean up: next to the biggest group of
    buildings still standing (defenses only for a unit that goes for
    defenses, while any stand), a group further from the edge counting for
    less, at the allowed point nearest it. None if nothing stands or nothing
    is allowed."""
    stand = [b for b in w.buildings if b.hp > 0 and not b.is_wall and not b.stats.is_trap
             and not b.hidden and b.stats.hp > 0]
    if stats.is_spell(name) or not stand:
        return None
    if name != CASTLE and stats.troop(name).targets == "defenses":
        stand = [b for b in stand if b.stats.is_defense] or stand
    ok = np.argwhere(w.deploy_mask(name, ring=True)).astype(float) - RING + 0.5
    if not len(ok):
        return None
    pts = np.array([(b.x + b.stats.size / 2, b.y + b.stats.size / 2) for b in stand])
    near = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1) <= CLEANUP_GROUP ** 2
    d2 = ((pts[:, None, :] - ok[None, :, :]) ** 2).sum(-1)
    closest = d2.argmin(1)
    gap = np.sqrt(d2[np.arange(len(pts)), closest])
    k = int(np.argmax(near.sum(1) / (1.0 + gap)))
    x, y = ok[closest[k]]
    return float(x), float(y)


def _deploy_event(w: World, name: str, x, y, strict: bool = False, index: int = 0, when: int = 0) -> bool:
    """Carry out one drop of a plan: at its point, or for a cleanup drop
    (`CLEANUP`) at `cleanup_spot` (plus its tap error, if any). A point the
    game refuses goes to the nearest allowed one, or raises with `strict`."""
    if isinstance(x, str):
        spot = cleanup_spot(w, name)
        if spot is None:
            return False
        dx, dy = y if y is not None else (0.0, 0.0)
        return _drop(w, name, round(spot[0] + dx, 2), round(spot[1] + dy, 2))
    if w.deploy(name, x, y):
        return True
    if strict:
        raise ValueError(f"deploy #{index} ({name} at ({x}, {y}) at "
                         f"{_seconds(when)}s) is not allowed")
    return _drop(w, name, x, y)


def _hero(w: World, name: str):
    """The attacker's hero of this name, once he is on the field."""
    for t in w.troops:
        if t.stats.hero and t.stats.name == name:
            return t
    return None


def _use_abilities(w: World, waiting: list[tuple], tick: int, heroes: dict) -> list[tuple]:
    """Use every ability whose moment has come. `waiting` holds (tick, hero,
    share of hit points); returns the ones still to come. `heroes` is a
    cache of the heroes found on the field."""
    keep = []
    for item in waiting:
        when, name, share = item
        if name == CASTLE:
            # Open the siege machine that carries the clan castle troops.
            machine = heroes.get(name)
            if machine is None:
                carrier = w.castle_carrier
                machine = heroes[name] = None if carrier is None else w.troops[carrier]
                if machine is None:
                    if any(n > 0 and stats.is_siege(k) for k, n in w.army_left.items()):
                        keep.append(item)       # not dropped yet
                    continue
            if machine.hp <= 0:
                continue
            if tick >= when or machine.hp < share * machine.stats.hp:
                w.release_castle()
            else:
                keep.append(item)
            continue
        hero = heroes.get(name)
        if hero is None:
            hero = heroes[name] = _hero(w, name)
            if hero is None:
                if w.army_left.get(name, 0) > 0:
                    keep.append(item)       # not dropped yet
                continue
        if hero.hp <= 0 or hero.ability_used:
            continue
        if tick >= when or hero.hp < share * hero.stats.hp:
            w.use_ability(name)
        else:
            keep.append(item)
    return keep


# How often a search rollout checks whether 3 stars are still possible, and
# how often a tracked one notes where the army is.
_GIVE_UP_FROM, _GIVE_UP_EVERY = 100, 25   # ticks
_TRACK_EVERY = 50


def _where(w: World, tick: int) -> tuple | None:
    """(tick, x, y of the army's middle, x, y of where it is hurt, hit points
    missing): where the attacker's live troops are, by housing space, and
    where the damage they have taken is."""
    n = sx = sy = hurt = hx = hy = 0.0
    for t in w.live_troops():
        if t.hp <= 0:
            continue
        st = t.stats
        size = st.housing or st.trap_housing or 1
        n += size
        sx += size * t.x
        sy += size * t.y
        miss = st.hp - t.hp
        if miss > 0:
            hurt += miss
            hx += miss * t.x
            hy += miss * t.y
    if not n:
        return None
    cx, cy = round(sx / n, 1), round(sy / n, 1)
    if not hurt:
        return tick, cx, cy, cx, cy, 0.0
    return tick, cx, cy, round(hx / hurt, 1), round(hy / hurt, 1), float(round(hurt))


class _PastDeadline(Exception):
    """A task's deadline passed before its attack was played out (`_play`)."""


# Ticks between looks at the clock when an attack has a deadline, and
# between looks at whether the army has reached a clan castle.
_CLOCK_EVERY = 50
_CASTLE_EVERY = 5


def _castle_spots(w: World) -> list[tuple[float, float, float]]:
    """(x, y, squared trigger radius) of each clan castle of the base."""
    return [(b.x + b.stats.size / 2, b.y + b.stats.size / 2, b.stats.trigger_radius ** 2)
            for b in w.buildings if b.stats.name == CASTLE and b.stats.trigger_radius > 0]


def _near_castle(w: World, spots: list[tuple[float, float, float]]) -> bool:
    """Is an attacking unit that brings castle troops out (not a summoned
    skeleton, CC-1) inside a clan castle's trigger radius?"""
    for t in w.live_troops():
        if t.hp > 0 and t.stats.triggers_traps:
            for cx, cy, r2 in spots:
                if (t.x - cx) ** 2 + (t.y - cy) ** 2 <= r2:
                    return True
    return False


def _play(w: World, events: Iterable[Event], potential: dict | None = None,
          strict: bool = False, track: list | None = None, deadline: float | None = None,
          castle: list | None = None) -> bool:
    """Drive a fresh world through the events, then play the attack out.

    With `potential` the attack stops as soon as 3 stars are out of reach;
    returns True if it stopped. With `strict` a drop the sim refuses raises
    ValueError; without, it goes to the nearest allowed point. `track`
    collects where the army was every few seconds (`_where`). `castle` gets
    the tick at which an attacking unit first came inside a clan castle's
    trigger radius (when its defenders come out, if it has any), looked at
    every half second. Past `deadline` (`_now()`) it raises `_PastDeadline`.
    """
    events = list(events)
    drops = [e for e in events if e[2] is not None]
    waiting = [(e[0], e[1], float(e[3] or 0.0)) for e in events if e[2] is None]
    heroes: dict = {}
    step = w.step
    tick = _tick(w.time)
    never = 1 << 30
    check = _GIVE_UP_FROM if potential is not None else never
    mark = _TRACK_EVERY if track is not None else never
    clock = 0 if deadline is not None else never
    scored = [b for b in w.buildings if not b.stats.is_wall] if potential is not None else []
    spots = _castle_spots(w) if castle is not None else []
    near = 0 if spots else never
    i, n = 0, len(drops)
    while not w.done:
        while i < n and drops[i][0] <= tick:
            when, name, x, y = drops[i]
            _deploy_event(w, name, x, y, strict, i, when)
            i += 1
        if waiting:
            waiting = _use_abilities(w, waiting, tick, heroes)
        step()
        tick += 1
        if tick >= clock:
            if _now() > deadline:
                raise _PastDeadline
            clock = tick + _CLOCK_EVERY
        if tick >= check:
            if _hopeless(w, scored, potential):
                return True
            check = tick + _GIVE_UP_EVERY
        if tick >= mark:
            here = _where(w, tick)
            if here is not None:
                track.append(here)
            mark = tick + _TRACK_EVERY
        if tick >= near:
            if _near_castle(w, spots):
                castle.append(tick)
                near = never
            else:
                near = tick + _CASTLE_EVERY
    return False


def replay_plan(layout: list[Placement], plan: dict, sim_seed: int | None = None,
                strict: bool = True) -> AttackResult:
    """Run a plan in the simulator: no env, no model, just `World`.

    Deploys and ability uses happen at the plan's times with the plan's sim
    seed (or `sim_seed` to try the same plan under a different one). With
    `strict`, a deploy the sim refuses (red zone, unit not in the army) raises
    ValueError; without, it goes to the nearest point where it is allowed.
    """
    seed = plan["sim_seed"] if sim_seed is None else sim_seed
    w = new_world(layout, plan["army"], plan["troop_level"], seed, plan.get("hero_modes"),
                  plan.get("castle_troops"), plan.get("pets"))
    _play(w, _plan_events(plan), strict=strict)
    return w.result()


class PlanAgent:
    """Plays a plan back inside an env from `plan_env`, for `record_episode`.

    The env's own deploy actions cannot place a troop on an arbitrary tile at
    an arbitrary tick, so this agent drops the troops on `env.world` itself
    and then tells the env to wait (one tick per step in a `plan_env`).
    """

    def __init__(self, plan: dict):
        events = _plan_events(plan)
        self.drops = [e for e in events if e[2] is not None]
        self.abilities = [(e[0], e[1], float(e[3] or 0.0)) for e in events if e[2] is None]
        self._next = 0
        self._waiting = list(self.abilities)
        self._heroes: dict = {}

    def act(self, env: ClashAttackEnv) -> int:
        w = env.world
        now = _tick(w.time)
        if now == 0 and not w.troops and not w.spells_cast:
            # A fresh episode.
            self._next, self._waiting, self._heroes = 0, list(self.abilities), {}
        while self._next < len(self.drops) and self.drops[self._next][0] <= now:
            _, troop, x, y = self.drops[self._next]
            _deploy_event(w, troop, x, y)
            self._next += 1
        if self._waiting:
            self._waiting = _use_abilities(w, self._waiting, now, self._heroes)
        return 0  # wait


class PlanRecordingEnv(ClashAttackEnv):
    """`ClashAttackEnv` that knows its sim seed and writes down every deploy.

    When an episode ends, `info["plan"]` holds that episode as a plan, so the
    plan survives the trip back from a subprocess env. Spells are deploys too,
    and a hero's ability is written down when it is used.
    `sim_seed=None` draws a new sim seed every episode; a number pins it.
    """

    def __init__(self, *args, sim_seed: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pinned_sim_seed = sim_seed
        self.sim_seed: int | None = None
        self.deploys: list[dict] = []
        self.abilities: list[dict] = []

    def _world_seed(self) -> int:
        self.sim_seed = (super()._world_seed() if self._pinned_sim_seed is None
                         else int(self._pinned_sim_seed))
        return self.sim_seed

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        out = super().reset(seed=seed, options=options)
        w = self.world
        self.deploys = deploys = []
        self.abilities = abilities = []
        inner, inner_use = w.deploy, w.use_ability

        def use_ability(name: str) -> bool:
            ok = inner_use(name)
            if ok:
                abilities.append({"t": _seconds(_tick(w.time)), "hero": name})
            return ok

        def deploy(name: str, x: float, y: float) -> bool:
            if name != CASTLE and w.army_left.get(name, 0) <= 0:
                return use_ability(name)    # a second tap on a hero is his ability
            ok = inner(name, x, y)
            if ok:
                deploys.append({"t": _seconds(_tick(w.time)), "troop": name,
                                "x": _coord(x), "y": _coord(y)})
            return ok

        w.deploy, w.use_ability = deploy, use_ability
        return out

    # Set by `plan_env` when the plan opens the siege machine at a moment of
    # its own: the env must not play the attack out once the army is down
    # while the clan castle troops still wait inside.
    hold_castle = False

    def _advance(self, ticks: int | None) -> None:
        if ticks is None and self.hold_castle and _castle_waiting(self.world):
            return      # one wait at a time until the machine is opened
        super()._advance(ticks)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            info = dict(info)
            info["plan"] = self.plan()
        return obs, reward, terminated, truncated, info

    def plan(self) -> dict:
        """The current episode so far, as a plan."""
        levels = {name: self.troop_levels.get(name, 1) for name in self.army}
        return make_plan(self.army, levels, self.sim_seed, self.deploys, self.world.result(),
                         self.abilities, self.hero_modes, self.castle_troops,
                         pets=getattr(self.world, "pets", None))


def _make_env(layout: list[Placement], army: dict[str, int], troop_level: Levels,
              sim_seed: int | None = None, hero_modes: dict[str, str] | None = None,
              castle_troops: Iterable | None = None, pets: dict[str, str] | None = None,
              **kwargs) -> PlanRecordingEnv:
    army = {k: v for k, v in army.items() if v > 0}
    th = th_level_of(layout)
    if castle_troops:
        kwargs["castle_troops"] = _castle_for_world(castle_troops)
    if pets is not None:
        kwargs["pets"] = dict(pets)
    e = PlanRecordingEnv(th_level=th or 1, army=army, troop_level=1,
                         fixed_layout=layout, sim_seed=sim_seed, hero_modes=hero_modes, **kwargs)
    # Exactly the levels `new_world` uses, so env episodes and replays agree:
    # nothing for the units the army does not bring (the troops a hero's
    # ability summons then come at the town hall's level, as in `new_world`).
    e.troop_levels = {**unit_levels(army, troop_level), **gear_levels(army, troop_level, th)}
    return e


def plan_env(layout: list[Placement], plan: dict) -> PlanRecordingEnv:
    """An env set up to play `plan` back with a `PlanAgent`: the plan's army,
    levels and sim seed, and one sim tick per wait action."""
    e = _make_env(layout, plan["army"], plan["troop_level"], sim_seed=plan["sim_seed"],
                  hero_modes=plan.get("hero_modes"), castle_troops=plan.get("castle_troops"),
                  pets=plan.get("pets"), wait_seconds=TICK)
    e.hold_castle = bool(plan.get("castle_troops") and plan.get("castle_release"))
    return e


def record_plan(layout: list[Placement], plan: dict, label: str = "plan") -> dict:
    """Play a plan through the env and return a replay dict for the viewer."""
    from .replay import record_episode
    return record_episode(plan_env(layout, plan), PlanAgent(plan), 0, label)


# ------------------------------------------------- what cannot be seen
#
# An attacker never sees the defender's traps or hidden teslas, and does not
# know what is in the clan castle. A plan that was tuned on a layout file
# that spells these out knows something a player could not. The solver can
# instead score a plan on bases where they were filled in at random.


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


# What real bases say about where traps and hidden teslas go. The parser's
# labels of 23 real town hall 4-7 bases (`data/labels`, traps and teslas
# marked where they really were) were scored under these weights:
#
# - Each trap on its own: the weights below put a real bomb or spring trap
#   on a tile about 5x likelier than a uniform guess over the free tiles does
#   (log-likelihood -4.8 against -6.4 a trap). A log-linear model fit to the
#   same labels (13 features, one base left out at a time) did a little
#   better on those (-4.5) and no better on the other traps or on the
#   fixtures. Giant bombs: 3x likelier on a tile next to a wall (-3.40 ->
#   -3.18). Air traps near air defenses: no gain beyond "near a defense"
#   (the bases put every kind of trap there).
# - A base has a style: real bases keep all their traps tight in the core or
#   spread them out, far more than drawing each trap on its own allows (the
#   real traps' mean depth fell outside the middle 80 % of independent draws
#   on 16 of 23 bases). A per-base depth exponent of 1, 2, 4 or 8 raises the
#   likelihood of a base's whole set of traps by 0.15 nats a trap (about 20x
#   for a base with 20 traps). Clustering around one defense did not help.
# - Hidden teslas: deep in the core (`_core` squared), next to walls and
#   between defenses: -3.57 -> -2.54 a tesla on the real bases (2.8x), -4.31
#   -> -3.49 on the fixtures.
#
# The fixture bases (bases/, `layouts`) place their traps by a rule of their
# own: next to a building, not bunched, deeper by a per-base style, more in
# front of doors. Scored the same way (a trap at a time, the styles mixed),
# the fixtures' real traps are -5.70 a trap under the weights above and
# -5.39 under the generator's own rule (`layouts.sample_traps`; -5.41 with
# the anchor read from the layout; doors add nothing measurable, they are
# only in funnel bases). On the 38 labelled real bases with traps it is the
# other way round: -4.75 above, -5.0 under the generator's rule. So half the
# trap placements (`GENERATOR_TRAPS`) follow the generator's rule and half
# the weights above: a plan has to hold up against both.
TRAP_DEPTHS = (1, 2, 4, 8)      # depth exponents of the trap styles (`sample_traps`)
GENERATOR_TRAPS = 0.5           # share of trap placements drawn by `layouts.sample_traps`
# The same for the hidden teslas: the fixtures' teslas are -1.6 to -2.4 nats
# a tesla under the generators' rule (`layouts.sample_hidden`) and -3.0 to
# -6.0 under the weights below (`_hidden_weights`, TH13-17), so half the
# placements follow the generators' rule.
GENERATOR_HIDDEN = 0.5          # share of hidden building placements drawn by `layouts.sample_hidden`


def _trap_weights(base: list[Placement], depth: float = 4) -> np.ndarray:
    """How likely a defender is to hide a trap on each tile of a base without
    traps: 0 where something stands or nothing is near, more next to
    buildings, in the lanes troops are squeezed through, close to the
    defenses and the town hall, and far more deep inside the base (`_core`
    to the power `depth`: higher keeps the traps tighter in the core)."""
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
    weight = weight * (1.0 + 2.0 * lane) * (1.0 + 2.0 * hot) * _core(base) ** depth
    weight[taken] = 0.0
    if not weight.any():
        weight = (~taken).astype(float)
    return weight


def _by_walls(base: list[Placement]) -> np.ndarray:
    """True on the tiles next to (or on) a wall."""
    walls = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for p in base:
        st = stats.building(p.name, p.level)
        if st.is_wall:
            walls[p.x:p.x + st.size, p.y:p.y + st.size] = True
    return _grow(walls, 1)


def _between_defenses(base: list[Placement], reach: float = 4.0) -> np.ndarray:
    """True on the tiles within `reach` tiles of the edges of two defenses or more."""
    xs, ys = np.meshgrid(np.arange(MAP_SIZE) + 0.5, np.arange(MAP_SIZE) + 0.5, indexing="ij")
    count = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.int16)
    for p in base:
        st = stats.building(p.name, p.level)
        if st.is_defense and not st.is_trap:
            h = st.size / 2
            count += np.hypot(xs - p.x - h, ys - p.y - h) <= h + reach
    return count >= 2


def _core(base: list[Placement]) -> np.ndarray:
    """How deep inside the base each tile is: 1.05 at the middle of its
    buildings, 0.05 at the farthest building and beyond.

    Traps go deep: on the hand-made fixture bases (TH4-7) traps sit at 0.42
    of the way from the middle to the farthest building on average, giant
    bombs too; trap weights without this factor put them at 0.65 (giant
    bombs at 0.86), with its fourth power at 0.45 (giant bombs at 0.50)."""
    centers = []
    for p in base:
        st = stats.building(p.name, p.level)
        if not st.is_wall and not st.is_trap:
            centers.append((p.x + st.size / 2, p.y + st.size / 2))
    if not centers:
        return np.ones((MAP_SIZE, MAP_SIZE))
    pts = np.array(centers)
    cx, cy = pts.mean(0)
    reach = float(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy).max()) + 1.0
    xs, ys = np.meshgrid(np.arange(MAP_SIZE) + 0.5, np.arange(MAP_SIZE) + 0.5, indexing="ij")
    return 0.05 + np.clip(1.0 - np.hypot(xs - cx, ys - cy) / reach, 0.0, 1.0)


def sample_traps(layout: list[Placement], seed: int, th_level: int | None = None,
                 generated: bool = False) -> list[Placement]:
    """The layout with its own traps replaced by a random plausible set.

    Every trap the town hall level allows is placed (a defender has no reason
    to leave one out), at its highest level, where a defender would hide it
    (`_trap_weights`; giant bombs likelier next to walls), no two side by
    side. Each seed also picks the base's style first: how tight in the core
    the traps are kept (`TRAP_DEPTHS`). A share of the seeds
    (`GENERATOR_TRAPS`, by a draw of their own), and every seed with
    `generated`, places them by the rule the fixture bases were made with
    instead (`layouts.sample_traps`). The same seed gives the same placement.
    """
    base = strip_traps(layout)
    th = th_level if th_level is not None else th_level_of(base)
    caps = trap_caps(th) if th is not None else {}
    if not caps:
        return base
    if generated or np.random.default_rng([int(seed), 4241]).random() < GENERATOR_TRAPS:
        from .layouts import sample_traps as generator_traps
        return generator_traps(base, th, np.random.default_rng([int(seed), 7927]))
    rng = np.random.default_rng([int(seed), 7919])
    weight = _trap_weights(base, depth=TRAP_DEPTHS[int(rng.integers(len(TRAP_DEPTHS)))])
    walls = 1.0 + 2.0 * _by_walls(base)
    out = list(base)
    # Larger traps first, while there is still room for them.
    order = sorted(caps.items(), key=lambda kv: (-stats.building(kv[0]).size, kv[0]))
    for name, (count, level) in order:
        size = stats.building(name).size
        for _ in range(count):
            w = _footprint_weights(weight * walls if name == "giant_bomb" else weight, size)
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


def strip_hidden(layout: list[Placement]) -> list[Placement]:
    """The layout without the buildings an attacker cannot see (hidden teslas)."""
    return [p for p in layout if not stats.building(p.name, p.level).hidden]


def hidden_caps(th_level: int) -> dict[str, tuple[int, int]]:
    """Hidden building name -> (how many, at what level) a town hall may own."""
    from .layouts import building_caps, max_building_level
    try:
        caps = building_caps(th_level)
    except ValueError:
        return {}
    out = {}
    for name in stats.building_names():
        n = int(caps.get(name, 0))
        if n > 0 and stats.building(name).hidden:
            top = max_building_level(name, th_level) or 1
            out[name] = (n, max(1, min(int(top), stats.max_level("building", name))))
    return out


def _outside(open_: np.ndarray) -> np.ndarray:
    """The open tiles that connect to the edge of the map through open tiles."""
    seen = np.zeros_like(open_)
    seen[0, :], seen[-1, :], seen[:, 0], seen[:, -1] = open_[0, :], open_[-1, :], open_[:, 0], open_[:, -1]
    while True:
        grown = seen.copy()
        grown[1:, :] |= seen[:-1, :]
        grown[:-1, :] |= seen[1:, :]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= open_
        if (grown == seen).all():
            return seen
        seen = grown


def red_zone_holes(layout: list[Placement]) -> np.ndarray:
    """Tiles where the buildings that can be seen would allow a drop, but that
    are cut off from the outside by the red zone. A base rarely leaves such a
    gap by accident: a hidden building in it would close it."""
    taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for p in layout:
        st = stats.building(p.name, p.level)
        if not st.is_trap and not st.hidden:
            taken[p.x:p.x + st.size, p.y:p.y + st.size] = True
    allowed = ~_grow(taken, 1)
    return allowed & ~_outside(allowed)


def _hidden_weights(seen: list[Placement]) -> np.ndarray:
    """How likely a defender is to have a hidden building on each tile of a
    base (given without its hidden buildings): 0 where something stands or
    nothing is near, more inside the walls, near the defenses and the town
    hall, deep in the core, next to walls and between two defenses, and far
    more in a gap in the red zone that nothing else explains."""
    n = MAP_SIZE
    taken = np.zeros((n, n), dtype=bool)   # buildings, walls and traps
    walls = np.zeros((n, n), dtype=bool)
    solid = np.zeros((n, n), dtype=bool)   # buildings only
    hot = np.zeros((n, n), dtype=bool)
    for p in seen:
        st = stats.building(p.name, p.level)
        x1, y1 = p.x + st.size, p.y + st.size
        taken[p.x:x1, p.y:y1] = True
        if st.is_trap:
            continue
        if st.is_wall:
            walls[p.x:x1, p.y:y1] = True
            continue
        solid[p.x:x1, p.y:y1] = True
        if st.is_defense or st.category == "town_hall":
            hot[max(p.x - 4, 0):x1 + 4, max(p.y - 4, 0):y1 + 4] = True
    built = solid | walls
    inside = ~built & ~_outside(~built)            # walled in
    weight = (1.0 * _grow(solid, 2) + 0.5 * _grow(built, 1)) \
        * (1.0 + 1.0 * hot) * (1.0 + 3.0 * inside) * (1.0 + 40.0 * red_zone_holes(seen))
    # Deep in the core, by the walls and between defenses (fit to real bases,
    # see TRAP_DEPTHS).
    weight = weight * _core(seen) ** 2 * (1.0 + 1.0 * _grow(walls, 1)) \
        * (1.0 + 1.0 * _between_defenses(seen))
    weight[taken] = 0.0
    if not weight.any():
        weight = (~taken).astype(float)
    return weight


def sample_hidden(layout: list[Placement], seed: int, th_level: int | None = None,
                  generated: bool = False) -> list[Placement]:
    """The layout with its hidden buildings replaced by a random plausible set.

    Every hidden building the town hall level allows is placed, at its
    highest level, on free ground where a defender would put it
    (`_hidden_weights`). A share of the seeds (`GENERATOR_HIDDEN`, by a draw
    of their own), and every seed with `generated`, places them the way the
    fixture bases were made instead (`layouts.sample_hidden`). The same seed
    gives the same placement. The new buildings come after the ones that can
    be seen and before the traps.
    """
    seen = strip_hidden(layout)
    th = th_level if th_level is not None else th_level_of(seen)
    caps = hidden_caps(th) if th is not None else {}
    if not caps:
        return seen
    if generated or np.random.default_rng([int(seed), 4243]).random() < GENERATOR_HIDDEN:
        from .layouts import sample_hidden as generator_hidden
        return generator_hidden(seen, th, np.random.default_rng([int(seed), 7933]))
    weight = _hidden_weights(seen)
    rng = np.random.default_rng([int(seed), 104729])
    placed = []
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
            placed.append(Placement(name, x, y, level))
            weight[x:x + size, y:y + size] = 0.0
    is_trap = [stats.building(p.name, p.level).is_trap for p in seen]
    return ([p for p, trap in zip(seen, is_trap) if not trap] + placed
            + [p for p, trap in zip(seen, is_trap) if trap])


# A screenshot parser misses buildings: on twelve real town hall 10-13
# screenshots, each parsed without its own examples (round 9), 57 buildings
# other than walls were missed outright (not read as something else), about
# five a base, defenses among them. A plan made on the parse alone may leave
# such a building standing, or walk into its fire. So the solver can try
# plans on versions of the base with what the parse lacks put back
# (`sample_missing`): for each kind of building, as many as the town hall
# allows less as many as were found, each with the chance below. On those
# pictures 58 of the 81 pieces counted that way were really there (the rest:
# buildings the bases did not have, or ones cut off by the picture's edge).
# All 57 missed buildings stood on ground the parse left free of other
# buildings (walls and traps aside); where on that ground was told no better
# by a fit to eleven features (nearby buildings and walls, depth in the base,
# the map's edge, a snug gap) than by a uniform draw, one base left out at a
# time, so the draw is uniform.
MISSING_SHARE = 0.7


def missing_caps(layout: list[Placement], th_level: int | None = None) -> dict[str, tuple[int, int]]:
    """Building name -> (how many the town hall allows beyond the ones in the
    layout, at what level), for the kinds a screenshot shows and the
    simulator models: no walls, traps, hidden buildings, hero banners or
    town hall. The level is the highest of the ones found, else the town
    hall's highest."""
    from .layouts import building_caps, max_building_level
    th = th_level if th_level is not None else th_level_of(layout)
    try:
        caps = building_caps(th) if th is not None else {}
    except ValueError:
        return {}
    known = set(stats.building_names())
    out = {}
    for name, cap in sorted(caps.items()):
        if name not in known or name in ("wall", "town_hall"):
            continue
        st = stats.building(name)
        if st.is_wall or st.is_trap or st.hidden or st.category == "banner":
            continue
        found = [p.level for p in layout if p.name == name]
        if int(cap) > len(found):
            top = max(found) if found else (max_building_level(name, th) or 1)
            out[name] = (int(cap) - len(found), max(1, min(int(top), stats.max_level("building", name))))
    return out


def sample_missing(layout: list[Placement], seed: int, th_level: int | None = None,
                   share: float = MISSING_SHARE) -> list[Placement]:
    """The layout with some of what a parse of it may have missed put back.

    Each building `missing_caps` names is there with chance `share`, on a
    spot drawn uniformly among the footprints that cover no other building
    (walls, traps and hidden buildings there make way; hero banners do
    not). Larger ones first.
    The same seed gives the same layout."""
    caps = missing_caps(layout, th_level)
    if not caps:
        return layout
    rng = np.random.default_rng([int(seed), 6151])
    solid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for p in layout:
        st = stats.building(p.name, p.level)
        if not (st.is_wall or st.is_trap or st.hidden):
            solid[p.x:p.x + st.size, p.y:p.y + st.size] = True
    added = []
    order = sorted(caps.items(), key=lambda kv: (-stats.building(kv[0]).size, kv[0]))
    for name, (count, level) in order:
        size = stats.building(name, level).size
        for _ in range(count):
            if rng.random() >= share:
                continue
            free = _footprint_weights((~solid).astype(float), size) >= 1.0
            spots = np.flatnonzero(free)
            if not len(spots):
                break
            x, y = divmod(int(spots[int(rng.integers(len(spots)))]), MAP_SIZE)
            added.append(Placement(name, x, y, level))
            solid[x:x + size, y:y + size] = True
    if not added:
        return layout
    taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for p in added:
        size = stats.building(p.name, p.level).size
        taken[p.x:p.x + size, p.y:p.y + size] = True
    kept = []
    for p in layout:
        size = stats.building(p.name, p.level).size
        if not taken[p.x:p.x + size, p.y:p.y + size].any():
            kept.append(p)
    # Before the traps and hidden buildings, as in a layout file.
    under = [stats.building(p.name, p.level).is_trap or stats.building(p.name, p.level).hidden for p in kept]
    return ([p for p, u in zip(kept, under) if not u] + added + [p for p, u in zip(kept, under) if u])


CASTLE = "clan_castle"   # the building whose `Placement.troops` are defending troops
HERO_HALL = "hero_hall"  # where the defending heroes stand


def castle_fills(th_level: int, capacity: int) -> list[list[list]]:
    """Sets of defending troops a clan castle of this capacity may well hold
    at a town hall, each as a `Placement.troops` list of [name, level].

    The first is always the empty castle. The others are built from the
    troops that town hall has, at their highest level there: a crowd of the
    cheapest ranged troop, the strongest ranged troop per housing space, the
    biggest single troop that fits, and half and half.
    """
    fills: list[list[list]] = [[]]
    units = []
    for name in stats.units_at_th(th_level):
        if stats.is_spell(name) or stats.is_hero(name):
            continue
        st = stats.troop(name, stats.troop_level_at_th(name, th_level))
        # What the simulator lets out of a castle, and what fights on its own.
        if st.suicide or st.dps <= 0 or st.targets != "any" or not 0 < st.housing <= capacity:
            continue
        units.append(st)
    if not units:
        return fills
    cheap = min(units, key=lambda u: (u.housing, -u.range, -u.dps))

    def fill(parts: list[tuple]) -> list[list]:
        left, out = capacity, []
        for u, share in parts + [(cheap, 1.0)]:
            k = min(int(share * capacity), left) // u.housing
            out += [[u.name, u.level]] * k
            left -= k * u.housing
        return out

    ranged = [u for u in units if u.range >= 2.0] or units
    strong = max(ranged, key=lambda u: u.dps * (2.0 if u.splash_radius > 0 else 1.0) / u.housing)
    big = max(units, key=lambda u: (u.housing, u.hp))
    for parts in ([(cheap, 1.0)], [(strong, 1.0)], [(big, 1.0)], [(strong, 0.5)]):
        made = fill(parts)
        if made and made not in fills:
            fills.append(made)
    return fills


def castle_text(fill: Iterable) -> str:
    """"5 wizard, 2 archer" for a `Placement.troops` list."""
    counts: dict[str, int] = {}
    for item in fill or ():
        name = item if isinstance(item, str) else item["name"] if isinstance(item, dict) else item[0]
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{n} {name}" for name, n in counts.items()) or "empty"


def layout_castle_fills(layout: list[Placement], th_level: int | None = None) -> list[list[list]]:
    """`castle_fills` for the first clan castle of a layout ([] without one)."""
    th = th_level if th_level is not None else th_level_of(layout)
    for p in layout:
        if p.name == CASTLE:
            return castle_fills(th or 1, stats.building(p.name, p.level).capacity)
    return []


def fill_castles(layout: list[Placement], which: int, th_level: int | None = None) -> list[Placement]:
    """The layout with fill number `which` of `castle_fills` (0 = empty) in
    every clan castle, whatever the layout says is in it."""
    th = th_level if th_level is not None else th_level_of(layout)
    out = []
    for p in layout:
        if p.name == CASTLE:
            fills = castle_fills(th or 1, stats.building(p.name, p.level).capacity)
            troops = fills[which % len(fills)]
            # Tuples, so the simulator can use the layout as a dictionary key.
            p = replace(p, troops=tuple((name, level) for name, level in troops) or None)
        out.append(p)
    return out


class Scenario(NamedTuple):
    """One world a plan is tried in. Every field but the sim seed is None for
    "as the layout says" (and exact taps), or a number that picks one of the
    possibilities."""
    traps: int | None = None    # seed of a random trap placement (`sample_traps`)
    sim_seed: int = 0
    hidden: int | None = None   # seed of a random placement of the hidden buildings (`sample_hidden`)
    castle: int | None = None   # which set of castle defenders (`castle_fills`; 0 = empty)
    taps: int | None = None     # seed of the tap error on every drop (`jitter`)
    generated: int | None = None   # 1: traps and hidden buildings only the way the base generators place them
    missing: int | None = None  # seed of what a parse may have missed, put back (`sample_missing`)


def _scenario(sc) -> Scenario:
    """A Scenario from a Scenario or a plain (traps, sim seed, ...) tuple."""
    return Scenario(*(None if v is None else int(v) for v in sc))


# How far off a person's tap is, at most: tiles in x and in y, and seconds.
TAP_TILES, TAP_SECONDS = 0.5, 0.3


def jitter(events: Iterable[Event], seed: int, tiles: float = TAP_TILES,
           seconds: float = TAP_SECONDS) -> tuple[Event, ...]:
    """The events as a person would carry them out: every drop up to `tiles`
    off in x and in y and up to `seconds` early or late, every ability use
    up to `seconds` early or late. The same seed gives the same errors."""
    rng = np.random.default_rng([int(seed), 15485863])
    lo, hi = -RING + 0.01, MAP_SIZE + RING - 0.01
    span = int(round(seconds / TICK))
    out = []
    for tick, name, x, y in events:
        dt, dx, dy = int(rng.integers(-span, span + 1)), *rng.uniform(-tiles, tiles, 2)
        tick = max(tick + dt, 0)
        if x is None:
            out.append((tick, name, x, y))
            continue
        if isinstance(x, str):
            # A cleanup drop: off by as much from wherever it goes.
            out.append((tick, name, x, (round(float(dx), 2), round(float(dy), 2))))
            continue
        fx = x + 0.5 if isinstance(x, (int, np.integer)) else float(x)
        fy = y + 0.5 if isinstance(y, (int, np.integer)) else float(y)
        out.append((tick, name, round(min(max(fx + dx, lo), hi), 2),
                    round(min(max(fy + dy, lo), hi), 2)))
    return tuple(sorted(out, key=lambda e: e[0]))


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
    track: tuple = ()        # where the army was every few seconds (`_where`)
    castle_at: int | None = None   # tick the army first came inside a clan castle's trigger radius

    @property
    def score(self) -> float:
        """Higher is better. Stars dominate, then destruction, then partial
        damage (a smooth signal between kills); 3-star attacks are ranked by
        their margin: how early they finish and how much of the army lives."""
        s = 10.0 * self.stars + 5.0 * self.destruction + self.damage
        if self.stars == 3:
            s += 1.0 - self.time_used / ATTACK_DURATION + 0.5 * self.army_left
        return s


def _outcome(w: World, cut: bool = False, track: tuple = (), castle_at: int | None = None) -> Outcome:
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
                   alive / housing if housing else 0.0, standing, cut, track, castle_at)


# Equipment levels past the top of the data: read as the top level.
_TOP_GEAR = (1 << 10,) * 4


class _Potential(dict):
    """Unit name -> (damage per second, one-off damage): generous upper
    bounds on what one unit can still take off the base's hit points. A unit
    that is not in the army (the troops a hero's ability summons) is worked
    out when it is first asked for."""

    def __init__(self, army: dict[str, int], troop_level: Levels):
        super().__init__()
        levels = unit_levels(army, troop_level)
        # The strongest boost anything in the army can give, taken as always on.
        self.boost = 1.0
        for name, level in levels.items():
            if stats.is_spell(name):
                self.boost = max(self.boost, stats.spell(name, level).damage_mult)
            elif stats.is_hero(name):
                ab = stats.hero_ability(name, level, gear=_TOP_GEAR)
                self.boost = max(self.boost, ab.rage_mult, ab.summon_mult)
        for name, level in levels.items():
            self[name] = self._of(name, level)

    def __missing__(self, name: str) -> tuple[float, float]:
        value = self[name] = self._of(name, stats.max_level("troop", name))
        return value

    def _of(self, name: str, level: int) -> tuple[float, float]:
        if stats.is_spell(name):
            sp = stats.spell(name, level)
            if sp.percent > 0:
                # Takes a share of every building's hit points in reach: no
                # bound that is both safe and useful while it is in hand.
                return 0.0, math.inf
            rate, once = 0.0, 8.0 * max(sp.damage, 0.0)   # a bolt may hit several buildings
            if sp.summons and sp.count:
                r, o = self[sp.summons]
                rate, once = rate + sp.count * r, once + sp.count * o
            return rate, once
        st = stats.troop(name, level)
        extra = 0.0
        # What comes out of it: when it dies (a golem's golemites), or what
        # it raises while it lives (a witch's skeletons), all at once.
        for other, k in ((st.splits_into, st.splits), (st.summons, st.summon_max or st.summon)):
            if other and k:
                r, o = self[other]
                extra += k * (r + o / ATTACK_DURATION)
        if st.hero:
            st = stats.hero(name, level, gear=_TOP_GEAR)    # at full strength
            ab = stats.hero_ability(name, level, gear=_TOP_GEAR)
            if ab.summons and ab.summoned:
                extra += ab.summoned * self[ab.summons][0]
        area = 1.0 if st.splash_radius <= 0 else (2.0 if st.splash_radius < 1.0 else 4.0)
        mult = area * max(st.favorite_damage_mult if st.targets != "walls" else 1.0, 1.0)
        once = 4.0 * st.death_damage + st.damage_per_hit * mult * self.boost
        return (0.0 if st.suicide else st.dps * mult * self.boost) + extra, once


def _potential(army: dict[str, int], troop_level: Levels) -> _Potential:
    return _Potential(army, troop_level)


def _castle_waiting(w: World) -> list:
    """The attacker's clan castle troops that are not on the field yet: all of
    them until the siege machine that carries them breaks apart or falls.
    Without a siege machine they count until the end (an over-estimate, which
    is the safe side for `_hopeless`)."""
    if not w.castle_troops:
        return []
    c = w.castle_carrier
    if c is None:
        return list(w.castle_troops)
    t = w.troops[c]
    if t.hp <= 0 or any(i == c for _, i in w.siege_breaks):
        return []
    return list(w.castle_troops)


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
    # Clan castle troops still waiting in their siege machine or in hand.
    for st in _castle_waiting(w):
        rate, once = potential[st.name]
        can += rate * left + once
    need = 0.0
    for b in scored:
        if b.hp > 0:
            need += b.hp
            if need > can:
                return True
    return False


def _army_key(army: dict[str, int], troop_level: Levels,
              hero_modes: dict[str, str] | None = None, castle_troops: Iterable | None = None,
              pets: dict[str, str] | None = None) -> tuple:
    """An army, its levels, its heroes' modes, its clan castle troops and
    its heroes' pets (None: the default ones) as something to send to a
    worker and look up."""
    levels = tuple(sorted(troop_level.items())) if isinstance(troop_level, dict) else int(troop_level)
    return (tuple((k, int(v)) for k, v in army.items() if v > 0), levels,
            tuple(sorted((hero_modes or {}).items())), _castle_list(castle_troops),
            None if pets is None else tuple(sorted(pets.items())))


class _Sim:
    """One base, ready to run plans on in this process, with any army."""

    def __init__(self, layout: list[Placement], army: dict[str, int] | None = None,
                 troop_level: Levels = 1):
        self.layout = layout
        self.key = _army_key(army, troop_level) if army else None   # the army when a task names none
        self._layouts: dict[tuple, list[Placement]] = {}
        self._armies: dict[tuple, tuple] = {}

    def layout_for(self, scenario) -> list[Placement]:
        """The base as it is in a scenario."""
        sc = _scenario(scenario)
        key = (sc.traps, sc.hidden, sc.castle, sc.generated, sc.missing)
        if key not in self._layouts:
            out = self.layout
            if sc.traps is not None:
                # First: hidden buildings kept off the layout's own traps
                # would give away where those are.
                out = strip_traps(out)
            if sc.missing is not None:
                out = sample_missing(out, sc.missing)
            if sc.hidden is not None:
                out = sample_hidden(out, sc.hidden, generated=bool(sc.generated))
            if sc.traps is not None:
                out = sample_traps(out, sc.traps, generated=bool(sc.generated))
            if sc.castle is not None:
                out = fill_castles(out, sc.castle)
            self._layouts[key] = out
        return self._layouts[key]

    def seen(self, scenario) -> list[Placement]:
        """What an attacker can see of the base in a scenario: nothing that
        the scenario fills in at random."""
        sc = _scenario(scenario)
        out = self.layout
        if sc.hidden is not None:
            out = strip_hidden(out)
        if sc.traps is not None:
            out = strip_traps(out)
        if sc.castle is not None:
            out = fill_castles(out, 0)
        return out

    def setup(self, key: tuple | None) -> tuple:
        """(army, levels, potential, hero modes, castle troops, pets) for an army key."""
        key = key or self.key
        if key not in self._armies:
            items, levels, modes = key[:3]
            castle = key[3] if len(key) > 3 else ()
            pets = dict(key[4]) if len(key) > 4 and key[4] is not None else None
            army = dict(items)
            levels = dict(levels) if isinstance(levels, tuple) else levels
            self._armies[key] = (army, levels, _potential(army, levels), dict(modes), castle, pets)
        return self._armies[key]

    def world(self, scenario, key: tuple | None = None) -> World:
        sc = _scenario(scenario)
        army, levels, _, modes, castle, pets = self.setup(key)
        return new_world(self.layout_for(sc), army, levels, sc.sim_seed, modes, castle, pets)

    def run(self, task: tuple) -> list[Outcome | None]:
        """One plan (as events) in each of the given scenarios. A task is
        (events, scenarios, give up early?, army key, deadline); the key may
        be left out for the army this `_Sim` was made with, the deadline (a
        `_now()` time) for none. A scenario not played out by the deadline
        is None, and so is every one after it: a search that has run out of
        time does not wait for work it can no longer use."""
        events, scenarios, give_up = task[:3]
        key = task[3] if len(task) > 3 else None
        deadline = task[4] if len(task) > 4 else None
        potential = self.setup(key)[2] if give_up else None
        out: list[Outcome | None] = []
        for sc in scenarios:
            sc = _scenario(sc)
            if deadline is not None and _now() > deadline:
                out.append(None)
                continue
            w = self.world(sc, key)
            track: list = []
            castle: list = []
            try:
                cut = _play(w, events if sc.taps is None else jitter(events, sc.taps), potential,
                            track=track, deadline=deadline, castle=castle)
            except _PastDeadline:
                out.append(None)
                continue
            out.append(_outcome(w, cut, tuple(track), castle[0] if castle else None))
        return out


# The pool worker's own `_Sim`.
_SIM: _Sim | None = None


def _init_worker(layout) -> None:
    global _SIM
    _SIM = _Sim(layout)


def _eval_task(task: tuple) -> list[Outcome]:
    return _SIM.run(task)


class _Evaluator:
    """Runs plans in the simulator, in a process pool when workers > 1.

    One evaluator serves a whole `solve`, whatever armies it tries: starting
    the worker processes costs about as much as a few hundred attacks.
    """

    def __init__(self, layout, workers: int):
        self.sim = _Sim(layout)
        self.workers = max(int(workers), 1)
        self.pool = None
        if self.workers > 1:
            self.pool = mp.get_context("spawn").Pool(self.workers, _init_worker, (layout,))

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


def wilson(wins: int, n: int, z: float = 1.645) -> tuple[float, float]:
    """Wilson score interval for a rate of `wins` out of `n` (90 % by
    default): where the true rate is likely to be."""
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    d = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def robustness(layout: list[Placement], plan: dict, n_seeds: int = 20,
               workers: int = 1, first_seed: int = 1000, random_traps: bool = False, *,
               random_hidden: bool = False, castles: bool = False, tap_error: bool = False,
               generated: bool = False, missing: bool = False, evaluator: _Evaluator | None = None) -> dict:
    """Replay the plan under `n_seeds` other sim seeds.

    The sim seed drives the random parts of the rules (what a wall costs a
    path, how long a troop pauses between targets), which is enough to change
    targets and timing: a plan can 3-star under one seed and fall short under
    another. On top of that every run can get its own version of what an
    attacker cannot know or do exactly:

    random_traps   a random trap placement (`sample_traps`) instead of the
                   traps in the layout
    random_hidden  a random placement of the hidden buildings (`sample_hidden`)
    castles        the sets of defenders a clan castle may hold
                   (`castle_fills`, the empty castle among them), in turn
    tap_error      every drop a little off in place and time (`jitter`)
    generated      the random traps and hidden buildings placed only the
                   way the base generators place them (`layouts.sample_traps`,
                   `layouts.sample_hidden`): for a fixture base, versions of
                   it as it might have come out of its generator
    missing        what a parse of the base may have missed, put back at
                   random (`sample_missing`)
    """
    return robustness_many(layout, plan, {"": dict(random_traps=random_traps, random_hidden=random_hidden,
                                                   castles=castles, tap_error=tap_error,
                                                   generated=generated, missing=missing)},
                           n_seeds, workers, first_seed, evaluator)[""]


def robustness_many(layout: list[Placement], plan: dict, kinds: dict[str, dict], n_seeds: int = 20,
                    workers: int = 1, first_seed: int = 1000,
                    evaluator: _Evaluator | None = None, runs: dict[str, list] | None = None,
                    ) -> dict[str, dict]:
    """`robustness` for several kinds of check at once (name -> its keyword
    arguments: random_traps, random_hidden, castles, tap_error, generated, missing), all of
    them sent to the workers together so that none waits for the slowest
    run of another. With `runs`, the `Outcome` of every run is kept there,
    by the name of the check."""
    events = tuple(_plan_events(plan))
    key = _army_key(plan["army"], plan["troop_level"], plan.get("hero_modes"), plan.get("castle_troops"),
                    plan.get("pets"))
    seeds = range(first_seed, first_seed + n_seeds)
    every = []
    for name, what in kinds.items():
        fills = layout_castle_fills(layout) if what.get("castles") else []
        every.append((name, what, fills, [
            Scenario(s if what.get("random_traps") else None, s, s if what.get("random_hidden") else None,
                     i % len(fills) if fills else None, s if what.get("tap_error") else None,
                     1 if what.get("generated") else None, s if what.get("missing") else None)
            for i, s in enumerate(seeds)]))
    ev = evaluator or _Evaluator(layout, min(workers, n_seeds * max(len(kinds), 1)))
    try:
        outs = [o[0] for o in ev.map([(events, (sc,), False, key) for *_, scs in every for sc in scs])]
    finally:
        if evaluator is None:
            ev.close()
    if runs is not None:
        runs.update({name: outs[k * n_seeds:(k + 1) * n_seeds] for k, (name, *_) in enumerate(every)})
    return {name: _robustness_summary(outs[k * n_seeds:(k + 1) * n_seeds], what, fills)
            for k, (name, what, fills, _) in enumerate(every)}


def _robustness_summary(outs: list[Outcome], what: dict, fills: list) -> dict:
    """The report of one kind of check (`robustness`) from its runs."""
    n_seeds = len(outs)
    random_traps, random_hidden = what.get("random_traps"), what.get("random_hidden")
    tap_error = what.get("tap_error")
    wins = sum(o.stars == 3 for o in outs)
    drawn = "generated" if what.get("generated") else "random"
    out = {
        "seeds": n_seeds,
        "traps": drawn if random_traps else "layout",
        "hidden": drawn if random_hidden else "layout",
        "castle": "fills" if fills else "layout",
        "taps": "off" if tap_error else "exact",
        "missing": "random" if what.get("missing") else "none",
        "three_star_rate": wins / n_seeds,
        # Where the true rate lies (90 % Wilson interval): a rate from 20
        # runs is only good to about +-10 points.
        "three_star_interval": [round(v, 3) for v in wilson(wins, n_seeds)],
        "mean_stars": sum(o.stars for o in outs) / n_seeds,
        "mean_destruction": sum(o.destruction for o in outs) / n_seeds,
        "min_destruction": min(o.destruction for o in outs),
        # Seconds of attack time the 3-star runs used, at most: how close
        # the plan cuts it.
        "slowest_3_star": max((o.time_used for o in outs if o.stars == 3), default=None),
        "stars": [o.stars for o in outs],     # run by run, in seed order
    }
    if fills:
        # 3-star runs and runs per set of defenders.
        out["by_castle"] = {
            castle_text(fill): [sum(o.stars == 3 for o in outs[k::len(fills)]), len(outs[k::len(fills)])]
            for k, fill in enumerate(fills)}
    return out


# -------------------------------------------------------------- search


@dataclass(frozen=True)
class Group:
    """`n` troops of one type dropped along the line a -> b (a point if a == b),
    one every `gap` ticks starting at `tick`. Coordinates are points on the
    map, in tiles. A `pinned` group is dropped exactly where it says (a plan
    that came from elsewhere); the others are moved to the nearest spot at
    the edge of the base where the unit may be dropped.

    A group with `ability` set drops nothing: the hero `troop` uses his
    ability at `tick`, or sooner if his hit points fall below that share.

    A `cleanup` group is held back and dropped at `tick` next to the biggest
    group of buildings still standing then (`cleanup_spot`); its points are
    not used."""
    troop: str
    n: int
    ax: float
    ay: float
    bx: float
    by: float
    tick: int
    gap: int = 1
    pinned: bool = False
    ability: float | None = None
    cleanup: bool = False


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

    `world` is the base as the attacker sees it. With `open_only`, gaps in
    the red zone that are cut off from the outside are left alone: when the
    base may have buildings that cannot be seen, such a gap is where one is.
    """

    def __init__(self, world: World, names: Iterable[str], ring: int = 2, open_only: bool = False):
        names = list(names)
        self.heroes = [n for n in names if stats.is_hero(n)]
        # The attacker's clan castle troops: the army's siege machine
        # (`carrier`) brings them, or they are put down with a drop of their
        # own ("clan_castle", `castle_drop`).
        castle = bool(getattr(world, "castle_troops", None))
        sieges = [n for n in names if stats.is_siege(n)]
        self.carrier = sieges[0] if castle and sieges else None
        self.castle_drop = castle and not sieges
        if self.castle_drop and CASTLE not in names:
            names.append(CASTLE)
        hall = next((b for b in world.buildings if b.stats.category == "town_hall"), None)
        self.hall = (hall.x + hall.stats.size / 2, hall.y + hall.stats.size / 2) if hall else None
        # The base's clan castle, and the spells that hurt its defenders (a
        # poison): they go on it when its troops come out.
        keep = next((b for b in world.buildings if b.stats.name == CASTLE), None)
        self.castle = (keep.x + keep.stats.size / 2, keep.y + keep.stats.size / 2) if keep else None
        self.poisons = [n for n in names if stats.is_spell(n) and stats.spell(n).max_dps > 0]
        # Spells that act on the attacker's troops where they were cast:
        # name -> "heal", "boost" (more damage, more speed, over walls) or
        # "revive". An ice block (town hall 14) shields the troops it lands
        # on, so it goes where they are hurt, as a heal does; an angry spell
        # (town hall 15) sends the troops in it at the defenses, so it goes
        # on their way, as a boost does; a revive spell (town hall 15) brings
        # back a hero who fell where it lands, so it goes where the army was
        # hurt, a while after.
        self.lasting = {}
        for n in names:
            if stats.is_spell(n):
                sp = stats.spell(n)
                if sp.heal > 0 or sp.block_time > 0:
                    self.lasting[n] = "heal"
                elif sp.effect == "revive":
                    self.lasting[n] = "revive"
                elif sp.damage_mult > 1.0 or sp.speed_add > 0 or sp.jump_time > 0 or sp.effect == "angry":
                    self.lasting[n] = "boost"
        scored = [b for b in world.buildings if not b.stats.is_wall and not b.hidden]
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
            if open_only and not ok.all():
                ok = _outside(ok)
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

    def units(self, army: dict[str, int]) -> dict[str, int]:
        """What the plan drops: the army, and the clan castle troops when
        they come with a drop of their own."""
        return {**army, CASTLE: 1} if self.castle_drop else army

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


def _decode(groups: list[Group], tiles: _Tiles) -> tuple[Event, ...]:
    """Groups -> events in time order: drops (tick, troop, x, y), at most one
    per tick (the pace of the env, and about what a person can tap), and
    ability uses (tick, hero, None, share of hit points).

    When two groups want the same tick, the one that started first goes on
    and the other waits, so a group is dropped in one go where it can be.
    """
    order = sorted((gi for gi, g in enumerate(groups) if g.ability is None),
                   key=lambda gi: (groups[gi].tick, gi))
    sent = {gi: 0 for gi in order}
    left = sum(groups[gi].n for gi in order)
    if not left:
        return ()
    start = now = groups[order[0]].tick
    out = []
    while left:
        for gi in order:
            g = groups[gi]
            i = sent[gi]
            if i < g.n and g.tick + i * g.gap <= now:
                if g.cleanup:
                    out.append((now - start, g.troop, CLEANUP, None))
                    sent[gi] += 1
                    left -= 1
                    now += 1
                    break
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
    heroes = set()
    for g in groups:
        if g.ability is not None and g.troop not in heroes:
            heroes.add(g.troop)
            out.append((max(g.tick - start, 0), g.troop, None, float(g.ability)))
    out.sort(key=lambda e: e[0])    # stable: a drop comes before an ability of the same tick
    return tuple(out)


def _with_abilities(groups: list[Group], tiles: _Tiles,
                    rng: np.random.Generator | None = None) -> list[Group]:
    """The plan with an ability group for every hero it drops and has none
    for yet: a quarter of a minute after the hero goes in, or sooner when the
    hero is down to half of full hit points (other values with `rng`). Also
    a drop for the clan castle troops when they need one (`_with_castle`),
    and the opening of the siege machine that carries them (late: it mostly
    reaches the town hall first)."""
    have = {g.troop for g in groups if g.ability is not None}
    out = _with_castle(list(groups), tiles)
    if tiles.carrier is not None and CASTLE not in have:
        # The siege machine is opened late (it mostly gets to the town hall
        # first), or at another moment with `rng`.
        drop = next((g for g in groups if g.troop == tiles.carrier and g.ability is None), None)
        if drop is not None:
            wait, share = 1200, 0.0
            if rng is not None:
                wait = int(rng.choice([100, 200, 400, 1200]))
                share = float(rng.choice([0.0, 0.0, 0.3]))
            out.append(Group(CASTLE, 1, 0.0, 0.0, 0.0, 0.0, drop.tick + wait, 1, ability=share))
    for hero in tiles.heroes:
        if hero in have:
            continue
        drop = next((g for g in groups if g.troop == hero and g.ability is None), None)
        if drop is None:
            continue
        wait, share = 150, 0.5
        if rng is not None:
            wait = int(rng.choice([50, 150, 300, 600]))
            share = float(rng.choice([0.0, 0.3, 0.5, 0.7]))
        out.append(Group(hero, 1, 0.0, 0.0, 0.0, 0.0, drop.tick + wait, 1, ability=share))
    return out


def _with_castle(groups: list[Group], tiles: _Tiles) -> list[Group]:
    """The plan with a drop for the clan castle troops when they need one of
    their own and it has none: where its biggest group of troops goes in, a
    moment after it."""
    if not tiles.castle_drop or any(g.troop == CASTLE and g.ability is None for g in groups):
        return groups
    troops = [g for g in groups if g.ability is None and g.troop != CASTLE
              and not tiles.zone[g.troop].free and not g.cleanup]
    if troops:
        a = max(troops, key=lambda g: g.n * max(stats.troop(g.troop).housing, 1))
        x, y, tick = a.ax, a.ay, a.tick + 20
    else:
        (x, y), tick = tiles.entry(CASTLE, 0.0), 0
    x, y = tiles.place(CASTLE, x, y)
    return groups + [Group(CASTLE, 1, x, y, x, y, tick, 1)]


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
    return _with_abilities(out, tiles, rng)


# ------------------------------------------------- openers a person would try


def _roles(army: dict[str, int], troop_level: Levels) -> dict[str, str]:
    """What each unit is for, read off its stats: spell, siege (a siege
    machine), support (does no damage: a healer), air, breaker (goes for
    walls), tank (goes for defenses), ranged or melee."""
    out = {}
    for name, level in unit_levels(army, troop_level).items():
        if stats.is_spell(name):
            out[name] = "spell"
            continue
        st = stats.troop(name, level)
        if st.siege:
            out[name] = "siege"
        elif st.dps <= 0:
            out[name] = "support"
        elif st.flying:
            out[name] = "air"
        elif st.targets == "walls":
            out[name] = "breaker"
        elif st.targets == "defenses":
            out[name] = "tank"
        else:
            out[name] = "ranged" if st.range >= 2.0 else "melee"
    return out


def _threat(st) -> float:
    """Damage per second a defense can put out against an army: an inferno
    tower in single mode at half its top rate (it has to heat up), in multi
    mode on all its targets at once."""
    if getattr(st, "multi", False):
        return st.dps * max(int(getattr(st, "max_targets", 1) or 1), 1)
    if getattr(st, "ramp", False):
        return 0.5 * float(getattr(st, "dps3", st.dps) or st.dps)
    return st.dps


def _spell_spots(world: World, army: dict[str, int], troop_level: Levels,
                 roles: dict[str, str]) -> dict[str, list[tuple[float, float, float]]]:
    """For each spell, the best few places to open with: defenses it can
    damage, the dangerous ones first (splash, and anti-air by how much of
    the army flies), and before all others one that the army's spells can
    destroy."""
    levels = unit_levels(army, troop_level)
    space = {n: stats.troop(n, levels[n]).housing * c for n, c in army.items() if roles[n] != "spell"}
    flies = sum(v for n, v in space.items() if roles[n] == "air") / max(sum(space.values()), 1)
    out = {}
    for name, role in roles.items():
        if role != "spell":
            continue
        sp = stats.spell(name, levels[name])
        ranked = []
        if sp.max_dps > 0:
            # It hurts troops, not buildings: where the defending troops are.
            for b in world.buildings:
                if b.stats.name in (CASTLE, HERO_HALL) and not b.stats.is_trap:
                    ranked.append((-b.stats.hp, b.id, (b.x + b.stats.size / 2, b.y + b.stats.size / 2, 0.0)))
            if ranked:
                ranked.sort()
                out[name] = [c for _, _, c in ranked[:3]]
                continue
        for b in world.buildings:
            st = b.stats
            # The town hall's weapon (the Giga Tesla) is no defense until it
            # wakes, but it is the one to freeze when the army gets there.
            giga = st.category == "town_hall" and st.dps > 0 and sp.freeze > 0
            if not (st.is_defense or giga) or b.hidden or (sp.damage > 0 and st.lightning_immune):
                continue
            value = _threat(st) * (2.0 if st.splash_radius > 0 else 1.0)
            if st.hits_air:
                # Mostly air: what cannot shoot up does not matter at all.
                value *= 1.0 + 4.0 * flies
            elif flies > 0.5:
                value *= 0.1
            if sp.damage > 0 and army[name] * sp.damage >= b.hp:
                value *= 3.0
            ranked.append((-value, b.id, (b.x + st.size / 2, b.y + st.size / 2, b.hp)))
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
    two fronts the main troops from one side, the rest (heroes, siege
               machines, the other troops) a quarter turn away: the defenses
               split their fire and the two meet in the middle

    Spells that strike open on the most dangerous defense they can hurt, as
    many on one as it takes to destroy it (the anti-air ones first when the
    army flies: they are gone before the first troop is in the air). Spells
    that last are cast on the way of the main group at about the time it gets
    there. A healer follows the tanks. Every hero uses his ability a while
    after he goes in, or sooner when he is down to half his hit points.
    """
    roles = _roles(army, troop_level)
    levels = unit_levels(army, troop_level)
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
                half = min(2.0, counts[name] / 2)
                if stats.troop(name, levels[name]).targets == "any":
                    # Nothing draws these together: spread them along the side.
                    half = min(max(counts[name] * 0.75, 2.0), 8.0) * (2.0 if wide else 1.0)
                # Behind a pack of flying shields (lava hounds), the other
                # fliers wait until the shields have drawn the fire.
                late = 30 if shields and name not in shields else 0
                groups.append(line(name, counts[name], theta, half, t + late, 2))
        lead = any(counts.get(n, 0) for n in of("tank") + of("air"))
        for name in of("siege"):
            if counts.get(name, 0):
                st = stats.troop(name, levels[name])
                # A machine that walks to the town hall goes first and opens
                # the walls; one that flies there waits until the defenses
                # are busy; one that goes for defenses goes with the fliers.
                late = 0 if not st.flying else (40 if st.targets == "town_hall" else 5)
                groups.append(line(name, counts[name], theta, 0.0, t + late))
        t += 15 if lead else 0
        for name in of("breaker"):
            if counts.get(name, 0):
                groups.append(line(name, counts[name], theta, 0.0, t + 10, 10))
        for name in of("support"):
            if counts.get(name, 0):
                groups.append(line(name, counts[name], theta, 0.0, t + 30, 5))
        for name in of("melee"):
            if counts.get(name, 0):
                half = min(max(counts[name] / 3, 2.0), 6.0) * (2.0 if wide else 1.0)
                groups.append(line(name, counts[name], theta, half, t + 5))
        for name in of("ranged"):
            if counts.get(name, 0):
                half = min(max(counts[name] / 3, 2.0), 8.0) * (2.0 if wide else 1.0)
                groups.append(line(name, counts[name], theta, half, t + 20))
        return groups

    leaders = [n for n in of("tank") + of("air") + of("melee") + of("ranged") if army.get(n, 0)]
    shields = [n for n in of("air") if _troop_kind(stats.troop(n, levels[n])) == "air_tank"]
    if sum(army[n] for n in shields) < 2:
        shields = []
    # Strikes first, so that an earthquake can go with them (below).
    casts = sorted(of("spell"), key=lambda n: stats.spell(n, levels[n]).damage <= 0)
    quakes = [n for n in casts if stats.spell(n, levels[n]).percent > 0]

    def arrival(theta: float, x: float, y: float) -> int:
        """Ticks until the main group, going in from `theta`, is close to
        (x, y), fighting its way at about half its speed."""
        lead = leaders[0]
        ex, ey = tiles.entry(lead, theta)
        pace = stats.troop(lead, levels[lead]).speed / 2.0
        return int(10 * max(math.hypot(x - ex, y - ey) - 3.0, 0.0) / max(pace, 0.1))

    keep = next((b for b in world.buildings if b.stats.name == CASTLE), None)
    trigger = keep.stats.trigger_radius if keep is not None else 0.0

    def reach(theta: float, x: float, y: float, r: float) -> int:
        """Ticks until the main group, going in from `theta` at full speed,
        is within `r` of (x, y): when a clan castle there sends its
        defenders out."""
        lead = leaders[0]
        ex, ey = tiles.entry(lead, theta)
        pace = stats.troop(lead, levels[lead]).speed
        return int(10 * max(math.hypot(x - ex, y - ey) - r, 0.0) / max(pace, 0.1))

    def spells(k: int, theta: float) -> list[Group]:
        out = []
        quake_left = {n: army[n] for n in quakes}
        dead: set = set()       # spots the strikes destroy
        for name in casts:
            sp = stats.spell(name, levels[name])
            # An ice block goes like a freeze: on the most dangerous defense
            # as the main group gets there (it shields the troops there); so
            # does a totem (town hall 16: it stuns the defenses around it and
            # draws their fire while it stands).
            timed = leaders and (sp.freeze > 0 or sp.max_dps > 0 or sp.capacity > 0
                                 or sp.block_time > 0 or sp.effect == "totem")
            if timed and sp.capacity > 0:
                # A clone: on the main group soon after it goes in, while it
                # is still together.
                ex, ey = tiles.entry(leaders[0], theta)
                cx, cy = tiles.center
                for i in range(army[name]):
                    f = 0.15 + 0.15 * i
                    x, y = tiles.place(name, ex + f * (cx - ex), ey + f * (cy - ey))
                    out.append(Group(name, 1, x, y, x, y, arrival(theta, x, y) + 20, 1))
                continue
            if timed:
                # A freeze or a poison: on its target when the main group gets
                # there (a castle's defenders only come out then).
                where = [c for c in spots.get(name, ()) if c[:2] not in dead] or \
                    spots.get(name) or [(*tiles.center, 0.0)]
                for i in range(army[name]):
                    x, y, _ = where[(k + i) % len(where)]
                    when = arrival(theta, x, y) + (20 if sp.max_dps > 0 else 10 if sp.block_time > 0 else 0)
                    if sp.max_dps > 0 and tiles.castle is not None and trigger > 0 \
                            and math.hypot(x - tiles.castle[0], y - tiles.castle[1]) < 1.0:
                        # On a clan castle: as the main group comes inside its
                        # trigger radius, when the defenders start to come out
                        # one at a time and walk through the cloud.
                        when = reach(theta, x, y, trigger) + 20
                    out.append(Group(name, 1, x, y, x, y, max(when, 0), 1))
                continue
            if name in tiles.lasting and leaders:
                # On the line from where the main group goes in to the middle
                # of the base, when a group that fights its way gets there.
                lead = leaders[0]
                ex, ey = tiles.entry(lead, theta)
                cx, cy = tiles.center
                dist = math.hypot(cx - ex, cy - ey)
                pace = stats.troop(lead, levels[lead]).speed / 2.5
                heal = tiles.lasting[name] in ("heal", "revive")
                # A revive: where the heroes are likely to have fallen, well
                # after they got there.
                late = 300 if tiles.lasting[name] == "revive" else 30 if heal else 0
                for i in range(army[name]):
                    f = min(max((i + 1) / (army[name] + 1) + (0.1 if heal else -0.1), 0.15), 0.9)
                    x, y = tiles.place(name, ex + f * (cx - ex), ey + f * (cy - ey))
                    when = int(10 * f * dist / max(pace, 0.1)) + late
                    out.append(Group(name, 1, x, y, x, y, when, 1))
                continue
            where = spots.get(name) or [(*tiles.center, 0.0)]
            if sp.damage <= 0:
                where = [c for c in where if c[:2] not in dead] or where
            left, j = (quake_left[name] if name in quake_left else army[name]), k
            while left > 0:
                x, y, hp = where[j % len(where)]
                need = left
                if sp.damage > 0 and left * sp.damage >= hp:
                    need = max(1, math.ceil(hp / sp.damage))    # enough to destroy it
                    for q in quakes:
                        # An earthquake first takes a share of its hit points
                        # off, if that saves at least one bolt.
                        share = stats.spell(q, levels[q]).percent / 100.0
                        fewer = max(1, math.ceil(hp * (1.0 - share) / sp.damage))
                        if quake_left[q] > 0 and fewer < need:
                            out.append(Group(q, 1, x, y, x, y, 0, 1))
                            quake_left[q] -= 1
                            need = fewer
                            break
                    dead.add((x, y))
                out.append(Group(name, need, x, y, x, y, 0, 1))
                left -= need
                j += 1
            if name in quake_left:
                quake_left[name] = 0
        return out

    # A hero who protects the others (the Grand Warden's eternal tome): when
    # the main group reaches the middle of the base, or, on every second
    # plan, just after the eagle artillery wakes up and fires its first burst.
    guards = [n for n in army if stats.is_hero(n) and stats.troop(n, levels[n]).support]
    eagles = [b.stats for b in world.buildings if b.stats.activation > 0 and not b.hidden]

    def woken(groups: list[Group]) -> int | None:
        """Tick at which the drops of `groups` wake the eagle artillery."""
        if not eagles:
            return None
        need, got = min(e.activation for e in eagles), 0
        for g in sorted((g for g in groups if g.ability is None), key=lambda g: g.tick):
            if stats.is_spell(g.troop):
                each = 5 * stats.spell(g.troop, levels[g.troop]).housing
            else:
                st = stats.troop(g.troop, levels[g.troop])
                each = st.trap_housing if stats.is_hero(g.troop) else st.housing
            if got + g.n * each >= need:
                return g.tick + max(math.ceil((need - got) / max(each, 1)) - 1, 0) * g.gap
            got += g.n * each
        return None

    def guarded(groups: list[Group], theta: float, k: int) -> list[Group]:
        if not guards or not leaders:
            return groups
        start = min((g.tick for g in groups if g.ability is None), default=0)
        when = start + arrival(theta, *tiles.center)
        wake = woken(groups)
        if wake is not None and k % 2:
            when = wake + 15
        return groups + [Group(h, 1, 0.0, 0.0, 0.0, 0.0, max(int(when), 0), 1, ability=0.0)
                         for h in guards]

    def opened(groups: list[Group], k: int) -> list[Group]:
        """When the siege machine with the clan castle troops is opened: on
        every second plan a little before a flying one would reach the town
        hall (its crash there wakes the Giga Tesla; opened sooner it falls
        on what is under it), or about when the main group reaches the
        middle; else it is left to break apart at the town hall."""
        if tiles.carrier is None or tiles.hall is None or not k % 2:
            return groups
        drop = next((g for g in groups if g.troop == tiles.carrier and g.ability is None), None)
        if drop is None:
            return groups
        st = stats.troop(drop.troop, levels[drop.troop])
        hx, hy = tiles.hall
        far = math.hypot(hx - drop.ax, hy - drop.ay) - st.range - (3.0 if st.flying else 0.0)
        wait = int(10 * max(far, 0.0) / max(st.speed * (1.0 if st.flying else 0.6), 0.1))
        return groups + [Group(CASTLE, 1, 0.0, 0.0, 0.0, 0.0, drop.tick + wait, 1, ability=0.0)]

    plans = []
    dirs = 8
    turn = float(rng.uniform(0, 2 * math.pi / dirs))
    k = 0
    for funnel, wide in ((False, False), (True, False), (False, True)):
        for d in range(dirs):
            theta = turn + 2 * math.pi * d / dirs
            plans.append(guarded(wave(army, theta, 0, funnel, wide) + spells(k, theta), theta, k))
            k += 1
    spread = of("melee") + of("ranged")
    # A hero who shoots from afar with three healers or more to follow her.
    medics = [n for n in of("support") if stats.troop(n, levels[n]).heal > 0]
    charger = None
    if sum(army[n] for n in medics) >= 3:
        charger = next((n for n in army if stats.is_hero(n) and roles[n] == "ranged"
                        and not stats.troop(n, levels[n]).support), None)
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
        plans.append(guarded(groups + spells(k, theta), theta, k))
        # Two sides: half and half, from opposite directions.
        half = {n: c // 2 for n, c in army.items() if roles[n] != "spell"}
        rest = {n: c - half[n] for n, c in army.items() if roles[n] != "spell"}
        plans.append(guarded(wave(rest, theta, 0, False, False)
                             + wave(half, theta + math.pi, 0, False, False) + spells(k + 1, theta),
                             theta, k + 1))
        k += 2
        if charger is not None:
            # Queen charge: the hero with the healers right behind her goes
            # in first; the rest of the army follows her a while later.
            rest = {n: c for n, c in army.items()
                    if roles[n] != "spell" and n != charger and n not in medics}
            groups = [line(charger, 1, theta, 0.0, 0)] + [
                line(n, army[n], theta, 0.0, 10, 3) for n in medics]
            groups += wave(rest, theta, 150, False, False)
            plans.append(guarded(groups + spells(k, theta), theta, k))
            k += 1
    # Two fronts: the troops the army has most of (by housing space) at theta,
    # everything else a quarter turn to one side or the other.
    camp = [n for n in army if roles[n] not in ("spell", "siege") and not stats.is_hero(n)]
    if len(army) - sum(roles[n] == "spell" for n in army) > 1 and camp:
        main = max(camp, key=lambda n: army[n] * stats.troop(n, levels[n]).housing)
        # What only helps those near it goes with them.
        with_main = {main} | {n for n in camp if roles[n] in ("support", "breaker")
                              or stats.troop(n, levels[n]).support}
        rest = {n: c for n, c in army.items() if roles[n] != "spell" and n not in with_main}
        for d in range(dirs):
            theta = turn + 2 * math.pi * d / dirs
            for side in (0.5 * math.pi, -0.5 * math.pi) if rest else ():
                groups = (wave({n: army[n] for n in with_main}, theta, 0, False, False)
                          + wave(rest, theta + side, 0, False, False))
                # The spells follow the one front or the other.
                plans.append(guarded(groups + spells(k, theta if k % 2 else theta + side), theta, k))
                k += 1
    return [_with_abilities(opened([g for g in plan if g.n > 0], i), tiles)
            for i, plan in enumerate(plans)]


# ------------------------------------------------------------- mutation


def _moved(g: Group, tiles: _Tiles, ax: float, ay: float) -> Group:
    """The group with its first point moved to (ax, ay), keeping its shape."""
    ax, ay = tiles.place(g.troop, ax, ay)
    return replace(g, ax=ax, ay=ay, bx=g.bx + ax - g.ax, by=g.by + ay - g.ay, pinned=False)


_OPS = ["nudge", "nudge", "jump", "join", "stretch", "widen", "slide", "slide", "turn_all", "turn_some",
        "retime", "retime", "delay_rest", "gap", "split", "give", "merge", "swap_time"]
# The changes to a cleanup group (`Group.cleanup`): its points mean nothing.
_CLEANUP_OPS = ["retime", "retime", "gap", "split", "give", "merge", "release"]
# How often a change holds some troops of a group back for a cleanup drop
# ("reserve"), as entries in `_OPS`; and when it may be dropped, in ticks
# after the first drop.
_RESERVE = 2
_RESERVE_AT = (200, 300, 400, 500, 600, 800, 1000, 1200)


# Share of the changes that put a poison on the clan castle as the army
# reaches it, when the plan has one and the castle's reach is known.
_CASTLE_SHARE = 0.12


def _castle_poison(groups: list[Group], tiles: _Tiles, rng: np.random.Generator,
                   castle_at: int) -> list[Group]:
    """The plan with one of its poisons on the clan castle, cast as the army
    first comes inside the castle's trigger radius (`castle_at`, ticks into
    the attack) or a little after: its defenders come out one at a time
    there and walk through the cloud. Other spells are left alone."""
    mine = [j for j, g in enumerate(groups) if g.ability is None and g.troop in tiles.poisons]
    if not mine or tiles.castle is None:
        return groups
    j = mine[int(rng.integers(len(mine)))]
    g = groups[j]
    start = min(o.tick for o in groups if o.ability is None)
    when = max(start + castle_at + int(rng.choice([0, 5, 10, 20, 40])), 0)
    cx, cy = tiles.castle
    if rng.random() < 0.3:
        cx, cy = cx + rng.normal(0, 1.5), cy + rng.normal(0, 1.5)
    x, y = tiles.place(g.troop, cx, cy)
    out = list(groups)
    if g.n > 1:
        out[j] = replace(g, n=g.n - 1)
        out.append(Group(g.troop, 1, x, y, x, y, when, 1))
    else:
        out[j] = Group(g.troop, 1, x, y, x, y, when, 1)
    return out


def _mutate(groups: list[Group], tiles: _Tiles, rng: np.random.Generator,
            standing: tuple = (), track: tuple = (), castle_at: int | None = None,
            reserve: bool = False) -> list[Group]:
    """A copy of the plan with one change (sometimes two).

    `standing` are the centers of buildings the plan left standing; when
    there are some, one of the possible changes is to send a few troops (or a
    spell) straight at one of them. `track` is where the plan's army was
    every few seconds (`_where`); with it, a spell that lasts can be moved to
    where the army was, or was hurt, at some moment. `castle_at` is when the
    army first came inside the clan castle's trigger radius; with it, a
    poison can be put on the castle then (`_castle_poison`). With `reserve`,
    another is to hold some troops back for a cleanup drop (`Group.cleanup`).
    """
    groups = list(groups)
    ops = _OPS + (["help"] * 4 if standing else []) + ["reserve"] * (_RESERVE if reserve else 0)
    for _ in range(1 + int(rng.random() < 0.3)):
        if castle_at is not None and tiles.poisons and rng.random() < _CASTLE_SHARE:
            groups = _castle_poison(groups, tiles, rng, castle_at)
            continue
        i = int(rng.integers(len(groups)))
        g = groups[i]
        if g.ability is not None:
            # A hero's ability: another moment, or another share of hit points.
            if rng.random() < 0.5:
                d = int(round(rng.normal(0, rng.choice([20, 100]))))
                groups[i] = replace(g, tick=max(g.tick + d, 0))
            else:
                groups[i] = replace(g, ability=float(rng.choice([0.0, 0.25, 0.4, 0.55, 0.7])))
            continue
        free = tiles.zone[g.troop].free
        op = rng.choice(ops + ["follow"] * 8) if track and g.troop in tiles.lasting else rng.choice(ops)
        if g.cleanup:
            op = rng.choice(_CLEANUP_OPS)
        if op == "reserve":
            # Hold some of the group back, to be dropped later next to what
            # still stands then: the last few, or a share of a big group.
            if free or g.troop == CASTLE or stats.is_hero(g.troop) or stats.troop(g.troop).siege:
                continue
            k = int(rng.integers(1, min(g.n, max(4, g.n // 3)) + 1))
            start = min(o.tick for o in groups if o.ability is None)
            when = start + int(rng.choice(_RESERVE_AT)) + int(rng.integers(0, 50))
            groups[i] = replace(g, n=g.n - k)
            groups.append(Group(g.troop, k, 0.0, 0.0, 0.0, 0.0, when, int(rng.choice([1, 2, 5])),
                                cleanup=True))
            groups = [o for o in groups if o.n > 0]
            continue
        if op == "release":
            # Back into the attack: with another group of its kind, or where
            # the biggest group of troops goes in.
            same = [j for j, o in enumerate(groups) if o.troop == g.troop and j != i
                    and o.ability is None and not o.cleanup]
            if same:
                j = int(rng.choice(same))
                groups[j] = replace(groups[j], n=groups[j].n + g.n)
                groups[i] = replace(g, n=0)
                groups = [o for o in groups if o.n > 0]
            else:
                x, y = tiles.random(g.troop, rng)
                groups[i] = replace(g, ax=x, ay=y, bx=x, by=y, cleanup=False, pinned=False)
            continue
        if op == "follow":
            kind = tiles.lasting[g.troop]
            if kind in ("heal", "revive"):
                # Where the army was hurt, the worse the likelier.
                hurt = np.array([row[5] for row in track], dtype=float) + 1.0
                when, _, _, x, y, _ = track[int(rng.choice(len(track), p=hurt / hurt.sum()))]
            else:
                when, x, y, _, _, _ = track[int(rng.integers(len(track)))]
            start = min(o.tick for o in groups if o.ability is None)
            if kind == "revive":
                # After a hero has fallen there, not before.
                when = start + when + int(rng.integers(0, 200))
            else:
                when = max(start + when - int(rng.integers(0, 50)), 0)
            x, y = tiles.place(g.troop, x, y)
            if g.n > 1:
                groups[i] = replace(g, n=g.n - 1)
                groups.append(Group(g.troop, 1, x, y, x, y, when, 1))
            else:
                groups[i] = Group(g.troop, 1, x, y, x, y, when, 1)
            continue
        if op == "nudge":      # slide the whole group a little
            s = rng.choice([1.5, 4.0])
            dx, dy = rng.normal(0, s, 2)
            groups[i] = _moved(g, tiles, g.ax + dx, g.ay + dy)
        elif op == "jump":     # move it somewhere else entirely
            groups[i] = _moved(g, tiles, *tiles.random(g.troop, rng))
        elif op == "join":     # move it to where another group goes in
            o = groups[int(rng.integers(len(groups)))]
            if o.ability is None and not o.cleanup:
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
                if o.ability is None and not tiles.zone[o.troop].free:
                    ax, ay = tiles.place(o.troop, *tiles.rotate(o.ax, o.ay, angle))
                    bx, by = tiles.place(o.troop, *tiles.rotate(o.bx, o.by, angle))
                    groups[j] = replace(o, ax=ax, ay=ay, bx=bx, by=by, pinned=False)
        elif op == "turn_some":  # part of the army from another side: a second front
            angle = rng.normal(0, 0.5) if rng.random() < 0.3 else rng.choice([-0.5, 0.5]) * math.pi
            names = sorted({o.troop for o in groups if o.ability is None and not tiles.zone[o.troop].free})
            some = {n for n in names if rng.random() < 0.5}
            for j, o in enumerate(groups):
                if o.ability is None and o.troop in some:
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
            same = [j for j, o in enumerate(groups)
                    if o.troop == g.troop and j != i and o.ability is None]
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


# Of the plans an army starts refining with (`solve`), the best this many
# also go in with a cleanup (`_with_cleanup`): the race tries the armies side
# by side and drops the weaker as it goes, so a change that pays off only
# once the search has found it would come too late for most of them.
CLEANUP_SEEDS = 4


def _with_cleanup(groups: list[Group], tiles: _Tiles, rng: np.random.Generator) -> list[Group] | None:
    """The plan with part of its biggest group of troops held back for a
    cleanup drop (`Group.cleanup`): a quarter or so, from 40 to 60 s after
    the first drop. None if it has a cleanup already or no group that can."""
    if any(g.cleanup for g in groups):
        return None
    able = [i for i, g in enumerate(groups) if g.ability is None and g.n > 1 and g.troop != CASTLE
            and not tiles.zone[g.troop].free and not stats.is_hero(g.troop) and not stats.troop(g.troop).siege]
    if not able:
        return None
    i = max(able, key=lambda i: groups[i].n)
    g = groups[i]
    k = max(1, min(g.n - 1, int(round(g.n * float(rng.choice([0.15, 0.25, 0.35]))))))
    start = min(o.tick for o in groups if o.ability is None)
    out = list(groups)
    out[i] = replace(g, n=g.n - k)
    out.append(Group(g.troop, k, 0.0, 0.0, 0.0, 0.0, start + int(rng.integers(400, 601)), 2, cleanup=True))
    return out


def _crossover(a: list[Group], b: list[Group], army: dict[str, int],
               rng: np.random.Generator) -> list[Group]:
    """Each troop type's groups come from one parent or the other."""
    out = []
    for troop in army:
        src = a if rng.random() < 0.5 else b
        out += [g for g in src if g.troop == troop]
    return out


def _groups_from_events(events: Iterable[Event]) -> list[Group]:
    """Turn a plain event list (e.g. from a policy rollout) into groups the
    search can mutate: runs of one troop on one point at a steady pace, and
    one group per ability use. They are pinned, so they decode back to
    exactly the same events."""
    groups: list[Group] = []
    abilities: list[Group] = []
    last_tick = None
    for tick, troop, x, y in events:
        if x is None:
            abilities.append(Group(troop, 1, 0.0, 0.0, 0.0, 0.0, tick, 1, pinned=True,
                                   ability=float(y or 0.0)))
            continue
        g = groups[-1] if groups else None
        if isinstance(x, str):
            if (g is not None and g.cleanup and g.troop == troop and (g.n == 1 or tick - last_tick == g.gap)
                    and 1 <= tick - last_tick <= 10):
                groups[-1] = replace(g, n=g.n + 1, gap=tick - last_tick)
            else:
                groups.append(Group(troop, 1, 0.0, 0.0, 0.0, 0.0, tick, 1, pinned=True, cleanup=True))
            last_tick = tick
            continue
        if (g is not None and not g.cleanup and g.troop == troop and (g.ax, g.ay) == (x, y) == (g.bx, g.by)
                and (g.n == 1 or tick - last_tick == g.gap) and 1 <= tick - last_tick <= 10):
            groups[-1] = replace(g, n=g.n + 1, gap=tick - last_tick)
        else:
            groups.append(Group(troop, 1, x, y, x, y, tick, 1, pinned=True))
        last_tick = tick
    return groups + abilities


def _refit(groups: list[Group], army: dict[str, int], tiles: _Tiles) -> list[Group]:
    """A plan made for one army, changed to drop exactly `army`: groups of
    units that are gone are left out, the others shrink or grow, and a unit
    the plan did not have goes in where its biggest group of troops does (a
    spell: on the middle of the base)."""
    out: list[Group] = []
    have: dict[str, int] = {}
    for g in groups:
        if g.ability is not None:
            if army.get(g.troop, 0) > 0 or (g.troop == CASTLE and tiles.carrier is not None):
                out.append(g)
            continue
        n = min(g.n, army.get(g.troop, 0) - have.get(g.troop, 0))
        if n > 0:
            out.append(replace(g, n=n))
            have[g.troop] = have.get(g.troop, 0) + n
    troops = [g for g in out if g.ability is None and g.troop != CASTLE and not tiles.zone[g.troop].free
              and not g.cleanup]
    anchor = max(troops, key=lambda g: g.n * max(stats.troop(g.troop).housing, 1)) if troops else None
    for name, n in army.items():
        short = n - have.get(name, 0)
        if short <= 0:
            continue
        same = [i for i, g in enumerate(out) if g.troop == name and g.ability is None and not g.cleanup] or \
            [i for i, g in enumerate(out) if g.troop == name and g.ability is None]
        if same:
            i = max(same, key=lambda i: out[i].n)
            out[i] = replace(out[i], n=out[i].n + short)
        elif anchor is None or tiles.zone[name].free:
            x, y = tiles.place(name, *tiles.center) if tiles.zone[name].free else tiles.random(
                name, np.random.default_rng(0))
            out.append(Group(name, short, x, y, x, y, 0, 1))
        else:
            ax, ay = tiles.place(name, anchor.ax, anchor.ay)
            bx, by = tiles.place(name, anchor.bx, anchor.by)
            out.append(Group(name, short, ax, ay, bx, by, anchor.tick, anchor.gap))
    return _with_abilities(out, tiles)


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
           hero_modes: dict[str, str] | None = None,
           castle_troops: Iterable | None = None, cleanup: bool = False,
           ) -> SearchResult:
    """Evolutionary search for a 3-star plan. No neural net.

    Starts from `start_from` (plans from elsewhere), openers a person would
    try (`_openers`) and random plausible attacks, then repeatedly mutates
    and recombines the best ones.

    A plan is scored in every scenario: `scenarios` is a list of `Scenario`
    (or plain (traps, sim seed) pairs); by default the layout as it is under
    each of `sim_seeds`. What the first scenario fills in at random (traps,
    hidden buildings) the search does not look at: it picks its drop points
    and spell targets on the base without them. One scenario: find any
    3-star. Several: find a plan that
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
    reuses a running process pool (and leaves it open). `castle_troops` are
    the attacker's clan castle troops (`new_world`).
    """
    t0 = _now()
    rng = np.random.default_rng(seed)
    army = {k: v for k, v in army.items() if v > 0}
    if not army:
        raise ValueError("the army is empty")
    if scenarios is None:
        scenarios = [(None, int(s)) for s in sim_seeds]
    scenarios = [_scenario(sc) for sc in scenarios]
    n_sc = len(scenarios)
    army_key = _army_key(army, troop_level, hero_modes, castle_troops)
    ev = evaluator or _Evaluator(layout, workers)
    # The base as the attacker sees it in the first scenario.
    world = new_world(ev.sim.seen(scenarios[0]), army, troop_level, scenarios[0].sim_seed, hero_modes,
                      castle_troops)
    tiles = _Tiles(world, army, open_only=scenarios[0].hidden is not None)
    children = children or max(4 * max(ev.workers, 1), 24)

    # Population entries: (rank, groups, events, outcomes).
    pop: list[tuple[tuple, list[Group], tuple, list[Outcome]]] = []
    seen: set = set()
    evals = 0
    solved_at: float | None = None
    best: tuple[tuple, tuple, list[Outcome]] | None = None
    history: list[tuple[float, int, float]] = []
    stale = 0

    deadline = t0 + budget_s

    def out_of_budget() -> bool:
        return (_now() - t0 >= budget_s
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
        late: set[int] = set()
        improved, stop = False, False
        r = 0
        while r < n_sc and active and not stop:
            if max_evals is not None:
                active = active[:max(max_evals - evals, 0)]
                if not active:
                    break
            # One scenario at a time while many plans are in the running (most
            # drop out in the first); once they are fewer than the workers,
            # several scenarios at once so that no worker sits idle.
            width = 1
            if r > 0 and max_evals is None:
                width = max(1, min(n_sc - r, ev.workers // len(active)))
            block = scenarios[r:r + width]
            r += width
            order = [i for _ in block for i in active]
            # Work still queued or running at the deadline comes back as
            # None at once, so a batch cannot run on past the budget.
            # The very first attack has none: there must be a plan to return.
            results = ev.map([(fresh[i][1], (sc,), give_up, army_key,
                               None if best is None and r == width and i == active[0] else deadline)
                              for sc in block for i in active])
            for i, res in zip(order, results):
                if res[0] is None or i in late:
                    # Not played out in time: the plan stops at the scenarios
                    # it has (in order: none after a gap).
                    late.add(i)
                    stop = True
                    continue
                evals += 1
                outs[i].append(res[0])
                if len(outs[i]) == n_sc and all(o.stars == 3 for o in outs[i]):
                    if solved_at is None:
                        solved_at = _now() - t0
                    # Stop, but let the plans tried alongside finish this
                    # scenario: one of them may be the better answer.
                    stop = stop or stop_when_solved
                if _now() - t0 >= budget_s:
                    stop = True
                    break
            active = [i for i in active if outs[i] and outs[i][0].stars == 3
                      and n_sc - sum(o.stars < 3 for o in outs[i]) >= bar]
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
                history.append((_now() - t0, evals, key[2]))
                if on_progress:
                    on_progress(_now() - t0, evals, o)
        pop.sort(key=lambda p: p[0], reverse=True)
        pop = pop[:population]
        stale = 0 if improved else stale + 1
        if patience is not None and stale >= patience:
            stop = True
        return stop or out_of_budget()

    def fresh_plans(n: int) -> list[list[Group]]:
        return [_random_groups(tiles.units(army), tiles, rng) for _ in range(n)]

    def failed(outs: list[Outcome]) -> tuple:
        """What a plan left standing, in the first scenario it failed."""
        for o in outs:
            if o.stars < 3:
                return o.standing
        return ()

    def reached(outs: list[Outcome]) -> int | None:
        """When the plan's army first reached the clan castle's trigger
        radius: in the first scenario it failed in, else in the first."""
        for o in outs:
            if o.stars < 3 and o.castle_at is not None:
                return o.castle_at
        return next((o.castle_at for o in outs if o.castle_at is not None), None)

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
                    a = _crossover(a, pop[int(rng.integers(len(pop)))][1], {**army, CASTLE: 1}, rng)
                cands.append(_mutate(a, tiles, rng, failed(parent[3]), parent[3][0].track,
                                     reached(parent[3]), reserve=cleanup))
            done = run(cands)
        outcomes = best[2] if best else None
        redo = [j for j in range(n_sc) if j >= len(outcomes) or outcomes[j].cut] if best else []
        if redo:
            # Report the best plan as a full replay shows it, in every
            # scenario: the ones it was not played out in, side by side.
            again = ev.map([(best[1], (scenarios[j],), False, army_key) for j in redo])
            outcomes = list(outcomes) + [None] * (n_sc - len(outcomes))
            for j, res in zip(redo, again):
                outcomes[j] = res[0]
    finally:
        if evaluator is None:
            ev.close()

    return SearchResult(
        events=best[1] if best else None, outcomes=outcomes,
        solved=bool(best) and all(o.stars == 3 for o in outcomes),
        evaluations=evals, seconds=_now() - t0, seconds_to_solved=solved_at,
        history=history, population=[p[1] for p in pop])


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
               on_progress: Callable[[float, int, dict], None] | None = None,
               hero_modes: dict[str, str] | None = None,
               castle_troops: Iterable | None = None) -> PpoResult:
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

    t0 = _now()
    army = {k: v for k, v in army.items() if v > 0}
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    def make(i: int):
        def _init():
            e = _make_env(layout, army, troop_level, sim_seed=sim_seed, hero_modes=hero_modes,
                          castle_troops=castle_troops)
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
                    on_progress(_now() - t0, self.num_timesteps, plan["result"])
                if plan["result"]["stars"] == 3 and self.first_3 is None:
                    self.first_3 = _now() - t0
            if self.first_3 is not None and stop_at_3_star:
                return False
            if max_steps is not None and self.num_timesteps >= max_steps:
                return False
            return _now() - t0 < budget_s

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
    return PpoResult(plan=watch.best, seconds=_now() - t0,
                     seconds_to_3_star=watch.first_3, episodes=watch.episodes,
                     timesteps=steps, replay_mismatches=watch.mismatches)


# --------------------------------------------------------------- armies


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


def _troop_kind(u) -> str | None:
    """What a troop is for in an army, read off its stats."""
    if u.siege:
        return "siege"
    if u.dps <= 0:
        return "healer" if u.heal > 0 else None
    if u.targets == "walls":
        return "breaker"
    if u.flying:
        if u.targets == "any":
            return "air"
        # Goes for defenses (or only some, as a lava hound for air
        # defenses): one that lasts far longer than it hits is a shield.
        return "air_tank" if u.hp > 20 * u.dps else "bomber"
    if u.targets == "defenses":
        return "jumper" if u.jumps else "tank"
    if u.targets == "any":
        if getattr(u, "burrows", False):
            # Goes under walls and traps to anything: a miner.
            return "burrower"
        return "ranged" if u.range >= 2.0 else "melee"
    return None


def _siege_kind(u) -> str:
    """What a siege machine does: "wrecker" walks to the town hall through
    the walls (the wall wrecker; the log launcher too), "blimp" flies to it,
    "slammer" flies to the defenses, "flinger" walks to the defenses and
    shoots them from afar (the flame flinger, town hall 14), "barracks" stays
    where it is put."""
    if not u.flying:
        if u.targets == "town_hall":
            return "wrecker"
        return "flinger" if u.targets == "defenses" else "barracks"
    return "blimp" if u.targets == "town_hall" else "slammer"


def _siege_for(army: dict[str, int], th_level: int, machines: list | None = None,
               want: str | None = None, carrier: bool = False) -> str:
    """The siege machine to bring with an army: the kind `want`, else a
    flying one to the town hall for an army that is mostly fliers and the
    wall wrecker for the others. Of a kind, the first the town hall has
    (the wall wrecker, the stone slammer), or with `carrier` one that drops
    troops as it goes (the sky wagon, town hall 17) where there is one."""
    if machines is None:
        machines = [u for u in _units_at(th_level)[0] if u.siege]
    if want is None:
        air = ground = 0
        for name, n in army.items():
            if n > 0 and not stats.is_spell(name) and not stats.is_hero(name) and not stats.is_siege(name):
                st = stats.troop(name)
                if st.flying:
                    air += n * st.housing
                else:
                    ground += n * st.housing
        want = "blimp" if air > ground else "wrecker"
    by_kind: dict[str, str] = {}
    for u in machines:
        by_kind.setdefault(_siege_kind(u), u.name)     # the first of a kind (the wall wrecker)
    if carrier:
        for u in machines:
            if getattr(u, "wagon", ()):
                by_kind[_siege_kind(u)] = u.name
    return by_kind.get(want) or next(iter(by_kind.values()))


# The second siege machine to bring (town hall 16 has room for two) by the
# kind of the first: one to the town hall goes with one to the defenses.
_SECOND_SIEGE = {"blimp": "slammer", "slammer": "blimp", "wrecker": "flinger", "flinger": "wrecker",
                 "barracks": "wrecker"}


def _sieges_for(army: dict[str, int], th_level: int, machines: list | None = None,
                want: str | None = None) -> list[str]:
    """The siege machines to bring with an army: `_siege_for`'s, and where
    the town hall has room for a second one (town hall 16), one of the other
    kind (`_SECOND_SIEGE`). The first named carries the clan castle troops."""
    if machines is None:
        machines = [u for u in _units_at(th_level)[0] if u.siege]
    first = _siege_for(army, th_level, machines, want)
    out = [first]
    if stats.siege_capacity(th_level) >= 2:
        kind = _siege_kind(stats.troop(first))
        # The second one of its kind that drops troops as it goes where the
        # town hall has one (the sky wagon beside a battle blimp, town hall 17).
        second = _siege_for(army, th_level, machines, _SECOND_SIEGE.get(kind, "wrecker"), carrier=True)
        if second != first:
            out.append(second)
    return out


def castle_for(army: dict[str, int], th_level: int) -> list[list]:
    """The clan castle troops to ask for with an army, as [name, level]
    pairs, donated at the best level the town hall allows: as many of the
    army's main troop (the most housing space in the army) as fit, then of
    the next, and what is left with the cheapest fighter the town hall has
    (a flier for an army of fliers). [] when the attacker's castle holds no
    troops."""
    room = stats.castle_capacity(th_level)
    if room <= 0:
        return []
    units = []
    air = 0
    for name, n in army.items():
        if n <= 0 or stats.is_spell(name) or stats.is_hero(name) or stats.is_siege(name):
            continue
        st = stats.troop(name)
        air += n * st.housing * (1 if st.flying else -1)
        if 0 < st.housing <= room:
            units.append((st.dps > 0, n * st.housing, name, st.housing))
    units.sort(reverse=True)
    troops = _units_at(th_level)[0]
    fighters = [u for u in troops if u.dps > 0 and not u.suicide and u.targets == "any" and not u.siege]
    fighters = [u for u in fighters if u.flying == (air > 0)] or fighters
    if fighters:
        cheap = min(fighters, key=lambda u: (u.housing, -u.range))
        units.append((True, 0, cheap.name, cheap.housing))
    out: list[list] = []
    left = room
    for _, _, name, housing in units:
        k = left // housing
        if k > 0:
            level = max(1, stats.troop_level_at_th(name, th_level))
            out += [[name, level]] * k
            left -= k * housing
    return out


def _spell_kind(sp) -> str | None:
    if sp.damage > 0:
        return "strike"
    if sp.heal > 0:
        return "heal"
    if sp.damage_mult > 1.0:
        return "boost"
    return sp.effect or None


def _units_at(th_level: int) -> tuple[list, list, list[str]]:
    """(troops, spells, hero names) a town hall has, at their highest level there."""
    troops, spells, heroes = [], [], []
    for name in stats.units_at_th(th_level):
        level = stats.troop_level_at_th(name, th_level)
        if stats.is_spell(name):
            spells.append(stats.spell(name, level))
        elif stats.is_hero(name):
            heroes.append(name)
        else:
            troops.append(stats.troop(name, level))
    return troops, spells, heroes


# The env's full army is tried below this town hall. From town hall 13 it is
# one or two of everything the town hall has: slow to simulate (about half as
# many attacks a second as the others, so it gets half the tuning) and, when
# a short screening picked it, its plans held up far less often than the
# others' (TH15 and TH16 fixtures, solver round 8).
FULL_UNTIL = 13

# From this town hall the air army brings a poison for the clan castle's
# defenders (a castle there holds 45 archers or more).
POISON_FROM = 13


def army_candidates(th_level: int) -> list[tuple[str, dict[str, int]]]:
    """Armies worth trying at a town hall, as (label, army). Each fills the
    camps and the spell factory and brings every hero.

    The first is the env's full army when it has one (below town hall 13,
    `FULL_UNTIL`). The others are built
    from what the town hall's units are (not from their names):

    ground     tanks in front, wall breakers, ranged troops behind, a healer
    air        the strongest flier that goes for anything, with enough
               striking spells to take out an air defense (and from town
               hall 13, `POISON_FROM`, a poison for the castle's defenders)
    bombers    fliers that go for defenses, with cheap fliers to clean up
    jump       troops that go for defenses over the walls, with healing spells
    burrow     troops that travel under walls and traps (miners, town hall
               10 on), with healing spells and a poison for the castle
    hybrid     the same with troops that jump the walls to defenses
    mixed      some of each

    From town hall 10 on also:

    lavaloon   flying shields (lava hounds), balloons and cheap fliers
    queen      queen charge: the queen with four healers, then miners and
               hog riders
    bowitch    big tanks, witches and bowlers
    edrag, edrag_loon  the heaviest flier when it is not the best for its
               space (the electro dragon, town hall 11), alone or with
               balloons
    yeti       yeti smash (town hall 12)
    riders     dragon riders with balloons (town hall 13)
    titan      electro titans with druids, bowlers and the flame flinger
               (town hall 14)
    roots      root riders, who ride through the walls, with druids, hog
               riders and ranged troops (town hall 15)
    meteor     meteor golems with druids, apprentice wardens and bowlers
               (town hall 17)

    The ice block (town hall 14) comes with the big armies, cast like a
    freeze, and so does the totem (town hall 16) where a lone striking spell
    would go; the queen charge takes healers that fly, and from town hall 15
    a revive spell for a hero who falls. From town hall 16, where there is
    room for two siege machines, an army brings one that goes for the town
    hall and one that goes for the defenses (`_sieges_for`; the second one
    is the sky wagon where the town hall has it, 17). At town hall 17 the
    queen charge, the titans, the root riders and the meteor golems bring
    the heroic spell for their heroes.

    Every army brings as many heroes as the hero hall has slots for; a hero
    who supports the others (the Grand Warden) always comes, flying with an
    army of fliers (`default_hero_modes`).
    """
    camp, room = stats.camp_capacity(th_level), stats.spell_capacity(th_level)
    troops, spells, heroes = _units_at(th_level)
    kinds: dict[str, list] = {}
    for u in troops:
        if _troop_kind(u):
            kinds.setdefault(_troop_kind(u), []).append(u)
    # Siege machines take no camp space; one comes on top (`_siege_for`).
    machines = kinds.pop("siege", [])

    def worth(u) -> float:
        return (u.dps or u.heal) * u.hp / (u.housing * u.housing)

    def best(kind: str):
        return max(kinds[kind], key=worth) if kind in kinds else None

    def cheap(kind: str):
        return min(kinds[kind], key=lambda u: (u.housing, -worth(u))) if kind in kinds else None

    fighters = [u for u in troops if u.dps > 0 and not u.suicide and u.targets == "any"]
    filler = min(fighters, key=lambda u: (u.housing, -u.range)) if fighters else None

    def pack(parts: list[tuple]) -> dict[str, int]:
        """Camp space shared out by weight; what is left over goes to the
        first units that fit, then to the cheapest fighter."""
        parts = [(u, share) for u, share in parts if u is not None and share > 0]
        total = sum(share for _, share in parts) or 1.0
        out: dict[str, int] = {}
        left = camp
        for u, share in parts + [(u, 0.0) for u, _ in parts] + ([(filler, 0.0)] if filler else []):
            k = (int(share / total * camp + 0.5) if share else left) // u.housing
            k = min(k, left // u.housing)
            if k > 0:
                out[u.name] = out.get(u.name, 0) + k
                left -= k * u.housing
        return out

    def cast(order: list[tuple]) -> dict[str, int]:
        """Spell factory space, to the kinds of spell in `order`: (kind, at
        most how many; None = as many as fit)."""
        out: dict[str, int] = {}
        left = room
        for kind, most in order + [(_spell_kind(sp), None) for sp in spells]:
            sp = next((sp for sp in spells if _spell_kind(sp) == kind), None)
            if sp is None:
                continue
            k = left // sp.housing if most is None else min(most, left // sp.housing)
            if k > 0:
                out[sp.name] = out.get(sp.name, 0) + k
                left -= k * sp.housing
        return out

    def strikes_for_an_air_defense() -> int:
        """How many striking spells destroy the toughest defense that only
        shoots up (0 if the spell factory cannot hold that many)."""
        sp = next((sp for sp in spells if _spell_kind(sp) == "strike"), None)
        hp = 0.0
        for name in stats.defense_names():
            level = stats.building_level_at_th(name, th_level)
            if level > 0:
                st = stats.building(name, level)
                if st.hits_air and not st.hits_ground and st.dps > 0 and not st.lightning_immune:
                    hp = max(hp, st.hp)
        if sp is None or not hp:
            return 0
        n = math.ceil(hp / sp.damage)
        return n if n * sp.housing <= room else 0

    def one(u) -> tuple:
        return (u, u.housing / camp) if u is not None and camp else (None, 0.0)

    tank, jumper, breaker = best("tank"), best("jumper"), best("breaker")
    ranged, shooter, melee = best("ranged"), cheap("ranged"), cheap("melee")
    air, flier, bomber, healer = best("air"), cheap("air"), best("bomber"), best("healer")
    shield, burrower = best("air_tank"), best("burrower")
    # A troop that gives everyone around it more hit points (the apprentice
    # warden, town hall 13): one with every big ground army, more with the
    # meteor golems. Without any, the meteor golems' openers 3-starred
    # th19_farming in 9% of runs, with one in 38%, with three in 55%.
    guard = max((u for u in troops if u.support and u.aura_hp > 0), key=worth, default=None)
    # (A little more than its space, so that rounding leaves one.)
    aided = (guard, 1.3 * guard.housing / camp) if guard else (None, 0.0)
    out: list[tuple[str, dict[str, int]]] = []

    def add(label: str, army: dict[str, int], siege: str | None = None) -> None:
        army = {k: v for k, v in army.items() if v > 0}
        if machines and stats.siege_capacity(th_level) > 0 and not any(
                stats.is_siege(n) for n in army):
            for name in _sieges_for(army, th_level, machines, siege):
                army[name] = 1
        if (any(not stats.is_spell(n) and not stats.is_hero(n) for n in army)
                and not stats.army_problems(army, th_level) and all(army != a for _, a in out)):
            out.append((label, army))

    def lords_for(fly: bool = False, first: tuple = ()) -> dict[str, int]:
        """As many heroes as the hero hall has slots for: the ones named in
        `first`, a hero who supports the others (the Grand Warden: his aura
        and his tome), then the strongest, and for an army of fliers the ones
        that fly or can hit fliers first."""
        def strength(name: str) -> tuple:
            h = stats.hero(name, stats.troop_level_at_th(name, th_level))
            return (name in first, h.support, fly and (h.flying or h.range >= 2.0), h.dps * h.hp)
        slots = stats.hero_slots(th_level) if hasattr(stats, "hero_slots") else len(heroes)
        return {name: 1 for name in sorted(heroes, key=strength, reverse=True)[:slots]}

    lords, flyers = lords_for(), lords_for(fly=True)
    full = getattr(env_mod, "FULL_ARMIES", {}).get(th_level)
    if full and th_level < FULL_UNTIL:
        add("full", dict(full))
    add("ground", {**pack([one(healer) if tank else (None, 0.0), aided, (tank, 0.30), (breaker, 0.06),
                           (ranged, 0.34), (shooter, 0.15), (melee, 0.15)]),
                   **cast([("heal", 1), ("boost", 1), ("strike", None)]), **lords})
    if air is not None:
        kills = strikes_for_an_air_defense()
        # From town hall 13 a poison for the clan castle's defenders: a
        # castle of 45 archers or more shreds the fliers (solver round 9).
        poison = [("poison", 1)] if th_level >= POISON_FROM else []
        order = ([("strike", kills)] + poison + [("boost", None), ("heal", None)] if kills
                 else poison + [("boost", None)])
        add("air", {**pack([(air, 1.0), (flier, 0.0)]), **cast(order + [("strike", None)]), **flyers},
            "slammer")
    if bomber is not None:
        add("bombers", {**pack([(shield, 2 * shield.housing / camp) if shield else (None, 0.0),
                                (bomber, 0.6), (flier or shooter, 0.4)]),
                        **cast([("boost", 1), ("heal", 1), ("strike", None)]), **flyers})
    if jumper is not None:
        add("jump", {**pack([(jumper, 0.7), (ranged, 0.2), (shooter, 0.1)]),
                     **cast([("heal", None)]), **lords})
    if burrower is not None:
        # Under the walls and the traps, kept alive by healing spells; the
        # poison for the castle's defenders.
        add("burrow", {**pack([(burrower, 1.0)]), **cast([("heal", None), ("poison", 1)]), **lords})
        add("hybrid", {**pack([(burrower, 0.65), (jumper, 0.35)]),
                       **cast([("heal", None), ("poison", 1)]), **lords})
    add("mixed", {**pack([(tank, 0.2), (jumper, 0.2), (air, 0.3), (ranged, 0.2), (breaker, 0.05),
                          (melee, 0.05)]),
                  **cast([("boost", 1), ("heal", 1), ("strike", None)]), **lords})
    if th_level >= 10:
        # The big armies of town hall 10 on.
        if shield is not None and bomber is not None:
            # Lava-loon: hounds soak the air defenses, balloons take the
            # defenses down, cheap fliers clean up; rage, haste and a freeze
            # carry them through the core, lightning on an air defense.
            add("lavaloon", {**pack([(shield, 2 * shield.housing / camp), (bomber, 0.55),
                                     (flier, 0.2)]),
                             **cast([("boost", 2), ("freeze", 1), ("ice_block", 1), ("poison", 1),
                                     ("haste", 2), ("totem", 1), ("strike", None)]), **flyers})
        queen = next((h for h in heroes if stats.hero(h, stats.troop_level_at_th(h, th_level)).range
                      >= 4.0 and not stats.hero(h, stats.troop_level_at_th(h, th_level)).support), None)
        # The healers that fly after her (not the druid, town hall 14, who walks).
        medic = max((u for u in kinds.get("healer", []) if u.flying), key=worth, default=None)
        if queen is not None and medic is not None and (burrower or jumper) is not None:
            # Queen charge: the queen with healers behind her clears one
            # side, the miners and hog riders follow.
            add("queen", {**pack([(medic, 4 * medic.housing / camp), aided, (burrower, 0.4),
                                  (jumper, 0.25), (shooter, 0.0)]),
                          **cast([("boost", 1), ("revive", 1), ("heroic", 1), ("heal", None), ("poison", 1)]),
                          **lords_for(first=(queen,))})
        ranged_ = kinds.get("ranged", [])
        summoner = max((u for u in ranged_ if u.summon), key=worth, default=None)
        # Bowlers: not the meteor golem (town hall 17), which leads an army of its own.
        bouncer = max((u for u in ranged_ if u.splash_radius > 0 and not u.summon and 6 <= u.housing < 20),
                      key=lambda u: u.hp, default=None)
        big = max(kinds.get("tank", []), key=lambda u: u.hp, default=None)
        if summoner is not None and bouncer is not None and big is not None:
            # Bowler-witch: big tanks in front, witches raising skeletons and
            # bowlers behind them; rage, a freeze and a poison for the core.
            add("bowitch", {**pack([(big, 2 * big.housing / camp), aided, (summoner, 0.3), (bouncer, 0.4),
                                    (breaker, 0.04), one(healer)]),
                            **cast([("boost", 2), ("freeze", 1), ("ice_block", 1), ("poison", 1),
                                    ("heal", None)]),
                            **lords})
        heavy = max(kinds.get("air", []), key=lambda u: u.hp, default=None)
        if heavy is not None and heavy is not air:
            # A heavier flier than the best one by strength for its space
            # (the electro dragon, whose bolt chains through buildings):
            # alone, and with balloons for the defenses.
            spells_for = cast([("boost", 3), ("freeze", 2), ("ice_block", 1), ("poison", 1),
                               ("totem", 1), ("strike", None)])
            add("edrag", {**pack([(heavy, 0.8), (bomber, 0.2)]), **spells_for, **flyers}, "blimp")
            add("edrag_loon", {**pack([(heavy, 0.6), (bomber, 0.4)]), **spells_for, **flyers},
                "slammer")
        yeti = max((u for u in kinds.get("melee", []) if getattr(u, "mites", 0)), key=worth, default=None)
        if yeti is not None:
            # Yeti smash: yetis in front (their yetimites jump the walls to
            # the defenses), witches and wizards behind, the wall wrecker
            # through the walls to the town hall.
            witch = max((u for u in kinds.get("ranged", []) if u.summon), key=worth, default=None)
            add("yeti", {**pack([(yeti, 0.55), aided, (witch, 0.2), (ranged, 0.15), (breaker, 0.04),
                                 one(healer)]),
                         **cast([("boost", 2), ("freeze", 1), ("ice_block", 1), ("poison", 1),
                                 ("heal", None)]),
                         **lords}, "wrecker")
        rider = max((u for u in kinds.get("bomber", []) if u.housing >= 20), key=lambda u: u.hp,
                    default=None)
        if rider is not None and bomber is not None and rider is not bomber:
            # Dragon riders (town hall 13): heavy fliers that go for the
            # defenses, with balloons beside them and a few cheap fliers.
            add("riders", {**pack([(rider, 0.6), (bomber, 0.3), (flier, 0.1)]),
                           **cast([("boost", 3), ("freeze", 2), ("ice_block", 1), ("poison", 1),
                                   ("totem", 1), ("strike", None)]), **flyers}, "blimp")
        titan = max((u for u in kinds.get("melee", []) if getattr(u, "aura_radius", 0) > 0),
                    key=lambda u: u.hp, default=None)
        if titan is not None:
            # Titan smash (town hall 14): electro titans in front, whose aura
            # hits everything around them, a ground healer (the druid) with
            # them, bowlers and wizards behind, the flame flinger on the
            # defenses from afar; rage, a freeze and an ice block for the core.
            walker = max((u for u in kinds.get("healer", []) if not u.flying), key=worth, default=healer)
            add("titan", {**pack([(titan, 0.45), aided, (walker, 2 * walker.housing / camp) if walker else (None, 0.0),
                                  (bouncer or ranged, 0.25), (ranged, 0.1), (breaker, 0.03)]),
                          **cast([("boost", 2), ("heroic", 1), ("ice_block", 1), ("freeze", 1), ("poison", 1),
                                  ("heal", None)]),
                          **lords}, "flinger")
        roots = max((u for u in kinds.get("tank", []) if getattr(u, "wall_hit", 0) > 0),
                    key=lambda u: u.hp, default=None)
        if roots is not None:
            # Root riders (town hall 15): tanks for the defenses that ride
            # through the walls and open them for the rest, druids healing
            # them, hog riders through the openings and ranged troops
            # behind; rage, a freeze, an ice block and a totem for the core.
            walker = max((u for u in kinds.get("healer", []) if not u.flying), key=worth, default=healer)
            add("roots", {**pack([(roots, 0.45), aided, (walker, 2 * walker.housing / camp) if walker else (None, 0.0),
                                  (jumper, 0.2), (bouncer or ranged, 0.15)]),
                          **cast([("boost", 2), ("heroic", 1), ("ice_block", 1), ("freeze", 1), ("totem", 1),
                                  ("poison", 1), ("heal", None)]),
                          **lords}, "flinger")
        meteor = max((u for u in ranged_ if u.splash_radius > 0 and u.housing >= 20), key=lambda u: u.hp,
                     default=None)
        if meteor is not None:
            # Meteor golems (town hall 17): heavy ground troops that hit
            # anything from afar and throw half of themselves over the walls,
            # druids healing them and apprentice wardens' auras over them, a
            # few bowlers behind, wall breakers and the wall wrecker to the
            # town hall; rage, the heroic spell (faster, a third less damage,
            # over the walls), a freeze, an ice block, a totem and a poison
            # for the core.
            walker = max((u for u in kinds.get("healer", []) if not u.flying), key=worth, default=healer)
            add("meteor", {**pack([(meteor, 0.5), (walker, 2 * walker.housing / camp) if walker else (None, 0.0),
                                   (guard, 3 * guard.housing / camp) if guard else (None, 0.0),
                                   (bouncer or ranged, 0.07), (ranged, 0.05), (breaker, 0.03)]),
                           **cast([("boost", 2), ("heroic", 1), ("freeze", 1), ("ice_block", 1), ("totem", 1),
                                   ("poison", 1),
                                   ("heal", None)]),
                           **lords}, "wrecker")
    return out


def mutate_army(army: dict[str, int], th_level: int, rng: np.random.Generator) -> dict[str, int] | None:
    """The army with some of one unit swapped for another the town hall has:
    troops for troops within the camps, spells for spells within the spell
    factory; or, when the hero hall has fewer slots than the town hall has
    heroes, one hero for another; or one siege machine for another. None if
    the draw gave nothing new."""
    troops, spells, heroes = _units_at(th_level)
    machines = [u.name for u in troops if u.siege]
    mine_siege = [n for n in machines if army.get(n, 0) > 0]
    others = [n for n in machines if n not in mine_siege]
    if mine_siege and others and rng.random() < 0.15:
        # One machine for another (the others the army brings stay).
        gone = mine_siege[int(rng.integers(len(mine_siege)))]
        out = {k: v for k, v in army.items() if k != gone}
        out[others[int(rng.integers(len(others)))]] = 1
        return None if stats.army_problems(out, th_level) else out
    benched = [h for h in heroes if not army.get(h)]
    mine = [h for h in heroes if army.get(h)]
    if benched and mine and rng.random() < 0.15:
        gone = mine[int(rng.integers(len(mine)))]
        out = {k: v for k, v in army.items() if k != gone}
        out[benched[int(rng.integers(len(benched)))]] = 1
        return None if stats.army_problems(out, th_level) else out
    in_spells = [sp for sp in spells if army.get(sp.name, 0) > 0]
    if in_spells and len(spells) > 1 and rng.random() < 0.3:
        pool, cap = spells, stats.spell_capacity(th_level)
    else:
        pool, cap = [u for u in troops if _troop_kind(u) not in (None, "siege")], stats.camp_capacity(th_level)
    have = [u for u in pool if army.get(u.name, 0) > 0]
    if not have or len(pool) < 2:
        return None
    src = have[int(rng.integers(len(have)))]
    others = [u for u in pool if u.name != src.name]
    dst = others[int(rng.integers(len(others)))]
    out = dict(army)
    free = cap - sum(out.get(u.name, 0) * u.housing for u in pool)
    # Give up at least enough of `src` for one `dst`, at most about a third.
    need = max(1, math.ceil((dst.housing - free) / src.housing))
    k = max(need, int(rng.integers(1, max(out[src.name] // 3, 1) + 1)))
    if k > out[src.name]:
        return None
    out[src.name] -= k
    free += k * src.housing
    add = free // dst.housing
    out[dst.name] = out.get(dst.name, 0) + add
    free -= add * dst.housing
    out[src.name] += free // src.housing      # what is left over goes back
    out = {name: n for name, n in out.items() if n > 0}
    if out == {name: n for name, n in army.items() if n > 0} or stats.army_problems(out, th_level):
        return None
    return out


# --------------------------------------------------------------- solve


# The defaults of `solve`, used by scripts/solve.py and scripts/attack.py
# alike: seconds to find a 3-star and choose the army, seconds of that for
# trying armies, seconds to refine, sim seeds per final check, and worker
# processes (the machine is often shared: a few, not every core).
BUDGET_S, ARMY_S, REFINE_S, CHECK_SEEDS, WORKERS = 120.0, 60.0, 90.0, 40, 4
# From this town hall on refining gets longer by default (`refine_time`): the
# bases are harder and, from town hall 16, attacks take about three times as
# long to simulate. One solve then takes 5 to 6 minutes instead of about 3
# (and a default solve, with its last stage, about 9: `FINISH_S`). On
# real town hall 13 and 14 bases (ten, from labelled screenshots) 90 s of
# refining left the plans short: the race's best plan 3-starred 60-75 % of
# its runs on the harder ones, and the final plans 79 % of 100 unseen replays
# with traps, teslas, castle and taps varied (the worse of two solves 75 %);
# with 240 s, 89.5 % (the worse of two 86 %), and with the bases' real traps
# 83 % -> 88 %.
REFINE_LONG_FROM, REFINE_LONG_S = 13, 240.0


def refine_time(th_level: int | None) -> float:
    """Seconds of refining by default at a town hall."""
    return REFINE_LONG_S if th_level is not None and th_level >= REFINE_LONG_FROM else REFINE_S


# Attacks every army gets in its first look (`solve`), as many for a slow one
# to simulate as for a fast one: by the clock, the electro dragons got twice
# the attacks of the meteor golems and won the choice on that alone (town
# hall 19). Then the best `TRIAL[0]` armies' best plans are tried side by side.
LOOK_EVALS = 48
# (armies, plans of each, new scenarios for each plan), one after the other.
TRIAL = ((8, 16, 3), (5, 8, 6), (4, 6, 11))

# From this town hall on the solver brings clan castle troops of its own by
# default (`solve`'s castle_troops="auto"). Below it the bases fall to the
# camps alone.
CASTLE_TROOPS_FROM = 10

# Scenario numbers (see `solve`): 0 is where a plan is first looked for, the
# final checks run from 1000 on, the pick from 2000 (all with tap error), the
# race from `RACE_FROM`.
PICK_FROM, PICK_MORE, RACE_FROM = 2000, 3000, 10000
# The best few of the pick get this many runs more.
LAST = (3, 40)
# Of the changes to an army in refining (`_Race.ARMY_SHARE`), the share that
# gives its heroes other pets (`stats.pet_pairings`) instead of other units.
# It costs no time (the race keeps its budget). On six town hall 14 bases and
# three higher ones, two default solves each, it chose other pets 3 times in
# 18 and no gain over the default pairs showed beyond the run-to-run noise
# (a plan holds up best with the pets it was tuned with, whichever they are).
PET_SHARE = 0.3

# Restarts (`solve`'s restarts): the whole solve, the choice of army and the
# refining, run this many times on its own (each with its own random seed and
# its own scenarios), and the plan kept that 3-stars most often in scenarios
# none of them was tuned or picked on. Two solves of one base end up far apart
# (one 22/40, another 40/40), and a person gets one. On ten real town hall 13
# and 14 bases (two solves each with 90 s of refining, 100 unseen replays
# with everything varied) the plan kept this way 3-starred 83 % on average,
# one solve 79 % and the worse of two 75 %; it kept the better plan of the
# two 8 times in 10. Each restart takes as long as a solve, so one after the
# other they are not worth it: the same time spent refining
# (`REFINE_LONG_FROM`) gained more. Below that town hall there is one.
RESTARTS = 1
# From the town hall where refining runs long (`REFINE_LONG_FROM`) a default
# solve restarts up to this many times, as many as the machine can run side
# by side (`restarts_for`): each restart is a process of its own with its own
# workers, so on a machine with the cores two cost the time of one. One
# solve of a real town hall 14 base is a draw: four solves of each of four
# parsed bases 3-starred the true base 53 to 91, 63 to 91, 86 to 96 and 48 to
# 78 times in 100, and (with twelve more solves) three quarters of the
# spread within a base was between plans grown from the same army. Two
# solves and the last stage (`FINISH_S`) on the same bases and seeds: 79 to
# 93, 96 to 100, 92 to 98 and 56 to 96.
RESTARTS_LONG = 2
# Scenario numbers of the choice between restarts (with tap error, like the
# pick's): the first `SELECT[0]` for each plan, `SELECT[1]` more for those
# within `SELECT_CLOSE` of the best in 3-star rate. Sixteen plans of four
# parsed town hall 14 bases (four solves each), each run in 300 such
# scenarios and 100 times on the true base: the plan kept of three by 40
# scenarios 3-starred the true base 83.0 % of the time on average, by 100
# 84.3 %, by 200 85.0 % (one solve 76.4 %, the best of the three 87.4 %).
SELECT_FROM, SELECT, SELECT_CLOSE = 5000, (100, 100), 0.1
# The last stage of a solve (`_finish`), from the town hall where refining
# runs long: the plans its restarts ended with are refined on for this long
# in one race with the workers of all of them, their armies as they are,
# cleanup drops allowed. Its scenario numbers are those of a restart far
# beyond the real ones (`FINISH_ATTEMPT`). Measured as two solves with three
# workers each and 200 s of last stage with six (the same work as 150 s with
# the eight of a default solve), 100 replays on the true base with traps,
# teslas, castle and taps varied: on four parsed town hall 14 bases, four
# seeds each, 87.6 % 3 stars on average where one solve gave 76.4 % (the
# worst of the sixteen 56 % for 48 %); on three true town hall 14 layouts,
# two seeds each, 89.7 % for 73.3 % (worst 81 % for 39 %). The last stage
# kept the first solve's plan 13 times in 22 and the second's 9 times. What
# is left is the parse: on the one base still unsteady (56 to 96) the plans
# 3-star the parsed layout 80 to 94 times in 100.
FINISH_S, FINISH_ATTEMPT = 150.0, 1000
# When all restarts end on the same army with plans that are not reliable (the
# best below the first number in 3-star rate, `_Plan.rate`), the last stage
# gives the best other army that dropped out of their refining a second chance
# if its best plan was within the second number of theirs: the third number's
# share of the time it is refined alone, then it races their plans. Armies
# improve at different speeds and share the attacks of a race, so a slow
# starter can be out before it has shown what it can become: on a town hall 16
# base the electro dragons left the race at 0.70 against a queen walk's 0.70,
# both solves went on with the queen (51 3-stars in 100 on the true base), and
# refined alone the dragons got 90. From three such pairs of solves of town
# hall 16 bases, the last stage run three times each way, 200 replays on the
# true base: 80.2 % 3 stars on average with the second chance, 70.6 % without
# (8 of the 9 better). From solves that were reliable already (0.87 and 0.91, one
# town hall 17 base) it cost some: 86 % with it, 92 % without. Racing along
# from the start of the last stage was not enough (the queen kept, 99/200,
# without the dragons 117/200), nor was sharing the time between the dropped
# armies of both solves (73 %). Giving the two solves an army each from the
# start, when their trials do not tell the best two apart, did not help
# either: 88.6 % with it, 92.1 % without (eight pairs of solves of five bases).
OTHER_BELOW, OTHER_ARMY, OTHER_SHARE = 0.85, 0.15, 0.5
# Exams: what a plan is worth is asked in new scenarios it was neither tuned
# nor chosen on (`_exam`), the same for all plans asked at once, `EXAM[0]` of
# them and `EXAM[1]` more when two are within `SELECT_CLOSE`.
# The restarts' plans have one before the last stage, and with 3 stars in
# `SURE` of its scenarios the best is kept as it is and there is no last stage.
# After it, its plan has to 3-star at least as many new ones as the best
# restart's. Short of `RELIABLE` the solve goes on in rounds (`_persist`)
# until it is reliable or `CAP_S` seconds have gone by in all.
# Measured on 22 solves of ten true layouts of town hall 15 to 19, races of a
# fixed number of attacks, 600 replays of each plan in other scenarios. The
# exam kept a restart's plan 8 times, which saves 1 to 2.5 minutes each (six
# of them against the last stage they would have had: +0.8 points, one +5.0,
# the others -0.7 to +1.2). Three bases that were weak (town hall 16 and 19),
# ten solves: 93.4 % with a last stage and nothing else, 95.3 % with these
# rules (+1.9, standard error 0.6), the worst 86.8 and 90.5; ten solves of
# seven steadier ones 97.5 % both ways and no time more. Four of the 22 went
# on: 89.9 -> 93.1 %, for 11 minutes twice and up to the cap twice; the last
# two were still at 92 and 90 % and said so. Of the 20 called reliable, 17
# had 95 % in the 600 replays and the other three 94.3 to 94.8.
# What a round should be, from four plans at 90 to 94 %: 150 s of refining
# further gave +1.9 points, 450 s +3.5, new restarts and a race with them
# (about as long as that) +4.0. Refining an army alone that the restarts had
# dropped gave +1 twice, and 25 and 48 points less than the plan twice.
EXAM, SURE, RELIABLE = (200, 200), 0.97, 0.95
CAP_S, ROUND_S = 1620.0, 150.0
EXAM_FROM = 20000000        # scenario numbers of the exams, beyond those of every restart and round
# Each restart's scenario numbers are this far from the last one's.
ATTEMPT_SPAN = 100000


@dataclass
class _Try:
    """One army the solver tries, and the best it has done with it."""
    label: str
    army: dict[str, int]
    levels: Levels
    events: list | None = None        # its best plan so far
    sim_seed: int = 0                 # the sim seed that plan is known under
    found_by: str = "search"
    result: dict | None = None        # of that plan where it was found
    found_at: float | None = None     # seconds of searching until its first 3-star
    population: list = field(default_factory=list)
    held: list | None = None          # its best plan's 3-star runs and runs in the trial and the race
    changes: int = 0                  # army mutations away from a candidate
    castle: list = field(default_factory=list)   # its clan castle troops, [name, level]
    pets: dict | None = None          # hero -> pet; None: `stats.default_pets`

    @property
    def modes(self) -> dict[str, str]:
        """The modes its heroes are set to (`default_hero_modes`)."""
        return default_hero_modes(self.army)

    @property
    def key(self) -> tuple:
        return _army_key(self.army, self.levels, self.modes, self.castle, self.pets)

    def heroes(self) -> list[str]:
        return [h for h, n in self.army.items() if n > 0 and stats.is_hero(h)]


def _worth(o: Outcome) -> float:
    """What a run says about a plan: 1 for 3 stars; a loss counts a little
    the closer it came. Of the measures tried on 40 openers with 60 runs each
    (town hall 19), this one told best from 5 to 20 runs which plan wins more
    often in the others."""
    return 1.0 if o.stars == 3 else 0.5 * o.destruction ** 8


@dataclass
class _Plan:
    """One plan in a race, with every run it has had."""
    tr: "_Try"
    groups: list
    events: tuple
    prior: float = 0.3                         # what is expected of it before its first run
    on: list = field(default_factory=list)     # the scenarios it ran in, by number
    outs: list = field(default_factory=list)   # and what came of it there
    family: int = 0
    # The prior counts as much as this many runs. The best of many plans tried
    # a few times each owes much of its record to luck; this holds it back.
    # Changed copies of one plan differ less than openers do (their true rates
    # by 2 to 6 points on a town hall 19 base, openers' by 7), so theirs counts
    # for more (`_Race.kid`).
    prior_runs: int = 10

    @property
    def wins(self) -> int:
        return sum(o.stars == 3 for o in self.outs)

    @property
    def rate(self) -> float:
        """The 3-star rate to expect of it, near misses counted a little."""
        return ((sum(_worth(o) for o in self.outs) + self.prior_runs * self.prior)
                / (len(self.outs) + self.prior_runs))


class _Race:
    """Tuning plans until one holds up whatever the dice, and choosing the
    army on the way.

    Every plan keeps all the runs it has had, each in a scenario nobody was
    chosen on before, so its record is worth more the longer it stays in. A
    generation makes `KIDS` changed copies of the best plans, runs them in a
    few new scenarios, the better third of them in more and the best few of
    those in more again (`STEPS`); the best plans so far run along. So a
    lucky plan is found out and few attacks go to bad ones.

    Several families race side by side (an army with some of its plans, and the
    changes to both): each gets as many attacks as the others, however slow it is to simulate, and the
    weakest drop out as the time goes (`FAMILIES`).
    """

    KIDS = 24
    STEPS = ((24, 5), (8, 10), (3, 20))    # (plans still in, scenarios more for each)
    KID_PRIOR = 40                         # runs a changed copy's prior counts as
    # The best plans run along with the copies, up to this many runs: a leader
    # soon has a long record, and a copy with a lucky short one does not pass it.
    ELITE, ENOUGH = 4, 200
    KEEP = 10                              # plans a family keeps
    FAMILIES = ((0.2, 4), (0.45, 3), (0.75, 2), (1.0, 1))   # until this share of the time: so many families
    ARMY_SHARE = 0.12                      # of the copies that change the army too

    def __init__(self, ev: _Evaluator, scenario: Callable[[int], Scenario], tiles_of: Callable,
                 rng: np.random.Generator, vary: Callable | None = None, first: int = 1,
                 cleanup: bool = False):
        self.ev, self.scenario, self.tiles_of, self.rng, self.vary = ev, scenario, tiles_of, rng, vary
        self.cleanup = cleanup             # changes may hold troops back for a cleanup drop
        self.next = first                  # the next scenario nobody has run in
        self.families: dict[int, list[_Plan]] = {}
        self.dropped: list[_Plan] = []     # the best plan of each family that is out
        self.out: list[list[_Plan]] = []   # and all the plans it had, best first
        self.seen: set = set()
        self.evals = 0

    def block(self, n: int) -> list[int]:
        self.next += n
        return list(range(self.next - n, self.next))

    def enter(self, tr: "_Try", plans: Iterable[list[Group]], prior: float = 0.3) -> list[_Plan]:
        """New plans for the army `tr` (not in a family yet)."""
        out = []
        for groups in plans:
            events = _decode(groups, self.tiles_of(tr))
            if events and (id(tr), events) not in self.seen:
                self.seen.add((id(tr), events))
                out.append(_Plan(tr, groups, events, prior))
        return out

    def play(self, plans: list[_Plan], on: list[int], deadline: float | None = None,
             max_evals: int | None = None) -> None:
        """Run every plan in the scenarios `on`; what is not played out by the
        deadline is left out."""
        jobs = [(p, j) for j in on for p in plans]
        if max_evals is not None:
            jobs = jobs[:max(max_evals - self.evals, 0)]
        tasks = [(p.events, (self.scenario(j),), False, p.tr.key, deadline) for p, j in jobs]
        for (p, j), res in zip(jobs, self.ev.map(tasks)):
            if res[0] is not None:
                self.evals += 1
                p.on.append(j)
                p.outs.append(res[0])

    def ranked(self, family: int | None = None) -> list[_Plan]:
        """The plans that have run, best first."""
        of = self.families.values() if family is None else [self.families[family]]
        return sorted((p for plans in of for p in plans if p.outs), key=lambda p: p.rate, reverse=True)

    def kid(self, family: int) -> _Plan | None:
        """A changed copy of one of the family's better plans."""
        rng, pool = self.rng, self.ranked(family)
        parent = pool[int(len(pool) * rng.random() ** 2)]
        tr, groups = parent.tr, parent.groups
        if self.vary is not None and rng.random() < self.ARMY_SHARE:
            tr = self.vary(tr)
            if tr is None:
                return None
            groups = _refit(groups, self.tiles_of(tr).units(tr.army), self.tiles_of(tr))
        else:
            same = [p for p in pool if p.tr is tr]
            if rng.random() < 0.1 and len(same) > 1:
                groups = _crossover(groups, same[int(rng.integers(len(same)))].groups,
                                    {**tr.army, CASTLE: 1}, rng)
            lost = [o for o in parent.outs if o.stars < 3]
            o = (lost or parent.outs)[int(rng.integers(len(lost or parent.outs)))]
            groups = _mutate(groups, self.tiles_of(tr), rng, o.standing if lost else (), o.track, o.castle_at,
                             reserve=self.cleanup)
        new = self.enter(tr, [groups], parent.rate)
        for p in new:
            p.prior_runs = self.KID_PRIOR
        return new[0] if new else None

    def run(self, budget_s: float, max_evals: int | None = None,
            on_progress: Callable[[float, int, _Plan], None] | None = None) -> _Plan | None:
        """Race until the time is up, or the best plan has won nearly every
        one of `ENOUGH` runs. Returns the best plan."""
        t0 = _now()
        deadline = t0 + budget_s if max_evals is None else None

        def spent() -> float:
            return (_now() - t0) / max(budget_s, 1e-9) if max_evals is None else self.evals / max(max_evals, 1)

        top = None
        while self.ranked():
            top = self.ranked()[0]
            if on_progress:
                on_progress(_now() - t0, self.evals, top)
            if spent() >= 1.0 or (len(top.outs) >= self.ENOUGH // 2 and top.wins >= 0.99 * len(top.outs)):
                break
            # The families still in, best first.
            left = next(n for share, n in self.FAMILIES if spent() < share)
            alive = sorted((f for f in self.families if self.ranked(f)),
                           key=lambda f: self.ranked(f)[0].rate, reverse=True)[:left]
            self.out += [self.ranked(f) for f in self.families if f not in alive and self.ranked(f)]
            self.dropped = [plans[0] for plans in self.out]
            self.families = {f: self.families[f] for f in alive}
            kids: list[_Plan] = []
            for i in range(4 * self.KIDS):
                if len(kids) >= self.KIDS:
                    break
                kid = self.kid(alive[i % len(alive)])
                if kid is not None:
                    kids.append(kid)
                    kid.family = alive[i % len(alive)]
            if not kids:
                break
            still = kids
            for step, (n, more) in enumerate(self.STEPS):
                # In equal numbers from each family, so that one that is
                # behind can catch up while it is in.
                each = math.ceil(n / len(alive))
                still = [p for f in alive
                         for p in sorted((k for k in still if k.family == f), key=lambda p: p.rate,
                                         reverse=True)[:each]]
                along = [p for f in alive for p in self.ranked(f)[:math.ceil(self.ELITE / len(alive))]
                         if len(p.outs) < self.ENOUGH] if step else []
                self.play(still + along, self.block(more), deadline, max_evals)
            for f in alive:
                self.families[f] += [k for k in kids if k.family == f and len(k.outs) > self.STEPS[0][1]]
                self.families[f] = self.ranked(f)[:self.KEEP] or self.families[f]
        return self.ranked()[0] if self.ranked() else top


def _kept(plans: Iterable[_Plan]) -> list[dict]:
    """Plans of a race written down for whoever goes on from them (`_finish`)."""
    return [{"groups": list(p.groups), "events": tuple(p.events), "army": dict(p.tr.army),
             "levels": p.tr.levels, "castle": [list(c) for c in p.tr.castle],
             "pets": p.tr.pets, "wins": p.wins,
             "label": p.tr.label + (f" +{p.tr.changes}" if p.tr.changes else ""),
             "runs": len(p.outs), "rate": p.rate} for p in plans]


def _final_checks(layout: list[Placement], plan: dict, th: int | None, missing: bool, check_seeds: int,
                  ev: _Evaluator) -> dict[str, dict]:
    """The checks `solve` reports on its final plan (`robustness_many`), on
    sim seeds from the plan's own + 1000."""
    first = int(plan["sim_seed"]) + 1000
    traps = bool(th is not None and trap_caps(th))
    teslas = bool(th is not None and hidden_caps(th))
    castle = len(layout_castle_fills(layout, th)) > 1

    kinds = {"robustness": {}}
    if traps:
        kinds["robustness_random_traps"] = {"random_traps": True}
    if teslas:
        kinds["robustness_random_hidden"] = {"random_hidden": True}
    if castle:
        kinds["robustness_castle"] = {"castles": True}
    kinds["robustness_taps"] = {"tap_error": True}
    if missing:
        kinds["robustness_missing"] = {"missing": True}
    kinds["robustness_everything"] = {"random_traps": traps, "random_hidden": teslas,
                                      "castles": castle, "tap_error": True, "missing": missing}
    if traps or teslas:
        # The layout as it might have come out of its generator: its
        # traps and hidden teslas placed again by the generators'
        # rules, the rest as it is. A fairer "as in the layout" than
        # the layout's one placement, which a plan can be unlucky on.
        kinds["robustness_generated"] = {"random_traps": traps, "random_hidden": teslas,
                                         "generated": True}
    return robustness_many(layout, plan, kinds, check_seeds, first_seed=first, evaluator=ev)


def _cores() -> int:
    return os.cpu_count() or 1


def restarts_for(th_level: int | None, workers: int = WORKERS) -> int:
    """How many times `solve` runs on its own by default at a town hall:
    once below `REFINE_LONG_FROM`; from there on as many times as the
    machine can run side by side with `workers` processes each, up to
    `RESTARTS_LONG`, so they cost no time."""
    if th_level is None or th_level < REFINE_LONG_FROM:
        return RESTARTS
    return max(min(RESTARTS_LONG, _cores() // max(int(workers), 1)), RESTARTS)


def finish_time(th_level: int | None) -> float:
    """Seconds a solve spends by default on its last stage (`_finish`):
    `FINISH_S` from the town hall where refining runs long, none below."""
    return FINISH_S if th_level is not None and th_level >= REFINE_LONG_FROM else 0.0


def _one(layout: list[Placement], kw: dict, k: int) -> tuple[dict, dict]:
    """Restart k of a solve: a solve with the seed `seed + 7919 k` and
    scenarios of its own, without checks or a last stage. Returns the plan
    and what `_keep` held at the end."""
    keep: dict = {}
    plan = solve(layout, **{**kw, "seed": kw["seed"] + 7919 * k}, check_seeds=0, restarts=1, finish_s=0,
                 _attempt=k, _keep=keep)
    return plan, keep


def _restart_main(conn, layout: list[Placement], kw: dict, k: int, talk: bool) -> None:
    """One restart in a process of its own (`_solves`): what it has to say
    and then its plan go down the pipe."""
    try:
        log = (lambda msg: conn.send(("say", msg))) if talk else None
        conn.send(("plan", _one(layout, {**kw, "log": log}, k)))
    except BaseException as e:      # the parent says what went wrong
        conn.send(("error", f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


def _solves(layout: list[Placement], restarts: int, kw: dict, side_by_side: int,
            first: int = 0) -> list[tuple[dict, dict]]:
    """The restarts of a solve (`_one`): (plan, what `_keep` held) of each,
    numbered from `first` on (seeds and scenarios go by the number).
    Up to `side_by_side` run at a time, each in a process of its own with
    its own workers; one at a time they run here."""
    say = kw.get("log") or (lambda msg: None)
    out: list = [None] * restarts
    if side_by_side <= 1:
        for k in range(restarts):
            if restarts > 1:
                say(f"restart {k + 1} of {restarts}")
            out[k] = _one(layout, kw, first + k)
        return out
    ctx = mp.get_context("spawn")
    todo, live = list(range(restarts)), {}
    try:
        while todo or live:
            while todo and len(live) < side_by_side:
                k = todo.pop(0)
                here, there = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_restart_main,
                                   args=(there, layout, {**kw, "log": None}, first + k, kw.get("log") is not None))
                proc.start()
                there.close()
                live[here] = (k, proc)
                say(f"restart {k + 1} of {restarts} started")
            for conn in mp_connection.wait(list(live)):
                k, proc = live[conn]
                try:
                    kind, what = conn.recv()
                except EOFError:
                    kind, what = "error", "it ended without a plan"
                if kind == "say":
                    say(f"[{k + 1}] {what}")
                    continue
                del live[conn]
                conn.close()
                proc.join()
                if kind == "error":
                    raise RuntimeError(f"restart {k + 1} of {restarts}: {what}")
                out[k] = what
    finally:
        for _, proc in live.values():
            proc.terminate()
    return out


def cap_time(th_level: int | None) -> float:
    """Seconds after which a solve starts no more rounds by default
    (`_persist`): `CAP_S` from the town hall where refining runs long, none
    below."""
    return CAP_S if th_level is not None and th_level >= REFINE_LONG_FROM else 0.0


def _select(layout: list[Placement], plans: list[dict], kw: dict, ev: _Evaluator,
            first: int | None = None, counts: tuple | None = None) -> tuple[int, list[int], int]:
    """Which of the plans (one of each restart) 3-stars most often in new
    scenarios none of them was tuned or picked on: every plan in the first
    `SELECT[0]`, then those still within reach of the best (`SELECT_CLOSE`)
    in `SELECT[1]` more. Returns (the best, 3-star runs of each, the most
    scenarios a plan ran in). `first` and `counts` stand in for `SELECT_FROM`
    and `SELECT`."""
    first, counts = SELECT_FROM if first is None else first, counts or SELECT
    th = th_level_of(layout)
    hide = bool(kw["hidden_teslas"] and th is not None and hidden_caps(th))
    missing = bool(kw["missing_pieces"] and missing_caps(layout, th))
    fills = layout_castle_fills(layout, th) if kw["unknown_castle"] else []
    fills = fills if len(fills) > 1 else []
    sim_seed = kw["sim_seed"]

    def scenario(i: int) -> Scenario:
        # As a solve's pick scenarios (`solve`'s scenario), numbers none of the restarts ran.
        return Scenario(traps=sim_seed + 1 + i if kw["hidden_traps"] else None, sim_seed=sim_seed + i,
                        hidden=sim_seed + 1 + i if hide else None,
                        castle=i % len(fills) if fills else None, taps=sim_seed + i,
                        missing=sim_seed + 1 + i if missing else None)

    def rate(k: int) -> float:
        return sum(o.stars == 3 for o in outs[k]) / max(len(outs[k]), 1)

    outs: list[list[Outcome]] = [[] for _ in plans]
    alive, done = list(range(len(plans))), 0
    for n in counts:
        if done:
            # Whoever is this far behind the best after the first round stays behind.
            alive = [k for k in alive if rate(k) >= max(map(rate, alive)) - SELECT_CLOSE]
            if len(alive) < 2:
                break
        on = [scenario(first + done + j) for j in range(n)]
        tasks = [(tuple(_plan_events(plans[k])), (sc,), False,
                  _army_key(plans[k]["army"], plans[k]["troop_level"], plans[k].get("hero_modes"),
                            plans[k].get("castle_troops"), plans[k].get("pets")))
                 for k in alive for sc in on]
        for t, res in zip([k for k in alive for _ in on], ev.map(tasks)):
            outs[t].append(res[0])
        done += n
    best = max(alive, key=lambda k: (sum(o.stars == 3 for o in outs[k]), sum(o.destruction for o in outs[k])))
    return best, [sum(o.stars == 3 for o in os_) for os_ in outs], done


def _other_army(keeps: list[dict]) -> tuple[int, list[dict]] | None:
    """The army that gets a second chance in the last stage: `keeps` is what
    `_keep` held for each restart. Only when there are several, all ended on
    the same army (small changes to it aside) and none of them reliable
    (`OTHER_BELOW`): the best plans of the best army that dropped out in any
    of them, if it was close (`OTHER_ARMY`). Returns (the restart it dropped
    out of, its plans), or None."""
    ended = [keep["plans"][0] for keep in keeps if keep.get("plans")]
    if len(ended) < 2 or len({p["label"].split(" +")[0] for p in ended}) > 1:
        return None
    out = [(k, keep["other"]) for k, keep in enumerate(keeps) if keep.get("plans") and keep.get("other")]
    if not out:
        return None
    k, plans = max(out, key=lambda o: o[1][0]["rate"])
    best = max(p["rate"] for p in ended)
    return (k, plans) if best < OTHER_BELOW and plans[0]["rate"] > best - OTHER_ARMY else None


def _finish(layout: list[Placement], starts: list[list[dict]], kw: dict, seconds: float,
            cleanup: bool = True, attempt: int = FINISH_ATTEMPT) -> tuple[dict, dict]:
    """The last stage of a solve: the plans its restarts ended with refined
    on for `seconds`, their armies as they are. One race (`_Race`) in which
    every restart is a family that starts from the plans its pick ended with
    (`starts`: what `_keep` held for each, the kept plan first), in
    scenarios none of them has seen; the families drop out as in any race
    until one is left, and a pick like a solve's ends it, with the plan the
    last family started from in it. An army the restarts dropped may be a
    family more (`_other_army`). `attempt` numbers its scenarios. With
    `cleanup`, changes may hold troops back for a cleanup drop
    (`Group.cleanup`). Returns the plan it ends with and its `_keep`, whose "family" says which restart it came from."""
    keep: dict = {}
    first = starts[0][0]
    out = solve(layout, **{**kw, "army": first["army"], "troop_level": first["levels"],
                           "castle_troops": first["castle"], "choose_army": False, "refine_s": seconds,
                           "cleanup": cleanup},
                check_seeds=0, restarts=1, finish_s=0, _attempt=attempt, _keep=keep, _start=starts)
    return out, keep


def _exam(layout: list[Placement], plans: list[dict], kw: dict, at: int,
          counts: tuple | None = None) -> tuple[int, list[int], int]:
    """`_select` in the scenarios from `at` on, `EXAM` of them, with the
    workers of `kw`."""
    with _Evaluator(layout, kw["workers"]) as ev:
        return _select(layout, plans, kw, ev, at, counts or EXAM)


def _persist(layout: list[Placement], plan: dict, plans: list[dict], kw: dict, until: float, at: int,
             fresh: Callable[[int], list[tuple[dict, dict]]], fresh_s: float,
             record: tuple[int, int] = (0, 0)) -> tuple[dict, dict]:
    """Going on with a solve until its plan is reliable or the time is up
    (`until`, a `_now()` time; a round that would not fit is not started).
    `plan` is the plan so far, `plans` its race's best as `_keep` holds them,
    `record` its 3-star runs and runs in exams, `at` the next exam's first
    scenario. Short of `RELIABLE` there are two kinds of rounds, in turn: the
    plan refined further (`ROUND_S`), and new restarts (`fresh`: the number of
    the round -> what `_solves` gives; they take `fresh_s`) whose plans race
    it for as long. What comes of a round takes the plan's place only if it
    3-stars more of the same new scenarios; its record then starts over, in
    others. Returns the plan and a report."""
    say = kw.get("log") or (lambda msg: None)
    t0, attacks, (won, runs), rounds = _now(), 0, record, []
    while True:
        if not runs:
            _, (won,), runs = _exam(layout, [plan], kw, at, EXAM[:1])
            at, attacks = at + runs, attacks + runs
        reliable, left = won >= RELIABLE * runs, until - _now()
        text = f"going on: {plans[0]['label']} 3-stars {won} of {runs} scenarios it was not tuned on"
        if reliable or left < ROUND_S:
            say(f"{text}: " + ("reliable, done" if reliable else "not reliable, but the time is up"))
            break
        new_ones = bool(rounds) and not rounds[-1]["fresh"] and left >= fresh_s + ROUND_S
        say(f"{text}, short of {RELIABLE:.0%}, {left / 60:.0f} min left: "
            + ("new restarts, then their plans race it" if new_ones else "it is refined further")
            + f" for {ROUND_S:.0f}s")
        starts = [plans]
        if new_ones:
            for p, keep in fresh(len(rounds)):
                attacks += (p["solver"]["refine"] or {}).get("attacks_simulated", 0)
                if keep.get("plans"):
                    starts.append(keep["plans"])
        new, own = _finish(layout, starts, {**kw, "seed": kw["seed"] + 104729 * (len(rounds) + 1)}, ROUND_S,
                           attempt=FINISH_ATTEMPT + 2 + len(rounds))
        best, both, n = _exam(layout, [plan, new], kw, at)
        at, attacks = at + n, attacks + 2 * n + new["solver"]["refine"]["attacks_simulated"]
        rounds.append({"fresh": new_ones, "army": new["solver"]["army"], "three_star_on": both, "scenarios": n,
                       "kept": best == 1})
        say(f"going on: the round's plan ({new['solver']['army']}) 3-stars {both[1]} of {n} new scenarios, the one "
            f"so far {both[0]}: " + ("it takes over" if best == 1 else "that one stays"))
        if best == 1:
            plan, plans, won, runs = new, own.get("plans") or plans, 0, 0
        else:
            won, runs = won + both[0], runs + n
    return plan, {"seconds": _now() - t0, "attacks_simulated": attacks, "rounds": rounds, "three_star_on": won,
                  "scenarios": runs, "reliable": reliable}


def _restarted(layout: list[Placement], restarts: int, kw: dict, check_seeds: int, finish_s: float,
               cap_s: float = 0.0) -> dict:
    """A solve with restarts or a last stage: `restarts` solves (`_solves`,
    side by side where the machine has the cores), each with a seed and
    scenarios of its own; then the last stage (`_finish`), which refines
    their plans on in one race with all the workers and keeps one, unless the
    best of them passes an exam as it is (`SURE`), and which is followed by
    more rounds while its plan is not reliable and fewer than `cap_s` seconds
    have gone by (`_persist`); without a last stage, the plan kept that
    3-stars most often in scenarios none of them was tuned or picked on
    (`_select`); then the usual checks."""
    say = kw.get("log") or (lambda msg: None)
    t0, wall0 = _now(), time.time()
    th = th_level_of(layout)
    workers = max(int(kw["workers"]), 1)
    side_by_side = max(min(restarts, _cores() // workers), 1)
    done = _solves(layout, restarts, kw, side_by_side)
    plans = [plan for plan, _ in done]
    ended = [plan["solver"]["army"] for plan in plans]      # the army each restart ended with
    t_solved = _now()
    missing = bool(kw["missing_pieces"] and missing_caps(layout, th))
    starts = [(k, keep["plans"]) for k, (_, keep) in enumerate(done) if keep.get("plans")]
    best, won, seen, finish, going, at = 0, None, None, None, None, EXAM_FROM
    all_workers = {**kw, "workers": workers * side_by_side}
    last = finish_s > 0 and bool(starts) and kw["refine_seeds"] > 0
    if last:
        best, won, seen = _exam(layout, plans, all_workers, at)
        at, last = at + seen, won[best] < SURE * seen
        say(f"exam: 3 stars in {' and '.join(map(str, won))} of up to {seen} new scenarios"
            + ("" if last else f", at least {SURE:.0%}: no last stage"))
    if last:
        first, ended_on = best, plans[best]
        other, alone_s, alone_evals = _other_army([keep for _, keep in done]), 0.0, 0
        if other is not None:
            k, plans_ = other
            say(f"last stage: every restart ended on {starts[0][1][0]['label'].split(' +')[0]}, not reliable yet; "
                f"{plans_[0]['label']}, which was close, is refined alone first")
            alone_s = OTHER_SHARE * finish_s
            alone, own = _finish(layout, [plans_], all_workers, alone_s, attempt=FINISH_ATTEMPT + 1)
            alone_evals = alone["solver"]["refine"]["attacks_simulated"]
            starts.append((k, own.get("plans") or plans_))
        better, kept = _finish(layout, [plans_ for _, plans_ in starts], all_workers, finish_s - alone_s)
        best = starts[kept.get("family", 0)][0]
        f = better["solver"]
        # The plan it started from stays if it does better in new scenarios.
        stay, both, n = _exam(layout, [better, ended_on], all_workers, at)
        at, won, seen = at + n, None, None
        finish = {"seconds": _now() - t_solved,
                  "changed": any(better.get(name) != plans[best].get(name)
                                 for name in ("deploys", "abilities", "castle_release")),
                  "workers": workers * side_by_side,
                  "attacks_simulated": alone_evals + f["refine"]["attacks_simulated"],
                  "three_star_on": f["refine"]["three_star_on"],
                  "scenarios": len(f["refine"]["sim_seeds"]), "pick": f["pick"]}
        say(f"last stage: {finish['attacks_simulated']} attacks more"
            + (f", restart {best + 1} kept" if len(plans) > 1 else "") + ", the plan "
            + ("changed" if finish["changed"] else "stayed as it was"))
        if other is not None:
            finish["other_army"] = other[1][0]["label"]
            finish["other_kept"] = not stay and kept.get("family", 0) == len(starts) - 1
        finish["exam"] = {"three_star_on": both, "scenarios": n}
        if stay:
            say(f"last stage: its plan 3-stars {both[0]} of {n} new scenarios, the one of restart {first + 1} "
                f"{both[1]}: that one stays")
            best, finish["changed"] = first, False
            held = done[first][1].get("plans") or kept.get("plans") or starts[0][1]
        else:
            info = plans[best]["solver"]
            info["cleanup"], info["solved"] = f["cleanup"], better["result"]["stars"] == 3
            if other is not None:
                info["army"] = f["army"]
            better["solver"] = info
            plans[best], held = better, kept.get("plans") or starts[kept.get("family", 0)][1]
        if cap_s > 0:
            # Restarts of later rounds are numbered on, for seeds and scenarios of their own.
            plan, going = _persist(layout, plans[best], held, all_workers, t0 + cap_s, at,
                                   lambda r: _solves(layout, restarts, kw, side_by_side, restarts * (r + 1)),
                                   t_solved - t0, (both[int(stay)], n))
            if plan is not plans[best]:
                info, r = plans[best]["solver"], plan["solver"]
                info["army"], info["cleanup"], info["solved"] = r["army"], r["cleanup"], plan["result"]["stars"] == 3
                plan["solver"] = info
                plans[best] = plan
    elif won is None and len(plans) > 1:
        with _Evaluator(layout, workers * side_by_side) as ev:
            best, won, seen = _select(layout, plans, kw, ev)
        say(f"restarts: 3 stars in {won} of up to {seen} new scenarios, restart {best + 1} kept")
    plan = plans[best]
    t_checks = _now()
    info = plan["solver"]
    if check_seeds > 0:
        with _Evaluator(layout, workers) as ev:
            info.update(_final_checks(layout, plan, th, missing, check_seeds, ev))
    if len(plans) > 1:
        info["restarts"] = {"plans": len(plans), "scenarios": seen, "three_star_on": won, "chosen": best,
                            "side_by_side": side_by_side,
                            "armies": ended,
                            "found_3_star": [p["solver"]["found_3_star"] for p in plans],
                            "seconds": [round(p["solver"]["seconds"], 1) for p in plans]}
        info["attempts"] = [a for p in plans for a in p["solver"]["attempts"]]
        info["found_3_star"] = any(p["solver"]["found_3_star"] for p in plans)
        # By the clock: restarts side by side take as long as the longest of them.
        info["stages"] = {"solves": round(t_solved - t0, 2)}
    if finish is not None:
        info["finish"] = finish
    if going is not None:
        info["going_on"] = going
    checked = info["stages"].pop("checks", 0.0)        # the checks come last, after the last stage
    if finish is not None or len(plans) > 1:
        more = going["seconds"] if going is not None else 0.0
        info["stages"]["finish" if finish is not None else "restarts"] = round(t_checks - t_solved - more, 2)
        if going is not None:
            info["stages"]["going on"] = round(more, 2)
    info["stages"]["checks"] = round(checked + _now() - t_checks, 2)
    info["seconds"] = _now() - t0
    info["slept_s"] = round(max(time.time() - wall0 - (_now() - t0), 0.0), 1)
    return plan


def solve(layout: list[Placement], army: dict[str, int] | None = None,
          troop_level: Levels | None = None, method: str = "search", budget_s: float = BUDGET_S, *,
          sim_seed: int = 0, workers: int = WORKERS, seed: int = 0, init: str | None = None,
          device: str = "auto", refine_s: float | None = None, refine_seeds: int = 6,
          check_seeds: int = CHECK_SEEDS, hidden_traps: bool = False, hidden_teslas: bool = False,
          unknown_castle: bool = False, tap_error: bool = False, choose_army: bool = False,
          army_s: float = ARMY_S, max_evals: int | None = None,
          castle_troops: list | str | None = "auto", pick_plans: int = 6, pick_seeds: int = 30,
          missing_pieces: bool = False, restarts: int | None = None, cleanup: bool = False,
          finish_s: float | None = None, cap_s: float | None = None,
          log: Callable[[str], None] | None = None, _attempt: int = 0,
          _keep: dict | None = None, _start: list[list[dict]] | None = None) -> dict:
    """Find a plan that 3-stars `layout`. Returns a plan dict.

    army     unit name -> count, spells and heroes included. Default: the
             full army for the layout's town hall (`full_army`), or with
             `choose_army` the best of several (see below).
    troop_level  one level for every unit, or a dict per unit. Default: the
             env's default levels for the layout's town hall.
    method   "search" (default): evolutionary plan search in the simulator.
             "ppo": per-base MaskablePPO (`init` = model to warm-start from).
             "auto": search first; if it has not found 3 stars after half the
             budget, PPO gets the rest. (Measured so far, the search found a
             3-star wherever PPO did and much sooner, so the PPO half is a
             fallback that has yet to pay off.)
    budget_s limit for finding a 3-star plan (and choosing the army). Every
             budget here counts seconds the machine is awake (`_now`), and
             each search keeps to its own: work still queued when one runs
             out is dropped, not waited for. The "solver" entry says where
             the time went ("stages") and how long the machine slept.
    refine_s once a 3-star plan exists, spend up to this long (default: 90 s,
             from town hall 16 on 240 s, `refine_time`) making it hold
             up whatever the dice (`_Race`): its plans and changed copies of
             them are tried in a few new scenarios each (see `Scenario`: other
             sim seeds and whatever the flags below make uncertain), the
             better ones in more, and each goes by all the runs it has had.
             Refining ends early when the best plan wins nearly every one of
             a hundred or more. With `choose_army` four families of plans of
             the best armies race, then three, two and one, and small changes
             to the armies join in. Army
             time (`army_s`) the choice of army did not use is added. 0 to
             skip.
    refine_seeds  scenarios each plan at hand is tried in first when there is
             only one army. 0 to skip refining.
    pick_plans, pick_seeds  after refining, the best `pick_plans` plans are
             tried again side by side in `pick_seeds` new scenarios
             (everything varied at once, tap error too), the best few of
             those in some more (`LAST`), and the one that 3-stars most often
             over all its runs is kept (`pick_plans` < 2: no pick).
    check_seeds  replay the final plan under this many further sim seeds and
             report the 3-star rate: with the layout as it is, and with each
             thing an attacker cannot know or do exactly varied in turn
             (traps, hidden buildings, castle defenders, tap error) and all
             at once, and with the traps and hidden buildings placed again
             the way the base generators place them ("robustness_generated":
             the layout as it might have come out of its generator). 0 to
             skip.

    What the attacker cannot see. With each flag the search and the refining
    run on random plausible versions instead of what the layout says, so the
    plan cannot lean on knowing it:

    hidden_traps    trap placements (`sample_traps`)
    hidden_teslas   placements of the hidden buildings (`sample_hidden`)
    unknown_castle  the defending troops in the clan castle (`castle_fills`:
                    empty and a few likely sets, in turn)
    tap_error       refine against taps that are a little off in place and
                    time (`jitter`), as a person's are
    missing_pieces  the layout is a parse of a screenshot, which may have
                    missed buildings: search and refine on versions with what
                    it lacks put back at random (`sample_missing`)
    cleanup         let plans hold some troops back and drop them later next
                    to what still stands (`Group.cleanup`): the search and
                    refining may make such drops, and each army starts
                    refining with some (`CLEANUP_SEEDS`)

    choose_army  try the armies of `army_candidates` for about `army_s`
             seconds: a first look at each, as many simulated attacks for
             every army (`LOOK_EVALS`), then the best plans of the best ones
             in new scenarios (`TRIAL`). The best three go into refining with
             changes to them (`mutate_army`). Ignored when `army` is given.
    max_evals  stop the search for a 3-star after this many simulated attacks
             (and the refining after as many again). For repeatable runs.
    castle_troops  the attacker's own clan castle troops: a list of names or
             [name, level] pairs, None or [] for none, or "auto" (default):
             from town hall 10 on (`CASTLE_TROOPS_FROM`) the ones
             `castle_for` asks for with each army, at the best level the
             town hall allows; none below. The army's siege machine carries
             them (town hall 12 on), else they have a drop of their own.

    restarts  run the whole solve (army, search, refining and pick) this
             many times, each with a seed and scenarios of its own, and keep
             the plan that 3-stars most often in new scenarios none of them
             saw (`SELECT`). As many as the machine has cores for run side
             by side, each a process of its own with `workers` workers
             (cores // workers at a time); the rest wait their turn. Default:
             `restarts_for` the town hall and the workers: one below town
             hall 13, from there two if they run side by side.
             Search only, and not with `max_evals`.
    finish_s  the last stage of a solve: seconds the plans its restarts
             ended with (or its own, without restarts) are refined on in
             one race with the workers of all of them, their armies as they
             are and cleanup drops allowed, down to one plan (`_finish`).
             When all restarts ended on the same army and it is not reliable,
             another one that was close when it dropped out is refined alone
             for half of that time first, then races along (`OTHER_ARMY`).
             Left out when the best plan of the restarts already 3-stars
             nearly all of an exam's new scenarios (`SURE`). Default:
             `finish_time` (150 s from town hall 13 on, none below). 0 to
             skip. Search only, and not with `max_evals`.
    cap_s    after a last stage whose plan is not reliable in new scenarios
             (`RELIABLE`), go on in rounds until it is or this many seconds
             have gone by since the start (`_persist`; `log` says what is
             done and why, the "going_on" entry what came of it). Default:
             `cap_time` (27 minutes from town hall 13 on, none below). 0 to
             stop after the last stage.

    The returned plan always carries the result of replaying it on `layout`
    with `replay_plan`; check `plan["result"]["stars"]` to see whether it
    worked. Its "solver" entry says how it was found.
    """
    if method not in ("auto", "search", "ppo"):
        raise ValueError(f"unknown method {method!r}")
    th = th_level_of(layout)
    if restarts is None:
        restarts = restarts_for(th, workers)
    if finish_s is None:
        finish_s = finish_time(th)
    if cap_s is None:
        cap_s = cap_time(th)
    if ((restarts > 1 or finish_s > 0) and method == "search" and max_evals is None and _attempt == 0
            and _start is None):
        return _restarted(layout, restarts, dict(
            army=army, troop_level=troop_level, method=method, budget_s=budget_s, sim_seed=sim_seed,
            workers=workers, seed=seed, init=init, device=device, refine_s=refine_s,
            refine_seeds=refine_seeds, hidden_traps=hidden_traps, hidden_teslas=hidden_teslas,
            unknown_castle=unknown_castle, tap_error=tap_error, choose_army=choose_army, army_s=army_s,
            castle_troops=castle_troops, pick_plans=pick_plans, pick_seeds=pick_seeds,
            missing_pieces=missing_pieces, cleanup=cleanup, log=log), check_seeds, finish_s, cap_s)
    if refine_s is None:
        refine_s = refine_time(th)
    if army is not None:
        candidates = [("given", {k: int(v) for k, v in army.items() if v > 0})]
    elif th is None:
        raise ValueError("the layout has no town hall, so there is no default army; pass one")
    elif choose_army and method != "ppo":
        candidates = army_candidates(th) or [("full", full_army(th))]
    else:
        candidates = [("full", full_army(th))]
    known = getattr(env_mod, "DEPLOY_TYPES", None) or getattr(env_mod, "TROOP_TYPES", None)
    for _, units in candidates:
        if not units:
            raise ValueError("the army is empty")
        for name in units:
            if known is not None and name not in known:
                raise ValueError(f"unknown unit {name!r} (the env knows: {', '.join(known)})")
    if troop_level is None and th is None:
        raise ValueError("the layout has no town hall, so there are no default "
                         "troop levels; pass troop_level")

    def levels_of(units: dict[str, int]) -> Levels:
        return troop_level if troop_level is not None else default_levels(th, units)

    def castle_of(units: dict[str, int]) -> list:
        if castle_troops != "auto":
            return [list(item) for item in _castle_list(castle_troops)]
        if th is None or th < CASTLE_TROOPS_FROM:
            return []
        return castle_for(units, th)

    tries = [_Try(label, units, levels_of(units), castle=castle_of(units)) for label, units in candidates]
    if _start:
        # Going on from the plans solves ended with (`_finish`): an army for
        # each of them, as it was.
        tries = [_Try(f[0]["label"], dict(f[0]["army"]), f[0]["levels"], castle=[list(c) for c in f[0]["castle"]],
                      pets=f[0]["pets"]) for f in _start]
    many = len(tries) > 1 and not _start
    say = log or (lambda msg: None)
    t0, wall0 = _now(), time.time()
    stages: dict[str, float] = {}     # seconds per stage, in order
    lap = [t0]

    def stage_done(name: str) -> None:
        t = _now()
        stages[name] = stages.get(name, 0.0) + t - lap[0]
        lap[0] = t

    workers = max(int(workers), 1)
    hide = bool(hidden_teslas and th is not None and hidden_caps(th))
    missing = bool(missing_pieces and missing_caps(layout, th))
    fills = layout_castle_fills(layout, th) if unknown_castle else []
    fills = fills if len(fills) > 1 else []

    def scenario(i: int) -> Scenario:
        """The i-th world a plan is tuned on; 0 is the one it is found in.
        A restart (`_attempt`) has worlds of its own, but the same first one."""
        j = i + _attempt * ATTEMPT_SPAN if i else 0
        return Scenario(traps=sim_seed + 1 + j if hidden_traps else None,
                        sim_seed=sim_seed + j,
                        hidden=sim_seed + 1 + j if hide else None,
                        castle=i % len(fills) if fills else None,
                        taps=sim_seed + j if (tap_error and i > 0) or PICK_FROM <= i < RACE_FROM else None,
                        missing=sim_seed + 1 + j if missing else None)

    attempts: list[dict] = []
    searched = 0.0      # seconds of searching so far (not counting the workers' start)
    refine = None
    checks: dict[str, dict | None] = dict.fromkeys(
        ("robustness", "robustness_random_traps", "robustness_random_hidden",
         "robustness_castle", "robustness_taps", "robustness_missing", "robustness_everything",
         "robustness_generated"))

    with _Evaluator(layout, workers) as ev:
        stage_done("start")

        def find(tr: _Try, budget: float, again: bool = False, evals: int | None = None) -> None:
            """Look for a 3-star with this army in the first scenario."""
            nonlocal searched
            r = search(layout, tr.army, tr.levels, budget_s=budget,
                       max_evals=evals if max_evals is None else max_evals,
                       stop_when_solved=evals is None or max_evals is not None,
                       scenarios=[scenario(0)], seed=seed + int(again), evaluator=ev,
                       hero_modes=tr.modes, castle_troops=tr.castle, cleanup=cleanup,
                       start_from=tr.population if again else None, openers=not again,
                       on_progress=lambda t, n, outs: say(
                           f"  search {tr.label:8s} {t:6.1f}s  {n:6d} attacks  best: "
                           f"{outs[0].stars} stars, {outs[0].destruction * 100:.0f}%"))
            o = r.outcome
            found = {"stars": o.stars, "destruction": o.destruction, "time_used": o.time_used}
            attempts.append({
                "method": "search", "army": tr.label, "seconds": r.seconds, "solved": r.solved,
                "seconds_to_3_star": r.seconds_to_solved, "attacks_simulated": r.evaluations,
                "best": found})
            if tr.result is None or _plan_rank(found) > _plan_rank(tr.result):
                tr.events, tr.result, tr.sim_seed, tr.found_by = list(r.events), found, sim_seed, "search"
            tr.population = r.population
            if r.solved and tr.found_at is None:
                tr.found_at = searched + r.seconds_to_solved
            searched += r.seconds

        tiles_by: dict[tuple, _Tiles] = {}

        def tiles_of(tr: _Try) -> _Tiles:
            """The drop points of an army on the base as the attacker sees it."""
            key = tr.key[:4]         # the pets change no drop point
            if key not in tiles_by:
                tiles_by[key] = _Tiles(new_world(ev.sim.seen(scenario(0)), tr.army, tr.levels, sim_seed,
                                                 tr.modes, tr.castle), tr.army, open_only=hide)
            return tiles_by[key]

        army_rng = np.random.default_rng([seed, 77])

        def vary(tr: _Try) -> _Try | None:
            """The army with a small change, as an army of its own: some of
            its units, or (`PET_SHARE` of the time) its heroes' pets
            (`stats.pet_pairings`)."""
            units, pets = tr.army, tr.pets
            options = stats.pet_pairings(th, tr.heroes(), tr.modes) if PET_SHARE > 0 else []
            if len(options) > 1 and army_rng.random() < PET_SHARE:
                now = options[0] if pets is None else pets
                others = [p for p in options if p != now]
                pick = others[int(army_rng.integers(len(others)))]
                pets = None if pick == options[0] else pick
            else:
                units = mutate_army(tr.army, th, army_rng)
                if units is None:
                    return None
                if pets is not None and sorted(pets) != sorted(h for h, n in units.items()
                                                               if n > 0 and stats.is_hero(h)):
                    pets = None      # a hero came or went: the default pets again
            known = next((t for t in tries if t.army == units and t.pets == pets), None)
            if known is None:
                known = _Try(tr.label, units, levels_of(units), sim_seed=tr.sim_seed, found_by=tr.found_by,
                             found_at=tr.found_at, changes=tr.changes + 1, castle=castle_of(units),
                             pets=pets)
                tries.append(known)
            return known

        tune = refine_s > 0 and refine_seeds > 0
        seed_rng = np.random.default_rng([seed, 31])

        def seeded(tr: _Try, plans: list) -> list:
            """Plans to start refining an army with: these, and the best few
            again with a cleanup (`CLEANUP_SEEDS`) if `cleanup`."""
            if not cleanup:
                return list(plans)
            more = [_with_cleanup(g, tiles_of(tr), seed_rng) for g in plans[:CLEANUP_SEEDS]]
            return list(plans) + [g for g in more if g is not None]
        race = _Race(ev, lambda i: scenario(i) if i else scenario(0)._replace(sim_seed=best.sim_seed), tiles_of, np.random.default_rng([seed, 5]),
                     vary if many and th is not None else None, RACE_FROM, cleanup=cleanup)

        def standing(tr: _Try) -> tuple:
            return (tr.found_at is not None, _plan_rank(tr.result) if tr.result else ())

        best = tries[0]
        if _start:
            for t, fam in zip(tries, _start):
                t.events, t.sim_seed, t.found_at = list(fam[0]["events"]), sim_seed, 0.0
                t.population = [list(p["groups"]) for p in fam
                                if (p["army"], p["castle"], p["pets"]) == (t.army, t.castle, t.pets)]
            stage_done("search")
        elif method in ("auto", "search"):
            if not many:
                find(best, budget_s if method == "search" else budget_s / 2)
            else:
                # A first look at every army, with as many attacks for each;
                # with more while none of them has a 3-star and there is time.
                evals, part = LOOK_EVALS, max(0.5 * army_s / len(tries), 2.0)
                for tr in tries:
                    find(tr, min(budget_s / len(tries), 3 * part), evals=evals)
                while (max_evals is None and all(tr.found_at is None for tr in tries)
                       and _now() - t0 < 0.5 * army_s):
                    evals *= 2
                    for tr in sorted(tries, key=standing, reverse=True)[:TRIAL[0][0]]:
                        find(tr, part, again=True, evals=evals)
                best = max(tries, key=standing)
                if best.found_at is None and budget_s - (_now() - t0) > 1.0:
                    # No army has a 3-star yet: the most promising gets the rest.
                    find(best, budget_s - (_now() - t0), again=True)
                if tune and best.found_at is not None:
                    # One scenario says little about an army. The best plans
                    # of the best armies are tried in new ones, the same for
                    # all of them, and the armies go by how their best holds up.
                    t_trial, before = _now(), race.evals
                    left = sorted(tries, key=standing, reverse=True)
                    for step, (n, plans, more) in enumerate(TRIAL):
                        left = left[:n]
                        if step == 0:
                            for k, tr in enumerate(left):
                                race.families[k] = race.enter(tr, seeded(tr, tr.population[:plans]))
                                for p in race.families[k]:
                                    p.family = k
                            on = [p for ps in race.families.values() for p in ps]
                        else:
                            on = [p for k in ranks[:n] for p in race.ranked(k)[:plans]]
                        race.play(on, race.block(more), t0 + budget_s, max_evals)
                        ranks = sorted((k for k in race.families if race.ranked(k)),
                                       key=lambda k: race.ranked(k)[0].rate, reverse=True)
                    for k in ranks:
                        p = race.ranked(k)[0]
                        p.tr.held = [p.wins, len(p.outs)]
                        attempts.append({"method": "screen", "army": p.tr.label,
                                         "seconds": (_now() - t_trial) * sum(len(q.outs) for q in race.families[k])
                                         / max(race.evals - before, 1),
                                         "attacks_simulated": sum(len(q.outs) for q in race.families[k]),
                                         "three_star_on": p.wins, "scenarios": len(p.outs)})
                        say(f"  army {p.tr.label}: its best plan 3 stars in {p.wins}/{len(p.outs)} scenarios")
                    if ranks:
                        best = race.ranked(ranks[0])[0].tr
                        # Two searches with the same army end up far apart (one
                        # edrag plan for th19_farming held up in 45% of runs,
                        # another in 97%), so the best two armies race as two
                        # families each, from different plans.
                        for k in ranks[:2]:
                            plans = race.ranked(k)
                            if len(plans) > 3:
                                race.families[k] = plans[::2]
                                race.families[k + len(tries)] = plans[1::2]

            stage_done("armies" if many else "search")

        tr = best
        if tr.found_at is None and method in ("auto", "ppo") and not many:
            r = ppo_search(ev.sim.layout_for(scenario(0)), tr.army, tr.levels,
                           budget_s=max(budget_s - (_now() - t0), 1.0),
                           init=init, n_envs=workers, device=device, seed=seed, hero_modes=tr.modes,
                           castle_troops=tr.castle, on_progress=lambda t, n, res: say(
                               f"  ppo {t:6.1f}s  {n:7d} steps  best: {res['stars']} stars, "
                               f"{res['destruction'] * 100:.0f}%"))
            attempts.append({
                "method": "ppo", "army": tr.label, "init": init, "seconds": r.seconds,
                "solved": r.seconds_to_3_star is not None,
                "seconds_to_3_star": r.seconds_to_3_star, "episodes": r.episodes,
                "timesteps": r.timesteps, "replay_mismatches": r.replay_mismatches,
                "best": r.plan["result"] if r.plan else None})
            if r.plan and (tr.result is None or _plan_rank(r.plan["result"]) > _plan_rank(tr.result)):
                # An episode is only known to work under the sim seed it ran with.
                tr.events = _plan_events(r.plan)
                tr.result, tr.sim_seed, tr.found_by = r.plan["result"], r.plan["sim_seed"], "ppo"
                tr.population = [_groups_from_events(tr.events)]
            if r.seconds_to_3_star is not None:
                tr.found_at = searched + r.seconds_to_3_star
            searched += r.seconds
            stage_done("ppo")

        if tr.events is None:
            raise RuntimeError("no attack was simulated; is the budget zero?")
        events = tr.events
        # Army time the choice did not need (an army that held up everywhere
        # at once ends it early) goes to refining, so a solve takes about as
        # long either way and the time goes where it helps most.
        spare = max(army_s - stages.get("armies", army_s), 0.0) if many and max_evals is None else 0.0
        refine_total = refine_s + spare if refine_s > 0 else 0.0
        origins: list[_Plan] = []
        if tr.found_at is not None and tune:
            t_refine, before = _now(), race.evals
            if _start:
                # A family for every solve, the plan it kept first.
                for k, (t, fam) in enumerate(zip(tries, _start)):
                    race.families[k] = race.enter(t, seeded(t, t.population), fam[0]["rate"])
                    for p in race.families[k]:
                        p.family = k
                    origins += race.families[k][:1]
                race.play([p for ps in race.families.values() for p in ps], race.block(refine_seeds),
                          t_refine + refine_total)
            elif not race.ranked():
                # One army only, or the armies had no trial.
                race.families = {0: race.enter(tr, seeded(tr, tr.population
                                                          or [_groups_from_events(tr.events)]))}
                race.play(race.families[0], race.block(refine_seeds), t_refine + refine_total,
                          before + max_evals if max_evals is not None else None)
            top = race.run(refine_total - (_now() - t_refine), None if max_evals is None else before + max_evals,
                           lambda t, n, p: say(f"  refine {t:6.1f}s  {n:6d} attacks  "
                                               f"{p.tr.label}{' +' + str(p.tr.changes) if p.tr.changes else ''}: "
                                               f"3 stars in {p.wins}/{len(p.outs)} scenarios"))
            stage_done("refine")
        pick = None
        if tr.found_at is not None and tune and top is not None:
            # The best plans, and the best of the families that dropped out if
            # it did about as well: some of those had a short run of bad luck.
            back = [p for p in race.dropped if p.rate > top.rate - 0.1]
            back = sorted(back, key=lambda p: p.rate, reverse=True)[:max(pick_plans, 1) // 3]
            t_pick, cands = _now(), race.ranked()[:max(pick_plans, 1) - len(back)] + back
            # The plan the best family started from stays in the pick.
            cands += [p for p in origins if p.family == top.family and p.outs and p not in cands]
            sure = not (hidden_traps or hide or fills or missing)
            if sure:
                # The base is known as it is: only plans that work there.
                race.play(race.ranked(), [0])
                hold = [p for p in race.ranked() if p.outs[-1].stars == 3 and p.on[-1] == 0]
                cands = hold[:max(pick_plans, 1)]
            if cands:
                top = cands[0]
            if len(cands) > 1 and pick_plans > 1 and pick_seeds > 0:
                # The best few again side by side, with everything an attacker
                # cannot know or do exactly varied at once, tap error too;
                # then the best of those for longer. Each goes by all the runs
                # it has had.
                race.play(cands, list(range(PICK_FROM, PICK_FROM + pick_seeds)))
                won = [sum(o.stars == 3 for o in p.outs[-pick_seeds:]) for p in cands]
                if max_evals is None and top.rate < 0.995:
                    race.play(sorted(cands, key=lambda p: p.rate, reverse=True)[:LAST[0]],
                              list(range(PICK_MORE, PICK_MORE + LAST[1])))
                k = max(range(len(cands)), key=lambda i: (cands[i].rate, -i))
                top = cands[k]
                pick = {"seconds": _now() - t_pick, "plans": len(cands), "scenarios": pick_seeds,
                        "three_star_on": won, "chosen": k, "record": [[p.wins, len(p.outs)] for p in cands]}
                say(f"  pick: 3 stars in {won} of {pick_seeds} new scenarios, plan {k} kept: "
                    f"{top.wins}/{len(top.outs)} in all its runs")
            used = bool(cands)
            if used:
                top.tr.found_at = top.tr.found_at if top.tr.found_at is not None else tr.found_at
                tr, events = top.tr, list(top.events)
                tr.held = [top.wins, len(top.outs)]
                if _keep is not None:
                    # The kept plan first, then the others of the pick, best first: as the
                    # groups the search works on, for whoever goes on from here (`_restarted`).
                    order = [top] + sorted((p for p in cands if p is not top), key=lambda p: p.rate, reverse=True)
                    _keep["family"] = top.family
                    _keep["plans"] = _kept(order)
                    # The best family of another army that dropped out on the way (`_other_army`).
                    others = [ps for ps in race.out if ps[0].tr.label != top.tr.label]
                    if others:
                        _keep["other"] = _kept(max(others, key=lambda ps: ps[0].rate)[:max(pick_plans, 1)])
            ran = [scenario(i) for i in top.on]
            refine = {"seconds": t_pick - t_refine, "sim_seeds": [sc.sim_seed for sc in ran],
                      "trap_seeds": [sc.traps for sc in ran] if hidden_traps else None,
                      "hidden_seeds": [sc.hidden for sc in ran] if hide else None,
                      "castles": [sc.castle for sc in ran] if fills else None,
                      "missing_seeds": [sc.missing for sc in ran] if missing else None,
                      "tap_seeds": [sc.taps for sc in ran] if tap_error else None,
                      "attacks_simulated": race.evals - before, "used": used, "three_star_on": top.wins}
            stage_done("pick")

        # The pets the heroes brought (town hall 14 on: the default pairs,
        # or the ones refining changed to), written down so a person knows them.
        pets = dict(getattr(new_world(layout, tr.army, tr.levels, tr.sim_seed, tr.modes, tr.castle, tr.pets),
                            "pets", None) or {})
        plan = plan_from_events(tr.army, tr.levels, tr.sim_seed, events, hero_modes=tr.modes,
                                castle_troops=tr.castle, pets=pets or None)
        plan["result"] = result_dict(replay_plan(layout, plan, strict=False))
        if check_seeds > 0:
            checks.update(_final_checks(layout, plan, th, missing, check_seeds, ev))
        stage_done("checks")

    plan["solver"] = {
        "requested": method, "found_by": tr.found_by,
        "solved": plan["result"]["stars"] == 3,
        # A 3-star was found where the plan was searched for. With hidden
        # traps and the like that is a random version of the base, so the
        # plan may 3-star there and in most checks but not on `layout`
        # under its own sim seed ("solved" false).
        "found_3_star": any(t.found_at is not None for t in tries),
        "seconds_to_3_star": min((t.found_at for t in tries if t.found_at is not None), default=None),
        "hidden_traps": bool(hidden_traps), "hidden_teslas": hide,
        "unknown_castle": bool(fills), "tap_error": bool(tap_error), "missing_pieces": missing,
        "cleanup": bool(cleanup),
        "army": tr.label + (f" +{tr.changes}" if tr.changes else ""),
        "armies": [{"label": t.label + (f" +{t.changes}" if t.changes else ""), "army": t.army,
                    "castle_troops": castle_text(t.castle), "pets": t.pets,
                    "seconds_to_3_star": t.found_at,
                    "held_up_in": t.held} for t in tries if t.changes == 0 or t is tr] if many else None,
        "attempts": attempts, "refine": refine, "pick": pick, **checks,
        # Seconds the machine was awake for (budgets count these), per
        # stage, and seconds it slept in the middle of the solve.
        "seconds": _now() - t0,
        "stages": {k: round(v, 2) for k, v in stages.items()},
        "slept_s": round(max(time.time() - wall0 - (_now() - t0), 0.0), 1),
    }
    return plan
