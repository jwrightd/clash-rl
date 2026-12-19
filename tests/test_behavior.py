"""Runs the facts of reference/behavior_facts.toml through the simulator.

Each fact names a scenario below and its arguments, the number the real game
is documented to give, and a tolerance. A fact with status "check" fails the
test when the simulator is outside the tolerance; one with status "info" has a
weak or disputed source and is only reported (xfail / xpass in the pytest
summary). To see every fact with the simulator's number:

    uv run python tests/test_behavior.py
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clashrl import stats
from clashrl.world import ARMED, TICK, Placement, World

FACTS_FILE = Path(__file__).resolve().parent.parent / "reference" / "behavior_facts.toml"
FACTS = tomllib.loads(FACTS_FILE.read_text())["fact"]

SCENARIOS = {}


def scenario(f):
    SCENARIOS[f.__name__] = f
    return f


# ------------------------------------------------------------------ helpers

def make(buildings, army, levels=None, th=7, seed=0, hall=True, mechanics=None):
    """A world with a town hall in the far corner (so there is always
    something left standing) and the given buildings. One goblin more than
    asked for stays in the attacker's hand, so the battle does not end early
    when the troops on the map do no damage (a healer alone, MAP-13)."""
    layout = ([Placement("town_hall", 1, 1, th)] if hall else []) + list(buildings)
    army = dict(army)
    army["goblin"] = army.get("goblin", 0) + 1
    return World(layout, army, levels or {}, seed=seed, mechanics=mechanics)


def put(w, name, x, y, frozen=True):
    """One troop of the army at an exact point. `frozen`: it cannot walk
    (unless a rage spell gives it speed)."""
    free = np.argwhere(w.deploy_mask())[0]
    assert w.deploy(name, int(free[0]), int(free[1])), name
    t = w.troops[-1]
    t.x, t.y = float(x), float(y)
    if frozen:
        t.stats = replace(t.stats, speed=0.0)
        w._trip_traps(t)            # a troop that never moves still stands on things
    return t


def first(w, name):
    return next(b for b in w.buildings if b.stats.name == name)


# ---------------------------------------------------- defenses against troops

@scenario
def hits_to_kill(defense, troop, defense_level=1, troop_level=1, distance=6.0):
    """How many hits of one defense a troop takes before it dies."""
    w = make([Placement(defense, 20, 20, defense_level)], {troop: 1}, {troop: troop_level})
    b = first(w, defense)
    t = put(w, troop, b.cx, b.cy + distance)
    hits, last = 0, t.hp
    for _ in range(1200):
        w.step()
        if t.hp < last:
            hits, last = hits + 1, t.hp
        if t.hp <= 0:
            return hits
    return 0


@scenario
def defense_hits(defense, troop, distance, defense_level=1, seconds=14.0):
    """1 if a troop standing `distance` tiles from the defense's center is hit."""
    w = make([Placement(defense, 20, 20, defense_level)], {troop: 1})
    b = first(w, defense)
    t = put(w, troop, b.cx, b.cy + distance)
    full = t.hp
    w.run(seconds)
    return float(t.hp < full)


@scenario
def attacker_gets_shot(troop, defense, defense_level=1):
    """1 if a troop that walks up to a lone defense and attacks it is shot by it."""
    w = make([Placement(defense, 20, 20, defense_level)], {troop: 1}, hall=False)
    b = first(w, defense)
    t = put(w, troop, b.cx, b.cy + 14.0, frozen=False)
    full = t.hp
    for _ in range(400):
        w.step()
        if t.hp < full:
            return 1.0
    return 0.0


# -------------------------------------------------------------------- traps

def _trap_tiles(trap, count):
    size = stats.building(trap).size
    return [(20 + i * size, 20) for i in range(count)], size


@scenario
def trap_hp_left(trap, troop, trap_level=1, troop_level=1, count=1):
    """Hit points a troop has left after `count` traps side by side went off under it."""
    tiles, size = _trap_tiles(trap, count)
    w = make([Placement(trap, x, y, trap_level) for x, y in tiles], {troop: 1}, {troop: troop_level})
    put(w, troop, 20 + count * size / 2, 20 + size / 2)
    w.run(8.0)
    return w.troops[0].hp


@scenario
def trap_triggers(trap, troop, distance, trap_level=1):
    """1 if a troop `distance` tiles from the trap's center sets it off."""
    w = make([Placement(trap, 20, 20, trap_level)], {troop: 1})
    trap_ = w.traps[0]
    put(w, troop, trap_.cx + distance, trap_.cy)
    w.run(3.0)
    return float(trap_.state != ARMED)


@scenario
def spring_crossing(troop, offset=0.0, count=1, spacing=1.0, level=1):
    """Troops run in a file across a spring trap, `offset` tiles to the side
    of its center. Returns how many are thrown out."""
    w = make([Placement("town_hall", 18, 36, 4), Placement("spring_trap", 20, 20, level)], {troop: count},
             hall=False)
    for i in range(count):
        put(w, troop, 20.5 + offset, 10.4 - i * spacing, frozen=False)
    w.run(8.0)
    return float(sum(t.ejected for t in w.troops))


@scenario
def spring_ejects(troop, count=1, level=1):
    """`count` troops stand on one spring trap. Returns how many are thrown out."""
    w = make([Placement("spring_trap", 20, 20, level)], {troop: count})
    for _ in range(count):
        put(w, troop, 20.5, 20.5)
    w.run(2.0)
    return float(sum(t.ejected for t in w.troops))


@scenario
def spring_damage(troop, level=1):
    """Hit points a troop standing on a spring trap loses."""
    w = make([Placement("spring_trap", 20, 20, level)], {troop: 1})
    t = put(w, troop, 20.5, 20.5)
    full = t.hp
    w.run(2.0)
    return full - t.hp


@scenario
def flies_past_air_bomb(troop, seconds=5.0):
    """Damage an air troop takes while it flies on over an air bomb for `seconds`."""
    w = make([Placement("town_hall", 20, 40, 5), Placement("air_bomb", 20, 20, 1)], {troop: 1}, hall=False)
    t = put(w, troop, 20.5, 14.0, frozen=False)
    full = t.hp
    w.run(seconds)
    assert w.traps[0].state != ARMED
    return full - t.hp


# ------------------------------------------------------------------- spells

@scenario
def spells_to_destroy(building, spell="lightning_spell", spell_level=1, building_level=1):
    """How many spells dropped on a building destroy it (99: twelve did not)."""
    w = make([Placement(building, 20, 20, building_level)], {spell: 12, "barbarian": 1}, {spell: spell_level})
    b = first(w, building)
    for n in range(1, 13):
        w.deploy(spell, b.cx, b.cy)
        w.step()
        if b.hp <= 0:
            return n
    return 99


@scenario
def spell_damage(building, distance=0.0, spell="lightning_spell", spell_level=1, building_level=1):
    """Damage one spell does to a building whose edge is `distance` tiles from where it lands."""
    w = make([Placement(building, 20, 20, building_level)], {spell: 1, "barbarian": 1}, {spell: spell_level})
    b = first(w, building)
    w.deploy(spell, b.x1 + distance, b.cy)
    w.step()
    return b.stats.hp - b.hp


@scenario
def healing_total(troop, level=1, distance=0.0):
    """Hit points a healing spell gives a badly hurt troop over its whole life."""
    w = make([], {troop: 1, "healing_spell": 1}, {"healing_spell": level})
    t = put(w, troop, 30.0, 30.0)
    t.stats = replace(t.stats, hp=1e6)
    t.hp = 1.0
    w.deploy("healing_spell", 30.0 + distance, 30.0)
    w.run(15.0)
    return t.hp - 1.0


@scenario
def healing_seconds():
    """Seconds from the cast to the last hit points a healing spell gives."""
    w = make([], {"giant": 1, "healing_spell": 1})
    t = put(w, "giant", 30.0, 30.0)
    t.stats = replace(t.stats, hp=1e6)
    t.hp = 1.0
    w.deploy("healing_spell", 30.0, 30.0)
    start, last, hp = w.time, w.time, t.hp
    for _ in range(200):
        w.step()
        if t.hp > hp:
            hp, last = t.hp, w.time
    return last - 0.1 - start       # the pulse came in the tick that ended at `last`


@scenario
def rage_damage_factor(troop, level=1, spells=1):
    """Damage of one hit under a rage spell, as a multiple of the normal hit."""
    w = make([Placement("gold_storage", 20, 20, 11)], {troop: 1, "rage_spell": spells}, {"rage_spell": level})
    b = first(w, "gold_storage")
    t = put(w, troop, b.cx, b.y1 + 0.2)
    normal = t.stats.damage_per_hit * (t.stats.favorite_damage_mult if t.stats.targets == "resources" else 1.0)
    for _ in range(spells):
        w.deploy("rage_spell", t.x, t.y)
    for _ in range(60):
        hp = b.hp
        w.step()
        if b.hp < hp:
            return (hp - b.hp) / normal
    return 0.0


@scenario
def rage_speed_added(troop, level=1):
    """What a rage spell adds to a troop's speed, on the scale the game shows."""
    w = make([], {troop: 1, "rage_spell": 1}, {"rage_spell": level})
    t = put(w, troop, 30.0, 30.0)
    w.deploy("rage_spell", 30.0, 30.0)
    w.step()
    return t.speed_add / stats.SHOWN_SPEED_TO_TILES


@scenario
def rage_seconds(level=1):
    """Seconds a troop that stays in a rage spell (it is busy on a storage) is enraged."""
    w = make([Placement("gold_storage", 20, 20, 11)], {"barbarian": 1, "rage_spell": 1}, {"rage_spell": level})
    b = first(w, "gold_storage")
    t = put(w, "barbarian", b.cx, b.y1 + 0.2)
    w.deploy("rage_spell", t.x, t.y)
    start = w.time
    for _ in range(400):
        w.step()
        if t.damage_mult == 1.0:
            return w.time - 0.1 - start
    return 99.0


# ------------------------------------------------------------------ healers

@scenario
def healer_rate(patient="giant", healers=1, level=1, rage=False):
    """Hit points per second `healers` healers give one hurt troop."""
    army = {patient: 1, "healer": healers, "rage_spell": 1}
    w = make([], army, {"healer": level})
    t = put(w, patient, 30.0, 30.0)
    t.stats = replace(t.stats, hp=1e7)
    t.hp = 1.0
    for _ in range(healers):
        put(w, "healer", 30.0, 32.0)
    w.run(4.0)                      # all of them are pulsing by now
    if rage:
        w.deploy("rage_spell", 30.0, 36.5)      # the healers are inside, their patient is not
    hp = t.hp
    w.run(7.0)                      # 10 pulses each
    return (t.hp - hp) / 7.0


@scenario
def healer_heals(patient):
    """Hit points a healer gives a hurt unit in 10 seconds."""
    w = make([], {patient: 1, "healer": 1})
    t = put(w, patient, 30.0, 30.0)
    t.hp = 1.0
    put(w, "healer", 30.0, 32.0)
    w.run(10.0)
    return t.hp - 1.0


# ---------------------------------------------------------------- wall breakers

def _ring(a, b, level):
    return [Placement("wall", x, y, level) for x in range(a, b + 1) for y in range(a, b + 1)
            if x in (a, b) or y in (a, b)]


@scenario
def breakers_needed(level, wall_level):
    """How many wall breakers, one after another, it takes to open a wall."""
    w = make([Placement("cannon", 20, 20, 1), *_ring(17, 25, wall_level)], {"wall_breaker": 8},
             {"wall_breaker": level})
    first(w, "cannon").reach2 = -1.0            # the cannon does not interfere
    for n in range(1, 9):
        assert w.deploy("wall_breaker", 21.5, 30.5)
        w.run(4.0)
        if w.walls_destroyed:
            return n
    return 99


@scenario
def breaker_on_building(level=1):
    """Damage a wall breaker does to a building when there are no walls."""
    w = make([Placement("gold_storage", 20, 20, 11)], {"wall_breaker": 1}, {"wall_breaker": level})
    b = first(w, "gold_storage")
    w.deploy("wall_breaker", 21.5, 28.5)
    w.run(6.0)
    return b.stats.hp - b.hp


@scenario
def breaker_ignores_lone_wall():
    """1 if a wall breaker leaves a single wall piece alone and goes for the building."""
    w = make([Placement("gold_storage", 20, 20, 11), Placement("wall", 21, 26, 1)], {"wall_breaker": 1})
    b = first(w, "gold_storage")
    w.deploy("wall_breaker", 21.5, 30.5)
    w.run(6.0)
    return float(w.walls_destroyed == 0 and b.hp < b.stats.hp)


# --------------------------------------------------------------- kill times

@scenario
def kill_time(troop, building, count=1, level=1, building_level=1):
    """Seconds `count` troops standing at a building need to destroy it."""
    w = make([Placement(building, 20, 20, building_level)], {troop: count}, {troop: level})
    b = first(w, building)
    for _ in range(count):
        t = put(w, troop, b.cx, b.ky1 + min(0.3, stats.troop(troop).range / 2), frozen=False)
        if t.stats.flying:
            t.x, t.y = b.cx, b.cy
    start = w.time
    for _ in range(1800):
        w.step()
        if b.hp <= 0:
            return w.time - start
    return 999.0


# --------------------------------------------------------------- behaviors

@scenario
def giant_ignores_defenders():
    """1 if a giant keeps going for a defense while clan castle troops hit him."""
    castle = Placement("clan_castle", 20, 20, 1, troops=["barbarian", "barbarian"])
    w = make([castle, Placement("cannon", 20, 34, 1)], {"giant": 1})
    cannon = first(w, "cannon")
    g = put(w, "giant", 21.5, 26.0, frozen=False)
    ok = True
    for _ in range(100):
        w.step()
        ok = ok and g.foe is None and (g.target is None or g.target is cannon)
    return float(ok and len(w.defenders) == 2 and g.hp < g.stats.hp)


@scenario
def castle_releases(distance, attacker="barbarian", inside=("barbarian",)):
    """How many troops come out of a clan castle when an attacker stands
    `distance` tiles from its center."""
    w = make([Placement("clan_castle", 20, 20, 3, troops=list(inside))], {attacker: 1})
    put(w, attacker, 21.5, 21.5 + distance)
    w.run(4.0)
    return float(len(w.defenders))


@scenario
def castle_keeps_ground_only_troops_in():
    """A balloon and a minion wait in the castle and a dragon comes: 1 if only
    the minion comes out."""
    w = make([Placement("clan_castle", 20, 20, 3, troops=["balloon", "minion"])], {"dragon": 1})
    put(w, "dragon", 21.5, 27.0)
    w.run(5.0)
    return float([d.stats.name for d in w.defenders] == ["minion"])


@scenario
def goblin_first_target():
    """1 if a goblin runs past a nearer builder's hut to a gold mine."""
    w = make([Placement("builder_hut", 20, 20, 1), Placement("gold_mine", 20, 10, 1)], {"goblin": 1}, hall=False)
    g = put(w, "goblin", 21.0, 25.0, frozen=False)
    w.run(1.0)
    return float(g.target is first(w, "gold_mine"))


@scenario
def goblin_resource_factor():
    """Goblin damage per hit on a gold storage, as a multiple of its hit on a builder's hut."""
    out = []
    for name in ("gold_storage", "builder_hut"):
        # A builder's hut above level 1 is armed (DEF-25): the plain one.
        w = make([Placement(name, 20, 20, 7 if name == "gold_storage" else 1)], {"goblin": 1}, hall=False)
        b = first(w, name)
        put(w, "goblin", b.cx, b.ky1 + 0.2, frozen=False)
        w.run(1.5)
        out.append(b.stats.hp - b.hp)
    return out[0] / out[1]


@scenario
def giant_ignores_hidden_tesla():
    """1 if a giant, with every other defense gone, goes for an ordinary
    building and not for a tesla that is still hidden."""
    w = make([Placement("hidden_tesla", 36, 36, 1), Placement("builder_hut", 20, 20, 1),
              Placement("cannon", 10, 30, 1)], {"giant": 1})
    w._damage_building(first(w, "cannon"), 1e6)
    g = put(w, "giant", 21.0, 25.0, frozen=False)
    w.run(1.0)
    return float(g.target is first(w, "builder_hut") and first(w, "hidden_tesla").hidden)


@scenario
def tesla_shows_at(destroyed, total):
    """1 if a hidden tesla has shown itself when `destroyed` of the base's
    `total` buildings are gone and nobody has come near it."""
    huts = [Placement("builder_hut", 6 + 3 * (i % 12), 8 + 3 * (i // 12), 1) for i in range(total - 2)]
    w = make([Placement("hidden_tesla", 40, 40, 1), *huts], {"barbarian": 1})
    put(w, "barbarian", 2.0, 20.0)
    for b in [b for b in w.buildings if b.stats.name == "builder_hut"][:destroyed]:
        w._damage_building(b, 1e6)
    return float(not first(w, "hidden_tesla").hidden)


@scenario
def tesla_wakes(distance, troop="barbarian"):
    """1 if a troop `distance` tiles from a hidden tesla's center wakes it."""
    w = make([Placement("hidden_tesla", 20, 20, 1)], {troop: 1})
    put(w, troop, 21.0, 21.0 + distance)
    w.run(1.5)
    return float(not first(w, "hidden_tesla").hidden)


@scenario
def tesla_red_zone():
    """1 if a troop can be dropped on the tile of a hidden tesla."""
    w = make([Placement("hidden_tesla", 20, 20, 1)], {"barbarian": 1})
    return float(w.can_deploy("barbarian", 20, 20))


@scenario
def red_zone(gap):
    """1 if a troop can be dropped `gap` tiles from the edge of a cannon."""
    w = make([Placement("cannon", 20, 20, 1)], {"barbarian": 1})
    return float(w.can_deploy("barbarian", 23 + gap - 1, 21))


@scenario
def hog_walls_destroyed(troop="hog_rider", level=1):
    """Wall pieces destroyed by the time a hog rider (or `troop`) has taken down a walled-in cannon."""
    w = make([Placement("cannon", 20, 20, 1), *_ring(17, 25, 3)], {troop: 1}, {troop: level})
    w.deploy(troop, 21.5, 30.5)
    cannon = first(w, "cannon")
    for _ in range(300):
        w.step()
        if cannon.hp <= 0:
            return float(w.walls_destroyed)
    return 99.0


@scenario
def dragon_takes_defender():
    """1 if a dragon goes for a defending ground troop that is nearer than any building."""
    w = make([Placement("clan_castle", 20, 20, 1, troops=["giant"])], {"barbarian": 1, "dragon": 1})
    put(w, "barbarian", 21.5, 29.5)
    w.run(3.0)                       # the giant is out and on his way to the barbarian
    giant = w.defenders[0]
    d = put(w, "dragon", giant.x + 2.0, giant.y + 1.0, frozen=False)
    w.run(1.0)
    return float(d.foe is giant)


@scenario
def sweeper_push(distance, level=1, other=0.0, troop="balloon"):
    """Tiles a balloon (or `troop`) `distance` tiles in front of an air
    sweeper is pushed by its first gust. `other`: a second one this far in front."""
    w = make([Placement("air_sweeper", 20, 20, level, facing=2)], {troop: 2})
    s = first(w, "air_sweeper")
    t = put(w, troop, s.cx, s.cy + distance)
    if other:
        put(w, troop, s.cx, s.cy + other)
    start = t.y
    for _ in range(80):
        w.step()
        if w.gusts:
            break
    return t.y - start


@scenario
def sweeper_group_pushed(troop="dragon", count=3, spacing=1.5, distance=8.0, level=1):
    """`count` air troops side by side, `spacing` tiles apart across the
    line from an air sweeper, `distance` tiles in front of it. Returns how many
    its first gust pushes."""
    w = make([Placement("air_sweeper", 20, 20, level, facing=2)], {troop: count})
    s = first(w, "air_sweeper")
    group = [put(w, troop, s.cx + (k - (count - 1) / 2) * spacing, s.cy + distance) for k in range(count)]
    start = [(t.x, t.y) for t in group]
    for _ in range(80):
        w.step()
        if w.gusts:
            break
    return float(sum((t.x, t.y) != p for t, p in zip(group, start)))


# --------------------------------------------------------------- air attack

@scenario
def zapquake(building, building_level, lightning_level, lightnings, quake_level=0, quakes=0):
    """1 if `lightnings` lightning spells and `quakes` earthquake spells
    dropped on the middle of a building destroy it."""
    army = {"lightning_spell": lightnings, "barbarian": 1}
    levels = {"lightning_spell": lightning_level}
    if quakes:
        army["earthquake_spell"] = quakes
        levels["earthquake_spell"] = quake_level
    w = make([Placement(building, 20, 20, building_level)], army, levels)
    b = first(w, building)
    for _ in range(quakes):
        w.deploy("earthquake_spell", b.cx, b.cy)
    for _ in range(lightnings):
        w.deploy("lightning_spell", b.cx, b.cy)
    w.run(3.0)
    return float(b.hp <= 0)


@scenario
def eagle_awake(troop_housing=0, heroes=0, spells=0):
    """1 if an eagle artillery has fired within 4 s of the attacker dropping
    `troop_housing` barbarians and a golem (30), `heroes` heroes and `spells`
    one-space spells (haste) far from it."""
    hero_names = ["barbarian_king", "archer_queen", "grand_warden"][:heroes]
    army = {"barbarian": troop_housing, "golem": 1, "haste_spell": spells, **{h: 1 for h in hero_names}}
    w = make([Placement("eagle_artillery", 20, 20, 1)], army, {"golem": 7}, th=11)
    for _ in range(troop_housing):
        put(w, "barbarian", 40.0, 42.0)
    for h in hero_names:
        put(w, h, 42.0, 40.0)
    for _ in range(spells):
        w.deploy("haste_spell", 40.0, 2.0)
    put(w, "golem", 42.0, 2.0)
    w.run(4.0)
    return float(w._shots_fired > 0)


@scenario
def chain_damage(hop, level=1):
    """Damage the electro dragon's lightning does to the `hop`-th building of
    a row (0 is its target), as a fraction of the first hit."""
    w = make([Placement("gold_storage", 10 + 4 * k, 20, 12) for k in range(6)], {"electro_dragon": 1},
             {"electro_dragon": level}, th=11)
    put(w, "electro_dragon", 11.5, 18.5)
    before = [b.hp for b in w.buildings]
    while all(b.hp == h for b, h in zip(w.buildings, before)) and w.time < 5.0:
        w.step()
    lost = [h - b.hp for b, h in zip(w.buildings[1:], before[1:])]
    return lost[hop] / lost[0]


@scenario
def slowed_shots(seconds=2.0):
    """Shots a level 1 cannon fires in `seconds` after an ice golem's first hit,
    as a fraction of the shots it fires unslowed."""
    def shots(golem):
        w = make([Placement("cannon", 20, 20, 1)], {"ice_golem": 1, "giant": 1}, {"giant": 1}, th=11)
        put(w, "giant", 21.5, 23.5)
        g = put(w, "ice_golem", 21.5, 19.8) if golem else None
        w.run(2.0)
        n = w._shots_fired
        w.run(seconds)
        return w._shots_fired - n
    return shots(True) / shots(False)


@scenario
def golem_death_freeze(defense, distance):
    """Seconds a level 1 `defense` with its edge `distance` tiles from a dying
    level 1 ice golem stays frozen."""
    w = make([Placement(defense, 20, 20, 1)], {"ice_golem": 1}, {"ice_golem": 1}, th=11)
    d = first(w, defense)
    g = put(w, "ice_golem", d.x1 + distance, d.cy)
    g.hp = 1.0
    w._damage_troop(g, 5.0)
    return d.stun


@scenario
def flight_seconds(troop, tiles=10.0, level=1):
    """Seconds an air troop takes to fly `tiles` tiles toward a building."""
    w = make([Placement("builder_hut", 30, 20, 1)], {troop: 1}, {troop: level}, hall=False)
    b = first(w, "builder_hut")
    t = put(w, troop, b.cx - tiles - stats.troop(troop).range, b.cy, frozen=False)
    x0 = t.x
    for _ in range(600):
        w.step()
        if t.x - x0 >= tiles - 1e-6:
            return w.time
        if t.engaged is not None:
            break
    return 999.0


@scenario
def stops_at(troop, building="builder_hut", level=1):
    """Distance from the building's center at which a flying troop that comes
    straight at it stops to attack."""
    w = make([Placement(building, 30, 20, 1)], {troop: 1}, {troop: level}, hall=False)
    b = first(w, building)
    t = put(w, troop, b.cx - 12.0, b.cy, frozen=False)
    for _ in range(600):
        w.step()
        if t.engaged is not None:
            return b.cx - t.x
    return 999.0


@scenario
def splash_hits_wall(troop, level=1):
    """1 if a troop attacking a building also damages the wall piece next
    to the side it attacks from."""
    w = make([Placement("gold_storage", 20, 20, 1), Placement("wall", 21, 23, 1)], {troop: 1},
             {troop: level}, hall=False)
    wall = first(w, "wall")
    put(w, troop, 21.5, 26.0, frozen=False)
    w.run(12.0)
    return float(wall.hp < wall.stats.hp)


@scenario
def tantrum_hit(other=None, distance=3.0, level=2):
    """Damage of a baby dragon's first hit on a gold storage. `other`: an
    air troop of the attacker this many tiles from him (frozen, far from any
    building)."""
    army = {"baby_dragon": 1}
    if other:
        army[other] = 1
    w = make([Placement("gold_storage", 20, 20, 11)], army, {"baby_dragon": level}, hall=False)
    b = first(w, "gold_storage")
    t = put(w, "baby_dragon", b.cx, b.y1 + 1.0, frozen=False)
    if other:
        put(w, other, t.x + distance, t.y)
    for _ in range(100):
        w.step()
        if b.hp < b.stats.hp:
            return b.stats.hp - b.hp
    return 0.0


@scenario
def hound_first_target():
    """1 if a lava hound flies past a nearer building to an air defense."""
    w = make([Placement("builder_hut", 20, 20, 1), Placement("air_defense", 20, 30, 1)], {"lava_hound": 1},
             hall=False)
    hut = first(w, "builder_hut")
    t = put(w, "lava_hound", hut.cx - 4.0, hut.cy, frozen=False)
    w.run(1.0)
    return float(t.target is first(w, "air_defense"))


@scenario
def pups_from(level=1):
    """Lava pups a lava hound of this level breaks into when it dies attacking."""
    w = make([Placement("builder_hut", 30, 20, 1)], {"lava_hound": 1}, {"lava_hound": level})
    t = put(w, "lava_hound", 10.0, 10.0)
    w._damage_troop(t, t.hp + 1.0)
    w.step()
    return float(sum(1 for u in w.troops if u.stats.name == "lava_pup"))


@scenario
def stars_for(destroyed, total, town_hall=False):
    """Stars for destroying `destroyed` of `total` buildings (the town hall among them or not)."""
    huts = [Placement("builder_hut", 6 + 3 * (i % 12), 8 + 3 * (i // 12), 1) for i in range(total - 1)]
    w = make(huts, {"barbarian": 1})
    put(w, "barbarian", 2.0, 20.0)
    victims = [b for b in w.buildings if b.stats.name == "builder_hut"][:destroyed - int(town_hall)]
    if town_hall:
        victims.append(w.buildings[0])
    for b in victims:
        w._damage_building(b, 1e6)
    return float(w.stars)


@scenario
def battle_seconds():
    """Seconds a battle lasts when the attacker's troop survives and the base is not destroyed."""
    w = make([], {"barbarian": 1})
    put(w, "barbarian", 30.0, 30.0)
    w.run(400.0)
    return w.time if w.done else 999.0


# ----------------------------------------------------------- town hall 10

@scenario
def beam_dps(level, start, end, mode="single", spell=None, spell_level=1, spell_at=0.0):
    """Damage per second an inferno tower does to a golem it is on, between
    `start` and `end` seconds after its first hit. `spell` (freeze or
    lightning) is dropped on the tower `spell_at` seconds after that hit."""
    army, levels = {"golem": 1}, {"golem": 5}
    if spell:
        army[spell], levels[spell] = 1, spell_level
    w = make([Placement("inferno_tower", 20, 20, level, mode=mode)], army, levels)
    b = first(w, "inferno_tower")
    g = put(w, "golem", b.cx, b.cy + 6.0)
    while g.hp == g.stats.hp:
        w.step()
    t0, cast = w.time, spell is None
    lost = {}
    for _ in range(int(round((end + 0.5) / TICK))):
        if not cast and w.time - t0 + 1e-9 >= spell_at:
            w.deploy(spell, b.cx, b.cy)
            cast = True
        h = g.hp
        w.step()
        lost[round(w.time - t0, 1)] = h - g.hp
    return sum(v for k, v in lost.items() if start < k <= end) / (end - start)


@scenario
def beam_targets(count, level=1):
    """How many of `count` giants standing in range a multi-mode inferno tower hurts in 3 s."""
    w = make([Placement("inferno_tower", 20, 20, level, mode="multi")], {"giant": count})
    b = first(w, "inferno_tower")
    giants = [put(w, "giant", b.cx - 2.0 + 0.5 * k, b.cy + 7.0) for k in range(count)]
    w.run(3.0)
    return sum(1 for g in giants if g.hp < g.stats.hp)


@scenario
def clone_copies(troop, count=1, spell_level=1, troop_level=1):
    """Copies a clone spell makes of `count` troops standing in it."""
    w = make([], {troop: count, "clone_spell": 1}, {troop: troop_level, "clone_spell": spell_level})
    for k in range(count):
        put(w, troop, 20.0 + 0.3 * k, 20.0)
    w.deploy("clone_spell", 20.0, 20.0)
    w.run(19.0)
    return len(w.troops) - count


@scenario
def spell_summons(spell, spell_level=1, seconds=13.0):
    """Units a summoning spell (skeleton, bat) has brought `seconds` after the cast."""
    w = make([Placement("builder_hut", 40, 40, 1)], {spell: 1}, {spell: spell_level})
    w.deploy(spell, 10.0, 30.0)
    w.run(seconds)
    return len(w.troops)


@scenario
def bat_resource_factor(spell_level=1):
    """Damage a bat spell's bats do in 3 s to a gold storage, as a multiple of
    what they do to a builder's hut."""
    out = []
    for name in ("gold_storage", "builder_hut"):
        w = make([Placement(name, 20, 20, 7 if name == "gold_storage" else 1)], {"bat_spell": 1},
                 {"bat_spell": spell_level}, hall=False)
        b = first(w, name)
        w.deploy("bat_spell", b.cx, b.cy + 3.0)
        w.run(3.0)
        out.append(b.stats.hp - b.hp)
    return out[0] / out[1]


# ------------------------------------------------------------------- runner

def measure(fact) -> float:
    return float(SCENARIOS[fact["scenario"]](**fact.get("args", {})))


def within(fact, value) -> bool:
    return abs(value - fact["expect"]) <= fact.get("tolerance", 0.0) + 1e-9



# ---------------------------------------------------------- town hall 12

@scenario
def town_hall_weapon_awake(destroyed, total):
    """1 if a level 12 town hall's Giga Tesla is awake after `destroyed` of
    `total` - 1 builder huts are destroyed (the town hall untouched), else 0."""
    huts = [Placement("builder_hut", 2 * (k % 22), 10 + 2 * (k // 22), 1) for k in range(total - 1)]
    w = make(huts, {"barbarian": 1}, th=12)
    for b in [b for b in w.buildings if b.stats.name == "builder_hut"][:destroyed]:
        w._damage_building(b, 1e9)
    return 1.0 if first(w, "town_hall").awake else 0.0


@scenario
def town_hall_weapon_targets(units=6, seconds=3.0):
    """How many of `units` golems standing 4 to 9 tiles from an awake Giga
    Tesla it hits within `seconds`."""
    w = World([Placement("town_hall", 20, 20, 12), Placement("builder_hut", 40, 40, 1)],
              {"golem": units, "goblin": 1}, {"golem": 9}, seed=0)
    hall = first(w, "town_hall")
    golems = [put(w, "golem", 22.0, 26.0 + k) for k in range(units)]
    w._damage_building(hall, 1.0)
    w.run(seconds)
    return float(sum(1 for g in golems if g.hp < g.stats.hp))


@scenario
def town_hall_weapon_blast(troop, distance):
    """Damage a `troop` `distance` tiles from a level 12 town hall's center
    takes when the town hall falls (2 s later)."""
    w = World([Placement("town_hall", 20, 20, 12), Placement("builder_hut", 40, 40, 1)],
              {troop: 1, "goblin": 1}, {}, seed=0)
    hall = first(w, "town_hall")
    t = put(w, troop, hall.cx + distance, hall.cy)
    w._damage_building(hall, 1e9)
    w.run(2.0)
    return t.stats.hp - t.hp


@scenario
def yetimites_out(damage, level=1):
    """Yetimites a yeti has let out after taking `damage` (all of them if it kills him)."""
    w = make([], {"yeti": 1}, {"yeti": level}, th=12)
    y = put(w, "yeti", 30.0, 30.0)
    w._damage_troop(y, damage)
    w.step()
    return float(sum(1 for t in w.troops if t.stats.name == "yetimite"))


@scenario
def headhunter_hero_factor():
    """Damage of one headhunter hit on a defending hero, over her listed damage per hit."""
    w = World([Placement("town_hall", 1, 1, 12), Placement("hero_hall", 20, 20, 6, troops=["barbarian_king"])],
              {"headhunter": 1, "goblin": 1}, {"headhunter": 1}, seed=0)
    king = w.defenders[0]
    hh = put(w, "headhunter", king.x + 2.0, king.y)
    hh.foe = king
    w._strike(hh, king)
    return (king.stats.hp - king.hp) / hh.stats.damage_per_hit


@scenario
def overgrown_damage(target):
    """Damage a level 5 lightning spell does to a level 13 `target` inside an overgrowth spell."""
    w = make([Placement(target, 20, 20, 13)], {"overgrowth_spell": 1, "lightning_spell": 1},
             {"lightning_spell": 5}, th=12)
    b = first(w, target)
    w.deploy("overgrowth_spell", b.cx, b.cy)
    w.deploy("lightning_spell", b.cx, b.cy)
    return b.stats.hp - b.hp


@scenario
def siege_wall_factor():
    """A wall wrecker's damage to a wall piece over its damage per hit."""
    w = World([Placement("town_hall", 20, 30, 12), Placement("wall", 22, 25, 13)],
              {"wall_wrecker": 1, "goblin": 1}, {"wall_wrecker": 1}, seed=0)
    wall = first(w, "wall")
    ww = put(w, "wall_wrecker", 22.0, 20.0, frozen=False)      # the town hall is straight ahead, the wall between
    for _ in range(100):
        w.step()
        if wall.hp < wall.stats.hp:
            break
    return (wall.stats.hp - wall.hp) / ww.stats.damage_per_hit


@scenario
def siege_spring_damage(level=7):
    """Damage a spring trap does to a wall wrecker standing on it (and whether it stays)."""
    w = make([Placement("spring_trap", 20, 20, level)], {"wall_wrecker": 1}, {"wall_wrecker": 1}, th=12)
    ww = put(w, "wall_wrecker", 20.5, 20.5)
    w.run(2.0)
    return ww.stats.hp - ww.hp if not ww.ejected else -1.0


# ------------------------------------------------------------- town hall 13

def th13(buildings, army, levels=None, hall=(36, 36)):
    """A town hall 13 base, the town hall out of the way; the attacker is town hall 13."""
    army = dict(army)
    army["goblin"] = army.get("goblin", 0) + 1
    return World([Placement("town_hall", hall[0], hall[1], 13), *buildings], army, levels or {}, seed=0,
                 attacker_th=13)


@scenario
def scattershot_damage(distance, seconds=10.0, level=1):
    """Damage a pinned golem takes from a scattershot `distance` tiles from its center."""
    w = th13([Placement("scattershot", 10, 20, level)], {"golem": 1}, {"golem": 10})
    g = put(w, "golem", 11.5 + distance, 21.5)
    for _ in range(int(round(seconds / 0.1))):
        w.step()
        if g.hp < g.stats.hp:
            break
    return g.stats.hp - g.hp


@scenario
def scatter_others(where):
    """Damage to a second unit when a scattershot's first rock lands on a golem
    6 tiles away: `where` is behind_air (a balloon right behind it) or beside (a
    golem 1.5 tiles to its side, still farther from the scattershot)."""
    w = th13([Placement("scattershot", 10, 20, 1)], {"golem": 2, "balloon": 1}, {"golem": 10, "balloon": 9})
    tgt = put(w, "golem", 17.5, 21.5)
    other = put(w, "balloon", 18.0, 21.5) if where == "behind_air" else put(w, "golem", 17.5, 23.0)
    w._defenses[0].search_at = 0.0
    for _ in range(100):
        w.step()
        if tgt.hp < tgt.stats.hp:
            break
    return other.stats.hp - other.hp


@scenario
def giga_inferno_blast(distance, tome=False):
    """Damage (or, with `tome`, the share of speed lost) of a golem `distance`
    tiles from a level 13 town hall's center when it falls."""
    w = th13([Placement("builder_hut", 2, 2)], {"golem": 1}, {"golem": 10}, hall=(20, 20))
    g = put(w, "golem", 22.0, 22.0 + distance)
    if tome:
        g.immune = 10_000
    w._damage_building(w._hall, 1e9)
    w.run(1.5)
    return g.chill if tome else g.stats.hp - g.hp


@scenario
def log_buildings_hit(row=6):
    """Buildings one log launcher log damages, with `row` gold mines in a line in front of it."""
    w = th13([Placement("gold_mine", 19, 30 - 4 * k, 15) for k in range(row)], {"log_launcher": 1},
             {"log_launcher": 1}, hall=(19, 2))
    put(w, "log_launcher", 20.5, 34.0)
    w.step()
    return float(sum(1 for b in w.buildings if b.stats.name == "gold_mine" and b.hp < b.stats.hp))


@scenario
def log_launcher_lifetime():
    """Seconds a level 1 log launcher lasts with nothing shooting it."""
    w = th13([], {"log_launcher": 1}, {"log_launcher": 1})
    ll = put(w, "log_launcher", 5.0, 5.0)
    while ll.hp > 0:
        w.step()
    return w.time


@scenario
def siege_barracks_units(level=1):
    """Units a siege barracks lets out in its lifetime, undisturbed."""
    w = th13([], {"siege_barracks": 1}, {"siege_barracks": level})
    sb = put(w, "siege_barracks", 5.0, 5.0)
    while sb.hp > 0:
        w.step()
    return float(len(w.troops) - 1)


@scenario
def recall_count(level=1, wizards=30, king=False):
    """Units a recall spell takes back from a crowd of wizards (and a king) in its radius."""
    army = {"wizard": wizards, "recall_spell": 1}
    if king:
        army["barbarian_king"] = 1
    w = th13([], army, {"recall_spell": level, "barbarian_king": 1})
    if king:
        put(w, "barbarian_king", 10.0, 10.0)
    for k in range(wizards):
        put(w, "wizard", 9.0 + (k % 5) * 0.5, 9.0 + (k // 5) * 0.5)
    w.deploy("recall_spell", 10.0, 10.0)
    took = w.recalls[0][1]
    return float(len(took))


@scenario
def seeking_shield_total(defenses=6):
    """Damage a level 1 seeking shield does in all, thrown among `defenses` cannons."""
    w = th13([Placement("cannon", 4 + 5 * k, 10, 19) for k in range(defenses)], {"royal_champion": 1},
             {"royal_champion": 1})
    put(w, "royal_champion", 2.0, 11.5)
    w.use_ability("royal_champion")
    return sum(b.stats.hp - b.hp for b in w.buildings if b.stats.name == "cannon")


@scenario
def apprentice_extra_hp(wardens=2):
    """Extra hit points a level 10 golem gets standing between `wardens` apprentice wardens."""
    w = th13([], {"golem": 1, "apprentice_warden": wardens}, {"golem": 10, "apprentice_warden": 1})
    g = put(w, "golem", 10.0, 10.0)
    for k in range(wardens):
        put(w, "apprentice_warden", 9.0 + 2 * k, 10.0)
    w.step()
    return g.ward


@scenario
def dragon_rider_crash(distance):
    """Damage to a cannon when a level 1 dragon rider falls `distance` tiles from its center."""
    w = th13([Placement("cannon", 20, 20, 19)], {"dragon_rider": 1}, {"dragon_rider": 1})
    cannon = first(w, "cannon")
    dr = put(w, "dragon_rider", 21.5 + distance, 21.5)
    hp = cannon.hp
    w._kill_troop(dr)
    return hp - cannon.hp



# ------------------------------------------------------------- town hall 14

def th14(buildings, army, levels=None, hall=(36, 36), pets=None):
    """A town hall 14 base, the town hall out of the way; the attacker is
    town hall 14 and brings no pets unless asked."""
    army = dict(army)
    army["goblin"] = army.get("goblin", 0) + 1
    return World([Placement("town_hall", hall[0], hall[1], 14), *buildings], army, levels or {}, seed=0,
                 attacker_th=14, pets=pets or {})


@scenario
def builder_repair(what="first", distance=3):
    """A level 2 builder's hut and a damaged building `distance` tiles from it:
    the first repair hit (`first`), or what was repaired in 10 s (`total`, or
    `wall` for a damaged wall piece)."""
    name = "wall" if what == "wall" else "gold_storage"
    w = th14([Placement("builder_hut", 20, 20, 2), Placement(name, 22 + distance, 20, 14)], {})
    b = first(w, name)
    b.hp -= 500.0
    w.run(10.0)
    if what == "first":
        return w.repairs[0][3] if w.repairs else 0.0
    return 500.0 - (b.stats.hp - b.hp)


@scenario
def giga_inferno_14(what):
    """A level 14 town hall falls with a golem 3.5 tiles from its center: the
    blast (`blast`) or the cloud's damage a second 6 s later (`poison`)."""
    w = th14([Placement("builder_hut", 2, 2)], {"golem": 1}, {"golem": 11}, hall=(20, 20))
    g = put(w, "golem", 22.0, 25.5)
    w._damage_building(w._hall, 1e9)
    for _ in range(10):
        w.step()
    if what == "blast":
        hp = g.hp
        w._update_blasts(w._tick)            # the blast alone, before the cloud's first pulse
        return hp - g.hp
    w.run(6.0)
    return g.poison_dps


@scenario
def titan_aura(seconds=0.35, level=1):
    """Damage an electro titan's aura does to a gold mine 2 tiles from her (out of her whip's reach)."""
    w = th14([Placement("gold_mine", 20, 20, 15)], {"electro_titan": 1}, {"electro_titan": level})
    mine = first(w, "gold_mine")
    put(w, "electro_titan", 25.0, 21.5)
    w.run(seconds)
    return mine.stats.hp - mine.hp


@scenario
def druid_heal(patient="hero"):
    """What one heal of a level 1 druid gives a hurt hero (or troop) next to him."""
    name, level = ("barbarian_king", 85) if patient == "hero" else ("pekka", 1)
    w = th14([], {name: 1, "druid": 1}, {name: level, "druid": 1})
    u = put(w, name, 10.0, 10.0)
    u.hp -= 500.0
    put(w, "druid", 10.0, 12.0)
    w.step()
    return 500.0 - (u.stats.hp - u.hp)


@scenario
def druid_transform(what="time"):
    """When a level 1 druid becomes a bear (seconds after his drop), or the bear's hit points."""
    w = th14([], {"druid": 1}, {"druid": 1})
    d = put(w, "druid", 10.0, 10.0)
    while d.hp > 0:
        w.step()
    return w.transforms[0][0] * 0.1 if what == "time" else w.troops[-1].hp


@scenario
def ice_block_share(level=1):
    """Damage a pinned golem in an ice block takes from a cannon in 5 s, as a
    share of what the same golem takes without one."""
    taken = []
    for cast in (True, False):
        w = th14([Placement("cannon", 20, 20, 20)], {"golem": 1, "ice_block_spell": 1},
                 {"golem": 11, "ice_block_spell": level})
        g = put(w, "golem", 21.5, 26.0)
        if cast:
            w.deploy("ice_block_spell", 21.5, 26.0)
        w.run(5.0)
        taken.append(g.stats.hp - g.hp)
    return taken[0] / taken[1]


@scenario
def flinger_lifetime(level=1):
    """Seconds a flame flinger lasts with nothing shooting it."""
    w = th14([], {"flame_flinger": 1}, {"flame_flinger": level})
    ff = put(w, "flame_flinger", 5.0, 5.0)
    while ff.hp > 0:
        w.step()
    return w.time


@scenario
def yak(what):
    """A level 1 mighty yak with a barbarian king: its ram on a wall piece as a
    multiple of its hit on a building (`walls`), or how long it rages after
    the king is knocked out (`rage`)."""
    w = th14([Placement("wall", 20, 20, 15), Placement("gold_mine", 30, 20, 15)], {"barbarian_king": 1},
             {"barbarian_king": 1, "mighty_yak": 1}, pets={"barbarian_king": "mighty_yak"})
    put(w, "barbarian_king", 2.0, 2.0)              # (moves the pet, the last one down)
    king, pet = w.troops[0], w.troops[1]
    if what == "rage":
        w._damage_troop(king, 1e9)
        return (pet.boost_until - w._tick) * 0.1
    wall, mine = first(w, "wall"), first(w, "gold_mine")
    w._troop_attack(pet, wall)
    w._troop_attack(pet, mine)
    return (wall.stats.hp - wall.hp) / (mine.stats.hp - mine.hp)


@scenario
def unicorn_heal(level=1):
    """What a unicorn gives its hurt hero in one pulse."""
    w = th14([], {"archer_queen": 1}, {"archer_queen": 85, "unicorn": level}, pets={"archer_queen": "unicorn"})
    put(w, "archer_queen", 10.0, 11.0)             # (moves the pet, the last one down)
    q = w.troops[0]
    q.x, q.y = 10.0, 10.0
    q.hp -= 500.0
    w.step()
    return 500.0 - (q.stats.hp - q.hp)


@scenario
def owl_chain():
    """An electro owl's bolt on a second building, as a share of the first."""
    w = th14([Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 24, 20, 15)], {"grand_warden": 1},
             {"grand_warden": 1, "electro_owl": 1}, pets={"grand_warden": "electro_owl"})
    put(w, "grand_warden", 2.0, 2.0)
    owl = w.troops[1]
    a, b = first(w, "gold_mine"), first(w, "elixir_collector")
    w._troop_attack(owl, a)
    return (b.stats.hp - b.hp) / (a.stats.hp - a.hp)

def th15(buildings, army, levels=None, hall=(36, 36), pets=None):
    """A town hall 15 base, the town hall out of the way; the attacker is
    town hall 15 and brings no pets unless asked."""
    army = dict(army)
    army["goblin"] = army.get("goblin", 0) + 1
    return World([Placement("town_hall", hall[0], hall[1], 15), *buildings], army, levels or {}, seed=0,
                 attacker_th=15, pets=pets or {})


@scenario
def monolith_hit(level=1):
    """A monolith's first shot on a level 10 pekka (7200 hit points)."""
    w = th15([Placement("monolith", 20, 20, level)], {"pekka": 1}, {"pekka": 10})
    p = put(w, "pekka", 21.5, 28.0)
    while p.hp == p.stats.hp:
        w.step()
    return p.stats.hp - p.hp


@scenario
def spell_tower(what):
    """A spell tower: the factor a rage tower puts on a cannon's shot
    (`rage`), or how long an invisibility tower hides a building (`hidden`,
    seconds)."""
    if what == "rage":
        w = th15([Placement("spell_tower", 20, 20, 1, mode="rage"), Placement("cannon", 24, 20, 21)],
                 {"golem": 1}, {"golem": 13})
        g = put(w, "golem", 21.0, 27.5)
        hits = []
        while len(hits) < 2:
            hp = g.hp
            w.step()
            if g.hp != hp:
                hits.append(hp - g.hp)
        return hits[1] / hits[0]
    w = th15([Placement("spell_tower", 20, 20, 3, mode="invisibility"), Placement("gold_mine", 23, 20, 15)],
             {"golem": 1}, {"golem": 13})
    mine = first(w, "gold_mine")
    w._damage_building(mine, 1.0)
    w.step()
    n = 0
    while mine.hidden:
        w.step()
        n += 1
    return n * 0.1


@scenario
def root_rider_wall_hit():
    """A level 1 root rider's hit on a wall piece."""
    w = th15([Placement("wall", 20, 20, 16)], {"root_rider": 1}, {"root_rider": 1})
    r = put(w, "root_rider", 2.0, 2.0)
    wall = first(w, "wall")
    w._troop_attack(r, wall)
    return wall.stats.hp - wall.hp


@scenario
def furnace_firemites(level=1):
    """How many firemites a furnace lets out before it burns out."""
    w = th15([Placement("gold_storage", 20, 20, 16)], {"furnace": 1}, {"furnace": level})
    put(w, "furnace", 21.5, 30.0)
    w.run(61.0)
    return sum(t.stats.name == "firemite" for t in w.troops)


@scenario
def revive_share(level=1):
    """The share of his hit points a knocked-out king comes back with."""
    w = th15([], {"barbarian_king": 1, "revive_spell": 1}, {"revive_spell": level})
    k = put(w, "barbarian_king", 10.0, 10.0)
    w._damage_troop(k, 1e9)
    assert w.deploy("revive_spell", 10.0, 10.0)
    w.step()
    king = w._heroes["barbarian_king"]
    return king.hp / king.stats.hp


@scenario
def angry_seconds():
    """How long a barbarian hit by an angry spell goes for defenses."""
    w = th15([Placement("gold_mine", 20, 20, 15), Placement("cannon", 30, 20, 21)], {"barbarian": 1, "angry_spell": 1})
    b = put(w, "barbarian", 21.5, 24.0, frozen=False)
    w.step()
    assert w.deploy("angry_spell", 21.5, 24.0)
    w.step()
    return (b.angry_until - (w._tick - 1)) * 0.1


@scenario
def fire_heart_blast(level=1):
    """What the fire heart does to a building 3 tiles away when its Dragon Duke is knocked out."""
    w = th15([Placement("gold_storage", 20, 20, 16)], {"dragon_duke": 1}, {"dragon_duke": 1, "fire_heart": level})
    d = put(w, "dragon_duke", 21.5, 26.0)
    st = first(w, "gold_storage")
    w._damage_troop(d, 1e9)
    return st.stats.hp - st.hp


@scenario
def phoenix_revive(level=1):
    """How long a phoenix keeps its knocked-out hero on the field (seconds)."""
    w = th15([], {"barbarian_king": 1}, {"phoenix": level}, pets={"barbarian_king": "phoenix"})
    put(w, "barbarian_king", 10.0, 11.0)
    k = w.troops[0]
    k.x, k.y = 10.0, 10.0
    w._damage_troop(k, 1e9)
    n = 0
    while k.hp > 0:
        w.step()
        n += 1
    return n * 0.1


# ------------------------------------------------------------ town hall 16

def th16(buildings, army, levels=None, pets=None, hall=(1, 1)):
    """A town hall 16 world (the attacker of town hall 16), no pets unless asked."""
    return World([Placement("town_hall", hall[0], hall[1], 16), *buildings], army, levels or {}, seed=0,
                 attacker_th=16, pets=pets or {})


@scenario
def ricochet(level=1, gap=2.0):
    """What a ricochet cannon's first ball does to the pekka standing `gap`
    tiles behind its target (another pekka)."""
    w = th16([Placement("ricochet_cannon", 20, 20, level)], {"pekka": 2}, {"pekka": 10})
    a = put(w, "pekka", 21.5, 27.0)
    b = put(w, "pekka", 21.5, 27.0 + gap)
    while a.hp == a.stats.hp:
        w.step()
    return b.stats.hp - b.hp


@scenario
def multi_archer(units=1, level=1):
    """What the nearest of `units` pekkas takes from a multi-archer tower's
    first volley."""
    w = th16([Placement("multi_archer_tower", 20, 20, level)], {"pekka": units}, {"pekka": 10})
    near = put(w, "pekka", 21.5, 26.0)
    for k in range(1, units):
        put(w, "pekka", 21.5 + k, 27.0 + k)
    while w._shots_fired == 0:
        w.step()
    w.run(0.5)                  # the arrows land; the next volley is 0.6 s after the first
    return near.stats.hp - near.hp


@scenario
def thrower_hit(level=1):
    """One hit of a thrower on a gold storage 5.5 tiles away."""
    w = th16([Placement("gold_storage", 20, 20, 17)], {"thrower": 1}, {"thrower": level})
    put(w, "thrower", 21.5, 28.0)
    st = first(w, "gold_storage")
    while st.hp == st.stats.hp:
        w.step()
    return st.stats.hp - st.hp


@scenario
def ruin_knight_after(level=1):
    """Seconds from a ruin witch standing on fresh rubble to her knight."""
    w = th16([Placement("gold_mine", 20, 20, 17)], {"ruin_witch": 1}, {"ruin_witch": level})
    w._damage_building(first(w, "gold_mine"), 1e9)
    put(w, "ruin_witch", 21.5, 21.5)
    n = 0
    while not w.knights:
        w.step()
        n += 1
    return (n - 1) * TICK


@scenario
def totem_seconds(level=1):
    """How long a totem stands with nothing shooting it."""
    w = th16([], {"totem_spell": 1, "barbarian": 1}, {"totem_spell": level})
    assert w.deploy("totem_spell", 20.0, 20.0)
    t = w.troops[-1]
    n = 0
    while t.hp > 0:
        w.step()
        n += 1
    return n * TICK


@scenario
def totem_drawn(level=1):
    """1 if an air defense goes for a totem (it takes ground and air units)."""
    w = th16([Placement("air_defense", 20, 20, 14)], {"totem_spell": 1, "barbarian": 1}, {"totem_spell": level})
    assert w.deploy("totem_spell", 21.5, 30.0)
    t = w.troops[-1]
    w.run(3.0)
    return float(first(w, "air_defense").target is t and t.hp < t.stats.hp - 334 * 3.1)


@scenario
def launcher_barrel(level=1):
    """Troops that come out of a troop launcher's first barrel (no clan castle troops)."""
    w = th16([Placement("gold_storage", 30, 30, 17)], {"troop_launcher": 1, "giant": 1}, {"troop_launcher": level})
    put(w, "giant", 10.0, 10.0)
    put(w, "troop_launcher", 8.0, 8.0)
    n = len(w.troops)
    w.step()
    w.step()
    return len(w.troops) - n


@scenario
def fox_hides(level=1):
    """Seconds a spirit fox hides its hero for when they come down."""
    w = th16([], {"archer_queen": 1}, {"spirit_fox": level}, pets={"archer_queen": "spirit_fox"})
    put(w, "archer_queen", 10.0, 10.0)
    q = w._heroes["archer_queen"]
    w.step()
    return (q.cloak - (w._tick - 1)) * TICK


@scenario
def jelly_brainwash(level=1):
    """Seconds an angry jelly sends its hero after defenses for."""
    w = th16([], {"barbarian_king": 1}, {"angry_jelly": level}, pets={"barbarian_king": "angry_jelly"})
    put(w, "barbarian_king", 10.0, 10.0)
    k = w._heroes["barbarian_king"]
    return (k.washed_until - w._tick) * TICK


@scenario
def giga_inferno_16(distance=4.0):
    """What a golem `distance` tiles from a level 16 town hall's center takes when it falls."""
    w = th16([Placement("builder_hut", 2, 2)], {"golem": 1}, {"golem": 10}, hall=(20, 20))
    g = put(w, "golem", 22.0, 22.0 + distance)
    w._damage_building(w._hall, 1e9)
    for _ in range(10):
        w.step()
    hp = g.hp
    w._update_blasts(w._tick)                # the blast alone, before the cloud's first pulse
    return hp - g.hp


# ---------------------------------------------------------------- town hall 17

def th17(buildings, army, levels=None, pets=None, hall=(1, 1)):
    """A town hall 17 world (the attacker of town hall 17), no pets unless asked."""
    return World([Placement("town_hall", hall[0], hall[1], 17), *buildings], army, levels or {}, seed=0,
                 attacker_th=17, pets=pets or {})


@scenario
def artillery_volley(units=1):
    """What the nearest of `units` dragons (in the air: no fire pool) takes
    from the Inferno Artillery's first volley."""
    w = th17([], {"dragon": units}, {"dragon": 12}, hall=(20, 20))
    ds = [put(w, "dragon", 22.0, 28.0 + k) for k in range(units)]
    while w._shots_fired == 0:
        w.step()
    w.run(2.0)
    return ds[0].stats.hp - ds[0].hp


@scenario
def multi_gear_burst(mode="fast_attack"):
    """What a pekka 6 tiles away takes from a level 1 multi-gear tower in the
    first second after its first shot lands."""
    w = th17([Placement("multi_gear_tower", 20, 20, 1, mode=mode)], {"pekka": 1}, {"pekka": 12}, hall=(38, 38))
    p = put(w, "pekka", 21.5, 27.5)
    while p.hp == p.stats.hp:
        w.step()
    w.run(0.95)
    return p.stats.hp - p.hp


@scenario
def firespitter_line(units=3):
    """How many of `units` pekkas standing one behind the other on its line one firespitter fireball hits."""
    w = th17([Placement("firespitter", 20, 20, 1, facing=0)], {"pekka": units}, {"pekka": 12}, hall=(38, 38))
    ps = [put(w, "pekka", 27.5 + 2 * k, 21.5) for k in range(units)]
    while w._shots_fired == 0:
        w.step()
    return sum(p.hp < p.stats.hp for p in ps)


@scenario
def giga_bomb_set_off(valkyries=3):
    """1 if `valkyries` (8 housing space each) within its trigger radius set off a giga bomb."""
    w = th17([Placement("giga_bomb", 30, 30, 1)], {"valkyrie": valkyries}, {"valkyrie": 11})
    for k in range(valkyries):
        put(w, "valkyrie", 30.0 + k, 31.0)
    return 0.0 if w.traps[0].armed else 1.0


@scenario
def giga_bomb_blast(distance=4.0):
    """What a dragon `distance` tiles from a level 1 giga bomb's center takes when it goes off."""
    w = th17([Placement("giga_bomb", 30, 30, 1)], {"pekka": 1, "dragon": 1}, {"pekka": 12, "dragon": 12})
    put(w, "pekka", 31.0, 31.0)                   # 25 housing space: sets it off
    d = put(w, "dragon", 31.0, 31.0 + distance)
    w.run(1.5)
    return d.stats.hp - d.hp


@scenario
def meteor_halves(level=2):
    """Hit points of each meteormite a full level `level` meteor golem comes apart into."""
    w = th17([Placement("gold_storage", 20, 20, 18)], {"meteor_golem": 1}, {"meteor_golem": level})
    put(w, "meteor_golem", 27.0, 21.5)
    while not w.hurls:
        w.step()
    a, b = w.troops[-2:]
    assert a.stats.name == b.stats.name == "meteormite" and a.hp == b.hp
    return a.hp


@scenario
def wagon_barrel(level=1):
    """Units that come out of a sky wagon's first barrel (no clan castle troops)."""
    w = th17([Placement("mortar", 20, 20, 17)], {"sky_wagon": 1}, {"sky_wagon": level}, hall=(38, 38))
    put(w, "sky_wagon", 21.5, 27.0)
    while not w.barrels:
        w.step()
    w.step()
    return len(w.troops) - 1


@scenario
def sneezy_boogers(seconds=25.0):
    """Boogers Sneezy has sneezed `seconds` after she comes down with her king."""
    w = th17([Placement("gold_storage", 20, 20, 18)], {"barbarian_king": 1}, {"sneezy": 1},
             pets={"barbarian_king": "sneezy"}, hall=(38, 38))
    put(w, "barbarian_king", 21.5, 30.0)          # he stands still: nothing falls, no booger dies
    w.run(seconds)
    return sum(t.stats.name == "booger" for t in w.troops)


@scenario
def heroic(what="cut", level=1):
    """A heroic spell on a pekka (or a king): how much of 100 damage it takes
    ("cut"), or how many tiles a second faster it walks ("speed")."""
    who = "barbarian_king" if what == "hero_speed" else "pekka"
    w = th17([], {who: 1, "heroic_spell": 1}, {"heroic_spell": level})
    t = put(w, who, 30.0, 30.0, frozen=False)
    assert w.deploy("heroic_spell", 30.0, 30.0)
    if what == "cut":
        hp = t.hp
        w._damage_troop(t, 100.0)
        return hp - t.hp
    return t.speed - t.stats.speed


# ---------------------------------------------------------------- town hall 18

def th18(buildings, army, levels=None, pets=None, hall=(36, 2), guardian=None, keep_guardian=False):
    """A town hall 18 world (the attacker of town hall 18) with a builder hut
    out of the way (so the battle goes on when the town hall falls), no pets
    unless asked; its guardian (the longshot unless `guardian` names another) is put
    out of the way unless `keep_guardian`."""
    w = World([Placement("town_hall", hall[0], hall[1], 18, mode=guardian), Placement("builder_hut", 40, 40),
               *buildings], army, levels or {},
              seed=0, attacker_th=18, pets=pets or {})
    if not keep_guardian:
        w.defenders[0].x = 99.0
    return w


@scenario
def revenge_damage(destroyed=0, seconds=5.0):
    """What a pekka 7 tiles from a level 1 revenge tower takes in `seconds`
    once `destroyed` buildings (gold mines) are down."""
    mines = [Placement("gold_mine", 2 + 4 * (k % 10), 30 + 4 * (k // 10), 18) for k in range(destroyed)]
    w = th18([Placement("revenge_tower", 20, 20, 1), *mines], {"pekka": 1, "goblin": 1}, {"pekka": 13})
    for b in [b for b in w.buildings if b.stats.name == "gold_mine"]:
        w._damage_building(b, 1e9)
    p = put(w, "pekka", 21.5, 28.5)
    w.run(seconds)
    return p.stats.hp - p.hp


@scenario
def revenge_bounce(stage=3, nth=2):
    """In a level 1 revenge tower's stage `stage`, what the `nth` of three
    pekkas in a row 0.8 tiles apart takes from its first shot (0: its target)."""
    w = th18([Placement("revenge_tower", 20, 20, 1)], {"pekka": 3, "goblin": 1}, {"pekka": 13})
    rt = first(w, "revenge_tower")
    w.destroyed_scored = (0, 5, 25, 50)[stage]
    w._revenge_stage()
    ps = [put(w, "pekka", 21.5 + 0.8 * k, 28.0) for k in range(3)]
    while all(p.hp == p.stats.hp for p in ps):
        w.step()
    w.step()
    assert rt.stage == stage
    return ps[nth].stats.hp - ps[nth].hp


@scenario
def wizard_bolt(what="hit", units=20):
    """A level 1 super wizard tower's first bolt among `units` pekkas packed
    near one another: how many it hits ("hit"), or what one that is not its
    target takes ("chain")."""
    w = th18([Placement("super_wizard_tower", 20, 20, 1)], {"pekka": units, "goblin": 1}, {"pekka": 13})
    ps = [put(w, "pekka", 21.0 + (k % 5) * 0.7, 26.5 + (k // 5) * 0.7) for k in range(units)]
    while not w.zaps:
        w.step()
    _, _, hit = w.zaps[0]
    if what == "hit":
        return sum(p.hp < p.stats.hp for p in ps)
    other = next(p for p in ps if p.id in hit[1:])
    return other.stats.hp - other.hp


@scenario
def longshot_blast():
    """What a dragon 2 tiles from a longshot takes when she falls."""
    w = th18([], {"dragon": 1, "goblin": 1}, {"dragon": 13}, keep_guardian=True)
    g = w.defenders[0]
    d = put(w, "dragon", 20.0, 20.0)
    g.x, g.y = 20.0, 22.0
    w._hurt(g, 1e9)
    return d.stats.hp - d.hp


@scenario
def smasher_hit(hall_down=False):
    """One hit of a level 5 smasher on a pekka next to him, with the town hall
    still up or destroyed."""
    w = th18([], {"pekka": 1, "goblin": 1}, {"pekka": 13}, hall=(20, 20), guardian="smasher", keep_guardian=True)
    if hall_down:
        w._damage_building(w._hall, 1e9)
    p = put(w, "pekka", 22.0, 24.5)
    while p.hp == p.stats.hp:
        w.step()
    return p.stats.hp - p.hp


@scenario
def logger_push():
    """Tiles a pekka is knocked back by a logger's log."""
    w = th18([], {"pekka": 1, "goblin": 1}, {"pekka": 13}, hall=(20, 20), guardian="logger", keep_guardian=True)
    p = put(w, "pekka", 22.0, 30.0)
    while not w.guardian_logs:
        w.step()
    return abs(p.y - 30.0) + abs(p.x - 22.0)


@scenario
def raven_hit():
    """One hit of a level 10 greedy raven on a gold storage near its king."""
    w = th18([Placement("mortar", 20, 20, 18), Placement("gold_storage", 26, 20, 19)],
             {"barbarian_king": 1, "goblin": 1}, {"greedy_raven": 10}, pets={"barbarian_king": "greedy_raven"})
    assert w.deploy("barbarian_king", 21.5, 27.0)
    store = first(w, "gold_storage")
    while store.hp == store.stats.hp:
        w.step()
    return store.stats.hp - store.hp


# ---------------------------------------------------------------- town hall 19

def th19(buildings, army, levels=None, hall=(36, 2), troops=None):
    """A town hall 19 world (the attacker of town hall 19) with a builder hut
    out of the way and no guardian shrine (so no guardian), no pets."""
    return World([Placement("town_hall", hall[0], hall[1], 19, mode=troops), Placement("builder_hut", 40, 40),
                  *buildings], army, levels or {}, seed=0, attacker_th=19, pets={})


@scenario
def spike(level=2, troop="pekka"):
    """What one spike of a spiky tower does to the unit (at its town hall 19
    level) whose hit it answers."""
    w = th19([Placement("spiky_tower", 20, 20, level)], {troop: 1, "goblin": 1},
             {troop: stats.troop_level_at_th(troop, 19)})
    free = np.argwhere(w.deploy_mask())[0]
    assert w.deploy(troop, int(free[0]), int(free[1]))
    t = w.troops[-1]
    t.x, t.y = 21.5, 25.0
    for _ in range(600):
        w.step()
        if w.spikes:
            return w.spikes[0][3]
    return 0.0


@scenario
def spiky_wake(seconds=0.9):
    """1 if a spiky tower answers a hit `seconds` after a pekka comes within
    its 11 tiles (the hit is forced at that moment), else 0."""
    w = th19([Placement("spiky_tower", 20, 20, 1)], {"pekka": 1, "goblin": 1}, {"pekka": 14})
    b = first(w, "spiky_tower")
    p = put(w, "pekka", 21.5, 31.0)                # 9.5 tiles from its center
    w.run(seconds)
    w._hitter = p
    w._damage_building(b, 1.0)
    w._hitter = None
    return 1.0 if w._spiked else 0.0


@scenario
def firecracker_splash(behind=2.5, air=True):
    """What a dragon (or a pekka) `behind` tiles behind a level 1 firecracker
    tower's pekka (or dragon) target takes from its first rocket."""
    w = th19([Placement("firecracker_tower", 20, 20, 1)], {"pekka": 1, "dragon": 1, "goblin": 1},
             {"pekka": 14, "dragon": 14})
    first_name, second = ("pekka", "dragon") if air else ("dragon", "pekka")
    a = put(w, first_name, 21.5, 28.0)
    b = put(w, second, 21.5, 28.0 + behind)
    while a.hp == a.stats.hp:
        w.step()
    return b.stats.hp - b.hp


@scenario
def hall_troops_out(seconds=0.1, troops=None):
    """Defending troops out of a level 19 town hall `seconds` after a pekka
    comes within its 13 tiles."""
    w = th19([], {"pekka": 1, "goblin": 1}, {"pekka": 14}, hall=(20, 20), troops=troops)
    put(w, "pekka", 22.0, 34.5)
    w.run(seconds)
    return len(w.defenders)


def _params():
    out = []
    for fact in FACTS:
        marks = [pytest.mark.xfail(strict=False, reason="informational: " + fact.get("note", "weak source"))] \
            if fact.get("status", "check") == "info" else []
        out.append(pytest.param(fact, id=fact["id"], marks=marks))
    return out


@pytest.mark.parametrize("fact", _params())
def test_fact(fact):
    value = measure(fact)
    assert within(fact, value), f'{fact["id"]}: simulator {value:g}, documented {fact["expect"]:g} ' \
                                f'(+- {fact.get("tolerance", 0.0):g}). {fact["claim"]} [{fact["source"]}]'


def test_the_facts_file_is_well_formed():
    ids = [f["id"] for f in FACTS]
    assert len(ids) == len(set(ids)) and len(ids) >= 40
    for f in FACTS:
        assert set(f) <= {"id", "th", "claim", "source", "scenario", "args", "expect", "tolerance", "status", "note"}
        assert f["scenario"] in SCENARIOS and f["claim"] and f["source"] and 1 <= f["th"] <= max(stats.th_levels())
        assert f.get("status", "check") in ("check", "info")
        assert f.get("status", "check") == "check" or f.get("note"), "an informational fact says why"
    assert {f["th"] for f in FACTS} >= set(range(1, 8))


if __name__ == "__main__":
    passed = 0
    for fact in FACTS:
        value = measure(fact)
        ok = within(fact, value)
        passed += ok
        status = fact.get("status", "check")
        print(f'{"ok  " if ok else "DIFF"} {status:5s} TH{fact["th"]} {fact["id"]:44s} sim {value:9.3f}  '
              f'documented {fact["expect"]:9.3f} +- {fact.get("tolerance", 0.0):g}')
    print(f"{passed} of {len(FACTS)} facts agree")
