"""The attack simulation: a fixed-timestep world of buildings, traps and troops.

This module knows nothing about reinforcement learning. It is a game engine
you can drive by hand (see scripts/watch.py), and the RL environment in
env.py is a thin wrapper around it.

Coordinates: tile (x, y) covers [x, x+1) x [y, y+1). A building at (x, y)
with size s covers tiles x..x+s-1, y..y+s-1. Troops have float positions.
Grids are indexed [x, y]. Buildings stand on tiles 0..43; troops can also be
dropped, and walk, on a ring RING tiles wide around them (-3 to 47).

Two layers. Ground troops walk, are stopped by walls and by the solid core of
a building (its footprint less a rim they can walk through), and set off
ground traps. Air troops fly in a straight line over everything and set off
air traps. A defense or trap only ever touches the layers it can hit.

The rules of behavior (who targets what, what a wall costs, how shots travel,
when the first hit lands) follow reference/mechanics.md; comments name its
rule IDs (TGT-4, PATH-2, ...). Their constants are in data/mechanics.toml.
Where the numbers come from, and which rules are simplified, is written down
in data/SOURCES.md.
"""

from __future__ import annotations

import math
import operator
import random
from dataclasses import dataclass, field, replace

import numpy as np

from . import pathing, stats
from .core import core
from .stats import BuildingStats, Mechanics, SpellStats, TroopStats

MAP_SIZE = 44          # the real village is 44x44 tiles
TICK = 0.1             # seconds per simulation step
ATTACK_DURATION = 180.0  # a real attack lasts 3 minutes

_EPS = 1e-9
_S = pathing.stride(MAP_SIZE)   # stride of the flat padded tile grids
_SUB = pathing.SUB              # path cells per tile side
# MAP-2: troops can be dropped, and walk, on a ring of tiles around the map.
# The path grid and the trap grid cover that ring too; position (x, y) is in
# path cell (int((x + RING) * _SUB), int((y + RING) * _SUB)), plus the border.
RING = stats.mechanics().deploy_ring
LEVEL_SIZE = MAP_SIZE + 2 * RING
_CS = pathing.stride(LEVEL_SIZE * _SUB)   # stride of the flat padded path grids
_PAD = RING * _SUB + 1                    # path cells before tile 0, border included
_TS = LEVEL_SIZE                          # stride of the trap grids (no border)
_STEP, _DIAG = pathing.STEP, pathing.DIAG
_INF = math.inf

# What the attacker deploys to put down his clan castle troops when no siege
# machine carries them (World.deploy("clan_castle", x, y)).
CASTLE = "clan_castle"

# Trap states.
ARMED, TRIGGERED, SPENT = "armed", "triggered", "spent"


def _tick_times() -> list[float]:
    """World.time at the start of every tick, added up exactly the way
    World.step does it (plus some slack past the end of the attack)."""
    out, t = [], 0.0
    for _ in range(int(ATTACK_DURATION / TICK) + 64):
        out.append(t)
        t = round(t + TICK, 6)
    return out


_TIMES = _tick_times()
_NEVER = 1 << 60     # a tick that never comes
# What an angry spell turns into going for defenses (SPELL-18).
_ANGERS = frozenset({"any", "resources", "heroes"})
_LONG_AGO = -(1 << 60)


_FRACTIONS: dict[float, float] = {}


def _fraction(seconds: float) -> float:
    """An attack period in ticks if it is not a whole number of ticks, else 0."""
    p = _FRACTIONS.get(seconds)
    if p is None:
        p = round(seconds / TICK, 6)
        p = _FRACTIONS[seconds] = p if abs(p - round(p)) > 1e-6 else 0.0
    return p


def _empty_path_grid() -> tuple[list[int], list[float]]:
    """(terrain, blank distance list) of a map with nothing on it: free
    inside, a blocked border around."""
    n = _CS * _CS
    terr = [pathing.BLOCKED] * n
    blank = [pathing.NO_ENTRY] * n
    for x in range(1, _CS - 1):
        base = x * _CS
        for y in range(1, _CS - 1):
            terr[base + y] = pathing.FREE
            blank[base + y] = _INF
    return terr, blank


_TERR0, _BLANK0 = _empty_path_grid()


def _countdown(start: float, stop_at_eps: bool) -> list[float]:
    """The values a timer takes when it is counted down by one TICK per step
    with the float arithmetic the per-tick code used: [start, ..., 0.0]. The
    index of the 0.0 is the number of ticks the timer runs.

    A cooldown (`stop_at_eps` False) is set to 0 once it falls below _EPS and
    blocks while it is above 0; a wind-up (`stop_at_eps` True) blocks while it
    is above _EPS."""
    vals = [start]
    v = start
    while True:
        v = v - TICK
        if (not v > _EPS) if stop_at_eps else (v < _EPS):
            vals.append(0.0)
            return vals
        vals.append(v)
        if len(vals) > 100_000:
            raise ValueError(f"timer {start!r} does not run out")


# Which rule of _core.c plays a defense's quiet ticks (its numbers there).
_OTHER, _PLAIN, _BEAM, _BEAMS, _ARCHERS, _VOLLEY, _SWEEPER, _EAGLE, _TOWER, _HIDER, _SPIKY = range(11)


class _BuildingState:
    """The rest of a Building's attributes, set in `Building.__post_init__`
    and `World`. Slots: faster to read than a dictionary of eighty."""
    __slots__ = (
        "watchers", "garrison", "release_at", "sweeper", "facing", "aimed", "hidden", "guards", "is_wall",
        "quakes", "jumped", "chill", "chill_until", "beam", "ramp_at", "beams", "eagle", "shells", "aim",
        "weapon", "awake", "grown_until", "tower", "ready_at", "dwell_from", "raged_until", "rage_boost",
        "cloaked_until", "archers", "volley", "arc", "stage", "guardian", "spiky", "spiky_from",
        "release_group", "carry", "cx", "cy", "x1", "y1", "kx0", "ky0", "kx1", "ky1",
        "cells",                             # path cells of its core
        "pools", "reach2", "min_reach2",     # defenses: the unit lists it can hit, its reach squared
        "kind", "most", "judged")            # for _core.c: see `_defense_kind`; the stats they are for


@dataclass(eq=False, slots=True)
class Building(_BuildingState):
    id: int
    stats: BuildingStats
    x: int
    y: int
    hp: float
    # Defense state.
    cooldown: float = 0.0
    target: Troop | None = None
    stun: float = 0.0   # seconds left of a lightning stun
    windup: float = 0.0     # seconds until the first shot at a newly picked target (DEF-3)
    search_at: float = 0.0  # earliest time of the next look for a target (DEF-2)
    # Wall state for the path search (PATH-2).
    selected_until: float = -1.0   # a troop chose to break this piece: cheaper until then
    cost_noise: float = 0.0        # fixed random part of the cost of crossing it
    cost_frac: float = 1.0         # health fraction its cost was last worked out with

    def __post_init__(self):
        # Troops that sleep while they work on this building (see Troop.wake).
        self.watchers: list[Troop] = []
        self.garrison: list[TroopStats] = []   # clan castle: defending troops still inside
        self.release_at = 0.0                  # earliest time the next one comes out (CC-2)
        self.sweeper = self.stats.push > 0.0   # an air sweeper: blows instead of shooting
        self.facing = 0.0                      # where it points, radians (0 = +x, pi/2 = +y)
        self.aimed = False                     # the layout said where it points
        self.hidden = self.stats.hidden        # a hidden tesla nothing has come near yet (DEF-12)
        self.guards: tuple | None = None       # hero hall: the heroes that defend it (None = the usual ones)
        self.is_wall = self.stats.category == "wall"
        self.quakes: tuple = ()                # earthquakes that reached it, in order (SPELL-8)
        self.jumped = 0                        # wall: jump spells over it right now (PATH-9)
        self.chill = 0.0                       # defense: a dark orb's slow ...
        self.chill_until = 0                   # ... until this tick
        # Inferno tower (DEF-16): a beam instead of shots. `ramp_at` is when
        # the single beam's heat started (-1: on its next hit); `beams` are a
        # multi-mode tower's targets (`target` is the first of them).
        self.beam = self.stats.ramp or self.stats.multi
        self.ramp_at = -1.0
        self.beams: tuple = ()
        # Eagle artillery (DEF-19): shells left in the burst and the spot they go to.
        self.eagle = self.stats.burst > 0
        self.shells = 0
        self.aim: tuple | None = None
        # Town hall 12: a town hall with a weapon (DEF-22, the Giga Tesla) is
        # not a defense until it wakes; an overgrowth spell tangles a building
        # until a tick (SPELL-14).
        self.weapon = self.stats.category == "town_hall" and (self.stats.multi or self.stats.artillery)
        self.awake = False
        self.grown_until = 0
        # Town hall 15: a spell tower (DEF-28) can cast again from tick
        # `ready_at`; attacking units have been in its range since tick
        # `dwell_from` (-1: none now). A rage tower's boost on a defense
        # (`raged_until`, `rage_boost`); an invisibility tower hides a building
        # until `cloaked_until`.
        self.tower = self.stats.tower
        self.ready_at = 0
        self.dwell_from = -1
        self.raged_until = 0
        self.rage_boost = 0.0
        self.cloaked_until = 0
        # Town hall 16: a multi-archer tower (DEF-31) keeps its targets in
        # `beams`, like a multi-mode inferno tower.
        self.archers = self.stats.archers
        # Town hall 17: the inferno artillery's volleys (DEF-33); half the arc
        # a firespitter turns in, radians (DEF-35, 0: all round); shots left
        # in a burst (DEF-34, DEF-35) are kept in `shells`.
        self.volley = self.stats.artillery
        self.arc = math.radians(self.stats.arc) / 2 if self.stats.arc else 0.0
        # Town hall 18: the stage a revenge tower is in (DEF-37: 0 = not yet
        # doing anything; -1: not a revenge tower); the guardian a town hall
        # or guardian shrine is the post of (DEF-36, its name; None: none).
        self.stage = 0 if self.stats.stage_at else -1
        self.guardian: str | None = None
        # Town hall 19: a spiky tower (DEF-40) and the tick it answers hits
        # from (-1: no attacker has come near yet); how many defending troops
        # come out at a time (DEF-39: a town hall's groups; 1 for a castle).
        self.spiky = self.stats.retaliate > 0.0
        self.spiky_from = -1
        self.release_group = 1
        # Its attack period is not a whole number of ticks (the X-Bow).
        per = self.stats.attack_speed / TICK
        self.carry = per > 0 and abs(per - round(per)) > 1e-6
        half = self.stats.size / 2
        self.cx = self.x + half
        self.cy = self.y + half
        self.x1 = self.x + self.stats.size
        self.y1 = self.y + self.stats.size
        # The solid core (U-6): troops walk through the rim around it, and
        # ground troops measure distance and range to it.
        inset = self.stats.core_inset
        self.kx0 = self.x + inset
        self.ky0 = self.y + inset
        self.kx1 = self.x1 - inset
        self.ky1 = self.y1 - inset
        self.kind, self.most = self._defense_kind()
        self.judged = self.stats

    def _defense_kind(self) -> tuple[int, float]:
        """(which of `_core.c`'s rules for quiet ticks fits this building,
        targets it takes at most or what wakes an eagle artillery), in the
        order `World._update_defense` tells them apart."""
        st = self.stats
        if self.spiky:
            return _SPIKY, 0
        if self.beam:
            return (_BEAMS, st.max_targets) if st.multi else (_BEAM, 1)
        if self.tower:
            if st.mode == "invisibility":
                return _HIDER, 0
            return (_TOWER if st.hits_ground and st.hits_air and not st.min_range else _OTHER), 0
        if self.sweeper:
            return (_SWEEPER if st.hits_air and not st.hits_ground else _OTHER), 1
        if self.eagle:
            return _EAGLE, st.activation
        if self.archers:
            return _ARCHERS, st.archers
        if self.volley:
            return _VOLLEY, 1
        return (_OTHER if self.arc else _PLAIN), 1

    @property
    def size(self) -> int:
        return self.stats.size

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy

    def tiles(self) -> list[tuple[int, int]]:
        s = self.size
        return [(self.x + i, self.y + j) for i in range(s) for j in range(s)]

    def dist_to(self, px: float, py: float) -> float:
        """Distance from a point to the nearest edge of this footprint."""
        dx = max(self.x - px, 0.0, px - self.x1)
        dy = max(self.y - py, 0.0, py - self.y1)
        return math.hypot(dx, dy)

    def core_dist(self, px: float, py: float) -> float:
        """Distance from a point to the solid core of this building."""
        dx = max(self.kx0 - px, 0.0, px - self.kx1)
        dy = max(self.ky0 - py, 0.0, py - self.ky1)
        return math.hypot(dx, dy)

    def nearest_point(self, px: float, py: float) -> tuple[float, float]:
        """The point of this footprint closest to (px, py)."""
        return min(max(px, self.x), self.x1), min(max(py, self.y), self.y1)


# What _core.c has to know about a kind of unit, by id() of its stats (which
# the entry keeps alive). `flags` are its numbers there.
_MOLDS: dict[int, object] = {}


def _mold(st: TroopStats):
    m = _MOLDS.get(id(st))
    if m is None:
        fights = not (st.boogers or st.rubble_summons or st.barrels)
        # Walks or flies to a building and hits it, with no rule of its own
        # in `World._update_troop` before that.
        goes = fights and not (st.spawns or st.heal or st.heal_chain or st.pet_rule == "heal_hero"
                               or (st.siege and (st.log_range or st.targets == "town_hall")))
        flags = sum(1 << k for k, on in enumerate((
            st.flying, goes, fights, st.pet, st.targets == "walls", st.burrows, st.triggers_traps, st.jumps,
            st.targets == "heroes", st.hits_air, st.hits_ground, st.hero or st.guardian, st.siege,
            st.hero)) if on)
        if len(_MOLDS) >= 1024:
            _MOLDS.clear()                  # units on the map keep theirs
        m = _MOLDS[id(st)] = core.Mold(st, flags, st.trap_housing, st.range, st.speed, st.hp)
    return m


@dataclass(eq=False, slots=True)
class Troop:
    id: int
    stats: TroopStats
    x: float
    y: float
    hp: float
    target: Building | None = None
    engaged: Building | None = None   # what it is winding up on or hitting
    search_at: float | None = 0.0     # when it will next look for a target (None = not waiting)
    last_search: float = -1e9
    blocking_wall: Building | None = None  # wall in our path we have to break first
    waypoint: tuple[float, float] | None = None   # where a walking ground troop is heading
    path: list[int] | None = None   # path cells still to walk (shared, never modified)
    path_i: int = 0
    deployed_at: float = 0.0
    terrain_seen: int = -1   # wall layout version a wall breaker last planned on
    ejected: bool = False    # thrown off the map by a spring trap
    # Timers are kept as tick numbers, so a troop that is only waiting (for
    # its next hit, or for the time to look for a target) costs nothing: the
    # world skips it until tick `wake`. Anything that changes what it should
    # do (its target or wall falls, a wall falls elsewhere) sets `wake` back.
    wake: int = 0              # first tick on which the world updates it again
    fire_tick: int = 0         # tick of its next hit on `engaged`, if nothing changes
    hit_tick: int = _LONG_AGO  # tick of its last hit
    arrive_tick: int = _LONG_AGO   # tick it came into range of `engaged`
    winding: bool = False      # between coming into range and the first hit (U-8)
    clock: list | None = None  # the world's [ticks played], shared
    died_at: int = 0           # ticks played when it died (its timers stop there)
    cooldowns: list | None = None   # countdown of its attack interval, per tick
    windups: list | None = None     # countdown of its wind-up, per tick
    speed_add: float = 0.0     # tiles per second a boost adds to its speed
    damage_mult: float = 1.0   # above 1 while enraged
    boost_until: int = 0       # tick the boost ends on
    # Unit against unit (TGT-5, TGT-8, CC-3): the enemy unit it is fighting
    # instead of a building, and whether that unit was in range last tick.
    foe: Troop | None = None
    foe_close: bool = False
    defender: bool = False     # fights for the base (a clan castle troop)
    home: Building | None = None   # a defender's clan castle, a defending hero's hero hall
    leash2: float = 0.0            # defender: goes for attackers this near its home (squared) ...
    sight2: float = 0.0            # ... and this near itself (squared)
    ability_used: bool = False     # hero
    summoned: bool = False         # came from a hero's ability, not from the army
    patient: Troop | None = None   # healer: the troop she is on
    healers: dict | None = None    # healer id -> tick of her last pulse on this troop (AIR-6)
    # Invisibility (the queen's ability): no defense or defending unit picks
    # it as a target before tick `cloak`; meanwhile each of its hits does
    # `cloak_bonus` more damage.
    cloak: int = 0
    cloak_bonus: float = 0.0
    # Poison (SPELL-7, defending units): seconds spent in poison, damage per
    # second now, the tick it wears off, and how much it slows the unit.
    poison_t: float = 0.0
    poison_max: float = 0.0
    poison_dps: float = 0.0
    poison_until: int = 0
    slow_attack: float = 0.0
    # Town hall 9: a haste boost (adds to a rage's), a freeze (the base's
    # units), a dark orb's slow (the base's units), a witch's next wave and
    # the skeletons she raised.
    haste_add: float = 0.0
    haste_until: int = 0
    frozen: int = 0
    chill: float = 0.0
    chill_until: int = 0
    summon_tick: int = -1
    raised: list | None = None
    # An attack period that is not a whole number of ticks (the dragon's
    # 1.25 s): the tick, with its fraction, the next hit is due on.
    due: float = -1.0
    # Town hall 10: a miner underground (no damage, no traps, no one targets
    # it), and the tick a clone vanishes on (0: not a clone).
    under: bool = False
    clone_until: int = 0
    # Town hall 11: frozen (an attacker, by a defending ice golem) until this
    # tick; no damage taken before tick `immune` (eternal tome); extra hit
    # points from a life gem, used up first, and the Warden that gave them.
    immune: int = 0
    shield: float = 0.0
    gem: Troop | None = None
    # Town hall 12: damage a yeti has taken and the yetimites he let out.
    taken: float = 0.0
    mites_out: int = 0
    # Town hall 13: extra hit points from apprentice wardens (used up after
    # the life gem's) and the most they were (HERO-6); a siege barracks'
    # units let out so far (MISC-7).
    ward: float = 0.0
    ward_max: float = 0.0
    spawned: int = 0
    # Town hall 14: an ice block (SPELL-16) cuts the damage it takes by
    # `block_cut` until tick `block_until` (it stands still meanwhile: `frozen`);
    # the tick a druid turns into a bear (MISC-13) and an electro titan's
    # next aura pulse (MISC-12); a pet's hero and what he was after when it
    # last looked, a hero's pet (MISC-11).
    block_until: int = 0
    block_cut: float = 0.0
    turn_at: int = 0
    aura_tick: int = 0
    owner: "Troop | None" = None
    aim: Building | None = None
    pet: "Troop | None" = None
    # Town hall 15: goes for defenses until this tick (angry spell, SPELL-18);
    # a phoenix that is still an egg (MISC-18).
    angry_until: int = 0
    egg: int = 0            # 1: an egg; 2: its hero is back for a while (MISC-18)
    # Town hall 16: a ruin witch's rubble (MISC-20), the tick she is done
    # clearing it (0: not clearing) and the knights she raised; a hero goes
    # for defenses until tick `washed_until` (an angry jelly, MISC-23); a
    # troop launcher's first barrel tick (-1: not started) and barrels thrown
    # (MISC-21) and a spirit fox's next hiding tick (MISC-22) use
    # `summon_tick` and `spawned`.
    rubble: Building | None = None
    vac_end: int = 0
    knights: int = 0
    washed_until: int = 0
    # Town hall 17: a meteormite's golem (what it joins back into), the
    # meteormite it pairs with and whether it is the one walking to it
    # (MISC-24); seconds in a fire pool (DEF-33); a heroic spell lets it walk
    # over walls until this tick (SPELL-20).
    golem: TroopStats | None = None
    partner: "Troop | None" = None
    rejoin: bool = False
    burn: float = 0.0
    heroic_until: int = 0
    mold: object = None      # its stats for _core.c (`_mold`)

    def __post_init__(self):
        if core is not None:
            self.mold = _mold(self.stats)

    def _ticks_played(self) -> int:
        if self.hp <= 0:
            return self.died_at
        return self.clock[0] if self.clock is not None else 0

    @property
    def cooldown(self) -> float:
        """Seconds until it can hit again; equals attack_speed on the tick of a hit."""
        table = self.cooldowns
        if table is None:
            return 0.0
        n = self._ticks_played() - 1 - self.hit_tick
        return table[n] if 0 <= n < len(table) else 0.0

    @property
    def windup(self) -> float:
        """Seconds until the first hit on what it just came into range of (U-8)."""
        table = self.windups
        if table is None or not self.winding or (self.engaged is None and self.foe is None):
            return 0.0
        n = self._ticks_played() - 1 - self.arrive_tick
        return table[n] if 0 <= n < len(table) else 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def flying(self) -> bool:
        return self.stats.flying

    @property
    def speed(self) -> float:
        """Tiles per second right now, boosts and slows included."""
        v = self.stats.speed + self.speed_add + self.haste_add
        return v * (1.0 - self.chill) if self.chill else v


@dataclass(eq=False, slots=True)
class Trap:
    """A hidden trap. Not a building: it has no hit points, blocks nothing,
    makes no red zone and does not count toward destruction."""
    id: int
    stats: BuildingStats
    x: int
    y: int
    state: str = ARMED
    timer: float = 0.0
    target: Troop | None = None
    triggered_at: float | None = None
    px: float = 0.0   # current position (an air bomb moves once triggered)
    py: float = 0.0
    air: bool = False   # skeleton trap: set to air mode
    left: int = 0       # skeleton trap: skeletons still to come out
    cx: float = field(init=False)
    cy: float = field(init=False)
    radius: float = field(init=False)     # its trigger radius

    def __post_init__(self):
        self.radius = self.stats.trigger_radius
        half = self.stats.size / 2     # a giant bomb is 2x2: (x, y) is its top-left tile
        self.cx = self.x + half
        self.cy = self.y + half
        self.px, self.py = self.cx, self.cy

    def sets_off(self, air: bool) -> bool:
        """Is this trap set off by units of that layer?"""
        if self.stats.spawned:
            return self.air == air       # a skeleton trap: the layer its mode names
        return self.stats.hits_air if air else self.stats.hits_ground

    @property
    def armed(self) -> bool:
        return self.state == ARMED

    @property
    def revealed(self) -> bool:
        """The attacker cannot see a trap until something sets it off (a
        giga bomb he can, TRAP-9)."""
        return self.state != ARMED or self.stats.visible

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy


@dataclass(eq=False)
class Builder:
    """The builder of an armed builder's hut (MISC-10): he repairs damaged
    buildings near his hut. Not a unit: nothing can hit him, and he does not
    count for anything."""
    hut: Building
    x: float
    y: float
    target: Building | None = None
    next_repair: float = 0.0  # tick (with its fraction) of his next repair hit on `target`
    busy: bool = False        # at `target` and repairing it


@dataclass(eq=False, slots=True)
class Projectile:
    """A shot in flight (DEF-4). `x, y` is where it is now, `target_x,
    target_y` where it is heading: the target's current position for a shot
    that follows its target, the spot the target stood on when a mortar or
    wizard tower fired."""
    id: int
    kind: str            # name of the building that fired it
    x: float
    y: float
    target_x: float
    target_y: float
    speed: float         # tiles per second
    damage: float        # fixed when the shot leaves (U-11)
    splash: float        # blast radius in tiles, 0 = single target
    homing: bool
    target: Troop | None   # the unit it was fired at
    air: bool            # that unit's layer: the blast only reaches this layer (DEF-5)
    source: Building | None = None
    fired_at: float = 0.0
    spent: bool = False
    # Eagle artillery shell (DEF-19): hits both layers, and `shock` damage out
    # to `shock_radius` around the spot.
    both: bool = False
    shock_radius: float = 0.0
    shock: float = 0.0
    # Scattershot rock (DEF-24): the target takes the hit, then a cone behind it.
    cone: bool = False
    # Ricochet cannon ball (DEF-30): after the hit it bounces on to one more
    # unit within `bounce_reach` tiles of the target for `bounce` damage.
    bounce: float = 0.0
    bounce_reach: float = 0.0
    # Inferno artillery fireball (DEF-33): leaves a fire pool where it lands.
    pool: bool = False


@dataclass
class SpellCast:
    """One spell the attacker dropped (kept for replays)."""
    name: str
    level: int
    x: float
    y: float
    time: float
    radius: float
    duration: float = 0.0    # seconds it keeps acting (0 = one strike)


@dataclass
class Placement:
    """One building or trap in a base layout. Layouts are plain data so they can be
    saved as JSON, generated randomly, or (eventually) imported from real bases."""
    name: str
    x: int
    y: int
    level: int = 1
    # Options only some buildings have. Saved layouts leave them out when unset.
    facing: int | None = None    # air sweeper: where it points, 0..7 in steps of 45 degrees
                                 # (0 = +x, 2 = +y); None = away from the middle of the base
    troops: list | None = None   # clan castle: the defending troops inside, in the order they
                                 # come out: names or [name, level] pairs.
                                 # hero hall: the heroes that defend it, the same way; None =
                                 # every hero the base's town hall has, at his highest level
                                 # there; [] = none (asleep or being upgraded)
    mode: str | None = None      # skeleton trap: "ground" (None means the same) or "air";
                                 # x-bow: "ground" (None means the same) or "ground_and_air";
                                 # inferno tower: "single" (None means the same) or "multi"


@dataclass
class AttackResult:
    destruction: float
    stars: int
    town_hall_destroyed: bool
    time_used: float
    troops_deployed: int
    troops_lost: int


def _twin(o):
    """A copy of a building or trap that shares its values."""
    new = object.__new__(type(o))
    for name in _SLOTS[type(o)]:
        if hasattr(o, name):
            setattr(new, name, getattr(o, name))
    return new


_SLOTS = {cls: tuple(name for c in cls.__mro__ for name in getattr(c, "__slots__", ()))
          for cls in (Building, Trap)}

if core is not None:
    core.bind(Troop, Building, Trap, Projectile, ARMED, TICK, _EPS, RING, _SUB, _PAD, _CS, _TS)
    _twin = core.twin


_BUILDING_ID = operator.attrgetter("id")

# How many layouts keep a blueprint (0 = build every world the slow way).
BLUEPRINTS = 16
_BLUEPRINT_CACHE: dict = {}      # layout key -> None (seen once) or its _Blueprint
_PLACEMENT_KEY = operator.attrgetter("name", "x", "y", "level", "facing", "troops", "mode")


def _layout_key(layout) -> tuple | None:
    """What a layout says, as a dictionary key (None: build it the slow way)."""
    try:
        key = tuple(map(_PLACEMENT_KEY, layout))
        hash(key)
    except TypeError:
        # A clan castle's troops are a list: spell them out.
        key = tuple((p.name, p.x, p.y, p.level, p.facing, repr(p.troops), p.mode) for p in layout)
    except AttributeError:
        return None                     # not Placements
    return key


class _Blueprint:
    """The part of a new World that depends on the layout alone, kept so the
    next World on the same layout copies it instead of working it out again
    (placing 150 buildings one by one is most of the cost of a World). Taken
    from a World right after its setup. Everything in it is either copied for
    each new World or never written to after the setup."""

    def __init__(self, w: "World"):
        self.mechanics = w.mechanics
        self.occupant = w.occupant.copy()
        self.terrain = w.terrain.copy()
        self.no_deploy = w.no_deploy.copy()
        self.buildings = []
        for b in w.buildings:
            model = _twin(b)
            model.watchers = []
            model.garrison = list(b.garrison)
            if hasattr(model, "pools"):
                del model.pools                   # a defense's pools belong to its World
            self.buildings.append(model)
        self.traps = []
        for t in w.traps:
            self.traps.append(_twin(t))
        self.banners = list(w.banners)      # never written to after the setup
        self.occ = w._occ
        self.cell_occ = w._cell_occ
        self.terr = w._terr[:]
        self.blank = w._blank[:]
        self.ground_traps = self._cells(w._ground_trap_grid)
        self.air_traps = self._cells(w._air_trap_grid)

    @staticmethod
    def _cells(grid: list | None) -> list | None:
        if grid is None:
            return None
        return [(i, tuple(t.id for t in cell)) for i, cell in enumerate(grid) if cell is not None]


class World:
    def __init__(
        self,
        layout: list[Placement],
        army: dict[str, int],
        troop_levels: dict[str, int] | None = None,
        seed: int | None = None,
        mechanics: Mechanics | None = None,
        attacker_th: int | None = None,
        hero_modes: dict[str, str] | None = None,
        castle_troops: list | None = None,
        pets: dict[str, str] | None = None,
    ):
        """`attacker_th` is the attacker's own town hall level; it decides how
        strong a hero is (weaker at town halls 4 and 5). Left out, the attacker
        is taken to be of the same town hall as the base. `hero_modes` sets a
        hero's mode on attack: {"grand_warden": "air"} makes the Warden fly
        (left out: ground). `castle_troops` are the attacker's own clan
        castle troops (names or [name, level] pairs; a missing level is
        `troop_levels`' or, failing that, the highest at the attacker's town
        hall): the first siege machine dropped carries them (CC-6), and
        without one in the army `deploy("clan_castle", x, y)` puts them all
        down at once. `pets` pairs heroes with pets (MISC-11):
        {"barbarian_king": "mighty_yak"}; a pet comes down with its hero, at
        the level `troop_levels` gives (else the highest at the attacker's
        town hall). Left out, each hero of the army takes the pet
        `stats.default_pets` gives him in his mode (none below town hall
        14); {} brings none."""
        self.rng = np.random.default_rng(seed)
        # Random choices the rules call for (wall cost noise, pauses). Separate
        # from `rng` so they do not depend on how many troops were deployed.
        self._rnd = random.Random(seed)
        self.mechanics = m = mechanics or stats.mechanics()
        self._wall_refresh = m.wall_cost_refresh
        self._search_interval = m.search_interval
        self._forget_time = m.forget_target_time
        self._air_bonus = m.air_troop_range_bonus
        self._list_size = m.target_list_size
        self._wall_path_penalty = m.wall_path_penalty
        self._unit_bonus = m.defense_range_bonus   # U-7: the same half tile, unit against unit
        self.time = 0.0
        self._tick = 0          # steps played; `time` is _TIMES[_tick]
        self._clock = [0]       # the same, shared with the troops (see Troop.cooldown)
        self._timers: dict = {}  # countdown tables by (kind, start value)
        self._clear_cache: dict = {}   # straight-line checks, until the map changes
        # Set this to a list and every building that loses hit points is
        # appended to it (the environment redraws only those).
        self.damaged: list[Building] | None = None
        self._box_cache: dict = {}     # core boxes of the target pools, until one shrinks
        self.buildings: list[Building] = []
        self.banners: list[Building] = []   # hero banners: posts of the defending heroes, never hit
        self.traps: list[Trap] = []
        self.troops: list[Troop] = []
        self.spells_cast: list[SpellCast] = []
        self.projectiles: list[Projectile] = []   # shots in flight
        self._shots_fired = 0
        # The base's own units (clan castle troops once they are out), every
        # one that ever came out, like `troops` for the attacker.
        self.defenders: list[Troop] = []
        self._out: list[Troop] = []        # the live ones
        self._out_dirty = False
        self._heroes: dict[str, Troop] = {}        # the attacker's heroes on the field
        self.abilities_used: list[tuple[str, float]] = []   # (hero, time), for replays
        self._boosted: list[Troop] = []            # units with a running boost
        self._spells: list[list] = []              # lasting spells: [stats, x, y, next tick, pulses left]
        self._heal_areas: tuple = (-1, {})         # healers' map of damaged troops, per tick
        self.gusts: list[tuple[float, int, float]] = []   # (time, air sweeper id, direction), for replays
        self._summons: list[tuple] = []            # summoned troops waiting to appear
        self._splits: list[tuple] = []             # units a dying golem breaks into, waiting to appear
        self._blasts: list[tuple] = []             # (tick, x, y, radius^2, damage, air, slow, slow seconds, poison): a death blast
        self._poisoned: list[Troop] = []           # defending units poison is working on
        self._quakes = 0                           # earthquakes cast so far
        self._quaking = 0                          # earthquakes still shaking
        self._later: list[tuple] = []              # (tick, x, y, stats): skeleton spell skeletons to come
        self._jumps: list[tuple] = []              # (end tick, walls): jump spells in force
        self._hasted: list[Troop] = []             # units with a running haste boost
        self._chilled: list = []                   # units and defenses a dark orb slowed
        self._orbs: list[list] = []                # dark orbs in flight: [x, y, dx, dy, left, ability, hit]
        self._witches: list[Troop] = []            # units that raise skeletons (both sides)
        self._clones: list[tuple] = []             # (tick it vanishes, unit): clone spell copies
        self._clone_room: dict[int, int] = {}      # clone spell cast -> housing space it may still copy
        self._clone_casts = 0
        self.hero_modes = dict(hero_modes or {})
        for name, mode in self.hero_modes.items():
            if mode not in stats.hero_modes(name):
                raise ValueError(f"{name} has no mode {mode!r} (modes: {stats.hero_modes(name)})")
        # Town hall 11.
        self._deployed_weight = 0                  # what the eagle artillery counts (DEF-19)
        self._wardens: list[tuple] = []            # (Grand Warden, his ability) on the field (HERO-4)
        self._gemmed: list[Troop] = []             # units with life gem hit points
        self._tomes: list[tuple] = []              # (end tick, warden, linger ticks): eternal tomes running
        self._tornadoes = 0
        # For observers (the recorder): every electro dragon hit, as (tick,
        # dragon id, ids of the buildings its bolt went through, in order),
        # and every bolt a dying electro dragon let loose, as (tick, dragon
        # id, x, y) where it landed. `tick` is the step it happened in (the
        # value of `time` before that step, in ticks).
        self.chain_hits: list[tuple[int, int, list[int]]] = []
        self.death_bolts: list[tuple[int, int, float, float]] = []
        # Town hall 12.
        self._cargo: list[tuple] = []              # (x, y, [stats]): units coming out of something, at the end of the tick
        self._carrier: Troop | None = None         # the siege machine with the clan castle troops inside
        # For observers: every siege machine that broke apart (reached its
        # goal, was opened by `release_castle`, or a siege barracks whose time
        # ran out) rather than being destroyed, as (tick, troop id), in order.
        self.siege_breaks: list[tuple[int, int]] = []
        self._grown: list[Building] = []           # buildings an overgrowth spell tangled
        self.overgrowths = 0                       # times buildings were tangled or let go (for observers)
        # Town hall 13.
        self._spawners: list[Troop] = []           # siege barracks still letting troops out (MISC-7)
        self._apprentices: list[Troop] = []        # apprentice wardens on the field (HERO-6)
        self._warded: list[Troop] = []             # units with apprentice aura hit points
        self._recalled: dict[str, list] = {}       # recall spell (SPELL-15): name -> [(hp, ability used)] waiting
        # For observers: every seeking shield throw as (tick, champion id,
        # [("building" | "unit", id), ...] in the order it hit them), every
        # log as (tick, launcher id, ids of the buildings it hit) and every
        # recall as (tick, ids of the units it took back).
        self.shield_hits: list[tuple] = []
        self.logs: list[tuple] = []
        self.recalls: list[tuple] = []
        # Town hall 14. For observers: every repair hit of a builder as (tick,
        # hut id, building id, hit points given back). Poison clouds the Giga
        # Inferno's blast left (DEF-26): [end tick, x, y, radius^2, max dps,
        # slow, next pulse tick]; attacking units their poison works on.
        self.repairs: list[tuple] = []
        self._clouds: list[list] = []
        self._toxic: list[Troop] = []
        self._titans: list[Troop] = []             # electro titans on the field (MISC-12)
        self._flingers: list[Troop] = []           # flame flingers on the field (MISC-14)
        self._shells: list[list] = []              # flame flinger shots to land: [tick, x, y, damage, flinger stats]
        self._burn: dict[int, float] = {}          # building id -> damage per second from the fires in `_burn_of`
        self._burn_of: list[list] = []
        self._fires: list[list] = []               # fires burning: [end tick, x, y, radius, dps, buildings in reach]
        self._pets_out: dict[str, Troop] = {}      # hero name -> his pet on the field
        # Town hall 15. Rage spell towers in force: [end tick, x, y, r^2, boost]
        # (DEF-28); buildings an invisibility tower hid; invisibility towers a
        # hit set off this tick; heroes that heal themselves (HERO-8); heroes a
        # phoenix brought back, until they fall for good: (tick, hero) (MISC-18).
        self._rages: list[list] = []
        self._cloaked: list[Building] = []
        self._alarms: list[Building] = []
        self._menders: list[tuple] = []
        self._doomed: list[tuple] = []
        # For observers: every spell tower cast as (tick, tower id, mode, x, y),
        # every revive as (tick, hero name, how: "spell" or "phoenix"), every
        # flame blower as (tick, hero id, angle), and a count of the times an
        # invisibility tower hid or showed buildings.
        self.tower_casts: list[tuple] = []
        self.revives: list[tuple] = []
        self.breaths: list[tuple] = []
        self.cloakings = 0
        self.stuns: list[tuple] = []     # (tick, unit id, ids of the defenses it stunned) (MISC-17/18)
        # For observers: every flame flinger shot as (tick, flinger id, x, y)
        # where it landed, and every druid that turned into a bear as (tick,
        # druid id, bear id).
        self.flings: list[tuple] = []
        self.transforms: list[tuple] = []
        # Every druid heal (MISC-13): (tick, druid id, ids of the units it
        # healed, in the order of the chain).
        self.heal_chains: list[tuple] = []
        # Town hall 16. For observers: every ricochet (DEF-30) as (tick,
        # cannon id, id of the unit hit, id of the unit the ball bounced to).
        self.ricochets: list[tuple] = []
        # Ruin witches (MISC-20): the buildings destroyed so far (rubble), in
        # order; rubble cleared or being walked to (building id -> witch);
        # knights to come out: (tick, x, y, stats, witch id). For observers:
        # every knight as (tick, witch id, knight id), every barrel a troop
        # launcher threw as (tick, launcher id, x, y) (MISC-21), every time a
        # spirit fox hid as (tick, fox id, hero id or -1) (MISC-22).
        self._rubble: list[Building] = []
        self._rubble_taken: dict[int, Troop] = {}
        self._knights_due: list[tuple] = []
        self.knights: list[tuple] = []
        # Every barrel a troop launcher (MISC-21) or a sky wagon (MISC-25)
        # threw: (tick, siege machine id, x, y, siege machine name); the
        # name, last, tells which kind threw it.
        self.barrels: list[tuple] = []
        # Town hall 17. Fire pools (DEF-33): [end tick, x, y, radius^2, max
        # dps, seconds to full heat]; golems coming apart or together at the
        # end of the tick (MISC-24): ("split", golem, x, y, hit points) or
        # ("join", walker, partner); sneezies that sneeze at the end of the
        # tick (MISC-26); units a heroic spell lets walk over walls
        # (SPELL-20). For observers: every meteor golem throw as (tick, golem
        # id, x, y) (sky wagon barrels go in `barrels`) and every giga bomb
        # as (tick, trap id, ids of the units it knocked back) (TRAP-9).
        self._pools: list[list] = []
        self._meteors: list[tuple] = []
        self._sneezes: list[Troop] = []
        self._heroic: list[Troop] = []
        self.hurls: list[tuple] = []
        self.knockbacks: list[tuple] = []
        self.fox_cloaks: list[tuple] = []
        self._launchers: list[Troop] = []
        self._foxes: list[Troop] = []
        self._totems: list[Troop] = []        # totems standing (SPELL-19): not in the unit pools
        # Town hall 18. Guardians on the field (DEF-36), revenge towers
        # (DEF-37). For observers: every log a logger threw as (tick,
        # guardian id, ids of the units it hit) and every super wizard tower
        # bolt as (tick, tower id, ids of the units it hit, its target first)
        # (DEF-38); revenge tower bounces go in `ricochets`.
        self._guardians: list[Troop] = []
        self._revenge: list[Building] = []
        self.guardian_logs: list[tuple] = []
        self.zaps: list[tuple] = []
        # Town hall 19. The attacking unit whose own attack is landing now
        # (DEF-40: a spiky tower answers it); for observers, every spike as
        # (tick, tower id, unit id, damage).
        self._hitter: Troop | None = None
        self._spiked: list[Building] = []
        self.spikes: list[tuple] = []
        self.army_left: dict[str, int] = dict(army)
        self.army_total: dict[str, int] = dict(army)
        self.troop_levels = troop_levels or {}
        self._units_left = sum(self.army_left.values())
        # MAP-13: a battle goes on while the attacker can still do damage: a
        # live troop that deals damage, or something left to deploy (a troop or
        # a damaging spell). Healers on the map and healing spells do not count.
        self._hand = sum(n for name, n in army.items() if self._keeps_going(name))
        self._fighters = 0      # live troops that do damage

        # Everything below that depends on the layout alone is worked out once
        # per layout and copied for the next world built on it (`_Blueprint`).
        n = _CS * _CS
        key = _layout_key(layout) if BLUEPRINTS > 0 else None
        blueprint = _BLUEPRINT_CACHE.get(key) if key is not None else None
        if isinstance(blueprint, _Blueprint) and blueprint.mechanics is m:
            self._restore(blueprint)
            fresh = False
        else:
            fresh = True
            # Per-tile grids.
            self.occupant = np.full((MAP_SIZE, MAP_SIZE), -1, dtype=np.int32)
            self.terrain = np.full((MAP_SIZE, MAP_SIZE), pathing.FREE, dtype=np.int8)
            # How many live buildings forbid deploying on each tile (the red zone).
            self.no_deploy = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.int32)

            for p in layout:
                if not stats.building(p.name, p.level).is_trap:
                    self._add_building(p)
            for p in layout:
                if stats.building(p.name, p.level).is_trap:
                    self._add_trap(p)
            # A sweeper whose layout does not say where it points: away from the
            # middle of the base, to the nearest of the eight directions.
            # A firespitter (DEF-35) the same way, to the nearest of four.
            sweepers = [b for b in self.buildings if (b.sweeper or b.arc) and not b.aimed]
            if sweepers:
                solid = [b for b in self.buildings if not b.is_wall]
                mx = sum(b.cx for b in solid) / len(solid)
                my = sum(b.cy for b in solid) / len(solid)
                for b in sweepers:
                    step = math.pi / 2 if b.arc else math.pi / 4
                    k = round(math.atan2(b.cy - my, b.cx - mx) / step) % round(2 * math.pi / step)
                    b.facing = k * step

            # Flat padded mirror of the occupant grid for the hot loops.
            occ = np.full((MAP_SIZE + 2, MAP_SIZE + 2), -1, dtype=np.int32)
            occ[1:-1, 1:-1] = self.occupant
            self._occ: list[int] = occ.ravel().tolist()
            # The path grid (see pathing.py): what is in each cell, which
            # building, and the blank distance list of a new field.
            self._terr: list[int] = _TERR0[:]
            self._cell_occ: list[int] = [-1] * n
            self._blank: list[float] = _BLANK0[:]
            for b in self.buildings:
                b.cells = self._solid_cells(b)
                kind = pathing.WALL if b.is_wall else pathing.BLOCKED
                for i in b.cells:
                    self._cell_occ[i] = b.id
                    self._terr[i] = kind
                    if kind == pathing.BLOCKED:
                        self._blank[i] = pathing.NO_ENTRY
        if attacker_th is None:
            attacker_th = next((b.stats.level for b in self.buildings
                                if b.stats.category == "town_hall"), None)
        self.attacker_th = attacker_th
        self._castles = [b for b in self.buildings if b.garrison]   # with troops still inside
        # MISC-11: the pet each hero brings.
        if pets is None:
            pets = stats.default_pets(attacker_th or 0, [n for n, k in army.items() if k > 0],
                                      self.hero_modes)
        for hero, pet in pets.items():
            if not stats.is_hero(hero):
                raise ValueError(f"{hero!r} is not a hero")
            if not stats.is_pet(pet):
                raise ValueError(f"{pet!r} is not a pet (pets: {stats.pet_names()})")
        if len(set(pets.values())) < len(pets):
            raise ValueError("a pet can go with one hero only")
        self.pets: dict[str, str] = dict(pets)

        # Wall costs, one list per multiplier in use (PATH-2: wall breakers pay
        # half). `_cost_class` maps a troop name to the index of its list.
        # A unit that jumps walls (PATH-10) pays nothing for them and has a
        # class of its own, because its plans never stop at a wall.
        self.castle_troops = self._read_castle_troops(castle_troops or [])
        self._castle_left = list(self.castle_troops)
        if self._castle_left and not any(n > 0 and stats.is_siege(k) for k, n in army.items()):
            self._hand += 1                 # one drop puts them all down (MAP-13)
        walkers = list(army) + [st.name for st in self.castle_troops] + list(self.pets.values())
        walkers += [t for k in list(walkers) if not stats.is_spell(k)
                    if (t := stats.troop(k).transforms_into)]          # a druid's bear
        if any(stats.troop(k).mites for k in walkers if not stats.is_spell(k)):
            walkers.append("yetimite")      # comes out of a yeti, jumps walls
        walkers += [u for k in list(walkers) if not stats.is_spell(k)
                    for u, _ in stats.troop(k).spawns if u not in walkers]     # a furnace's firemites
        classes = [(1.0, False)]
        self._cost_class: dict[str, int] = {}
        for name in walkers:
            if not stats.is_spell(name):
                unit = stats.troop(name, self.troop_levels.get(name, 1))
                cls = (0.0, True) if unit.jumps or self.hero_modes.get(name) == "air" \
                    else (unit.wall_cost_mult, False)
                if cls not in classes:
                    classes.append(cls)
                self._cost_class[name] = classes.index(cls)
        # SPELL-20: a unit under a heroic spell plans like a unit that jumps walls.
        self._jump_class = 0
        if any(n > 0 and stats.is_spell(k) and stats.spell(k).effect == "heroic" for k, n in army.items()):
            if (0.0, True) not in classes:
                classes.append((0.0, True))
            self._jump_class = classes.index((0.0, True))
        self._wall_mults = mults = [mult for mult, _ in classes]
        # The path grid as a jumper sees it: walls are open ground.
        self._jterr: list[int] | None = None
        if any(jumps for _, jumps in classes):
            self._jterr = [pathing.FREE if v == pathing.WALL else v for v in self._terr]
        self._extras: list[list[float]] = [[0.0] * n for _ in mults]
        self._extra = self._extras[0]
        self._selected: list[Building] = []   # wall pieces with a running selection
        # The random part of a wall piece's cost is drawn per battle, in the
        # order the pieces were built.
        uniform, noise = self._rnd.uniform, m.wall_cost_random
        for b in self.buildings:
            if b.is_wall:
                b.cost_noise = uniform(0.0, noise)
                self._set_wall_cost(b)

        # Live units, kept as lists so nothing has to skip the dead.
        self._live: list[Troop] = []      # deploy order
        self._ground: list[Troop] = []
        self._air: list[Troop] = []
        self._alive = 0
        self._dirty = False
        # What troops can go for: everything but walls and what is still hidden.
        self._hidden = [b for b in self.buildings if b.hidden]
        self.reveals = 0        # how many hidden buildings have shown themselves
        self._reveal_ticks = max(1, int(round(m.reveal_interval / TICK)))
        self._scored = [b for b in self.buildings if not b.is_wall and not b.hidden]
        self._walls = [b for b in self.buildings if b.is_wall]   # standing wall pieces
        self._defenses = [b for b in self._scored if b.stats.is_defense]
        self._resources = [b for b in self._scored if b.stats.resource_target]
        self._air_defenses = [b for b in self._defenses if b.stats.name == "air_defense"]
        self._eagles = [b for b in self._defenses if b.eagle]
        self._invis_towers = [b for b in self._defenses if b.tower and b.stats.mode == "invisibility"]
        # Town hall 14: the builders of armed builder's huts (MISC-10).
        self.builders: list[Builder] = [Builder(b, b.cx, b.cy) for b in self._defenses if b.stats.repair > 0.0]
        # DEF-22: the town hall with a weapon; it joins the defenses when it wakes.
        self._hall = next((b for b in self.buildings if b.stats.category == "town_hall"), None)
        self._tesla = self._hall if self._hall is not None and self._hall.weapon else None
        for b in self._defenses + self._hidden + ([self._tesla] if self._tesla else []):
            b.pools = ((self._ground,) if b.stats.hits_ground else ()) + \
                      ((self._air,) if b.stats.hits_air else ())
            # DEF-1: reach, center to center, squared.
            b.reach2 = (b.stats.range + m.defense_range_bonus) ** 2
            b.min_reach2 = b.stats.min_range ** 2
        if self._tesla is not None and self._tesla.volley:
            # DEF-33: the inferno artillery is a defense from the start.
            self._tesla.awake = True
            if not self._tesla.hidden:
                self._defenses.append(self._tesla)
                self._defenses.sort(key=_BUILDING_ID)

        # Tile -> armed traps whose trigger circle touches that tile.
        if fresh:
            self._ground_trap_grid = self._build_trap_grid(False)
            self._air_trap_grid = self._build_trap_grid(True)
        else:
            self._ground_trap_grid = self._trap_grid(blueprint.ground_traps)
            self._air_trap_grid = self._trap_grid(blueprint.air_traps)
        self._active_traps: list[Trap] = []

        self.total_scored = len(self._scored) + len(self._hidden)   # DEF-12: hidden ones count too
        self.destroyed_scored = 0
        self.town_hall_destroyed = False
        self.troops_lost = 0

        # Path fields by target building id and wall cost class, and the log
        # of map changes they have to catch up with (see pathing.catch_up).
        self._fields: dict[int, pathing.Field] = {}
        self._path_log: list[tuple[int, list[int]]] = []
        self._terrain_version = 0   # counts destroyed walls
        # What _core.c needs to play the quiet ticks (`step`; None: no _core.c).
        self._kit = None
        if core is not None:
            self._kit = core.Kit(self._ground, self._air, self._terr, self._jterr, self._ground_trap_grid,
                                 self._air_trap_grid, self._unit_bonus, self._air_bonus, self._forget_time,
                                 self._search_interval)
        # HERO-3: the heroes that defend stand at their hero hall from the start.
        base_th = next((b.stats.level for b in self._scored if b.stats.category == "town_hall"), 0)
        for b in self._scored:
            if b.stats.name == "hero_hall" and (b.guards or (b.guards is None and base_th)):
                self._post_guards(b, base_th)
        for b in self._scored:
            if b.guardian is not None:
                self._post_guardian(b, base_th)
        self._revenge = [b for b in self._defenses if b.stage == 0]
        if fresh and key is not None:
            # Seen once: remember the layout. Seen twice: keep its blueprint.
            if key in _BLUEPRINT_CACHE:
                _BLUEPRINT_CACHE[key] = _Blueprint(self)
            else:
                while len(_BLUEPRINT_CACHE) >= BLUEPRINTS:
                    del _BLUEPRINT_CACHE[next(iter(_BLUEPRINT_CACHE))]
                _BLUEPRINT_CACHE[key] = None

    def _post_guards(self, hall: Building, th: int) -> None:
        guards = hall.guards
        if guards is None:
            # One hero per slot of the hero hall (wiki Hero_Hall: one Hero
            # Banner per slot).
            guards = tuple((name, None) for name in stats.default_guards(th))
        # Each defending hero stands at a hero banner of his own, in layout
        # order; one without a banner stands at the hero hall.
        posts = self.banners
        for k, (name, level) in enumerate(guards):
            post = posts[k] if k < len(posts) else hall
            if level is None:
                level = max(1, stats.troop_level_at_th(name, th))
            # A defending hero carries no equipment (wiki Archer_Queen,
            # revision 626966).
            st = stats.troop(name, int(level))
            d = Troop(id=len(self.defenders), stats=st, x=post.cx, y=post.cy, hp=st.hp,
                      deployed_at=0.0, search_at=0.0, clock=self._clock, defender=True, home=post,
                      leash2=st.search_radius ** 2, sight2=_INF)
            d.cooldowns, d.windups = self._countdowns(st)
            self.defenders.append(d)
            self._out.append(d)

    def _post_guardian(self, post: Building, th: int) -> None:
        """DEF-36: the guardian stands at its post from the start, at its
        highest level at the base's town hall."""
        name = post.guardian
        level = max(1, stats.guardian_level_at_th(name, th))
        st = stats.troop(name, level)
        r = st.patrol_radius
        d = Troop(id=len(self.defenders), stats=st, x=post.cx, y=post.cy, hp=st.hp, deployed_at=0.0,
                  search_at=0.0, clock=self._clock, defender=True, home=post, leash2=r * r, sight2=_INF)
        d.cooldowns, d.windups = self._countdowns(st)
        self.defenders.append(d)
        self._out.append(d)
        self._guardians.append(d)

    def _restore(self, bp: _Blueprint) -> None:
        """Set up the map from a blueprint: the same state the slow way
        through the layout leaves, on fresh objects."""
        self.occupant = bp.occupant.copy()
        self.terrain = bp.terrain.copy()
        self.no_deploy = bp.no_deploy.copy()
        buildings = self.buildings
        for model in bp.buildings:
            b = _twin(model)
            b.watchers = []
            b.garrison = list(model.garrison)
            buildings.append(b)
        traps = self.traps
        for model in bp.traps:
            traps.append(_twin(model))
        self.banners = list(bp.banners)
        self._occ = bp.occ              # never written after the setup: shared
        self._cell_occ = bp.cell_occ    # the same
        self._terr = bp.terr[:]
        self._blank = bp.blank[:]

    def _trap_grid(self, cells: list | None) -> list | None:
        """A trap grid (see _build_trap_grid) from a blueprint's (tile, trap ids)."""
        if cells is None:
            return None
        grid: list = [None] * (_TS * _TS)
        traps = self.traps
        for i, ids in cells:
            grid[i] = [traps[k] for k in ids]
        return grid

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _keeps_going(name: str) -> bool:
        """Does one of these in the hand keep the battle going (MAP-13)?
        Troops and damaging spells do (lightning, poison, earthquake)."""
        if not stats.is_spell(name):
            return True
        sp = stats.spell(name)
        return sp.damage > 0 or sp.effect in ("poison", "quake", "skeletons")

    def _add_banner(self, p: Placement, st: BuildingStats) -> None:
        """A hero banner: a post for a defending hero and a red zone; nothing
        targets it, it blocks nothing and does not count."""
        s = st.size
        if p.x < 0 or p.y < 0 or p.x + s > MAP_SIZE or p.y + s > MAP_SIZE:
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) is off the map")
        if (self.occupant[p.x:p.x + s, p.y:p.y + s] != -1).any():
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps a building")
        if self._on_banner(p.x, p.y, s):
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps another hero banner")
        b = Building(id=-1 - len(self.banners), stats=st, x=p.x, y=p.y, hp=1.0)
        self.banners.append(b)
        self._red_zone(b, +1)

    @property
    def deployed_weight(self) -> int:
        """What the eagle artillery counts toward waking up (DEF-19): housing
        space deployed, a spell's 5 times, a hero 25. Read-only."""
        return self._deployed_weight

    def _on_banner(self, x: int, y: int, s: int) -> bool:
        """Does an s x s footprint at (x, y) cover a tile of a hero banner?
        Banners take tiles like any building, though they are kept out of
        the occupant grid (nothing walks into or targets them)."""
        return any(b.x < x + s and x < b.x + b.stats.size and b.y < y + s and y < b.y + b.stats.size
                   for b in self.banners)

    def _add_building(self, p: Placement) -> None:
        st = stats.building(p.name, p.level)
        if st.category == "banner":
            self._add_banner(p, st)
            return
        mode = getattr(p, "mode", None)
        guard = None
        hall_pick = None
        if st.guardians:
            # DEF-36: the post of a guardian; its mode names which one.
            guard = mode or st.guardians[0]
            if guard not in st.guardians:
                raise ValueError(f"a level {st.level} {p.name}'s guardian is one of {list(st.guardians)}, "
                                 f"not {guard!r}")
            mode = None
        elif st.hall_troops:
            # DEF-39: a town hall's defending troops; its mode names which.
            hall_pick = self._hall_troops(st, mode)
            mode = None
        if st.stage_at and mode is not None:
            raise ValueError(f"a {p.name} takes no mode: its stage follows the buildings destroyed (DEF-37)")
        if st.modes or mode is not None:
            st = stats.building(p.name, p.level, mode)   # DEF-15: an X-Bow's mode
        s = st.size
        if p.x < 0 or p.y < 0 or p.x + s > MAP_SIZE or p.y + s > MAP_SIZE:
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) is off the map")
        if (self.occupant[p.x:p.x + s, p.y:p.y + s] != -1).any() or self._on_banner(p.x, p.y, s):
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps another building")
        b = Building(id=len(self.buildings), stats=st, x=p.x, y=p.y, hp=st.hp)
        b.guardian = guard
        if hall_pick is not None:
            b.garrison, b.release_group = hall_pick
        self.buildings.append(b)
        self.occupant[p.x:p.x + s, p.y:p.y + s] = b.id
        self.terrain[p.x:p.x + s, p.y:p.y + s] = pathing.WALL if st.is_wall else pathing.BLOCKED
        if not st.hidden or self.mechanics.hidden_red_zone:
            self._red_zone(b, +1)       # MAP-6: a hidden tesla makes no zone
        troops = getattr(p, "troops", None)
        if st.name == "hero_hall":
            if troops is not None:
                b.guards = tuple((item, None) if isinstance(item, str) else
                                 (item["name"], item.get("level")) if isinstance(item, dict) else
                                 (item[0], item[1]) for item in troops)
                for name, _ in b.guards:
                    if not stats.is_hero(name):
                        raise ValueError(f"{name!r} is not a hero")
                if len(b.guards) > max(st.slots, 1):
                    raise ValueError(f"a level {st.level} hero hall has {st.slots} hero slot(s), "
                                     f"not {len(b.guards)}")
        elif troops:
            b.garrison = self._read_garrison(st, troops)
        if (b.sweeper or b.arc) and getattr(p, "facing", None) is not None:
            k = int(p.facing) % 8
            if b.arc:
                k -= k % 2                  # DEF-35: a firespitter turns in steps of 90 degrees
            b.facing = k * (math.pi / 4)
            b.aimed = True

    @staticmethod
    def _hall_troops(st: BuildingStats, mode) -> tuple[list[TroopStats], int]:
        """DEF-39: the troops a town hall holds (the option its mode names,
        else the default) at their highest level at that town hall, and how
        many come out at a time."""
        pick = mode or st.hall_default
        options = {name: (n, group, need) for name, n, group, need in st.hall_troops}
        if pick not in options:
            raise ValueError(f"a level {st.level} town hall holds one of {list(options)}, not {pick!r}")
        n, group, need = options[pick]
        level = stats.troop_level_at_th(pick, st.level)
        if level < need:
            raise ValueError(f"town hall troops {pick!r} need level {need}, the town hall allows {level}")
        unit = stats.troop(pick, level)
        return [unit] * n, group

    @staticmethod
    def _read_garrison(st: BuildingStats, items) -> list[TroopStats]:
        """The defending troops of a clan castle, from a layout's `troops`."""
        if st.name != "clan_castle":
            raise ValueError(f"a {st.name} cannot hold defending troops")
        out = []
        for item in items:
            if isinstance(item, str):
                name, level = item, 1
            elif isinstance(item, dict):
                name, level = item["name"], item.get("level", 1)
            else:
                name, level = item
            # Only troops a barracks trains (super troops too): not heroes, pets,
            # siege machines (they have the castle's own slot) or anything
            # that only comes out of another unit (a bear, a firemite, ...).
            if name not in stats.troop_names() or stats.is_hero(name) or stats.is_siege(name):
                raise ValueError(f"{name!r} is not a troop a clan castle can hold")
            unit = stats.troop(name, int(level))
            if unit.pet or unit.summoned_only:
                raise ValueError(f"{name!r} is not a troop a clan castle can hold")
            if unit.suicide or unit.dps <= 0:
                raise ValueError(f"{name} is not modeled as a defending troop")
            out.append(unit)
        need = sum(unit.housing for unit in out)
        if need > st.capacity:
            raise ValueError(f"clan castle level {st.level} holds {st.capacity} housing space, not {need}")
        return out

    @staticmethod
    def _solid_cells(b: Building) -> list[int]:
        """Flat indices of the path cells a building's core (or a wall) fills."""
        return [(x + _PAD) * _CS + y + _PAD
                for x in range(round(b.kx0 * _SUB), round(b.kx1 * _SUB))
                for y in range(round(b.ky0 * _SUB), round(b.ky1 * _SUB))]

    def _set_wall_cost(self, wall: Building) -> None:
        """Write what crossing a wall piece costs the path search (PATH-2):
        more for a healthy piece, less for one a troop has already chosen.
        A straight crossing passes _SUB cells of the piece, so each carries
        that share."""
        m = self.mechanics
        wall.cost_frac = frac = wall.hp / wall.stats.hp
        health = m.wall_cost_health * frac
        if wall.selected_until > self.time:
            health *= 1.0 - m.wall_selected_discount
        cost = (m.wall_cost_base + health + wall.cost_noise) / _SUB
        if wall.jumped:
            cost = 0.0                  # under a jump spell: open ground (PATH-9)
        for mult, extra in zip(self._wall_mults, self._extras):
            c = cost * mult
            for i in wall.cells:
                extra[i] = c

    def _select_wall(self, wall: Building) -> None:
        """A troop chose to break this piece: it is cheaper for the others for
        a while (PATH-2)."""
        fresh = wall.selected_until <= self.time
        wall.selected_until = self.time + self.mechanics.wall_selected_time
        if fresh:
            self._selected.append(wall)
            self._set_wall_cost(wall)
            self._path_log.append((pathing.CHEAPER, wall.cells))

    def _expire_selected(self) -> None:
        """Put wall pieces whose selection ran out back to full cost."""
        now = self.time
        keep = []
        for wall in self._selected:
            if wall.selected_until > now and wall.hp > 0:
                keep.append(wall)
            elif wall.hp > 0:
                # Dearer again: the one change fields cannot catch up with.
                self._set_wall_cost(wall)
                self._fields.clear()
                self._path_log.clear()
        self._selected = keep

    def _add_trap(self, p: Placement) -> None:
        st = stats.building(p.name, p.level)
        s = st.size
        if p.x < 0 or p.y < 0 or p.x + s > MAP_SIZE or p.y + s > MAP_SIZE:
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) is off the map")
        if (self.occupant[p.x:p.x + s, p.y:p.y + s] != -1).any() or self._on_banner(p.x, p.y, s):
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps a building")
        if any(t.x < p.x + s and p.x < t.x + t.stats.size and t.y < p.y + s and p.y < t.y + t.stats.size
               for t in self.traps):
            raise ValueError(f"{p.name} at ({p.x}, {p.y}) overlaps another trap")
        trap = Trap(id=len(self.traps), stats=st, x=p.x, y=p.y)
        mode = getattr(p, "mode", None)
        if st.spawned:
            if mode not in (None, "ground", "air"):
                raise ValueError(f"a skeleton trap's mode is 'ground' or 'air', not {mode!r}")
            trap.air = mode == "air"
        elif mode is not None:
            raise ValueError(f"a {p.name} has no mode")
        self.traps.append(trap)

    def _build_trap_grid(self, air: bool) -> list | None:
        traps = [t for t in self.traps if t.sets_off(air)]
        if not traps:
            return None
        grid: list = [None] * (_TS * _TS)
        for trap in traps:
            r = trap.stats.trigger_radius
            for x in range(max(int(trap.cx - r), 0), min(int(trap.cx + r), MAP_SIZE - 1) + 1):
                for y in range(max(int(trap.cy - r), 0), min(int(trap.cy + r), MAP_SIZE - 1) + 1):
                    # Nearest point of the tile to the trap's center.
                    dx = max(x - trap.cx, 0.0, trap.cx - (x + 1))
                    dy = max(y - trap.cy, 0.0, trap.cy - (y + 1))
                    if dx * dx + dy * dy <= r * r:
                        i = (x + RING) * _TS + y + RING
                        if grid[i] is None:
                            grid[i] = []
                        grid[i].append(trap)
        return grid

    def _red_zone(self, b: Building, delta: int) -> None:
        # You cannot deploy on a building or wall, or within 1 tile of one.
        # Traps make no red zone.
        x0, y0 = max(b.x - 1, 0), max(b.y - 1, 0)
        x1, y1 = min(b.x + b.size + 1, MAP_SIZE), min(b.y + b.size + 1, MAP_SIZE)
        self.no_deploy[x0:x1, y0:y1] += delta

    # ------------------------------------------------------------- queries

    @property
    def destruction(self) -> float:
        return self.destroyed_scored / max(self.total_scored, 1)

    @property
    def destruction_percent(self) -> int:
        """Overall damage as the game shows it: a whole percent, rounded up."""
        n = max(self.total_scored, 1)
        return (100 * self.destroyed_scored + n - 1) // n

    @property
    def stars(self) -> int:
        s = 0
        if self.destruction_percent >= 50:
            s += 1
        if self.town_hall_destroyed:
            s += 1
        if self.destroyed_scored == self.total_scored:
            s += 1
        return s

    @property
    def walls_destroyed(self) -> int:
        return self._terrain_version

    @property
    def defenses_alive(self) -> int:
        """How many defenses still stand."""
        return len(self._defenses)

    @property
    def troops_alive(self) -> int:
        return self._alive

    def live_troops(self) -> list[Troop]:
        """The attacker's troops that are alive, in the order they were dropped."""
        if self._dirty:
            return [t for t in self._live if t.hp > 0]
        return self._live

    @property
    def troops_remaining_to_deploy(self) -> int:
        """Units still in the attacker's hand (troops and spells)."""
        return self._units_left

    @property
    def done(self) -> bool:
        if self.time >= ATTACK_DURATION - _EPS:
            return True
        if self.destroyed_scored == self.total_scored:
            return True
        # Unused spells keep the battle going even with every troop dead, and
        # so does an earthquake that is still shaking.
        if self._hand == 0 and self._fighters == 0 and not self._summons and not self._splits \
                and not self._quaking and not self._later and not self._cargo and not self._spawners \
                and not self._knights_due and not self._launchers:
            return True
        return False

    def deploy_mask(self, name: str | None = None, ring: bool = False) -> np.ndarray:
        """Bool grid [x, y] of tiles where a troop may be deployed right now.
        Spells (pass their name) can be dropped anywhere. With `ring` the grid
        also covers the ring of tiles around the map (MAP-2), which is always
        deployable: index [x + RING, y + RING]."""
        if name is not None and stats.is_spell(name):
            size = LEVEL_SIZE if ring else MAP_SIZE
            return np.ones((size, size), dtype=bool)
        if not ring:
            return self.no_deploy == 0
        mask = np.ones((LEVEL_SIZE, LEVEL_SIZE), dtype=bool)
        mask[RING:-RING or None, RING:-RING or None] = self.no_deploy == 0
        return mask

    def can_deploy(self, name: str, x: float, y: float) -> bool:
        """May `name` be dropped at (x, y)? A whole number means that tile;
        any other number is the exact point."""
        if name == CASTLE:
            if not self._castle_left or self._carried():
                return False
        elif self.army_left.get(name, 0) <= 0:
            return self.ability_ready(name)    # a hero on the field: use his ability
        if not (-RING <= x < MAP_SIZE + RING and -RING <= y < MAP_SIZE + RING):
            return False
        if stats.is_spell(name):
            return True                    # MAP-10: anywhere on the level
        if not (0 <= x < MAP_SIZE and 0 <= y < MAP_SIZE):
            return True                    # MAP-2: the ring is always open
        return self.no_deploy[int(x), int(y)] == 0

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

    def deploy(self, name: str, x: float, y: float) -> bool:
        """Drop one troop, or cast one spell, at (x, y). Returns False if not
        allowed. Whole numbers name a tile and mean its center; any other
        number is the exact point, and the troop appears exactly there
        (MAP-9: no snapping and no random offset)."""
        if not self.can_deploy(name, x, y):
            return False
        if name == CASTLE:
            return self._drop_castle(x, y)
        if self.army_left.get(name, 0) <= 0:
            # A hero is dropped once; "dropping" him again uses his ability,
            # like the second tap on his button in the game.
            return self.use_ability(name)
        if isinstance(x, (int, np.integer)):
            x = x + 0.5
        if isinstance(y, (int, np.integer)):
            y = y + 0.5
        x, y = float(x), float(y)
        self.army_left[name] -= 1
        self._units_left -= 1
        if self._keeps_going(name):
            self._hand -= 1
        level = self.troop_levels.get(name, 1)
        if stats.is_spell(name):
            sp = stats.spell(name, level)
            self._deployed_weight += sp.eagle_weight or 5 * sp.housing   # DEF-19: a spell's housing space counts 5 times
            self._cast(sp, x, y)
            return True
        back = self._recalled.get(name)
        back = back.pop(0) if back else None     # SPELL-15: a recalled one goes first
        if stats.is_hero(name):
            st = stats.hero(name, level, self.attacker_th, self._gear(name))
            if self.hero_modes.get(name) == "air":
                st = replace(st, flying=True)
            if back is None:
                self._deployed_weight += st.trap_housing     # DEF-19: a hero counts 25
            hero = self._heroes[name] = self._spawn(st, x, y)
            if back is not None:
                hero.hp, hero.ability_used = back
            if name in self.pets:
                self._bring_pet(hero, x, y)
            self._hero_extras(hero)
        else:
            st = stats.troop(name, level)
            if back is None:
                self._deployed_weight += st.housing
            t = self._spawn(st, x, y)
            if back is not None:
                t.hp = back[0]
            if st.aura_hp:
                self._apprentices.append(t)             # HERO-6
            if st.aura_damage:
                self._titans.append(t)                  # MISC-12
            if st.burst:
                self._flingers.append(t)                # MISC-14
            if st.spawns:
                t.summon_tick = self._tick              # MISC-7: the first one comes out at once
                self._spawners.append(t)
            if st.barrels:
                t.summon_tick = -1                      # MISC-21: waits for a big enough unit
                self._launchers.append(t)
            if st.deploy_cloak > 0.0:
                self._hide(t, st.deploy_cloak)          # a sneaky goblin
            if st.siege and self._castle_left and self._carrier is None:
                self._carrier = t                       # CC-6: the clan castle troops ride inside
        return True

    def _spawn(self, st: TroopStats, x: float, y: float) -> Troop:
        """Put one of the attacker's troops on the map."""
        t = Troop(id=len(self.troops), stats=st, x=x, y=y, hp=st.hp, deployed_at=self.time,
                  search_at=self.time, clock=self._clock)
        t.cooldowns, t.windups = self._countdowns(st)
        self.troops.append(t)
        self._live.append(t)
        (self._air if st.flying else self._ground).append(t)
        self._alive += 1
        if st.dps > 0 or st.transforms_into or st.rubble_summons:
            self._fighters += 1         # a druid keeps the battle going: he becomes a bear; a ruin witch raises knights
        if st.transform_after:
            t.turn_at = self._tick + int(round(st.transform_after / TICK))
        if st.aura_damage:
            t.aura_tick = self._tick    # MISC-12: the aura works from the moment she is down
        if st.summon:
            self._witches.append(t)      # a witch: her first wave comes at once
            t.summon_tick = self._tick
        if st.triggers_traps:
            self._trip_traps(t)   # dropped right on top of one
        return t

    # -------------------------------------------------------------- heroes

    def _gear(self, name: str) -> tuple:
        """Levels of a hero's pieces of equipment (`troop_levels` under each
        piece's name, 1 when it is not there)."""
        return tuple(int(self.troop_levels.get(piece, 1)) for piece in stats.equipment_names(name))

    def ability_ready(self, name: str) -> bool:
        """Is this hero on the field, alive, with his ability not used yet?"""
        hero = self._heroes.get(name)
        return hero is not None and hero.hp > 0 and not hero.ability_used

    def abilities_ready(self) -> list[str]:
        return [name for name in self._heroes if self.ability_ready(name)]

    def use_ability(self, name: str) -> bool:
        """Use a hero's ability (once per attack). What it does comes from his
        equipment (HERO-2): he gets hit points back, is enraged for a while
        and summons troops around him."""
        if not self.ability_ready(name):
            return False
        hero = self._heroes[name]
        hero.ability_used = True
        ab = stats.hero_ability(name, hero.stats.level, self.attacker_th, self._gear(name))
        hero.hp = min(hero.hp + ab.recovery, hero.stats.hp)
        if ab.rage_duration > 0.0:
            self._boost(hero, ab.rage_mult, ab.rage_speed, ab.rage_duration)
        if ab.cloak_duration > 0.0:
            hero.cloak_bonus = ab.cloak_bonus
            self._hide(hero, ab.cloak_duration)
        self._summon(hero.x, hero.y, ab)
        if ab.orb_damage > 0.0:
            self._send_orb(hero, ab)
        if ab.shield_damage > 0.0:
            self._throw_shield(hero, ab)
        if ab.cone_damage > 0.0:
            self._breathe(hero, ab)
        if ab.tome_duration > 0.0:
            # The eternal tome: nothing in his aura takes damage for a while.
            end = self._tick + int(round(ab.tome_duration / TICK))
            self._tomes.append((end, hero, int(round(ab.tome_linger / TICK))))
            hero.immune = max(hero.immune, end)
        self.abilities_used.append((name, self.time))
        return True

    def _summon(self, px: float, py: float, ab: stats.HeroAbility) -> None:
        """The summoned troops of an ability appear on a circle around the hero."""
        if not ab.summons or ab.summoned <= 0:
            return
        level = ab.summon_level or self.troop_levels.get(ab.summons)   # henchmen: the puppet's level
        if level is None:
            th = self.attacker_th
            level = max(1, stats.troop_level_at_th(ab.summons, th)) if th else 1
        st = stats.troop(ab.summons, level)
        r = self.mechanics.hero_summon_radius
        terr = self._terr
        for k in range(ab.summoned):
            a = 2.0 * math.pi * k / ab.summoned
            x, y = px + r * math.cos(a), py + r * math.sin(a)
            inside = -RING <= x < MAP_SIZE + RING and -RING <= y < MAP_SIZE + RING
            if not inside or terr[(int((x + RING) * _SUB) + 1) * _CS + int((y + RING) * _SUB) + 1]:
                x, y = px, py           # the circle runs into something there
            t = self._spawn(st, x, y)
            t.summoned = True
            if ab.summon_duration > 0.0:
                self._boost(t, ab.summon_mult, ab.summon_speed, ab.summon_duration)
            if ab.summon_cloak > 0.0:
                self._hide(t, ab.summon_cloak)

    def _hide(self, t: Troop, seconds: float) -> None:
        """Make a unit invisible for a while: defenses and defending units
        that were after it let it go, and none picks it until it shows again.
        Shots already on the way still land; splash and traps still hurt it."""
        t.cloak = self._tick + int(round(seconds / TICK))
        self._let_go(t)

    def _let_go(self, t: Troop) -> None:
        """Defenses and defending units that were after a unit drop it."""
        for b in self._defenses:
            if b.target is t:
                b.target = None
                b.search_at = self.time
        for d in self._out:
            if d.foe is t:
                d.foe = None
                d.foe_close = False
                d.search_at = self.time

    def _open_cell(self, x: float, y: float) -> bool:
        """Is the point on the level and not inside something solid?"""
        if not (-RING <= x < MAP_SIZE + RING and -RING <= y < MAP_SIZE + RING):
            return False
        return not self._terr[(int((x + RING) * _SUB) + 1) * _CS + int((y + RING) * _SUB) + 1]

    def _boost(self, t: Troop, mult: float, speed: float, seconds: float) -> None:
        """Enrage a unit: `mult` times the damage and `speed` tiles per second
        faster for `seconds`. Boosts do not add up; the stronger one stays
        (SPELL-11)."""
        tick = self._tick
        running = t.boost_until > tick
        if running and t.damage_mult > mult:
            return
        t.damage_mult = mult
        t.speed_add = speed
        t.boost_until = max(t.boost_until, tick + int(round(seconds / TICK)))
        # Boosts that ran out were taken off the list when this tick began.
        if not running:
            self._boosted.append(t)

    def _expire_boosts(self, tick: int) -> None:
        keep = []
        for t in self._boosted:
            if t.boost_until > tick and t.hp > 0:
                keep.append(t)
            else:
                t.damage_mult = 1.0
                t.speed_add = 0.0
        self._boosted = keep

    def step(self) -> None:
        """Advance the simulation by one tick."""
        if self.done:
            return
        if self._dirty:
            self._live[:] = [t for t in self._live if t.hp > 0]
            self._ground[:] = [t for t in self._ground if t.hp > 0]
            self._air[:] = [t for t in self._air if t.hp > 0]
            self._dirty = False
        tick = self._tick
        self._clock[0] = tick + 1
        if self._boosted:
            self._expire_boosts(tick)
        if self._hasted or self._chilled or self._jumps or self._heroic:
            self._expire_th9(tick)
        if self._spells:
            self._pulse_spells(tick)
        if self._witches:
            self._raise_skeletons(tick)
        if self._wardens:
            self._warden_aura(tick)
        if self._apprentices or self._warded:
            self._apprentice_aura()
        if self._titans:
            self._titan_aura(tick)
        update = self._update_troop
        kit = self._kit
        if kit is not None:
            # _core.c plays the ticks on which a unit only waits or moves on.
            # It leaves alone, and returns the place of, the next one that
            # does more or that it is not sure about: all the rules are in the
            # update methods, which without it play every tick.
            live, quiet, now = self._live, core.troops, self.time
            i = quiet(kit, live, 0, tick, now)
            while i >= 0:
                update(live[i], tick)
                i = quiet(kit, live, i + 1, tick, now)
        else:
            for t in self._live:
                # A troop that is only waiting is skipped until its `wake` tick.
                if t.wake <= tick and t.hp > 0:
                    update(t, tick)
        if self._hidden and tick % self._reveal_ticks == 0:
            self._look_from_hidden()
        update = self._update_defense
        defenses = tuple(self._defenses)  # a crashing balloon can destroy one mid-loop
        if kit is not None:
            # Whether anyone is alive can change with every shot: asked again after each.
            i = 0
            quiet = core.defenses
            while (i := quiet(kit, defenses, i, tick, self.time, self._alive, self._totems,
                              self._deployed_weight)) >= 0:
                update(defenses[i])
                i += 1
        else:
            for b in defenses:
                if b.hp > 0:
                    update(b)
        if self._cloaked:
            # DEF-28: defenses an invisibility tower hid keep shooting.
            for b in tuple(self._cloaked):
                if b.hp > 0 and (b.stats.is_defense or b.awake):
                    update(b)
        if self.projectiles:
            self._update_projectiles()
        if self._active_traps:
            self._update_traps()
        if self._blasts and tick >= self._blasts[0][0]:
            self._update_blasts(tick)
        if self._clouds or self._toxic:
            self._update_clouds(tick)
        if self.builders:
            self._update_builders(tick)
        if self._flingers or self._shells or self._fires:
            self._update_flingers(tick)
        if self._castles:
            self._update_castles()
        if self._poisoned:
            self._update_poison(tick)
        if self._pools:
            self._update_pools(tick)
        if self._out:
            if self._out_dirty:
                self._out[:] = [d for d in self._out if d.hp > 0]
                self._out_dirty = False
            if kit is not None:
                out, quiet, now = self._out, core.defenders, self.time
                i = quiet(kit, out, 0, tick, now)
                while i >= 0:
                    self._update_defender(out[i], tick)
                    i = quiet(kit, out, i + 1, tick, now)
            else:
                for d in self._out:
                    if d.hp > 0:
                        self._update_defender(d, tick)
        if self._summons:
            # Troops summoned in the middle of the tick (a hero's ability going
            # off as he falls) appear at its end.
            waiting, self._summons = self._summons, []
            for px, py, ab in waiting:
                self._summon(px, py, ab)
        if self._splits:
            waiting, self._splits = self._splits, []
            for item in waiting:
                self._split(*item)
        if self._cargo:
            waiting, self._cargo = self._cargo, []
            for item in waiting:
                self._unpack(*item)
        if self._meteors:
            self._meteor_turns()
        if self._sneezes:
            self._sneeze()
        if self._grown:
            self._ungrow(tick)
        if self._alarms:
            waiting, self._alarms = self._alarms, []
            for b in waiting:
                if b.hp > 0 and self._tick >= b.ready_at:
                    self._tower_cast(b, None)       # DEF-28: an invisibility tower
        if self._cloaked:
            self._uncloak(tick)
        if self._menders:
            self._mend()
        if self._doomed:
            self._fall_for_good(tick)
        if self._later and tick >= self._later[0][0]:
            self._spawn_later(tick)
        if self._orbs:
            self._fly_orbs()
        if self._clones and tick >= self._clones[0][0]:
            self._expire_clones(tick)
        if self._totems:
            self._update_totems()
        if self._foxes:
            self._fox_cloaks(tick)
        if self._knights_due and tick >= self._knights_due[0][0]:
            self._raise_knights(tick)
        self._tick = tick + 1
        self.time = round(self.time + TICK, 6)

    def _countdowns(self, st) -> tuple[list[float], list[float]]:
        """(cooldown, wind-up) countdown tables of a unit, see `_countdown`."""
        key = (st.attack_speed, st.windup)
        tables = self._timers.get(key)
        if tables is None:
            tables = self._timers[key] = (_countdown(st.attack_speed, False),
                                          _countdown(st.windup, True))
        return tables

    def _next_fire(self, u: Troop, tick: int) -> int:
        """The tick of a unit's next hit, after one on this tick. A period
        that is not a whole number of ticks (the dragon's 12.5) is kept on
        its exact schedule: the part of a tick a hit had to wait past its
        time counts toward the next one, so a dragon breathes 8 times in
        10 s, not 7.7 times."""
        table = u.cooldowns
        if u.chill and not u.defender:
            # DEF-23: slowed by the Giga Inferno's blast: hits further apart.
            return tick + max(1, int(round((len(table) - 1) / (1.0 - u.chill))))
        p = _fraction(table[0])        # a cooldown table starts at the period
        if not p:
            return tick + len(table) - 1
        due = u.due
        base = due if tick - 1 + 1e-6 < due <= tick + 1e-6 else tick
        u.due = base + p
        return max(tick + 1, math.ceil(u.due - 1e-6))

    def _tick_at(self, when: float) -> int:
        """The first tick, from the current one on, whose time has reached `when`."""
        k = self._tick
        j = k + int((when - self.time) * 10.0) - 2
        if j > k:
            k = j
        times = _TIMES
        n = len(times)
        while k < n and times[k] + _EPS < when:
            k += 1
        return k

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds / TICK))):
            if self.done:
                break
            self.step()

    # ----------------------------------------------------------- targeting

    @staticmethod
    def _nearest(pool: list[Building], px: float, py: float) -> Building | None:
        """The building whose center is nearest (TGT-3, for air troops)."""
        if core is not None:
            return core.nearest(pool, px, py)
        best, best_d = None, math.inf
        for b in pool:
            dx, dy = b.cx - px, b.cy - py
            d = dx * dx + dy * dy
            if d < best_d:
                best, best_d = b, d
        return best

    def _search(self, t: Troop) -> None:
        """Choose a target and the way to it. Favorite targets first; if none
        of them is left, any building."""
        st = t.stats
        t.path = t.waypoint = t.blocking_wall = t.engaged = None
        t.search_at = None
        t.last_search = self.time
        if self._selected:
            self._expire_selected()
        pref = st.targets
        if t.angry_until > self._tick and pref in _ANGERS:
            pref = "defenses"               # SPELL-18: an angry spell
        washed = t.washed_until > self._tick
        if washed:
            pref = "defenses"               # MISC-23: an angry jelly's hero
        if pref == "walls" and self._search_wall_breaker(t):
            return
        if st.support and self._follow(t):
            return
        if st.pet and st.fights_units and self._out and t.owner is not None and t.owner.hp > 0 \
                and self._pick_foe(t):
            return                          # MISC-18: a poison lizard spits at the base's units first
        if st.pet_rule == "hero_target" and self._pet_search(t):
            return
        if pref == "heroes":
            if self._out and self._hunt(t):
                return
            pref = "any"                   # no hero left: like a troop with no favorite
        if self._out and (pref == "any" or st.fights_units or washed) and not st.suicide and self._pick_foe(t):
            return                         # TGT-5 (TGT-12: the royal champion too); not a firemite
        if st.pet_rule == "near" and self._pet_search(t):
            return
        pool = None
        if pref == "defenses":
            pool = self._defenses
        elif pref == "resources":
            pool = self._resources
        elif pref == "air_defense":
            pool = self._air_defenses      # TGT-2: a lava hound, air defenses only
        pool = pool or self._scored
        if st.flying:
            # Air troops take the single nearest (TGT-4).
            t.target = self._nearest(pool, t.x, t.y)
            return

        # TGT-4: the few nearest candidates, nearest first (ties: built first).
        # TGT-3: for a ground troop "near" is the distance to the solid core.
        px, py = t.x, t.y
        if core is not None:
            ranked = core.ranked(self._boxes(pool), px, py, self._list_size)
        else:
            ranked = []
            for kx0, kx1, ky0, ky1, bid, b in self._boxes(pool):
                dx = kx0 - px
                if dx < 0.0:
                    dx = px - kx1
                    if dx < 0.0:
                        dx = 0.0
                dy = ky0 - py
                if dy < 0.0:
                    dy = py - ky1
                    if dy < 0.0:
                        dy = 0.0
                ranked.append((dx * dx + dy * dy, bid, b))
            ranked.sort()
            del ranked[self._list_size:]
        if not ranked:
            t.target = None
            return
        # One that is already in range wins, without moving.
        r2 = st.range * st.range
        for d2, _, b in ranked:
            if d2 < r2:
                t.target = b
                return
        # Otherwise the cheapest real walk, where every wall piece on the way
        # counts as extra tiles.
        best = None
        best_cost = _INF
        for _, _, b in ranked:
            plan = self._plan(t, b)
            if plan[0] < best_cost:
                best_cost, best = plan[0], b
                best_plan = plan
        if best is None:
            # No way to any of them: head straight for the nearest.
            t.target = ranked[0][2]
            return
        t.target = best
        t.blocking_wall = wall = best_plan[1]
        t.path = best_plan[2]
        t.path_i = 0
        if wall is not None:
            self._select_wall(wall)
            if self._sees(t, wall):
                t.path = None

    def _boxes(self, pool: list[Building]) -> list[tuple]:
        """(core x0, x1, y0, y1, id, building) of every building in one of the
        target pools, kept until a building of the pool is destroyed."""
        key = id(pool)
        boxes = self._box_cache.get(key)
        if boxes is None:
            boxes = self._box_cache[key] = [(b.kx0, b.kx1, b.ky0, b.ky1, b.id, b) for b in pool]
        return boxes

    def _route(self, t: Troop, target: Building) -> None:
        """Plan the walk to a target that is already chosen."""
        if self._selected:
            self._expire_selected()
        _, t.blocking_wall, t.path = self._plan(t, target)
        t.path_i = 0
        t.waypoint = None
        if t.blocking_wall is not None:
            self._select_wall(t.blocking_wall)

    def _plan(self, t: Troop, b: Building) -> tuple:
        """The walk of a ground troop to a building: (cost, wall, path).

        cost   tiles walked plus a penalty per wall piece crossed (TGT-4);
               infinite if there is no way
        wall   the first wall piece the walk runs into, or None (PATH-4)
        path   the cells to walk through, up to that wall or to the building
        """
        # PATH-1: with nothing solid on the straight line there is nothing to
        # search. `path` None means "walk straight at it".
        px, py = t.x, t.y
        # PATH-10: to a unit that jumps walls they are open ground; it walks
        # round buildings like everyone else.
        heroic = t.heroic_until > self._tick        # SPELL-20: so does a heroic spell
        terr = self._jterr if t.stats.jumps or heroic else self._terr
        if core is not None:
            d = core.straight(terr or self._terr, px, py, b, t.stats.range)
            if d is not None:
                return (d, None, None)
        else:
            lo, hi = b.kx0, b.kx1
            gx = lo if px < lo else hi if px > hi else px
            lo, hi = b.ky0, b.ky1
            gy = lo if py < lo else hi if py > hi else py
            d = math.sqrt((gx - px) ** 2 + (gy - py) ** 2)
            if self._line_clear(px, py, gx, gy, d, t.stats.range, terr):
                return (d, None, None)
        cls = self._jump_class if heroic else self._cost_class.get(t.stats.name, 0)
        fkey = b.id * 8 + cls
        field = self._fields.get(fkey)
        if field is None:
            field = self._fields[fkey] = pathing.Field(self._blank, b.cells, len(self._path_log))
        elif field.seen != len(self._path_log):
            pathing.catch_up(field, self._path_log, _CS)
        q = (int((t.x + RING) * _SUB) + 1) * _CS + int((t.y + RING) * _SUB) + 1
        # Ranged troops stop as soon as they are in range, so their plans
        # depend on the range; melee troops share one plan per cell.
        r = t.stats.range
        ranged = r > _STEP
        key = (q, r) if ranged else q
        plan = field.plans.get(key)
        if plan is not None:
            return plan
        way = pathing.trace(field, self._extras[cls], terr, self._cell_occ, _CS, q, r, _PAD, _SUB,
                            b.kx0, b.kx1, b.ky0, b.ky1)
        if way is None:
            plan = (_INF, None, None)
        else:
            length, walls, first, path = way
            plan = (length + self._wall_path_penalty * walls, self.buildings[first] if first >= 0 else None, path)
        field.plans[key] = plan
        return plan

    def _line_clear(self, px: float, py: float, gx: float, gy: float, d: float, r: float,
                    terr: list[int] | None = None) -> bool:
        """Can a troop at (px, py) walk straight toward the point (gx, gy) on
        the edge of a core, `d` away, until it is within range `r` of it?
        `terr` is the path grid to look at (a jumper's has no walls)."""
        back = r - 0.1 if r > 0.1 else 1e-6     # where the walk ends, short of the core
        if d <= back:
            return True
        f = (1.0 - back / d) * _SUB
        x0, y0 = (px + RING) * _SUB, (py + RING) * _SUB
        return pathing.line_clear(terr or self._terr, _CS, x0, y0, x0 + (gx - px) * f, y0 + (gy - py) * f)

    def _sees(self, t: Troop, b: Building) -> bool:
        """Is the straight walk from a troop to a building (or wall) clear?"""
        px, py = t.x, t.y
        gx = min(max(px, b.kx0), b.kx1)
        gy = min(max(py, b.ky0), b.ky1)
        d = math.sqrt((gx - px) ** 2 + (gy - py) ** 2)
        jumps = t.stats.jumps or t.heroic_until > self._tick
        return self._line_clear(px, py, gx, gy, d, t.stats.range, self._jterr if jumps else None)

    def _search_wall_breaker(self, t: Troop) -> bool:
        """PATH-7: a wall breaker goes for the wall on the way to the nearest
        building that walls are in the way of. Its `target` is that building
        and its `blocking_wall` the wall piece it will blow up. With no such
        building it takes the nearest wall piece that is part of a run of
        walls. Returns False if there is nothing for it to break (it then
        acts like any other troop)."""
        if not self._walls:
            return False
        m = self.mechanics
        t.terrain_seen = self._terrain_version
        px, py = t.x, t.y
        seekers = 0
        for u in self._ground:
            if u.hp > 0 and u.stats.targets == "walls":
                seekers += 1
        if seekers <= m.wb_smart_limit:
            # Nearest buildings first; one it can walk to without crossing a
            # wall is skipped (an open compartment does not attract it).
            reach = m.wb_smart_radius ** 2
            ranked = []
            for b in self._scored:
                dx = b.kx0 - px
                if dx < 0.0:
                    dx = px - b.kx1
                    if dx < 0.0:
                        dx = 0.0
                dy = b.ky0 - py
                if dy < 0.0:
                    dy = py - b.ky1
                    if dy < 0.0:
                        dy = 0.0
                d2 = dx * dx + dy * dy
                if d2 <= reach:
                    ranked.append((d2, b.id, b))
            ranked.sort()
            for _, _, b in ranked[:m.wb_smart_count]:
                plan = self._plan(t, b)
                if plan[1] is not None:
                    t.target = b
                    t.blocking_wall = plan[1]
                    t.path = None if self._sees(t, plan[1]) else plan[2]
                    t.path_i = 0
                    self._select_wall(plan[1])
                    return True
        # No walled-in building: the nearest wall piece with enough neighbors.
        occ, buildings, need = self._occ, self.buildings, m.wb_min_neighbors
        best, best_d = None, _INF
        for wall in self._walls:
            dx = wall.kx0 - px
            if dx < 0.0:
                dx = px - wall.kx1
                if dx < 0.0:
                    dx = 0.0
            dy = wall.ky0 - py
            if dy < 0.0:
                dy = py - wall.ky1
                if dy < 0.0:
                    dy = 0.0
            d2 = dx * dx + dy * dy
            if d2 < best_d:
                i = (wall.x + 1) * _S + wall.y + 1
                n = 0
                for off in (_S, -_S, 1, -1):
                    other = occ[i + off]
                    if other >= 0 and buildings[other].is_wall and buildings[other].hp > 0:
                        n += 1
                if n >= need:
                    best, best_d = wall, d2
        if best is None:
            return False
        t.target = best
        self._route(t, best)
        return True

    # -------------------------------------------------------------- troops

    def _update_troop(self, t: Troop, tick: int) -> None:
        if t.frozen > tick:
            t.wake = t.frozen       # a defending ice golem's last breath (DEF-21)
            return
        st = t.stats
        if t.egg:
            self._update_egg(t, tick)                # MISC-18: a phoenix not hatched yet
            return
        if t.rejoin:
            self._walk_back(t)                       # MISC-24: a meteormite going back to its half
            return
        if st.boogers and self._update_sneezy(t, tick):
            return                                   # MISC-26: Sneezy while her hero is up
        if st.pet:
            h = t.owner
            aim = h.target if h is not None and h.hp > 0 else None
            if aim is not t.aim:
                # MISC-11: its hero went for something else (or fell): look again.
                t.aim = aim
                if t.foe is None and st.pet_rule != "heal_hero":
                    self._search_after(t, 0.0)
                    if self.time + _EPS < t.search_at:
                        return
        if st.rubble_summons:
            self._update_ruin_witch(t, tick)         # MISC-20
            return
        if st.barrels:
            self._update_troop_launcher(t, tick)     # MISC-21
            return
        if t.foe is not None:
            self._fight(t, tick)
            return
        if st.spawns:
            self._update_spawner(t, tick)            # MISC-7: a siege barracks; MISC-16: a furnace
            return
        if st.siege:
            if st.log_range:
                self._update_launcher(t, tick)       # MISC-8: a log launcher
                return
            if st.targets == "town_hall":
                self._update_siege(t, tick)
                return
        if st.heal_chain or st.pet_rule == "heal_hero":
            self._update_druid(t, tick)              # MISC-13, and the unicorn (MISC-11)
            return
        if st.heal:
            self._update_healer(t, tick)
            return
        if t.search_at is not None:
            # Standing idle until it is time to look for a target.
            if self.time + _EPS < t.search_at:
                t.wake = self._tick_at(t.search_at)
                return
            self._search(t)
            if t.foe is not None:
                return
            target = t.target
            if target is None:
                t.search_at = self.time + self._search_interval
                t.wake = self._tick_at(t.search_at)
                return
            wall = t.blocking_wall
        else:
            target = t.target
            wall = t.blocking_wall
            if target.hp <= 0 or (wall is not None and wall.hp <= 0) or target.hidden:
                # PATH-7: a wall breaker's real target is its wall piece. It
                # carries on when the building behind is destroyed and only
                # looks again when the piece itself is gone.
                if wall is None or wall.hp <= 0 or st.targets != "walls":
                    # U-9: a short idle pause after the target is destroyed
                    # (not for a hero).
                    m = self.mechanics
                    self._search_after(t, 0.0 if st.hero else
                                       self._rnd.uniform(m.retarget_delay_min, m.retarget_delay_max))
                    return

        # In range of what it is after (the wall in the way, else the target)?
        # U-7: a ground troop measures to the solid core and must be strictly
        # inside its range; an air troop measures center to center.
        victim = wall or target
        r = st.range
        if st.flying:
            r += self._air_bonus
            dx, dy = victim.cx - t.x, victim.cy - t.y
            in_range = dx * dx + dy * dy <= r * r
        else:
            px, py = t.x, t.y
            dx = victim.kx0 - px
            if dx < 0.0:
                dx = px - victim.kx1
                if dx < 0.0:
                    dx = 0.0
            dy = victim.ky0 - py
            if dy < 0.0:
                dy = py - victim.ky1
                if dy < 0.0:
                    dy = 0.0
            in_range = dx * dx + dy * dy < r * r
        if in_range:
            if t.engaged is not victim:
                # U-8: just came into range. The first hit lands one wind-up
                # later (with no wind-up: as soon as the last hit allows).
                t.engaged = victim
                t.waypoint = None
                t.arrive_tick = tick
                if t.under:
                    self._surface(t)
                if st.wall_speed and victim.is_wall:
                    # MISC-15: a root rider at a wall: no wind-up, her wall pace.
                    t.winding = False
                    fire = max(tick + 1, t.hit_tick + max(1, int(round(st.wall_speed / TICK))))
                elif st.windup > 0.0:
                    t.winding = True
                    fire = tick + len(t.windups) - 1
                    t.due = tick + round(st.windup / TICK, 6)
                else:
                    t.winding = False
                    fire = max(tick + 1, t.hit_tick + len(t.cooldowns) - 1)
                # Nothing to do until then, unless what it works on falls.
                t.fire_tick = t.wake = fire
                target.watchers.append(t)
                if wall is not None:
                    wall.watchers.append(t)
                return
            if tick < t.fire_tick:
                t.wake = t.fire_tick      # woken early, nothing has changed
                return
            self._hitter = t            # DEF-40: whose own attack this is
            self._troop_attack(t, victim)
            self._hitter = None
            if self._spiked:
                self._spike(t)
            t.winding = False
            t.hit_tick = tick
            if st.wall_speed and victim.is_wall:
                t.fire_tick = fire = tick + max(1, int(round(st.wall_speed / TICK)))
            else:
                t.fire_tick = fire = self._next_fire(t, tick)
            if victim.hp > 0 and target.hp > 0:
                t.wake = fire
            return
        t.engaged = None

        if self.time - t.last_search >= self._forget_time and st.targets != "walls":
            # TGT-7: this long on the way without getting into range: look again.
            self._search(t)
            if t.foe is not None:
                return
            target = t.target
            if target is None:
                t.search_at = self.time + self._search_interval
                return
            victim = t.blocking_wall or target

        if st.flying:
            v = st.speed + t.speed_add + t.haste_add
            if t.chill:
                v *= 1.0 - t.chill          # DEF-23
            self._step_toward(t, target.cx, target.cy, v * TICK)
            grid = self._air_trap_grid
        else:
            if st.burrows and not t.under:
                self._burrow(t)
            self._walk(t, victim)
            grid = self._ground_trap_grid
        # Traps are only looked at where a troop has just moved to.
        if grid is not None and st.triggers_traps and not t.under:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
            if traps is not None:
                self._check_traps(t, traps)

    def _search_after(self, t: Troop, delay: float) -> None:
        """Make a troop drop what it is doing and look for a target after
        `delay` seconds, but not sooner than the search interval allows (U-9)."""
        t.search_at = max(self.time + delay, t.last_search + self._search_interval)
        t.blocking_wall = t.path = t.waypoint = t.engaged = None
        t.wake = self._tick_at(t.search_at)

    def _walk(self, t: Troop, victim: Building) -> None:
        """Move a ground troop one tick along its path, then straight at what
        it wants to hit."""
        budget = (t.stats.speed + t.speed_add + t.haste_add) * TICK
        if t.chill:
            budget *= 1.0 - t.chill         # DEF-23: slowed by the Giga Inferno's blast
        path = t.path
        r = t.stats.range
        r2 = r * r
        while path is not None and budget > _EPS:
            i = t.path_i
            if i >= len(path):
                t.path = path = None
                break
            c = path[i]
            wx = (c // _CS - _PAD + 0.5) / _SUB
            wy = (c % _CS - _PAD + 0.5) / _SUB
            dx, dy = wx - t.x, wy - t.y
            d = math.sqrt(dx * dx + dy * dy)
            if d > budget:
                f = budget / d
                t.x += dx * f
                t.y += dy * f
                t.waypoint = (wx, wy)
                return
            t.x, t.y = wx, wy
            budget -= d
            t.path_i = i + 1
            # Close enough to hit from this cell: stop here.
            dx = victim.kx0 - wx
            if dx < 0.0:
                dx = wx - victim.kx1
                if dx < 0.0:
                    dx = 0.0
            dy = victim.ky0 - wy
            if dy < 0.0:
                dy = wy - victim.ky1
                if dy < 0.0:
                    dy = 0.0
            d2 = dx * dx + dy * dy
            if d2 < r2:
                t.waypoint = None
                return
            # PATH-1: from here the rest of the way may be a straight line.
            # The answer is the same for every troop that comes through this
            # cell after the same victim, until something is destroyed.
            jumps = t.stats.jumps or t.heroic_until > self._tick
            key = (c, victim.id, r, True) if jumps else (c, victim.id, r)
            clear = self._clear_cache.get(key)
            if clear is None:
                gx = min(max(wx, victim.kx0), victim.kx1)
                gy = min(max(wy, victim.ky0), victim.ky1)
                clear = self._clear_cache[key] = self._line_clear(
                    wx, wy, gx, gy, math.sqrt(d2), r, self._jterr if jumps else None)
            if clear:
                t.path = path = None
        t.waypoint = None
        if budget > _EPS:
            # The path is walked (or there never was one): the last stretch
            # goes straight at the nearest point of the victim's core.
            px, py = t.x, t.y
            lo, hi = victim.kx0, victim.kx1
            dx = (lo if px < lo else hi if px > hi else px) - px
            lo, hi = victim.ky0, victim.ky1
            dy = (lo if py < lo else hi if py > hi else py) - py
            d = math.hypot(dx, dy)
            if d < _EPS:
                return
            f = budget / d
            if f > 1.0:
                f = 1.0
            t.x = px + dx * f
            t.y = py + dy * f

    @staticmethod
    def _step_toward(t, gx: float, gy: float, dist: float) -> None:
        dx, dy = gx - t.x, gy - t.y
        d = math.hypot(dx, dy)
        if d < _EPS:
            return
        f = min(dist / d, 1.0)
        t.x += dx * f
        t.y += dy * f

    @staticmethod
    def _favorite_mult(st: TroopStats, b: Building) -> float:
        """Damage multiplier of a troop against one building."""
        pref = st.targets
        if pref == "walls":
            return st.favorite_damage_mult if b.stats.is_wall else 1.0
        if pref == "resources":
            return st.favorite_damage_mult if b.stats.resource_target else 1.0
        if pref == "defenses":
            if b.stats.is_defense or b.awake:
                return st.favorite_damage_mult
            if st.town_hall_mult != 1.0 or st.resource_mult != 1.0:
                # A yetimite: twice the damage to the town hall, half to resources.
                if b.stats.category == "town_hall":
                    return st.town_hall_mult
                if b.stats.resource_target:
                    return st.resource_mult
            return 1.0
        return 1.0

    def _buildings_near(self, px: float, py: float, r: float) -> list[Building]:
        """Live buildings and walls whose footprint is within r of a point."""
        if core is not None:
            return core.footprints(self._occ, _S, MAP_SIZE, self.buildings, px, py, r)
        occ = self._occ
        out = []
        seen = set()
        for x in range(max(int(px - r), 0), min(int(px + r), MAP_SIZE - 1) + 1):
            base = (x + 1) * _S + 1
            for y in range(max(int(py - r), 0), min(int(py + r), MAP_SIZE - 1) + 1):
                bid = occ[base + y]
                if bid >= 0 and bid not in seen:
                    seen.add(bid)
                    b = self.buildings[bid]
                    if b.hp > 0 and b.dist_to(px, py) <= r:
                        out.append(b)
        return out

    def _troop_attack(self, t: Troop, victim: Building) -> None:
        st = t.stats
        dmg = st.damage_per_hit
        if st.burst:
            self._fling(t, victim)           # MISC-14: a flame flinger's burst
            return
        if st.wagon:
            self._wagon_barrel(t, victim)    # MISC-25: a sky wagon's barrel
            return
        if victim.is_wall and st.wall_damage_mult != 1.0 and st.targets != "walls":
            dmg *= st.wall_damage_mult       # a mighty yak's ram (MISC-11)
        if victim.is_wall and st.wall_hit:
            dmg = st.wall_hit                # MISC-15: a root rider rides through
        if st.tantrum_radius:
            dmg = self._tantrum(t)
        if t.damage_mult != 1.0:
            dmg *= t.damage_mult
        if t.cloak_bonus and t.cloak > self._tick:
            dmg += t.cloak_bonus         # the invisibility vial's stronger shots
        if st.chain_targets:
            self._hitter = None              # DEF-40: a chain is not answered
            self._chain(st, victim, dmg, t)
        elif st.pierce:
            self._pierce(t, victim, dmg)
        elif st.splash_around:
            # A valkyrie's swing hits everything around her, her target included.
            hit = self._buildings_near(t.x, t.y, st.splash_radius)
            if victim not in hit:
                hit.append(victim)
            for b in hit:
                self._damage_building(b, dmg)
        elif st.splash_radius > 0:
            if victim.is_wall and st.targets == "walls":
                # PATH-8: a wall breaker's blast is measured from the wall piece.
                px, py = victim.cx, victim.cy
            else:
                # The blast is centered where the hit lands on the victim.
                px, py = victim.nearest_point(t.x, t.y)
            self._splash_buildings(st, px, py, st.splash_radius, dmg)
            if st.bounce:
                # A bowler's boulder rolls on the way it was thrown and hits
                # again further on, what is behind its target (not the target
                # a second time).
                dx, dy = px - t.x, py - t.y
                d = math.hypot(dx, dy)
                if d > _EPS:
                    f = st.bounce / d
                    for b in self._buildings_near(px + dx * f, py + dy * f, st.splash_radius):
                        if b is not victim:
                            self._damage_building(b, dmg)
        elif st.resource_mult != 1.0:
            # A bat does less to resource buildings.
            self._damage_building(victim, dmg * st.resource_mult if victim.stats.resource_target else dmg)
        elif st.favorite_damage_mult != 1.0:
            self._damage_building(victim, dmg * self._favorite_mult(st, victim))
        else:
            self._damage_building(victim, dmg)
        if st.slam_radius:
            self._slam(t, victim)
        if st.slow and victim.hp > 0 and (victim.stats.is_defense or victim.awake):
            self._slow_defense(victim, st.slow, st.slow_time)
        if st.suicide:
            if st.fire_time:
                # MISC-16: a firemite leaves a fire where it lands (the flame
                # flinger's, MISC-14).
                px, py = victim.nearest_point(t.x, t.y)
                self._fires.append([self._tick + int(round(st.fire_time / TICK)), px, py, st.fire_radius,
                                    st.fire_dps, self._buildings_near(px, py, st.fire_radius)])
            # A super wall breaker blows up a second time (its death damage).
            self._kill_troop(t, death_damage=st.mega_bomb)
        elif st.hurls:
            self._hurl(t, victim)            # MISC-24: a meteor golem comes apart

    def _splash_buildings(self, st: TroopStats, px: float, py: float, r: float, dmg: float) -> None:
        plain = st.favorite_damage_mult == 1.0
        for b in self._buildings_near(px, py, r):
            self._damage_building(b, dmg if plain else dmg * self._favorite_mult(st, b))

    def _damage_building(self, b: Building, dmg: float) -> None:
        if b.hp <= 0 or b.hidden:
            return
        if self._invis_towers and not b.is_wall:
            self._sound_alarm(b)            # DEF-28: an invisibility tower nearby
        b.hp -= dmg
        if self.damaged is not None:
            self.damaged.append(b)
        if b.spiky and b.hp > 0 and self._hitter is not None and 0 <= b.spiky_from <= self._tick:
            self._spiked.append(b)       # answered once the attack is over
        if b.hp <= 0:
            b.hp = 0.0
            self._destroy(b)
        elif b.weapon and not b.awake:
            self._wake_tesla(b)          # DEF-22: hit, the Giga Tesla comes out
        elif b.is_wall and b.cost_frac - b.hp / b.stats.hp >= self._wall_refresh:
            # A weakened piece is cheaper to go through: paths may change.
            self._set_wall_cost(b)
            self._path_log.append((pathing.CHEAPER, b.cells))

    def _destroy(self, b: Building) -> None:
        b.target = None
        for t in b.watchers:
            t.wake = 0
        b.watchers = []
        self._clear_cache.clear()
        self.terrain[b.x:b.x1, b.y:b.y1] = pathing.FREE
        terr, blank = self._terr, self._blank
        for i in b.cells:
            terr[i] = pathing.FREE
            blank[i] = _INF
        for extra in self._extras:      # every cost class: rubble costs nothing
            for i in b.cells:
                extra[i] = 0.0
        jterr = self._jterr
        if jterr is not None:
            for i in b.cells:
                jterr[i] = pathing.FREE
        # Rubble is walkable at once (PATH-6), so paths may change.
        self._path_log.append((pathing.CHEAPER if b.is_wall else pathing.OPENED, b.cells))
        if not b.stats.hidden or self.mechanics.hidden_red_zone:
            self._red_zone(b, -1)
        if b.is_wall:
            self._terrain_version += 1
            self._walls.remove(b)
            # PATH-5: every troop that is after a wall drops it and looks again
            # shortly, so a group pours through the first hole. Wall breakers
            # keep their piece (PATH-7).
            delay = self.mechanics.wall_research_delay_max
            for t in self._ground:
                if t.blocking_wall is not None and t.hp > 0 and t.stats.targets != "walls":
                    self._search_after(t, self._rnd.uniform(0.0, delay))
        else:
            self._box_cache.clear()
            self.destroyed_scored += 1
            self._scored.remove(b)
            self._rubble.append(b)          # MISC-20: what a ruin witch clears
            if b.stats.is_defense or b.awake:
                self._defenses.remove(b)
            if b.stats.resource_target:
                self._resources.remove(b)
            if b in self._air_defenses:
                self._air_defenses.remove(b)
            if b.stats.category == "town_hall":
                self.town_hall_destroyed = True
                for g in self._guardians:
                    if g.hp > 0 and g.stats.hall_rage_speed:
                        # DEF-36: the smasher is enraged for the rest of the battle.
                        g.damage_mult = g.stats.hall_rage_mult
                        g.haste_add = g.stats.hall_rage_speed
            if self._revenge:
                self._revenge_stage()
            if b.stats.death_damage > 0.0:
                # DEF-14: a bomb tower blows up a moment after it falls.
                st = b.stats
                self._blasts.append((self._tick_at(self.time + st.death_delay), b.cx, b.cy,
                                     st.death_radius ** 2, st.death_damage, st.death_air,
                                     st.death_slow, st.death_slow_time, st.death_poison))
            tesla = self._tesla
            if tesla is not None and not tesla.awake and tesla.hp > 0 \
                    and self.destruction_percent >= tesla.stats.wake_at:
                self._wake_tesla(tesla)    # DEF-22: half the base is down
            if self._hidden:
                m = self.mechanics
                share = m.reveal_at_destruction
                if (m.reveal_when_alone and not self._scored) or (share and self.destruction_percent >= share):
                    for h in tuple(self._hidden):
                        self._reveal(h)

    def _look_from_hidden(self) -> None:
        """DEF-12: a hidden building shows itself when an attacking unit is
        within its trigger radius."""
        for b in tuple(self._hidden):
            cx, cy, r2 = b.cx, b.cy, b.stats.trigger_radius ** 2
            for pool in (self._ground, self._air):
                if core.near(pool, cx, cy, r2) if core is not None else \
                        any(t.hp > 0 and (t.x - cx) ** 2 + (t.y - cy) ** 2 <= r2 for t in pool):
                    self._reveal(b)
                    break

    def _reveal(self, b: Building) -> None:
        b.hidden = False
        self._hidden.remove(b)
        self.reveals += 1
        # Back among the targets, in the order of building (ties go to the older).
        for pool, belongs in ((self._scored, True), (self._defenses, b.stats.is_defense or b.awake),
                              (self._resources, b.stats.resource_target)):
            if belongs:
                pool.append(b)
                pool.sort(key=_BUILDING_ID)
        self._box_cache.clear()
        b.search_at = self.time
        if self.damaged is not None:
            self.damaged.append(b)      # the environment draws it now
        if self.mechanics.reveal_retargets:
            # A building that pops up makes every troop look for a target
            # again (wall breakers keep their wall, PATH-7).
            for t in self._live:
                if t.hp > 0 and t.foe is None and not t.stats.heal and t.stats.targets != "walls" \
                        and t.search_at is None:
                    self._search_after(t, 0.0)

    def _damage_troop(self, t: Troop, dmg: float) -> None:
        if t.hp <= 0 or t.under:
            return
        if t.immune or t.shield or t.ward or t.block_until:
            if t.immune > self._tick:
                return                  # the eternal tome (HERO-4)
            if t.block_until > self._tick:
                dmg *= 1.0 - t.block_cut     # an ice block (SPELL-16)
            if t.shield > 0.0:
                # Life gem hit points go first.
                take = dmg if dmg < t.shield else t.shield
                t.shield -= take
                dmg -= take
                if dmg <= 0.0:
                    return
            if t.ward > 0.0:
                # Then an apprentice warden's (HERO-6).
                take = dmg if dmg < t.ward else t.ward
                t.ward -= take
                dmg -= take
                if dmg <= 0.0:
                    return
        t.hp -= dmg
        if t.stats.mites:
            self._yeti_hurt(t, dmg)
        if t.hp <= 0:
            self._kill_troop(t)

    def _kill_troop(self, t: Troop, death_damage: bool = True, effects: bool = True,
                    lost: bool = True) -> None:
        if t.stats.decoy:
            # SPELL-19: a totem is not one of the attacker's units: it just falls.
            t.hp = 0.0
            t.died_at = self._clock[0]
            return
        pet = t.pet
        if pet is not None and pet.egg == 1 and pet.hp > 0 and effects and not t.ejected and not t.defender:
            # MISC-18: his phoenix brings him back, unhurt for a while.
            self._phoenix_revive(t, pet)
            return
        t.died_at = self._clock[0]
        t.hp = 0.0
        st = t.stats
        turns = bool(st.transforms_into) and effects and not t.ejected
        if effects and lost and not turns:
            self.troops_lost += 1       # a clone that runs out of time is not lost
        self._alive -= 1
        self._dirty = True
        if turns:
            self._become(t)             # MISC-13: his hit points ran out: he is a bear now
        if st.dps > 0 or st.transforms_into or st.rubble_summons:
            self._fighters -= 1
        elif st.spawns:
            self._spawners.remove(t)    # MISC-7: a siege barracks lets out no more
        elif st.barrels:
            self._launchers.remove(t)   # MISC-21: a troop launcher throws no more
        if death_damage and st.death_damage > 0:
            # A shot-down balloon crashes; a killed wall breaker's bomb goes off.
            self._splash_buildings(st, t.x, t.y, st.death_radius, st.death_damage)
            if st.death_hits_units:
                # A golem's blast also hurts defending ground units (MISC-2).
                r2 = st.death_radius ** 2
                for d in tuple(self._out):
                    if d.hp > 0 and not d.stats.flying and (d.x - t.x) ** 2 + (d.y - t.y) ** 2 <= r2:
                        self._hurt(d, st.death_damage)
        if death_damage and st.strikes:
            self._death_strikes(t)
        if not effects:
            return                      # a clone that runs out of time: nothing happens
        if st.freeze > 0.0 and not t.ejected:
            self._death_freeze(t.x, t.y, st.freeze_radius, st.freeze)
        if st.splits and not t.ejected:
            self._splits.append((t.x, t.y, st, None))
        if st.mites and t.mites_out < st.mites and not t.ejected:
            # MISC-6: the yetimites he still carries come out as he falls.
            self._cargo.append((t.x, t.y, [stats.troop("yetimite", st.level)] * (st.mites - t.mites_out)))
            t.mites_out = st.mites
        if t is self._carrier:
            self._unload(t)
        if st.hero and not t.defender and not t.ejected:
            ab = stats.hero_ability(st.name, st.level, self.attacker_th, self._gear(st.name))
            if ab.defeat_damage > 0.0:
                self._defeat_blast(t, ab)       # HERO-8: the fire heart
        if st.hero and t.pet is not None and t.pet.hp > 0 and t.pet.stats.brainwash \
                and t.pet.cloak > self._tick:
            t.pet.cloak = self._tick        # MISC-23: the jelly's spell breaks when its hero falls
        if st.hero and t.pet is not None and t.pet.hp > 0 and t.pet.stats.rage_time:
            # MISC-11: a mighty yak is enraged when its hero is knocked out.
            ps = t.pet.stats
            self._boost(t.pet, ps.rage_mult, ps.rage_speed, ps.rage_time)
        if st.hero and not t.ability_used and not t.ejected and self.mechanics.hero_auto_ability:
            # An ability that was never used goes off as the hero falls: the
            # part that outlives him (the summoned troops) still happens.
            t.ability_used = True
            ab = stats.hero_ability(st.name, st.level, self.attacker_th, self._gear(st.name))
            self._summons.append((t.x, t.y, ab))
            self.abilities_used.append((st.name, self.time))

    # ------------------------------------------------------- town hall 11

    def _chain(self, st: TroopStats, victim: Building, dmg: float, t: Troop | None = None) -> None:
        """AIR-8: an electro dragon's bolt goes on from its target to the
        nearest building not hit yet, up to `chain_targets` in all, each
        jump weaker. Walls are left out (UNVERIFIED). The buildings it went
        through are recorded in `chain_hits`."""
        hit = {victim.id}
        order = [victim.id]
        self.chain_hits.append((self._tick, t.id if t is not None else -1, order))
        prev = victim
        self._damage_building(victim, dmg)
        for _ in range(st.chain_targets - 1):
            dmg *= 1.0 - st.chain_decay
            best, best_key = None, None
            for b in self._buildings_near(prev.cx, prev.cy, st.chain_distance):
                if b.is_wall or b.hidden or b.id in hit:
                    continue
                key = (b.dist_to(prev.cx, prev.cy), -b.stats.hp, b.id)
                if best_key is None or key < best_key:
                    best, best_key = b, key
            if best is None:
                return
            hit.add(best.id)
            order.append(best.id)
            self._damage_building(best, dmg)
            prev = best

    def _pierce(self, t: Troop, victim: Building, dmg: float) -> None:
        """A super archer's arrow flies from her through her target on to
        `pierce` tiles and hits every building (not walls) it crosses."""
        sx, sy = t.x, t.y
        gx, gy = victim.cx, victim.cy
        dx, dy = gx - sx, gy - sy
        d = math.hypot(dx, dy)
        hit = {victim.id}
        self._damage_building(victim, dmg)
        if d < _EPS:
            return
        ux, uy = dx / d, dy / d
        occ, buildings = self._occ, self.buildings
        k, n = 1, int(t.stats.pierce / 0.25)
        while k <= n:
            x, y = sx + ux * 0.25 * k, sy + uy * 0.25 * k
            k += 1
            if 0.0 <= x < MAP_SIZE and 0.0 <= y < MAP_SIZE:
                bid = occ[(int(x) + 1) * _S + int(y) + 1]
                if bid >= 0 and bid not in hit:
                    hit.add(bid)
                    b = buildings[bid]
                    if b.hp > 0 and not b.is_wall:
                        self._damage_building(b, dmg)

    def _slow_defense(self, b: Building, share: float, seconds: float) -> None:
        """DEF-21: an ice golem's hit: the defense shoots `share` less often."""
        until = self._tick + int(round(seconds / TICK))
        if b.chill_until <= self._tick:
            self._chilled.append(b)
        b.chill = max(b.chill, share)
        b.chill_until = max(b.chill_until, until)

    def _death_freeze(self, px: float, py: float, r: float, seconds: float) -> None:
        """DEF-21: a dying ice golem freezes the defenses (any part of the
        footprint inside) and the base's units (center inside) around it,
        like a freeze spell, and does no damage."""
        n = int(round(seconds / TICK))
        for b in self._buildings_near(px, py, r):
            if (b.stats.is_defense or b.awake) and not b.hidden:
                b.stun = max(b.stun, seconds)
        r2 = r * r
        until = self._tick + n
        for d in self._out:
            if d.hp > 0 and (d.x - px) ** 2 + (d.y - py) ** 2 <= r2 and d.frozen < until:
                d.fire_tick += until - max(d.frozen, self._tick)
                d.frozen = until

    def _death_strikes(self, t: Troop) -> None:
        """AIR-8: a dying electro dragon's bolts land at random spots near it."""
        st = t.stats
        rnd = self._rnd
        for _ in range(st.strikes):
            a = rnd.uniform(0.0, 2.0 * math.pi)
            r = st.strike_radius * math.sqrt(rnd.random())
            bx, by = t.x + r * math.cos(a), t.y + r * math.sin(a)
            self.death_bolts.append((self._tick, t.id, bx, by))
            for b in self._buildings_near(bx, by, st.strike_area):
                if not b.is_wall:
                    self._damage_building(b, st.strike_damage)

    def _follow(self, t: Troop) -> bool:
        """HERO-4: the Grand Warden goes for the building that the most
        housing space of the other attacking troops near him is after."""
        r2 = t.stats.search_radius ** 2
        weight: dict[int, float] = {}
        for u in self._live:
            b = u.target
            if (u is not t and u.hp > 0 and b is not None and b.hp > 0 and not b.is_wall
                    and not u.stats.hero and (u.x - t.x) ** 2 + (u.y - t.y) ** 2 <= r2):
                weight[b.id] = weight.get(b.id, 0.0) + u.stats.housing
        if not weight:
            return False
        bid = min(weight, key=lambda i: (-weight[i], i))
        b = self.buildings[bid]
        t.target = b
        if not t.stats.flying:
            _, wall, path = self._plan(t, b)
            t.blocking_wall, t.path, t.path_i = wall, path, 0
        return True

    def _warden_aura(self, tick: int) -> None:
        """HERO-4: the life gem's extra hit points and the eternal tome's
        protection, for the units in a Grand Warden's aura."""
        if self._tomes:
            keep = []
            for end, w, linger in self._tomes:
                if end <= tick or w.hp <= 0:
                    continue
                keep.append((end, w, linger))
                r2 = w.stats.aura_radius ** 2
                until = min(tick + linger, end) if linger else end
                for u in self._live if core is None else core.near(self._live, w.x, w.y, r2):
                    if u.hp > 0 and (u.x - w.x) ** 2 + (u.y - w.y) ** 2 <= r2:
                        u.immune = max(u.immune, until, end if u is w else 0)
            self._tomes = keep
        if self._kit is not None and len(self._wardens) == 1:
            w, ab = self._wardens[0]
            if w.hp > 0 and ab.aura_hp_percent > 0.0:
                gemmed = core.gems(self._live, self._gemmed, w, w.stats.aura_radius ** 2,
                                   ab.aura_housing or 1 << 30, ab.aura_hp_percent, ab.aura_hp_cap)
                if gemmed is not None:
                    self._gemmed = gemmed
                    return
        inside: set = set()
        for w, ab in self._wardens:
            if w.hp <= 0:
                continue
            if ab.aura_hp_percent <= 0.0:
                continue
            r2 = w.stats.aura_radius ** 2
            near = [u for u in self._live if u is not w and u.hp > 0 and u.id not in inside
                    and (u.x - w.x) ** 2 + (u.y - w.y) ** 2 <= r2]
            near.sort(key=lambda u: (-u.stats.trap_housing, u.id))
            room = ab.aura_housing or 1 << 30
            for u in near:
                if u.stats.trap_housing > room:
                    continue
                room -= u.stats.trap_housing
                inside.add(u.id)
                if u.gem is None:
                    u.gem = w
                    u.shield = min(u.hp * ab.aura_hp_percent / 100.0, ab.aura_hp_cap)
                    self._gemmed.append(u)
        if self._gemmed:
            keep = []
            for u in self._gemmed:
                if u.id in inside and u.hp > 0:
                    keep.append(u)
                else:
                    u.gem = None
                    u.shield = 0.0      # gone when it leaves the aura
            self._gemmed = keep
        if not self._gemmed and not self._tomes and all(w.hp <= 0 for w, _ in self._wardens):
            self._wardens = []

    # ---------------------------------------------------- unit against unit

    def _update_castles(self) -> None:
        """CC-1, CC-2: troops come out of a clan castle one at a time while an
        attacker they can hit is inside its radius."""
        now = self.time
        emptied = False
        for b in self._castles:
            if b.hp <= 0 or not b.garrison:
                emptied = True       # troops still inside a castle that falls are lost
                continue
            if now + _EPS < b.release_at:
                continue
            cx, cy, r2 = b.cx, b.cy, b.stats.trigger_radius ** 2
            # CC-1: summoned skeletons do not bring them out.
            if core is not None:
                ground = any(t.stats.triggers_traps for t in core.near(self._ground, cx, cy, r2))
                air = any(t.stats.triggers_traps for t in core.near(self._air, cx, cy, r2))
            else:
                ground = any(t.hp > 0 and (t.x - cx) ** 2 + (t.y - cy) ** 2 <= r2 and t.stats.triggers_traps
                             for t in self._ground)
                air = any(t.hp > 0 and (t.x - cx) ** 2 + (t.y - cy) ** 2 <= r2 and t.stats.triggers_traps
                          for t in self._air)
            if not (ground or air):
                continue
            left = b.release_group      # DEF-39: a town hall lets out a group at a time
            k = 0
            while k < len(b.garrison) and left > 0:
                st = b.garrison[k]
                if ground or (air and st.hits_air):
                    del b.garrison[k]
                    d = Troop(id=len(self.defenders), stats=st, x=cx, y=cy, hp=st.hp,
                              deployed_at=now, search_at=now, clock=self._clock,
                              defender=True, home=b, leash2=r2, sight2=self.mechanics.cc_search_radius ** 2)
                    d.cooldowns, d.windups = self._countdowns(st)
                    self.defenders.append(d)
                    self._out.append(d)
                    if st.summon:
                        self._witches.append(d)
                        d.summon_tick = self._tick
                    b.release_at = now + self.mechanics.cc_release_interval
                    left -= 1
                else:
                    k += 1
        if emptied:
            self._castles = [b for b in self._castles if b.hp > 0 and b.garrison]

    def _update_defender(self, d: Troop, tick: int) -> None:
        """CC-3: a defending troop chases attackers inside its castle's radius
        and within its own search radius, over walls, and walks back to the
        castle when there is nothing in reach."""
        st = d.stats
        if d.frozen > tick:
            return                      # SPELL-5: frozen, neither moves nor attacks
        home = d.home
        foe = d.foe
        if foe is not None and (foe.hp <= 0 or not self._in_reach(d, foe)):
            foe = d.foe = None
            d.foe_close = False
        if foe is None:
            if self.time + _EPS >= d.search_at:
                d.search_at = self.time + self._search_interval
                if self._kit is not None and d.mold.stats is st:
                    foe = core.foe(self._kit, d, tick)
                else:
                    best = _INF
                    pools = ((self._ground,) if st.hits_ground else ()) + ((self._air,) if st.hits_air else ())
                    for pool in pools:
                        for t in pool:
                            if t.hp > 0:
                                dd = (t.x - d.x) ** 2 + (t.y - d.y) ** 2
                                if dd < best and t.cloak <= tick and self._in_reach(d, t):
                                    best, foe = dd, t
                d.foe = foe
            if foe is None:
                # Back home (a hero goes back to where his hall stood); a
                # skeleton has no home and waits where it is.
                if home is not None and (home.hp > 0 or st.hero or st.guardian):
                    self._step_toward(d, home.cx, home.cy, d.speed * TICK)
                return
        dx, dy = foe.x - d.x, foe.y - d.y
        r = st.range + self._unit_bonus
        if dx * dx + dy * dy <= r * r:
            if not d.foe_close:
                self._come_close(d, tick)
            elif tick >= d.fire_tick:
                self._strike(d, foe)
                d.winding = False
                d.hit_tick = tick
                if d.slow_attack or d.chill:
                    wait = len(d.cooldowns) - 1
                    if d.slow_attack:
                        # Poisoned: a lower attack rate (SPELL-7).
                        wait = int(round(wait / (1.0 - d.slow_attack)))
                    if d.chill:
                        wait = int(round(wait / (1.0 - d.chill)))    # a dark orb's slow
                    d.fire_tick = tick + wait
                else:
                    d.fire_tick = self._next_fire(d, tick)
                self._alert(foe)
            return
        d.foe_close = False
        self._step_toward(d, foe.x, foe.y, d.speed * TICK)

    def _in_reach(self, d: Troop, t: Troop) -> bool:
        home = d.home
        if home is not None and (t.x - home.cx) ** 2 + (t.y - home.cy) ** 2 > d.leash2:
            return False
        return (t.x - d.x) ** 2 + (t.y - d.y) ** 2 <= d.sight2

    def _come_close(self, u: Troop, tick: int) -> None:
        """A unit has just come into range of the enemy unit it is after: its
        first hit lands one wind-up later (U-8)."""
        u.foe_close = True
        u.arrive_tick = tick
        if u.stats.windup > 0.0:
            u.winding = True
            u.fire_tick = tick + len(u.windups) - 1
            u.due = tick + round(u.stats.windup / TICK, 6)
        else:
            u.winding = False
            u.fire_tick = max(tick + 1, u.hit_tick + len(u.cooldowns) - 1)

    def _strike(self, u: Troop, victim: Troop) -> None:
        """One hit of a unit on an enemy unit. Splash reaches the enemy units
        of the same layer around the victim."""
        st = u.stats
        dmg = (self._tantrum(u) if st.tantrum_radius else st.damage_per_hit) * u.damage_mult
        if u.cloak_bonus and u.cloak > self._tick:
            dmg += u.cloak_bonus
        if u.defender and self._rages:
            dmg *= self._tower_rage(u)          # DEF-28: a rage spell tower
        if st.poison_time and victim.defender:
            # TGT-11: a headhunter: more damage to a hero, and her poison.
            if victim.stats.hero:
                dmg *= st.favorite_damage_mult
            self._venom(u, victim)
        if st.log_roll:
            self._log(u, victim, dmg)          # DEF-36: a logger's log
            return
        if st.splash_both and not victim.defender:
            # DEF-36: the smasher's splash reaches both layers.
            vx, vy, r2 = victim.x, victim.y, st.splash_radius ** 2
            for pool in (self._ground, self._air):
                for other in tuple(pool):
                    if other.hp > 0 and (other.x - vx) ** 2 + (other.y - vy) ** 2 <= r2:
                        self._hurt(other, dmg)
            return
        if st.splash_radius > 0:
            if victim.defender:
                pool = self._out
            else:
                pool = self._air if victim.stats.flying else self._ground
            flying = victim.stats.flying
            vx, vy, r2 = victim.x, victim.y, st.splash_radius ** 2
            if st.splash_around:
                vx, vy = u.x, u.y        # a valkyrie: around herself
            for other in tuple(pool):
                if (other.hp > 0 and other.stats.flying == flying
                        and (other.x - vx) ** 2 + (other.y - vy) ** 2 <= r2):
                    self._hurt(other, dmg)
        else:
            self._hurt(victim, dmg)

    def _hurt(self, u: Troop, dmg: float) -> None:
        """Damage to a unit of either side."""
        if not u.defender:
            self._damage_troop(u, dmg)
        elif u.hp > 0:
            u.hp -= dmg
            if u.hp <= 0:
                u.died_at = self._clock[0]
                u.hp = 0.0
                self._out_dirty = True
                st = u.stats
                if st.death_damage > 0 and st.death_hits_units:
                    # A defending golem's blast hurts attacking ground units
                    # (a longshot's air units too, DEF-36).
                    r2 = st.death_radius ** 2
                    for pool in (self._ground, self._air) if st.death_air else (self._ground,):
                        for t in tuple(pool):
                            if t.hp > 0 and (t.x - u.x) ** 2 + (t.y - u.y) ** 2 <= r2:
                                self._damage_troop(t, st.death_damage)
                if st.death_rage_radius:
                    self._death_rage(u)          # DEF-36: a smasher's rage spell
                if st.splits:
                    self._splits.append((u.x, u.y, st, u))
                if st.freeze_defense > 0.0:
                    # A defending ice golem freezes the attacking units around.
                    until = self._tick + int(round(st.freeze_defense / TICK))
                    r2 = st.freeze_radius_defense ** 2
                    for t in self._live:
                        if t.hp > 0 and (t.x - u.x) ** 2 + (t.y - u.y) ** 2 <= r2 and t.frozen < until:
                            t.frozen = until

    def _can_fight(self, t: Troop, d: Troop, d2: float) -> bool:
        """Can an attacking troop take on this defending unit? It has to be
        able to hit it, and a ground troop has to be in range already or have
        a clear straight walk to it: it does not look for a way round walls
        to a unit that will come to it anyway."""
        st = t.stats
        if d.stats.flying and not st.hits_air:
            return False
        if st.targets == "heroes" and d.stats.hero:
            return True                    # a headhunter goes over walls for a hero
        r = st.range + self._unit_bonus
        if st.flying or d2 <= r * r:
            return True
        return pathing.line_clear(self._terr, _CS, (t.x + RING) * _SUB, (t.y + RING) * _SUB,
                                  (d.x + RING) * _SUB, (d.y + RING) * _SUB)

    def _pick_foe(self, t: Troop) -> bool:
        """TGT-5: a troop with no favourite target takes a defending unit
        that is nearer than the nearest building."""
        st = t.stats
        px, py = t.x, t.y
        best, best_d = None, _INF
        for d in self._out:
            if d.hp > 0:
                dd = (d.x - px) ** 2 + (d.y - py) ** 2
                if dd < best_d:
                    best, best_d = d, dd
        if best is None or not self._can_fight(t, best, best_d):
            return False
        if core is not None:
            if core.closer(self._scored, px, py, best_d, st.flying):
                return False
        elif st.flying:
            for b in self._scored:
                if (b.cx - px) ** 2 + (b.cy - py) ** 2 <= best_d:
                    return False
        else:
            for b in self._scored:
                dx = max(b.kx0 - px, 0.0, px - b.kx1)
                dy = max(b.ky0 - py, 0.0, py - b.ky1)
                if dx * dx + dy * dy <= best_d:
                    return False
        self._engage(t, best)
        return True

    def _engage(self, t: Troop, d: Troop) -> None:
        """An attacking troop drops what it is doing and goes for a unit."""
        t.foe = d
        t.foe_close = False
        t.target = t.blocking_wall = t.path = t.waypoint = t.engaged = None
        t.search_at = None
        t.wake = 0

    def _alert(self, victim: Troop) -> None:
        """TGT-8: a defending unit has hit `victim`. Attacking troops near the
        victim that have no favourite target and are not fighting a unit turn
        on a defending unit near themselves."""
        m = self.mechanics
        r2, u2 = m.alert_radius ** 2, m.alert_unit_radius ** 2
        vx, vy = victim.x, victim.y
        fast = self._kit is not None and all(d.mold.stats is d.stats for d in self._out)
        for u in self._live if core is None else core.near(self._live, vx, vy, r2):
            if (u.hp > 0 and u.foe is None and (u.stats.targets == "any" or u.stats.fights_units) and u.stats.dps > 0
                    and (u.x - vx) ** 2 + (u.y - vy) ** 2 <= r2):
                best, best_d = None, u2
                known = fast and u.mold.stats is u.stats
                if known:
                    best = core.rival(self._kit, u, self._out, u2)
                for d in self._out if not known else ():
                    if d.hp > 0:
                        dd = (d.x - u.x) ** 2 + (d.y - u.y) ** 2
                        if dd <= best_d and self._can_fight(u, d, dd):
                            best, best_d = d, dd
                if best is not None:
                    self._engage(u, best)

    def _fight(self, t: Troop, tick: int) -> None:
        """One tick of an attacking troop that is after a defending unit."""
        foe = t.foe
        st = t.stats
        if foe.hp <= 0:
            t.foe = None
            m = self.mechanics
            self._search_after(t, 0.0 if st.hero else
                               self._rnd.uniform(m.retarget_delay_min, m.retarget_delay_max))
            return
        dx, dy = foe.x - t.x, foe.y - t.y
        d2 = dx * dx + dy * dy
        r = st.range + self._unit_bonus
        if d2 <= r * r:
            if not t.foe_close:
                if t.under:
                    self._surface(t)
                self._come_close(t, tick)
            elif tick >= t.fire_tick:
                self._strike(t, foe)
                t.winding = False
                t.hit_tick = tick
                t.fire_tick = self._next_fire(t, tick)
            return
        t.foe_close = False
        if not self._can_fight(t, foe, d2):
            # It walked behind something: back to the buildings.
            t.foe = None
            self._search_after(t, 0.0)
            return
        if st.burrows and not t.under:
            self._burrow(t)
        self._step_toward(t, foe.x, foe.y, t.speed * TICK)
        grid = self._air_trap_grid if st.flying else self._ground_trap_grid
        if grid is not None and st.triggers_traps and not t.under:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
            if traps is not None:
                self._check_traps(t, traps)

    # ------------------------------------------------------------ defenses

    def _update_defense(self, b: Building) -> None:
        if b.stage == 0:
            return                      # DEF-37: a revenge tower before its first stage
        if b.spiky:
            self._spiky_watch(b)        # DEF-40: it never shoots
            return
        if b.beam:
            self._update_inferno(b)
            return
        raw = cd = b.cooldown - TICK
        if cd < _EPS:
            cd = 0.0
        b.cooldown = cd
        if b.stun > 0.0:
            b.stun = b.stun - TICK if b.stun - TICK > _EPS else 0.0
            return
        if b.tower:
            self._update_tower(b)
            return
        if b.sweeper:
            self._update_sweeper(b, cd)
            return
        if b.eagle:
            self._update_eagle(b, cd, raw)
            return
        if b.archers:
            self._update_archers(b, cd, raw)
            return
        if b.volley:
            self._update_artillery(b, cd)
            return
        tgt = b.target
        if self._alive == 0 and not self._totems:
            if tgt is not None:
                b.target = None
            return
        st = b.stats
        cx, cy = b.cx, b.cy
        rmax = b.reach2
        rmin = b.min_reach2

        # Defenses stick to their target until it dies or leaves range (DEF-2).
        if tgt is not None:
            if tgt.hp <= 0:
                tgt = b.target = None
            else:
                dx, dy = tgt.x - cx, tgt.y - cy
                d = dx * dx + dy * dy
                if d > rmax or d < rmin or (b.arc and not self._in_arc(b, tgt)):
                    tgt = b.target = None
        if tgt is None:
            # Look for the nearest troop in range, at most once per interval.
            now = self.time
            if now + _EPS < b.search_at:
                return
            b.search_at = now + self._search_interval
            best = math.inf
            tick = self._tick
            arc = b.arc
            fast = core is not None and not arc and not self._totems
            if fast:
                tgt = core.target(b, tick)
            for pool in b.pools if not fast else ():
                for t in pool:
                    if t.hp > 0:
                        dx, dy = t.x - cx, t.y - cy
                        d = dx * dx + dy * dy
                        if d < best and rmin <= d <= rmax and t.cloak <= tick \
                                and (not arc or self._in_arc(b, t)):
                            best, tgt = d, t
            if self._totems:
                # SPELL-19: a totem is a target for every defense, ground or air.
                for t in self._totems:
                    if t.hp > 0:
                        d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                        if d < best and rmin <= d <= rmax and (not arc or self._in_arc(b, t)):
                            best, tgt = d, t
            if tgt is None:
                return
            b.target = tgt
            # DEF-3: the first shot at a new target comes one wind-up later.
            # Splash defenses in the middle of their cycle keep their rhythm.
            b.windup = 0.0 if st.splash_radius > 0 and cd > 0.0 else st.windup
            return

        w = b.windup
        wound = w > 0.0
        if wound:
            w -= TICK
            if w > _EPS:
                b.windup = w
                return
            b.windup = 0.0
        elif cd > 0.0:
            return
        if st.burst_shots:
            self._burst(b, tgt, raw, wound)      # DEF-34, DEF-35
            return
        self._fire(b, tgt)
        period = st.attack_speed / (1.0 - b.chill) if b.chill else st.attack_speed
        if (b.carry or b.chill) and not wound and raw < 0.0:
            # A period that is not a whole number of ticks (the X-Bow's 0.128 s,
            # a slowed defense): the part of the last tick it had to wait past
            # its time counts toward the next shot, so the rate comes out right.
            period += max(raw, -TICK)
        b.cooldown = period

    def _update_eagle(self, b: Building, cd: float, raw: float) -> None:
        """DEF-19: the eagle artillery sleeps until enough of the army is down,
        then fires bursts of shells at the spot with the most attacking hit
        points around it, a new spot for every burst."""
        st = b.stats
        if self._deployed_weight < st.activation or cd > 0.0 or self._alive == 0:
            return
        if not b.shells:
            now = self.time
            if now + _EPS < b.search_at:
                return
            b.search_at = now + self._search_interval
            b.aim = self._eagle_aim(b)
            if b.aim is None:
                return
            b.shells = st.burst
        tgt = b.aim[2]
        self._shots_fired += 1
        p = Projectile(
            id=self._shots_fired, kind=st.name, x=b.cx, y=b.cy,
            target_x=b.aim[0], target_y=b.aim[1], speed=st.projectile_speed,
            damage=st.damage_per_hit, splash=st.splash_radius, homing=False, target=tgt,
            air=tgt.stats.flying, source=b, fired_at=self.time, both=True,
            shock_radius=st.shock_radius, shock=st.shock_damage,
        )
        if p.speed <= 0.0:
            self._impact(p)
        else:
            self.projectiles.append(p)
        b.shells -= 1
        period = st.attack_speed if b.shells else st.burst_interval - (st.burst - 1) * st.attack_speed
        if b.chill:
            period /= 1.0 - b.chill
        if -TICK + _EPS < raw < 0.0:
            period += raw    # it was waiting for this shot: keep the exact rhythm (0.75 s is 7.5 ticks)
        b.cooldown = period

    def _eagle_aim(self, b: Building) -> tuple | None:
        """(x, y, unit): the attacking unit in reach with the most attacking
        hit points within the shockwave radius of it (ties: deployed first)."""
        cx, cy, rmin, rmax = b.cx, b.cy, b.min_reach2, b.reach2
        tick = self._tick
        units = [t for pool in b.pools for t in pool if t.hp > 0 and not t.under]
        r2 = b.stats.shock_radius ** 2
        if core is not None:
            best = core.thickest(units, cx, cy, rmin, rmax, tick, r2)
            return None if best is None else (best.x, best.y, best)
        best, best_score = None, -1.0
        for t in units:
            d = (t.x - cx) ** 2 + (t.y - cy) ** 2
            if d < rmin or d > rmax or t.cloak > tick:
                continue
            score = 0.0
            for u in units:
                if (u.x - t.x) ** 2 + (u.y - t.y) ** 2 <= r2:
                    score += u.hp
            if score > best_score:
                best, best_score = t, score
        return None if best is None else (best.x, best.y, best)

    def _update_inferno(self, b: Building) -> None:
        """DEF-16: an inferno tower. Its beam hits every `attack_speed`
        seconds with no shot in flight. Single mode: one target, the damage
        per second steps up to `dps2` and `dps3` the longer the beam stays on
        it; a new target, a lightning bolt or a freeze starts it over.
        Multi mode: up to `max_targets` targets, each at `dps`. Targets are
        taken nearest first (ties: the one deployed first) and kept while
        they live and stay in range (DEF-2)."""
        raw = cd = b.cooldown - TICK
        if cd < _EPS:
            cd = 0.0
        b.cooldown = cd
        if b.stun > 0.0:
            b.stun = b.stun - TICK if b.stun - TICK > _EPS else 0.0
            b.ramp_at = -1.0
            return
        st = b.stats
        if self._alive == 0 and not self._totems:
            b.target = None
            b.beams = ()
            return
        cx, cy, rmax = b.cx, b.cy, b.reach2
        tick = self._tick
        now = self.time
        if st.multi:
            beams = tuple(t for t in b.beams if t.hp > 0 and t.cloak <= tick
                          and (t.x - cx) ** 2 + (t.y - cy) ** 2 <= rmax)
            if len(beams) < st.max_targets and now + _EPS >= b.search_at:
                b.search_at = now + self._search_interval
                near = []
                for pool in (*b.pools, self._totems) if self._totems else b.pools:
                    for t in pool:
                        if t.hp > 0 and t.cloak <= tick and t not in beams:
                            d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                            if d <= rmax:
                                near.append((d, t.id, t))
                if near:
                    near.sort(key=lambda e: (e[0], e[1]))
                    if not beams:
                        b.windup = st.windup
                    beams += tuple(t for _, _, t in near[:st.max_targets - len(beams)])
            b.beams = beams
            b.target = tgt = beams[0] if beams else None
            if tgt is None:
                return
        else:
            tgt = b.target
            if tgt is not None and (tgt.hp <= 0 or (tgt.x - cx) ** 2 + (tgt.y - cy) ** 2 > rmax):
                tgt = b.target = None
            if tgt is None:
                if now + _EPS < b.search_at:
                    return
                b.search_at = now + self._search_interval
                best = math.inf
                fast = core is not None and not self._totems
                if fast:
                    tgt = core.target(b, tick)
                for pool in () if fast else (*b.pools, self._totems):
                    for t in pool:
                        if t.hp > 0 and t.cloak <= tick:
                            d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                            if d < best and d <= rmax:
                                best, tgt = d, t
                if tgt is None:
                    return
                b.target = tgt
                b.windup = st.windup
                b.ramp_at = -1.0
                return
        w = b.windup
        wound = w > 0.0
        if wound:
            w -= TICK
            if w > _EPS:
                b.windup = w
                return
            b.windup = 0.0
        elif cd > 0.0:
            return
        boost = 1.0 + b.rage_boost if b.raged_until > tick else 1.0      # DEF-28
        if st.multi:
            dmg = st.dps * st.attack_speed * boost
            for t in beams:
                self._damage_troop(t, dmg)
        else:
            if b.ramp_at < 0.0:
                b.ramp_at = now
            on = now - b.ramp_at + _EPS
            t1, t2 = st.ramp_times
            dps = st.dps3 if on >= t2 else st.dps2 if on >= t1 else st.dps
            self._damage_troop(tgt, dps * st.attack_speed * boost)
        period = st.attack_speed / (1.0 - b.chill) if b.chill else st.attack_speed
        if not wound and raw < 0.0:
            period += max(raw, -TICK)      # 0.128 s is not a whole number of ticks
        b.cooldown = period

    def _update_sweeper(self, b: Building, cd: float) -> None:
        """DEF-11: an air sweeper turns, within its cone, to the nearest air
        troop in range and blows it back every few seconds."""
        tgt = b.target
        if tgt is not None and (tgt.hp <= 0 or not self._in_cone(b, tgt)):
            tgt = b.target = None
        if tgt is None:
            now = self.time
            if now + _EPS < b.search_at:
                return
            b.search_at = now + self._search_interval
            best = _INF
            cx, cy = b.cx, b.cy
            tick = self._tick
            for t in self._air:
                if t.hp > 0:
                    d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                    if d < best and t.cloak <= tick and self._in_cone(b, t):
                        best, tgt = d, t
            if tgt is None:
                return
            b.target = tgt
            b.windup = b.stats.windup       # DEF-3
            return
        w = b.windup
        if w > 0.0:
            w -= TICK
            if w > _EPS:
                b.windup = w
                return
            b.windup = 0.0
        elif cd > 0.0:
            return
        self._gust(b, tgt)
        b.cooldown = b.stats.attack_speed

    @staticmethod
    def _turn(a: float, b: float) -> float:
        """Smallest angle between two directions, radians."""
        d = abs(a - b) % (2.0 * math.pi)
        return 2.0 * math.pi - d if d > math.pi else d

    def _in_cone(self, b: Building, t: Troop) -> bool:
        """Can the sweeper turn to this troop: in range and no more than half
        its cone away from where it faces?"""
        dx, dy = t.x - b.cx, t.y - b.cy
        d = dx * dx + dy * dy
        if d > b.reach2 or d < b.min_reach2:
            return False
        return self._turn(math.atan2(dy, dx), b.facing) <= math.radians(b.stats.cone) / 2 + 1e-9

    def _gust(self, b: Building, tgt: Troop) -> None:
        """Blow every air troop in the narrow arc around the target straight
        away from the sweeper. The blind spot only counts for choosing the
        target: the blast also takes a troop that is nearer than that."""
        st = b.stats
        cx, cy = b.cx, b.cy
        aim = math.atan2(tgt.y - cy, tgt.x - cx)
        half = math.radians(st.gust_arc) / 2 + 1e-9
        lo, hi = -float(RING), float(MAP_SIZE + RING) - 1e-6
        self.gusts.append((self.time, b.id, aim))
        for t in self._air:
            if t.hp <= 0:
                continue
            dx, dy = t.x - cx, t.y - cy
            d2 = dx * dx + dy * dy
            if d2 > b.reach2 or d2 < 1e-12 or self._turn(math.atan2(dy, dx), aim) > half:
                continue
            d = math.sqrt(d2)
            t.x = min(max(t.x + dx / d * st.push, lo), hi)
            t.y = min(max(t.y + dy / d * st.push, lo), hi)
            t.wake = 0          # it may have been blown out of range of its target

    # -------------------------------------------------------------- healers

    def _update_healer(self, t: Troop, tick: int) -> None:
        """AIR-4: a healer flies to a ground troop of her own side and heals
        the troops around it; she has no target among the buildings."""
        st = t.stats
        patient = t.patient
        if patient is not None and patient.hp <= 0:
            patient = t.patient = None
            t.foe_close = False
        if self.time + _EPS >= t.search_at:
            t.search_at = self.time + self._search_interval
            best = self._heal_target(t, patient)
            if best is not patient:
                patient = t.patient = best
                t.foe_close = False
        if patient is None:
            return
        dx, dy = patient.x - t.x, patient.y - t.y
        r = st.range + self._air_bonus
        if dx * dx + dy * dy <= r * r:
            if not t.foe_close:
                self._come_close(t, tick)
            elif tick >= t.fire_tick:
                self._heal_pulse(t, patient, tick)
                t.winding = False
                t.hit_tick = tick
                t.fire_tick = self._next_fire(t, tick)
            return
        t.foe_close = False
        self._step_toward(t, patient.x, patient.y, (st.speed + t.speed_add) * TICK)
        grid = self._air_trap_grid
        if grid is not None:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
            if traps is not None:
                self._check_traps(t, traps)

    def _heal_target(self, t: Troop, current: Troop | None) -> Troop | None:
        """AIR-5: the map is scored in areas by the housing space of the
        damaged ground troops in each; a healer goes for the best area (the
        nearest of equals) and leaves the troop she is on only for an area
        that is clearly better."""
        size = self.mechanics.healer_area
        if self._heal_areas[0] != self._tick:
            areas: dict = {}
            for u in self._ground:
                if 0 < u.hp < u.stats.hp and not u.stats.siege and not u.stats.spawns:
                    key = (int((u.x + RING) / size), int((u.y + RING) / size))
                    area = areas.get(key)
                    if area is None:
                        areas[key] = [u.stats.trap_housing or 1, [u]]
                    else:
                        area[0] += u.stats.trap_housing or 1
                        area[1].append(u)
            self._heal_areas = (self._tick, areas)
        areas = self._heal_areas[1]
        if not areas:
            # Nobody is hurt: stay, or go to the nearest ground troop.
            if current is not None:
                return current
            best, best_d = None, _INF
            for u in self._ground:
                if u.hp > 0 and not u.stats.siege and not u.stats.spawns:
                    d = (u.x - t.x) ** 2 + (u.y - t.y) ** 2
                    if d < best_d:
                        best, best_d = u, d
            return best
        best_key, best_score, best_d = None, 0, _INF
        for key, area in areas.items():
            mx, my = (key[0] + 0.5) * size - RING, (key[1] + 0.5) * size - RING
            d = (mx - t.x) ** 2 + (my - t.y) ** 2
            if area[0] > best_score or (area[0] == best_score and d < best_d):
                best_key, best_score, best_d = key, area[0], d
        if current is not None:
            key = (int((current.x + RING) / size), int((current.y + RING) / size))
            here = areas.get(key)
            if key == best_key or best_score < self.mechanics.healer_switch_factor * (here[0] if here else 0):
                return current
        mx, my = (best_key[0] + 0.5) * size - RING, (best_key[1] + 0.5) * size - RING
        return min(areas[best_key][1], key=lambda u: (u.x - mx) ** 2 + (u.y - my) ** 2)

    def _heal_pulse(self, healer: Troop, patient: Troop, tick: int) -> None:
        """One pulse: every ground troop of the attacker around the patient
        gets hit points back, a hero less, and less from each healer after the
        second on the same troop (AIR-6)."""
        st = healer.stats
        r2 = st.splash_radius ** 2
        px, py = patient.x, patient.y
        stack = self.mechanics.heal_stack
        stale = 2 * (len(healer.cooldowns) - 1)     # two pulse periods
        hid = healer.id
        for u in self._ground:
            if u.hp > 0 and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2:
                marks = u.healers
                if marks is None:
                    marks = u.healers = {}
                for k in [k for k, last in marks.items() if tick - last > stale]:
                    del marks[k]
                marks[hid] = tick                   # keeps her place in the order of arrival
                rank = list(marks).index(hid)
                share = stack[rank] if rank < len(stack) else stack[-1]
                full = u.stats.hp
                if u.hp < full and share > 0.0 and not u.stats.siege and not u.stats.spawns:
                    # An enraged healer heals that much more (SPELL-3).
                    gain = (st.heal_hero if u.stats.hero else st.heal) * share * healer.damage_mult
                    u.hp = min(u.hp + gain, full)

    def _fire(self, b: Building, tgt: Troop) -> None:
        """Launch a defense's shot at a troop (DEF-4)."""
        st = b.stats
        self._shots_fired += 1
        dmg = st.damage_per_hit
        if b.raged_until > self._tick:
            dmg *= 1.0 + b.rage_boost          # DEF-28: a rage spell tower
        if st.bonus_percent:
            dmg += tgt.stats.hp * st.bonus_percent / 100.0    # DEF-27: the monolith
        if st.line_targets:
            self._spit(b, tgt, dmg)            # DEF-35: a firespitter's fireball
            return
        if st.chain_flat:
            self._zap(b, tgt, dmg)             # DEF-38: a super wizard tower's bolt
            return
        p = Projectile(
            id=self._shots_fired, kind=st.name, x=b.cx, y=b.cy,
            target_x=tgt.x, target_y=tgt.y, speed=st.projectile_speed,
            damage=dmg, splash=st.splash_radius,
            homing=st.projectile_homing, target=tgt, air=tgt.stats.flying,
            source=b, fired_at=self.time, cone=st.scatter_cone > 0.0,
        )
        if st.chain_targets > 1:
            p.bounce, p.bounce_reach = dmg * (1.0 - st.chain_decay), st.chain_distance   # DEF-30
        if st.fire_dps:
            p.pool = True                      # DEF-33
        if p.speed <= 0.0:
            self._impact(p)       # no travel time: it lands now
        else:
            self.projectiles.append(p)

    def _update_projectiles(self) -> None:
        landed = False
        for p in self.projectiles if self._kit is None else self._arriving():
            tgt = p.target
            if p.homing or p.splash <= 0.0:
                if tgt.hp > 0:
                    p.target_x, p.target_y = tgt.x, tgt.y
                elif p.splash <= 0.0:
                    # U-11: a single-target shot whose target died is wasted.
                    p.spent = landed = True
                    continue
            dx, dy = p.target_x - p.x, p.target_y - p.y
            d = math.sqrt(dx * dx + dy * dy)
            step = p.speed * TICK
            if d <= step:
                p.x, p.y = p.target_x, p.target_y
                self._impact(p)
                p.spent = landed = True
            else:
                f = step / d
                p.x += dx * f
                p.y += dy * f
        if landed:
            self.projectiles[:] = [p for p in self.projectiles if not p.spent]

    def _arriving(self):
        """The shots that land or are wasted this tick; _core.c moves the others on."""
        shots, fly = self.projectiles, core.shots
        i = fly(shots, 0)
        while i >= 0:
            yield shots[i]
            i = fly(shots, i + 1)

    def _impact(self, p: Projectile) -> None:
        """A shot arrives: single-target shots hit their target, splash hits
        every troop within the radius of the impact point that is on the same
        layer as the troop it was fired at (DEF-5)."""
        r = p.splash
        if r <= 0.0:
            self._damage_troop(p.target, p.damage)
            if p.bounce:
                self._ricochet(p)
            if p.pool:
                st = p.source.stats
                self._pools.append([self._tick + int(round(st.fire_time / TICK)), p.target_x, p.target_y,
                                    st.fire_radius ** 2, st.fire_dps, st.fire_ramp])
            return
        px, py, r2, dmg = p.target_x, p.target_y, r * r, p.damage
        if p.cone:
            self._scatter(p)
            return
        if p.both:
            # An eagle artillery shell: both layers, and the shockwave around.
            s2, shock = p.shock_radius ** 2, p.shock
            for pool in (self._ground, self._air):
                for t in tuple(pool):
                    if t.hp > 0:
                        d = (t.x - px) ** 2 + (t.y - py) ** 2
                        if d <= r2:
                            self._damage_troop(t, dmg)
                        elif d <= s2:
                            self._damage_troop(t, shock)
            return
        for t in (self._air if p.air else self._ground):
            if t.hp > 0 and (t.x - px) ** 2 + (t.y - py) ** 2 <= r2:
                self._damage_troop(t, dmg)
        if self._totems:
            for t in tuple(self._totems):      # SPELL-19: a totem is in no pool
                if t.hp > 0 and (t.x - px) ** 2 + (t.y - py) ** 2 <= r2:
                    self._damage_troop(t, dmg)

    def _scatter(self, p: Projectile) -> None:
        """DEF-24: a scattershot's rock lands. Its target takes the full hit;
        the units of the same layer in the cone behind the target (seen from
        the scattershot) take less the further back they are: from the full
        hit down to `inner_min` over the first `scatter_inner` tiles, then
        from `outer_max` down to `outer_min` at `scatter_outer` tiles. A unit
        exactly where the target is counts as in the cone (ASSUMPTION)."""
        st = p.source.stats
        px, py, full = p.target_x, p.target_y, p.damage
        tgt = p.target
        if tgt is not None and tgt.hp > 0:
            self._damage_troop(tgt, full)
        ux, uy = px - p.source.cx, py - p.source.cy
        n = math.hypot(ux, uy)
        if n < _EPS:
            return
        ux, uy = ux / n, uy / n
        cos_half = math.cos(math.radians(st.scatter_cone / 2.0))
        inner, outer = st.scatter_inner, st.scatter_outer
        pools = (self._ground, self._air) if st.scatter_both else (self._air if p.air else self._ground,)
        for t in [u for pool in pools for u in pool]:
            if t is tgt or t.hp <= 0:
                continue
            dx, dy = t.x - px, t.y - py
            d = math.sqrt(dx * dx + dy * dy)
            if d > outer + _EPS:
                continue
            if d > _EPS and dx * ux + dy * uy < d * cos_half - _EPS:
                continue                  # beside or in front of the target
            if d <= inner:
                dmg = full + (st.inner_min - full) * d / inner
            else:
                dmg = st.outer_max + (st.outer_min - st.outer_max) * (d - inner) / (outer - inner)
            self._damage_troop(t, dmg)

    def _ricochet(self, p: Projectile) -> None:
        """DEF-30: a ricochet cannon's ball bounces from its target to the
        nearest other live, visible unit of the same layer within
        `bounce_reach` tiles of where the target was hit (ties: the one
        deployed first), which may be out of the cannon's range."""
        first = p.target
        px, py = p.target_x, p.target_y
        tick = self._tick
        st = p.source.stats if p.source is not None else None
        # DEF-37: a revenge tower's ball in its last stage bounces twice, each
        # time from the unit it hit last and weaker again.
        left = st.chain_targets - 1 if st is not None and st.stage_at else 1
        hit, dmg = [first], p.bounce
        while left > 0:
            best, near = p.bounce_reach * p.bounce_reach + _EPS, None
            for t in (self._air if p.air else self._ground):
                if t.hp > 0 and t.cloak <= tick and t not in hit:
                    d = (t.x - px) ** 2 + (t.y - py) ** 2
                    if d < best:
                        best, near = d, t
            if near is None:
                break
            px, py = near.x, near.y
            self._damage_troop(near, dmg)
            self.ricochets.append((tick, p.source.id if p.source else -1, hit[-1].id, near.id))
            hit.append(near)
            dmg *= 1.0 - st.chain_decay if st is not None else 0.0
            left -= 1

    def _update_archers(self, b: Building, cd: float, raw: float) -> None:
        """DEF-31: a multi-archer tower. Its archers keep their targets while
        they live, stay in range and can be seen (DEF-2), and take the
        nearest new ones (ties: the one deployed first) up to one each. Every
        `attack_speed` seconds each archer shoots: with three targets one
        arrow each, with two the closer gets two, with one it gets all."""
        st = b.stats
        if self._alive == 0 and not self._totems:
            b.target = None
            b.beams = ()
            return
        cx, cy, rmax, rmin = b.cx, b.cy, b.reach2, b.min_reach2
        tick = self._tick
        now = self.time
        beams = tuple(t for t in b.beams if t.hp > 0 and t.cloak <= tick
                      and rmin <= (t.x - cx) ** 2 + (t.y - cy) ** 2 <= rmax)
        if len(beams) < st.archers and now + _EPS >= b.search_at:
            b.search_at = now + self._search_interval
            near = []
            for pool in (*b.pools, self._totems) if self._totems else b.pools:
                for t in pool:
                    if t.hp > 0 and t.cloak <= tick and t not in beams:
                        d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                        if rmin <= d <= rmax:
                            near.append((d, t.id, t))
            if near:
                near.sort(key=lambda e: (e[0], e[1]))
                if not beams:
                    b.windup = st.windup     # DEF-3: a first target after none
                beams += tuple(t for _, _, t in near[:st.archers - len(beams)])
        b.beams = beams
        b.target = beams[0] if beams else None
        if not beams:
            return
        w = b.windup
        wound = w > 0.0
        if wound:
            w -= TICK
            if w > _EPS:
                b.windup = w
                return
            b.windup = 0.0
        elif cd > 0.0:
            return
        k = len(beams)
        if k == 1:
            shots = beams * st.archers
        else:
            ranked = sorted(beams, key=lambda t: ((t.x - cx) ** 2 + (t.y - cy) ** 2, t.id))
            shots = tuple(ranked[i % k] for i in range(st.archers))
        for t in shots:
            self._fire(b, t)
        period = st.attack_speed / (1.0 - b.chill) if b.chill else st.attack_speed
        if (b.carry or b.chill) and not wound and raw < 0.0:
            period += max(raw, -TICK)
        b.cooldown = period

    # --------------------------------------------------------------- traps

    def _trip_traps(self, t: Troop) -> None:
        if not t.stats.triggers_traps:
            return
        grid = self._air_trap_grid if t.stats.flying else self._ground_trap_grid
        if grid is not None:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
            if traps is not None:
                self._check_traps(t, traps)

    def _check_traps(self, t: Troop, traps: list[Trap]) -> None:
        if t.cloak > self._tick and t.stats.brainwash:
            return                          # MISC-23: an angry jelly under its spell
        for trap in traps:
            if trap.state == ARMED:
                r = trap.stats.trigger_radius
                if t.stats.trap_housing < trap.stats.min_housing:
                    continue        # TRAP-5: too small for a seeking air mine
                if (t.x - trap.cx) ** 2 + (t.y - trap.cy) ** 2 <= r * r:
                    if trap.stats.group_housing and self._crowd(trap) < trap.stats.group_housing:
                        continue    # TRAP-9: not enough of them yet for a giga bomb
                    trap.state = TRIGGERED
                    trap.timer = trap.stats.delay
                    trap.target = t
                    trap.triggered_at = self.time
                    self._active_traps.append(trap)

    def _update_traps(self) -> None:
        for trap in self._active_traps:
            if trap.stats.spawned:
                self._skeleton_trap(trap)
                continue
            if trap.stats.duration > 0.0:
                self._tornado(trap)
                continue
            if trap.timer > _EPS:
                trap.timer -= TICK
                if trap.timer > _EPS:
                    continue
            st = trap.stats
            if st.speed > 0:
                self._fly_air_bomb(trap)
            elif st.capacity > 0:
                self._spring(trap)
            elif st.knockback:
                self._giga_bomb(trap)
            else:
                self._explode(trap, trap.cx, trap.cy)
        self._active_traps = [t for t in self._active_traps if t.state == TRIGGERED]

    def _tornado(self, trap: Trap) -> None:
        """TRAP-8: for its duration the tornado hurts every attacking unit
        around it a little each tick and pulls it toward its center."""
        st = trap.stats
        ticks = int(round(st.duration / TICK))
        if not trap.left:
            trap.left = ticks
        dmg = st.total_damage / ticks
        cx, cy, r2 = trap.cx, trap.cy, st.splash_radius ** 2
        for pool, air in ((self._ground, False), (self._air, True)):
            for t in tuple(pool):
                if t.hp <= 0 or t.under:
                    continue
                dx, dy = cx - t.x, cy - t.y
                d2 = dx * dx + dy * dy
                if d2 > r2:
                    continue
                self._damage_troop(t, dmg)
                if t.hp <= 0 or d2 < _EPS:
                    continue
                weight = 1 if t.stats.siege else min(5, max(1, math.ceil(t.stats.trap_housing / 3)))
                step = st.pull / weight * (st.air_pull if air else 1.0) * TICK
                d = math.sqrt(d2)
                f = step / d if step < d else 1.0
                nx, ny = t.x + dx * f, t.y + dy * f
                if air or self._open_cell(nx, ny):
                    t.x, t.y = nx, ny
                    if t.wake > self._tick + 1:
                        t.wake = self._tick + 1     # it was waiting: let it see it moved
        trap.left -= 1
        if trap.left <= 0:
            trap.state = SPENT

    def _skeleton_trap(self, trap: Trap) -> None:
        """TRAP-3: `delay` after it is set off the first skeleton comes out,
        then one every `spawn_interval` seconds. They are defending units of
        the trap's layer with no home: they go for the nearest attacking unit
        of that layer within the clan castle search radius (UNVERIFIED) and
        wait where they are when there is none."""
        st = trap.stats
        k = st.spawned - trap.left if trap.left else 0
        if self.time + _EPS < trap.triggered_at + st.delay + k * st.spawn_interval:
            return
        if not trap.left:
            trap.left = st.spawned
        unit = stats.trap_skeleton(st.spawn_level, trap.air, st.air_speed)
        while trap.left and self.time + _EPS >= trap.triggered_at + st.delay + (st.spawned - trap.left) * st.spawn_interval:
            d = Troop(id=len(self.defenders), stats=unit, x=trap.cx, y=trap.cy, hp=unit.hp,
                      deployed_at=self.time, search_at=self.time, clock=self._clock, defender=True,
                      home=None, leash2=_INF, sight2=self.mechanics.cc_search_radius ** 2)
            d.cooldowns, d.windups = self._countdowns(unit)
            self.defenders.append(d)
            self._out.append(d)
            trap.left -= 1
        if not trap.left:
            trap.state = SPENT

    def _explode(self, trap: Trap, px: float, py: float) -> None:
        st = trap.stats
        r2 = st.splash_radius ** 2
        pools = ((self._ground,) if st.hits_ground else ()) + ((self._air,) if st.hits_air else ())
        for pool in pools:
            for t in pool:
                if t.hp > 0 and (t.x - px) ** 2 + (t.y - py) ** 2 <= r2:
                    self._damage_troop(t, st.damage)
        trap.state = SPENT

    def _spring(self, trap: Trap) -> None:
        """Throw the biggest troop standing on the trap off the map."""
        st = trap.stats
        r2 = st.trigger_radius ** 2
        best, best_key = None, None
        for t in self._ground:
            if t.hp > 0 and not t.under:      # a miner underground is out of its reach
                d = (t.x - trap.cx) ** 2 + (t.y - trap.cy) ** 2
                if d <= r2:
                    key = (-t.stats.trap_housing, d, t.id)
                    if best_key is None or key < best_key:
                        best, best_key = t, key
        if best is None:
            # Everyone ran past before it sprang: it stays armed.
            trap.state = ARMED
            trap.target = None
            return
        trap.target = best
        if best.stats.trap_housing <= st.capacity and not best.stats.siege:
            best.ejected = True
            self._kill_troop(best, death_damage=best.stats.mega_bomb)
        else:
            # Too big to throw: it takes the trap's damage, a hero or a siege
            # machine half (TRAP-4).
            self._damage_troop(best, st.damage * 0.5 if best.stats.hero or best.stats.siege else st.damage)
        trap.state = SPENT

    def _fly_air_bomb(self, trap: Trap) -> None:
        """Chase the troop that set it off (or the spot where it died)."""
        tgt = trap.target
        step = trap.stats.speed * TICK
        dx, dy = tgt.x - trap.px, tgt.y - trap.py
        d = math.hypot(dx, dy)
        if d <= step:
            trap.px, trap.py = tgt.x, tgt.y
            if trap.stats.splash_radius > 0.0:
                self._explode(trap, trap.px, trap.py)
            else:
                # TRAP-5: a seeking air mine hits the one unit it went for
                # (nothing if that unit died on the way).
                if tgt.hp > 0:
                    self._damage_troop(tgt, trap.stats.damage)
                trap.state = SPENT
        else:
            trap.px += dx / d * step
            trap.py += dy / d * step

    # -------------------------------------------------------------- spells

    def _pulse_spells(self, tick: int) -> None:
        """Lasting spells act again every few ticks until their pulses run out."""
        over = False
        for spell in self._spells:
            if tick >= spell[3]:
                self._spell_pulse(spell[0], spell[1], spell[2], spell[5])
                spell[3] = tick + max(1, int(round(spell[0].pulse_interval / TICK)))
                spell[4] -= 1
                if spell[4] <= 0:
                    over = True
                    if spell[0].effect == "quake":
                        self._quaking -= 1
        if over:
            self._spells = [spell for spell in self._spells if spell[4] > 0]

    def _spell_pulse(self, sp: SpellStats, px: float, py: float, cast: int = 0) -> None:
        if sp.effect == "clone":
            self._clone_pulse(sp, px, py, cast)
        elif sp.effect == "quake":
            self._quake_pulse(sp, px, py, cast)
        elif sp.effect == "poison":
            self._poison_pulse(sp, px, py)
        elif sp.effect == "angry":
            self._anger_pulse(sp, px, py)
        elif sp.effect == "heal":
            # SPELL-2: every troop of the attacker whose center is inside,
            # ground or air; a hero gets a share.
            r2 = sp.radius * sp.radius
            for pool in (self._ground, self._air):
                for u in pool:
                    if 0 < u.hp < u.stats.hp and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2 and not u.stats.siege:
                        gain = sp.heal * sp.hero_factor if u.stats.hero else sp.heal
                        u.hp = min(u.hp + gain, u.stats.hp)
        elif sp.effect == "rage":
            # SPELL-3: every troop of the attacker inside is boosted for a
            # moment; the next pulse renews it. SPELL-11: boosts do not add up,
            # and a troop with a favorite target gets half the speed.
            r2 = sp.radius * sp.radius
            half = sp.speed_add * self.mechanics.rage_favorite_speed
            share = sp.hero_factor
            for pool in (self._ground, self._air):
                for u in pool:
                    if u.hp > 0 and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2 and not u.stats.siege:
                        st = u.stats
                        if st.hero:
                            # A hero gets a share of both boosts.
                            self._boost(u, 1.0 + (sp.damage_mult - 1.0) * share, sp.speed_add * share,
                                        sp.boost_time)
                        else:
                            self._boost(u, sp.damage_mult, sp.speed_add if st.targets == "any" else half,
                                        sp.boost_time)
        elif sp.effect == "invisibility":
            # SPELL-13: every attacking unit inside cannot be seen for a short
            # while; the next pulse renews it.
            r2 = sp.radius * sp.radius
            tick = self._tick
            until = tick + max(1, math.ceil(sp.cloak_time / TICK - 1e-9))
            for pool in (self._ground, self._air):
                for u in pool:
                    if u.hp > 0 and u.cloak < until and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2 \
                            and not u.stats.siege:
                        seen = u.cloak <= tick
                        u.cloak = until
                        if seen:
                            self._let_go(u)
        elif sp.effect == "haste":
            # SPELL-9: like rage, speed only; a hero and a troop with a
            # favorite target get half. It adds to a rage's speed (an
            # assumption); two hastes do not add up (SPELL-11).
            r2 = sp.radius * sp.radius
            until = self._tick + int(round(sp.boost_time / TICK))
            for pool in (self._ground, self._air):
                for u in pool:
                    if u.hp > 0 and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2 and not u.stats.siege:
                        st = u.stats
                        add = sp.speed_add * (sp.hero_factor if st.hero else
                                              1.0 if st.targets == "any" else self.mechanics.rage_favorite_speed)
                        if u.haste_until <= self._tick:
                            self._hasted.append(u)
                            u.haste_add = add
                        elif add > u.haste_add:
                            u.haste_add = add
                        u.haste_until = until

    def _cast(self, sp: SpellStats, px: float, py: float) -> None:
        self.spells_cast.append(SpellCast(sp.name, sp.level, px, py, self.time, sp.radius,
                                          sp.duration or sp.jump_time or sp.freeze or sp.spawn_time
                                          or sp.grow_time or sp.block_time or sp.hero_time))
        if sp.effect in ("jump", "freeze", "skeletons", "overgrowth", "recall", "ice_block", "revive", "totem",
                         "heroic"):
            {"jump": self._jump, "freeze": self._freeze, "skeletons": self._skeleton_spell,
             "overgrowth": self._overgrow, "recall": self._recall,
             "ice_block": self._ice_block, "revive": self._revive, "totem": self._totem,
             "heroic": self._heroic_spell}[sp.effect](sp, px, py)
            return
        if sp.pulses > 1:
            # A lasting spell: the first pulse at once (like lightning, it
            # lands the moment it is cast), the rest from the step loop.
            cast = 0
            if sp.effect == "quake":
                self._quakes += 1
                self._quaking += 1
                cast = self._quakes
            elif sp.effect == "clone":
                self._clone_casts += 1
                cast = self._clone_casts
                self._clone_room[cast] = sp.capacity
            self._spell_pulse(sp, px, py, cast)
            self._spells.append([sp, px, py, self._tick + max(1, int(round(sp.pulse_interval / TICK))),
                                 sp.pulses - 1, cast])
        elif sp.effect == "lightning":
            # One bolt: full damage to every building and wall in the radius.
            # Simplification: it lands the moment it is cast.
            for b in self._buildings_near(px, py, sp.radius):
                if b.stats.lightning_immune or b.hidden:
                    continue
                self._damage_building(b, sp.damage)
                if b.hp > 0 and (b.stats.is_defense or b.awake):
                    b.stun = sp.stun
                    b.target = None
                    b.search_at = 0.0   # it looks for a target as soon as the stun ends
            # SPELL-1: and to every defending unit in the radius.
            r2 = sp.radius * sp.radius
            for d in tuple(self._out):
                if d.hp > 0 and (d.x - px) ** 2 + (d.y - py) ** 2 <= r2:
                    self._hurt(d, sp.damage)
        else:
            raise ValueError(f"unknown spell effect {sp.effect!r}")

    def _quake_pulse(self, sp: SpellStats, px: float, py: float, cast: int) -> None:
        """SPELL-8: one of an earthquake's pulses. Together they take a share
        of the maximum hit points of every building and wall piece in the
        radius, less for each earthquake that reached it before; walls take
        an extra share that grows with each one. Storages are immune, and so
        is a hidden tesla that is still underground."""
        share = sp.percent / 100.0 / sp.pulses
        for b in self._buildings_near(px, py, sp.radius):
            if b.stats.quake_immune or b.hidden:
                continue
            if cast not in b.quakes:
                b.quakes = b.quakes + (cast,)
            n = b.quakes.index(cast) + 1
            if b.is_wall:
                frac = share / n + 0.05 * (n - 1) ** 2 / sp.pulses
            else:
                frac = share / (2 * n - 1)
            self._damage_building(b, b.stats.hp * frac)

    def _poison_pulse(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-7: one pulse of a poison cloud on the defending units inside.
        Their time in poison grows (several clouds add up faster) and with it
        the damage per second, up to the spell's highest; it goes on for a
        while after they leave."""
        r2 = sp.radius * sp.radius
        until = self._tick + int(round(sp.linger / TICK))
        for d in self._out:
            if d.hp > 0 and (d.x - px) ** 2 + (d.y - py) ** 2 <= r2:
                if d.poison_until <= self._tick:
                    d.poison_t = 0.0
                    d.poison_max = 0.0
                    self._poisoned.append(d)
                d.poison_t += sp.pulse_interval
                if sp.max_dps > d.poison_max:
                    d.poison_max = sp.max_dps
                dps = d.poison_max * min(1.0, d.poison_t / sp.ramp) if sp.ramp > 0 else d.poison_max
                d.poison_dps = dps * sp.hero_factor if d.stats.hero else dps * d.stats.poison_share
                d.poison_until = until
                d.speed_add = -d.stats.speed * sp.slow_speed
                d.slow_attack = max(d.slow_attack, sp.slow_attack)

    def _update_poison(self, tick: int) -> None:
        keep = []
        for d in self._poisoned:
            if d.hp <= 0:
                continue
            if tick >= d.poison_until:
                d.poison_dps = d.poison_t = d.poison_max = 0.0
                d.speed_add = 0.0
                d.slow_attack = 0.0
                continue
            keep.append(d)
            self._hurt(d, d.poison_dps * TICK)
        self._poisoned = keep

    def _update_blasts(self, tick: int) -> None:
        """DEF-14: a fallen bomb tower's blast hurts every attacking ground
        unit near where it stood."""
        keep = []
        for item in self._blasts:
            if item[0] > tick:
                keep.append(item)
                continue
            _, bx, by, r2, dmg, air, slow, slow_time, poison = item
            for pool in (self._ground, self._air) if air else (self._ground,):
                for t in tuple(pool):
                    if t.hp > 0 and (t.x - bx) ** 2 + (t.y - by) ** 2 <= r2:
                        self._damage_troop(t, dmg)
                        if slow and t.hp > 0 and not poison:
                            self._slow_troop(t, slow, slow_time)    # DEF-23
            if poison:
                # DEF-26: the Giga Inferno of town hall 14 leaves a poison cloud.
                self._clouds.append([tick + int(round(slow_time / TICK)), bx, by, r2, poison, slow, tick])
        self._blasts = keep

    def _slow_troop(self, t: Troop, share: float, seconds: float) -> None:
        """DEF-23: the Giga Inferno's blast: an attacking unit moves and hits
        `share` slower for a while (the eternal tome does not stop it)."""
        until = self._tick + int(round(seconds / TICK))
        if t.chill_until <= self._tick:
            self._chilled.append(t)
        t.chill = max(t.chill, share)
        t.chill_until = max(t.chill_until, until)

    def _update_clouds(self, tick: int) -> None:
        """DEF-26: a poison cloud left by the Giga Inferno of town hall 14
        works on the attacking units, ground and air, like a poison spell on
        the base's units (SPELL-7, its ramp, linger and hero share): every
        pulse a unit inside spends in it raises its damage per second toward
        the cloud's highest, and it is slowed (speed and attack rate) while
        the poison lasts. The eternal tome stops the damage, not the slow."""
        if self._clouds:
            sp = stats.spell("poison_spell")
            every = max(1, int(round(sp.pulse_interval / TICK)))
            linger = int(round(sp.linger / TICK))
            keep = []
            for c in self._clouds:
                end, px, py, r2, top, slow, due = c
                if tick > end:
                    continue
                keep.append(c)
                if tick < due:
                    continue
                c[6] = tick + every
                for pool in (self._ground, self._air):
                    for t in pool:
                        if t.hp > 0 and not t.under and (t.x - px) ** 2 + (t.y - py) ** 2 <= r2:
                            if t.poison_until <= tick:
                                t.poison_t = 0.0
                                t.poison_max = 0.0
                                self._toxic.append(t)
                            t.poison_t += sp.pulse_interval
                            if top > t.poison_max:
                                t.poison_max = top
                            dps = t.poison_max * min(1.0, t.poison_t / sp.ramp) if sp.ramp > 0 else t.poison_max
                            t.poison_dps = dps * sp.hero_factor if t.stats.hero else dps
                            t.poison_until = tick + linger
                            self._slow_troop(t, slow, sp.linger)
            self._clouds = keep
        if self._toxic:
            keep = []
            for t in self._toxic:
                if t.hp <= 0:
                    continue
                if tick >= t.poison_until:
                    t.poison_dps = t.poison_t = t.poison_max = 0.0
                    continue
                keep.append(t)
                self._damage_troop(t, t.poison_dps * TICK)
            self._toxic = keep

    def _update_builders(self, tick: int) -> None:
        """MISC-10: each builder of a standing armed builder's hut picks the
        damaged building (not a wall, not destroyed, not hidden or tangled)
        nearest to him whose footprint is within `repair_range` tiles of his
        hut's center, walks straight to it (ASSUMPTION: walls and buildings do
        not stop him; he repairs from within 1 tile of its footprint) and
        repairs it every `repair_speed` seconds until it is whole or
        destroyed. Several builders on one building add up (simplification:
        the game takes up to 10 % off with five)."""
        keep = []
        for w in self.builders:
            hut = w.hut
            if hut.hp <= 0:
                continue                        # he hides under his hut for good
            keep.append(w)
            st = hut.stats
            b = w.target
            if b is not None and (b.hp <= 0 or b.hp >= b.stats.hp or b.hidden):
                b = w.target = None
                w.busy = False
            if b is None:
                if tick % 5:
                    continue                    # idle builders look twice a second
                best, best_d = None, _INF
                reach = st.repair_range
                for c in self._scored:
                    if c.hp < c.stats.hp and c.hp > 0 and c.grown_until <= tick \
                            and c.dist_to(hut.cx, hut.cy) <= reach:
                        d = c.dist_to(w.x, w.y)
                        if d < best_d:
                            best, best_d = c, d
                if best is None:
                    continue
                b = w.target = best
                w.busy = False
            if not w.busy:
                d = b.dist_to(w.x, w.y)
                if d > 1.0:
                    gx, gy = b.nearest_point(w.x, w.y)
                    self._step_toward(w, gx, gy, min(st.builder_speed * TICK, d - 1.0 + 1e-6))
                    if b.dist_to(w.x, w.y) > 1.0 + 1e-6:
                        continue
                w.busy = True
                w.next_repair = tick + st.repair_speed / TICK      # his first hit one interval later
                continue
            if tick >= w.next_repair - 1e-6 and b.grown_until <= tick:
                amount = min(st.repair * st.repair_speed, b.stats.hp - b.hp)
                b.hp += amount
                self.repairs.append((tick, hut.id, b.id, amount))
                if self.damaged is not None:
                    self.damaged.append(b)      # the environment draws it again
                w.next_repair = max(w.next_repair + st.repair_speed / TICK, tick + 1.0)   # 7.5 ticks, kept exact
        self.builders = keep

    def _split(self, x: float, y: float, st: TroopStats, parent: Troop | None) -> None:
        """MISC-2: a golem that dies breaks into golemites of its level (a lava
        hound into lava pups), on a small circle around where it fell
        (UNVERIFIED placement). A defending golem's golemites defend like it did."""
        child = stats.troop(st.splits_into, st.level)
        n = st.splits if parent is None else st.splits_defense   # a lava hound has fewer pups on defense
        r = 0.5
        for k in range(n):
            a = 2.0 * math.pi * k / n
            cx, cy = x + r * math.cos(a), y + r * math.sin(a)
            if not self._open_cell(cx, cy):
                cx, cy = x, y
            if parent is None:
                self._spawn(child, cx, cy)
            else:
                d = Troop(id=len(self.defenders), stats=child, x=cx, y=cy, hp=child.hp,
                          deployed_at=self.time, search_at=self.time, clock=self._clock, defender=True,
                          home=parent.home, leash2=parent.leash2, sight2=parent.sight2)
                d.cooldowns, d.windups = self._countdowns(child)
                self.defenders.append(d)
                self._out.append(d)


    # ------------------------------------------------------ town hall 12

    def _read_castle_troops(self, items) -> list[TroopStats]:
        """The attacker's clan castle troops (CC-6), from names or
        [name, level] pairs."""
        out = []
        th = self.attacker_th
        for item in items:
            if isinstance(item, str):
                name, level = item, None
            elif isinstance(item, dict):
                name, level = item["name"], item.get("level")
            else:
                name, level = item
            if name not in stats.troop_names() or stats.is_hero(name) or stats.is_siege(name):
                raise ValueError(f"{name!r} is not a troop a clan castle can hold")
            if level is None:
                level = self.troop_levels.get(name) or (max(1, stats.troop_level_at_th(name, th)) if th else 1)
            out.append(stats.troop(name, int(level)))
        if out and th:
            room = stats.castle_capacity(th)
            need = sum(st.housing for st in out)
            if need > room:
                raise ValueError(f"the clan castle of town hall {th} holds {room} housing space, not {need}")
        return out

    def _carried(self) -> bool:
        """Do the clan castle troops wait for a siege machine of the army?"""
        return any(n > 0 and stats.is_siege(k) for k, n in self.army_total.items())

    def _drop_castle(self, x: float, y: float) -> bool:
        """Put down the attacker's clan castle troops, all at that spot."""
        if isinstance(x, (int, np.integer)):
            x = x + 0.5
        if isinstance(y, (int, np.integer)):
            y = y + 0.5
        units, self._castle_left = self._castle_left, []
        self._hand -= 1
        for st in units:
            self._spawn(st, float(x), float(y))     # DEF-19: they add nothing to the eagle's count
        return True

    def _unload(self, t: Troop) -> None:
        """A siege machine broke: its clan castle troops come out at the end
        of the tick where it was."""
        if self._castle_left:
            self._cargo.append((t.x, t.y, self._castle_left))
            self._castle_left = []

    def _unpack(self, x: float, y: float, units: list) -> None:
        """Units coming out of something (a siege machine's clan castle
        troops, a yeti's yetimites) on a small circle around the spot
        (UNVERIFIED placement, like a golem's golemites)."""
        n = len(units)
        r = 0.5 if n > 1 else 0.0
        for k, st in enumerate(units):
            a = 2.0 * math.pi * k / n
            cx, cy = x + r * math.cos(a), y + r * math.sin(a)
            if not self._open_cell(cx, cy):
                cx, cy = x, y
            self._spawn(st, cx, cy)

    def release_castle(self) -> bool:
        """The attacker breaks the siege machine that carries his clan castle
        troops open now (the game's button). False if there is none on the
        field."""
        t = self._carrier
        if t is None or t.hp <= 0 or not self._castle_left:
            return False
        self._break_apart(t)
        return True

    def _break_apart(self, t: Troop) -> None:
        """A siege machine reached its goal or was opened: it is gone (not
        lost) and lets its clan castle troops out."""
        self.siege_breaks.append((self._tick, t.id))
        self._kill_troop(t, lost=False)

    @property
    def castle_carrier(self) -> int | None:
        """Id (index in `troops`) of the siege machine that carries, or
        carried, the attacker's clan castle troops (CC-6); None if no siege
        machine took them."""
        return None if self._carrier is None else self._carrier.id

    def _update_siege(self, t: Troop, tick: int) -> None:
        """MISC-5: a wall wrecker or battle blimp heads straight for the town
        hall (or where it stood) and breaks apart when it gets there. The
        wrecker hits whatever building or wall piece is in its way; the blimp
        drops a bomb every `attack_speed` seconds on the buildings under it."""
        st = t.stats
        hall = self._hall
        if hall is None:
            self._break_apart(t)            # no town hall to go to
            return
        if st.flying:
            dx, dy = hall.cx - t.x, hall.cy - t.y
            r = st.range + self._air_bonus
            reached = dx * dx + dy * dy <= r * r
        else:
            reached = hall.core_dist(t.x, t.y) < st.range
        if reached:
            self._break_apart(t)
            return
        if st.flying:
            if tick >= t.fire_tick:
                if t.fire_tick == 0:
                    t.fire_tick = tick + len(t.windups) - 1     # the first bomb one wind-up after the drop
                else:
                    for b in self._buildings_near(t.x, t.y, st.splash_radius):
                        self._damage_building(b, st.damage_per_hit)
                    t.hit_tick = tick
                    t.fire_tick = tick + len(t.cooldowns) - 1
            self._step_toward(t, hall.cx, hall.cy, t.speed * TICK)
            grid = self._air_trap_grid
        else:
            d = math.hypot(hall.cx - t.x, hall.cy - t.y)
            blocker = None
            if d > _EPS:
                # What is half a tile ahead (UNVERIFIED reach of its ram).
                ax, ay = t.x + (hall.cx - t.x) / d * 0.5, t.y + (hall.cy - t.y) / d * 0.5
                if 0.0 <= ax < MAP_SIZE and 0.0 <= ay < MAP_SIZE:
                    bid = self._occ[(int(ax) + 1) * _S + int(ay) + 1]
                    if bid >= 0 and self.buildings[bid].hp > 0 and self.buildings[bid] is not hall:
                        blocker = self.buildings[bid]
            if blocker is not None:
                if t.engaged is not blocker:
                    t.engaged = blocker
                    t.arrive_tick = tick
                    t.fire_tick = max(tick + len(t.windups) - 1, t.hit_tick + len(t.cooldowns) - 1)
                elif tick >= t.fire_tick:
                    mult = st.wall_damage_mult if blocker.is_wall else 1.0
                    self._damage_building(blocker, st.damage_per_hit * mult)
                    t.hit_tick = tick
                    t.fire_tick = tick + len(t.cooldowns) - 1
                return
            t.engaged = None
            self._step_toward(t, hall.cx, hall.cy, t.speed * TICK)
            grid = self._ground_trap_grid
        if grid is not None and t.hp > 0:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)] if -RING <= t.x < MAP_SIZE + RING \
                and -RING <= t.y < MAP_SIZE + RING else None
            if traps is not None:
                self._check_traps(t, traps)

    def _slam(self, t: Troop, victim: Building) -> None:
        """MISC-5: a stone slammer's second blow: `slam_max` to everything
        within `slam_full` tiles of where the boulder lands, falling off to
        `slam_min` at `slam_radius`; walls take `slam_wall_mult` times that."""
        st = t.stats
        px, py = victim.nearest_point(t.x, t.y)
        span = st.slam_radius - st.slam_full
        for b in self._buildings_near(px, py, st.slam_radius):
            d = b.dist_to(px, py)
            if d <= st.slam_full or span <= 0.0:
                dmg = st.slam_max
            else:
                dmg = st.slam_max + (st.slam_min - st.slam_max) * min(1.0, (d - st.slam_full) / span)
            self._damage_building(b, dmg * (st.slam_wall_mult if b.is_wall else 1.0))

    def _yeti_hurt(self, t: Troop, dmg: float) -> None:
        """MISC-6: a yeti lets out a yetimite after `mite_first` damage taken
        and one more every `mite_every` after that, while he has any."""
        st = t.stats
        t.taken += dmg
        if t.taken < st.mite_first or t.hp <= 0:
            return
        due = min(st.mites, 1 + int((t.taken - st.mite_first) // st.mite_every))
        if due > t.mites_out:
            self._cargo.append((t.x, t.y, [stats.troop("yetimite", st.level)] * (due - t.mites_out)))
            t.mites_out = due

    def _hunt(self, t: Troop) -> bool:
        """TGT-11: a headhunter goes for the nearest of the base's heroes."""
        best, best_d = None, _INF
        for d in self._out:
            if d.hp > 0 and d.stats.hero:
                dd = (d.x - t.x) ** 2 + (d.y - t.y) ** 2
                if dd < best_d:
                    best, best_d = d, dd
        if best is None:
            return False
        self._engage(t, best)
        return True

    def _venom(self, u: Troop, victim: Troop) -> None:
        """TGT-11: a headhunter's hit poisons a defending unit for a moment:
        slower, attacking less often, losing hit points."""
        st = u.stats
        tick = self._tick
        if victim.poison_until <= tick:
            victim.poison_t = 0.0
            victim.poison_max = 0.0
            self._poisoned.append(victim)
        victim.poison_dps = max(victim.poison_dps, st.poison_dps)
        victim.poison_until = max(victim.poison_until, tick + int(round(st.poison_time / TICK)))
        victim.speed_add = min(victim.speed_add, -victim.stats.speed * st.poison_slow)
        victim.slow_attack = max(victim.slow_attack, st.poison_attack)

    def _wake_tesla(self, b: Building) -> None:
        """DEF-22: the Giga Tesla comes out of the town hall and from now on
        is a defense (troops that go for defenses take it too)."""
        b.awake = True
        if b.hidden:
            return                          # tangled: it joins when it is let go
        self._defenses.append(b)
        self._defenses.sort(key=_BUILDING_ID)
        self._box_cache.clear()
        b.search_at = self.time

    # ------------------------------------------------------ town hall 13

    def _throw_shield(self, hero: Troop, ab: stats.HeroAbility) -> None:
        """HERO-7: the royal champion's seeking shield hits `shield_targets`
        different targets, `shield_damage` each, with no range limit: from
        her to the nearest defense, then from there to the next nearest, and
        so on; with no defense left, the nearest building or unit of the base.
        Walls, tangled buildings and a hidden tesla that has not shown itself
        are skipped. Every hit lands at once (simplification)."""
        px, py = hero.x, hero.y
        done_b: set = set()
        done_u: set = set()
        order: list = []
        self.shield_hits.append((self._tick, hero.id, order))
        for _ in range(ab.shield_targets):
            best, best_key = None, None
            for b in self._defenses:
                if b.hp > 0 and not b.hidden and b.id not in done_b:
                    key = (b.dist_to(px, py), b.id)
                    if best_key is None or key < best_key:
                        best, best_key = b, key
            if best is None:
                for b in self._scored:
                    if b.hp > 0 and not b.hidden and b.id not in done_b:
                        key = (b.dist_to(px, py), 0, b.id)
                        if best_key is None or key < best_key:
                            best, best_key = b, key
                for d in self._out:
                    if d.hp > 0 and d.id not in done_u:
                        key = (math.hypot(d.x - px, d.y - py), 1, d.id)
                        if best_key is None or key < best_key:
                            best, best_key = d, key
            if best is None:
                return
            if isinstance(best, Building):
                done_b.add(best.id)
                order.append(("building", best.id))
                px, py = best.cx, best.cy
                self._damage_building(best, ab.shield_damage)
            else:
                done_u.add(best.id)
                order.append(("unit", best.id))
                px, py = best.x, best.y
                self._hurt(best, ab.shield_damage)

    def _apprentice_aura(self) -> None:
        """HERO-6: every attacking unit within an apprentice warden's aura
        (not siege machines, not that warden) has `aura_hp` percent more hit
        points. Auras do not add up: the strongest apprentice aura counts, and
        with a life gem the larger bonus of the two (ASSUMPTION: modelled as
        an apprentice pool of what it gives beyond the life gem's, used up
        after it). The extra hit points are gone when the unit leaves."""
        if self._kit is not None:
            self._apprentices = [w for w in self._apprentices if w.hp > 0]
            warded = core.wards(
                self._live, self._warded,
                [(w, w.stats.aura_radius ** 2, w.stats.aura_hp) for w in self._apprentices],
                [(w, ab.aura_hp_percent, ab.aura_hp_cap) for w, ab in self._wardens])
            if warded is not None:
                self._warded = warded
                return
        gems = {w.id: ab for w, ab in self._wardens}
        pct: dict = {}
        live = []
        for w in self._apprentices:
            if w.hp <= 0:
                continue
            live.append(w)
            r2 = w.stats.aura_radius ** 2
            for u in self._live:
                if u is not w and u.hp > 0 and not u.stats.siege and (u.x - w.x) ** 2 + (u.y - w.y) ** 2 <= r2:
                    pct[u.id] = max(pct.get(u.id, 0.0), w.stats.aura_hp)
        self._apprentices = live
        warded = []
        seen = set()
        for u in self._warded + [self.troops[i] for i in pct]:
            if u.id in seen:
                continue
            seen.add(u.id)
            if u.hp <= 0:
                u.ward = u.ward_max = 0.0
                continue
            want = u.stats.hp * pct.get(u.id, 0.0) / 100.0
            if u.gem is not None and u.gem.id in gems and want > 0.0:
                ab = gems[u.gem.id]
                want = max(0.0, want - min(u.stats.hp * ab.aura_hp_percent / 100.0, ab.aura_hp_cap))
            if want > u.ward_max:
                u.ward += want - u.ward_max     # more maximum hit points: as many more now
            elif u.ward > want:
                u.ward = want                   # fewer: what is above the new top is gone
            u.ward_max = want
            if want > 0.0:
                warded.append(u)
            else:
                u.ward = 0.0
        self._warded = warded

    def _update_spawner(self, t: Troop, tick: int) -> None:
        """MISC-7: a siege barracks lets out its troops one after another,
        the first at once and the rest evenly over its lifetime, and loses
        hit points evenly over that time (the eternal tome does not stop
        that). When its time is up it breaks apart."""
        st = t.stats
        total = sum(n for _, n in st.spawns)
        due = t.spawned
        if total:
            step = st.lifetime / total
            due = min(total, 1 + int((tick - t.summon_tick) * TICK / step + 1e-6))
        while t.spawned < due:
            k = t.spawned
            for name, n in st.spawns:
                if k < n:
                    break
                k -= n
            if stats.troop(name).summoned_only:
                level = st.level                # a furnace's firemites: its own level (MISC-16)
            else:
                level = self.troop_levels.get(name)
            if level is None:
                th = self.attacker_th
                level = max(1, stats.troop_level_at_th(name, th)) if th else 1
            u = self._spawn(stats.troop(name, int(level)), t.x, t.y)
            u.summoned = True
            t.spawned += 1
        if (tick - t.summon_tick + 1) * TICK >= st.lifetime - 1e-6:
            if st.siege:
                self._break_apart(t)
            else:
                self._kill_troop(t, lost=False)     # a furnace burns out
            return
        t.hp -= st.decay * TICK
        if t.hp <= 0.0:
            self._kill_troop(t)

    def _update_launcher(self, t: Troop, tick: int) -> None:
        """MISC-8: a log launcher rolls straight for the town hall (or where
        it stood) and stops at whatever is in its way or in front of the
        hall. Every `attack_speed` seconds from its landing it launches a
        log and hits everything around itself (point blank). It loses
        `decay` hit points a second."""
        st = t.stats
        if t.fire_tick == 0:
            t.fire_tick = tick                  # the first log at once (UNVERIFIED)
        if tick >= t.fire_tick:
            self._launch_log(t)
            t.hit_tick = tick
            t.fire_tick = tick + len(t.cooldowns) - 1
        if t.hp > 0:
            hall = self._hall
            gx, gy = (hall.cx, hall.cy) if hall is not None else (t.x, t.y)
            d = math.hypot(gx - t.x, gy - t.y)
            blocked = hall is not None and hall.hp > 0 and hall.core_dist(t.x, t.y) < st.range
            if not blocked and d > _EPS:
                ax, ay = t.x + (gx - t.x) / d * 0.5, t.y + (gy - t.y) / d * 0.5
                if 0.0 <= ax < MAP_SIZE and 0.0 <= ay < MAP_SIZE:
                    bid = self._occ[(int(ax) + 1) * _S + int(ay) + 1]
                    blocked = bid >= 0 and self.buildings[bid].hp > 0
            if not blocked and d > _EPS:
                self._step_toward(t, gx, gy, t.speed * TICK)
                grid = self._ground_trap_grid
                if grid is not None and -RING <= t.x < MAP_SIZE + RING and -RING <= t.y < MAP_SIZE + RING:
                    traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
                    if traps is not None:
                        self._check_traps(t, traps)
        if t.hp > 0:
            t.hp -= st.decay * TICK             # not stopped by the eternal tome
            if t.hp <= 0.0:
                self._kill_troop(t)

    def _launch_log(self, t: Troop) -> None:
        """MISC-8: one log and the point-blank blast that goes with it."""
        st = t.stats
        mult = st.wall_damage_mult
        r = st.point_blank_radius
        for b in self._buildings_near(t.x, t.y, r):
            self._damage_building(b, st.point_blank * (mult if b.is_wall else 1.0))
        r2 = r * r
        for d in tuple(self._out):
            if d.hp > 0 and not d.stats.flying and (d.x - t.x) ** 2 + (d.y - t.y) ** 2 <= r2:
                self._hurt(d, st.point_blank)
        hall = self._hall
        if hall is None:
            return
        dx, dy = hall.cx - t.x, hall.cy - t.y
        n = math.hypot(dx, dy)
        if n < _EPS:
            return
        ux, uy = dx / n, dy / n
        hit: set = set()
        order: list = []
        self.logs.append((self._tick, t.id, order))
        buildings, occ = 0, self._occ
        k, steps = 1, int(st.log_range / 0.25)
        while k <= steps and buildings < st.log_hits:
            x, y = t.x + ux * 0.25 * k, t.y + uy * 0.25 * k
            k += 1
            if not (0.0 <= x < MAP_SIZE and 0.0 <= y < MAP_SIZE):
                continue
            bid = occ[(int(x) + 1) * _S + int(y) + 1]
            if bid < 0 or bid in hit:
                continue
            hit.add(bid)
            b = self.buildings[bid]
            if b.hp <= 0 or b.hidden:
                continue
            order.append(bid)
            if b.is_wall:
                self._damage_building(b, st.damage_per_hit * mult)
            else:
                buildings += 1
                self._damage_building(b, st.damage_per_hit)

    def _recall(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-15: the attacker's units within the radius go back to the
        deployment bar with the hit points they have, up to `capacity`
        housing space (a hero counts 25): heroes first, then the most housing
        space, then the earliest dropped. Only units that came from the army;
        siege machines, clones and summoned units stay."""
        r2 = sp.radius * sp.radius
        cands = []
        for u in self._live:
            st = u.stats
            if (u.hp > 0 and not st.siege and not u.summoned and not u.clone_until and not u.ejected
                    and st.name in self.army_total and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2):
                cands.append(u)
        cands.sort(key=lambda u: (not u.stats.hero, -u.stats.trap_housing, u.id))
        room = sp.capacity
        took = []
        for u in cands:
            size = u.stats.trap_housing
            if size > room:
                continue
            room -= size
            took.append(u.id)
            name = u.stats.name
            self._recalled.setdefault(name, []).append((u.hp, u.ability_used))
            self._kill_troop(u, death_damage=False, effects=False, lost=False)
            u.hp = 0.0
            self.army_left[name] = self.army_left.get(name, 0) + 1
            self._units_left += 1
            if self._keeps_going(name):
                self._hand += 1
            if u.stats.hero and self._heroes.get(name) is u:
                del self._heroes[name]
        self.recalls.append((self._tick, took))

    def _overgrow(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-14: buildings within the radius are tangled for a while: no
        troop targets them, nothing damages them, a defense among them stops."""
        tick = self._tick
        until = tick + int(round(sp.grow_time / TICK))
        for b in self._buildings_near(px, py, sp.radius):
            if b.is_wall:
                continue
            if b.grown_until > tick:
                b.grown_until = max(b.grown_until, until)
                continue
            if b.hidden:
                continue                    # a hidden tesla still underground
            b.hidden = True
            b.grown_until = until
            self._grown.append(b)
            self.overgrowths += 1
            for pool in (self._scored, self._defenses, self._resources, self._air_defenses):
                if b in pool:
                    pool.remove(b)
            b.target = None
            b.beams = ()
            for t in b.watchers:
                t.wake = 0
            b.watchers = []
            if self.damaged is not None:
                self.damaged.append(b)
            for t in self._live:
                if t.hp > 0 and t.target is b and t.stats.targets != "walls" and not t.stats.siege:
                    self._search_after(t, 0.0)
        self._box_cache.clear()

    def _ungrow(self, tick: int) -> None:
        """SPELL-14: tangled buildings whose time is up are back."""
        keep = []
        back = False
        for b in self._grown:
            if b.grown_until > tick:
                keep.append(b)
                continue
            b.hidden = False
            b.grown_until = 0
            back = True
            self.overgrowths += 1
            for pool, belongs in ((self._scored, True), (self._defenses, b.stats.is_defense or b.awake),
                                  (self._resources, b.stats.resource_target),
                                  (self._air_defenses, b.stats.name == "air_defense")):
                if belongs:
                    pool.append(b)
                    pool.sort(key=_BUILDING_ID)
            b.search_at = self.time
            if self.damaged is not None:
                self.damaged.append(b)
        if back:
            self._box_cache.clear()
        self._grown = keep

    # ------------------------------------------------------- town hall 9

    def _expire_th9(self, tick: int) -> None:
        """Haste boosts, dark orb slows, jump spells and heroic wall walks
        that ran out."""
        if self._heroic:
            keep = []
            for u in self._heroic:
                if u.heroic_until > tick and u.hp > 0:
                    keep.append(u)
                elif u.hp > 0 and u.engaged is None and u.target is not None and u.target.hp > 0 \
                        and u.foe is None and u.search_at is None and not u.rejoin:
                    self._route(u, u.target)    # SPELL-20: walls are in its way again
                    u.wake = tick
            self._heroic = keep
        if self._hasted:
            keep = []
            for t in self._hasted:
                if t.haste_until > tick and t.hp > 0:
                    keep.append(t)
                else:
                    t.haste_add = 0.0
            self._hasted = keep
        if self._chilled:
            keep = []
            for u in self._chilled:
                if u.chill_until > tick and u.hp > 0:
                    keep.append(u)
                else:
                    u.chill = 0.0
            self._chilled = keep
        if self._jumps and tick >= self._jumps[0][0]:
            keep = []
            for end, walls in self._jumps:
                if end > tick:
                    keep.append((end, walls))
                    continue
                for wall in walls:
                    wall.jumped -= 1
                    if wall.jumped == 0 and wall.hp > 0:
                        for i in wall.cells:
                            self._terr[i] = pathing.WALL
                        self._set_wall_cost(wall)
                # Walls are in the way again: the one change fields cannot
                # catch up with.
                self._fields.clear()
                self._path_log.clear()
                self._clear_cache.clear()
                self._jump_retarget()
            self._jumps = keep

    def _jump(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-4, PATH-9: for a while the wall pieces inside are open ground
        to ground troops (any part of a piece's footprint inside counts)."""
        walls = [b for b in self._buildings_near(px, py, sp.radius) if b.is_wall]
        opened = []
        for wall in walls:
            wall.jumped += 1
            if wall.jumped == 1:
                for i in wall.cells:
                    self._terr[i] = pathing.FREE
                for extra in self._extras:
                    for i in wall.cells:
                        extra[i] = 0.0
                opened.extend(wall.cells)
        if opened:
            self._path_log.append((pathing.CHEAPER, opened))
            self._clear_cache.clear()
        end = self._tick + int(round(sp.jump_time / TICK))
        self._jumps.append((end, walls))
        self._jumps.sort(key=lambda item: item[0])
        self._jump_retarget()

    def _jump_retarget(self) -> None:
        """TGT-7: a jump spell that starts or stops makes the ground troops
        that are walking or breaking a wall look again."""
        for t in self._ground:
            if t.hp > 0 and t.foe is None and t.search_at is None and not t.stats.jumps \
                    and t.stats.targets != "walls" and (t.blocking_wall is not None or t.engaged is None):
                self._search_after(t, 0.0)

    def _freeze(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-5: defenses (any part of the footprint inside) and the base's
        units (center inside) stop for a while. A hidden tesla that has not
        shown itself is not frozen. The time to a defense's next shot runs on."""
        n = int(round(sp.freeze / TICK))
        for b in self._buildings_near(px, py, sp.radius):
            if (b.stats.is_defense or b.awake) and not b.hidden:
                b.stun = max(b.stun, sp.freeze)
        r2 = sp.radius * sp.radius
        until = self._tick + n
        for d in self._out:
            if d.hp > 0 and (d.x - px) ** 2 + (d.y - py) ** 2 <= r2:
                if d.frozen < until:
                    d.fire_tick += until - max(d.frozen, self._tick)   # its next hit waits too
                    d.frozen = until

    def _skeleton_spell(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-10: `count` skeletons one after another over `spawn_time`
        seconds, on open tiles inside the radius (none if there is no open
        tile). Spots: a sunflower spiral from the middle, each moved to the
        nearest open tile center (UNVERIFIED: the game picks at random)."""
        r = sp.radius
        open_tiles = []
        for x in range(int(math.floor(px - r)), int(math.floor(px + r)) + 1):
            for y in range(int(math.floor(py - r)), int(math.floor(py + r)) + 1):
                cx, cy = x + 0.5, y + 0.5
                if (cx - px) ** 2 + (cy - py) ** 2 > r * r:
                    continue
                if not (-RING <= x < MAP_SIZE + RING and -RING <= y < MAP_SIZE + RING):
                    continue
                if 0 <= x < MAP_SIZE and 0 <= y < MAP_SIZE and self.occupant[x, y] >= 0 \
                        and self.buildings[self.occupant[x, y]].hp > 0:
                    continue
                open_tiles.append((cx, cy))
        if not open_tiles:
            return
        unit = stats.troop(sp.summons, sp.summon_level)
        n = sp.count
        step = sp.spawn_time / n
        for k in range(n):
            a = k * 2.399963229728653
            rr = r * math.sqrt((k + 0.5) / n)
            gx, gy = px + rr * math.cos(a), py + rr * math.sin(a)
            x, y = min(open_tiles, key=lambda c: ((c[0] - gx) ** 2 + (c[1] - gy) ** 2, c))
            self._later.append((self._tick_at(self.time + k * step), x, y, unit))
        self._later.sort(key=lambda item: item[0])

    def _clone_pulse(self, sp: SpellStats, px: float, py: float, cast: int) -> None:
        """SPELL-6: every troop of the attacker inside (center within the
        radius), the first deployed first, is copied where it stands while
        the copy fits in the housing space the spell has left. Heroes are not
        copied; copies are (wiki Clone_Spell). A copy has full health and
        vanishes `lifespan` seconds later."""
        room = self._clone_room[cast]
        if room <= 0:
            return
        r2 = sp.radius * sp.radius
        until = self._tick + int(round(sp.lifespan / TICK))
        for t in tuple(self._live):
            st = t.stats
            if t.hp > 0 and not st.hero and not st.siege and 0 < st.housing <= room \
                    and (t.x - px) ** 2 + (t.y - py) ** 2 <= r2:
                room -= st.housing
                c = self._spawn(st, t.x, t.y)
                c.clone_until = until
                self._clones.append((until, c))
        self._clone_room[cast] = room

    def _expire_clones(self, tick: int) -> None:
        clones = self._clones
        while clones and clones[0][0] <= tick:
            _, c = clones.pop(0)
            if c.hp > 0:
                self._kill_troop(c, death_damage=False, effects=False)

    def _burrow(self, t: Troop) -> None:
        """A miner goes underground: nothing can target or hurt it there."""
        t.under = True
        t.cloak = _NEVER
        self._let_go(t)

    def _surface(self, t: Troop) -> None:
        """A miner comes up at its target; traps around it can go off now.
        A battle drill (MISC-17) or diggy (MISC-18) stuns defenses as it comes
        up, and the drill breaks the wall pieces next to it."""
        t.under = False
        t.cloak = 0
        st = t.stats
        if st.stun_time:
            victim = t.engaged
            if st.stun_radius:
                near = [b for b in self._defenses if b.core_dist(t.x, t.y) <= st.stun_radius]
            else:
                near = [victim] if victim is not None and victim in self._defenses else []
            for b in near:
                if b.hp > 0 and not b.hidden:
                    b.stun = max(b.stun, st.stun_time)
                    b.target = None
                    b.beams = ()
                    b.ramp_at = -1.0
                    b.search_at = 0.0
            self.stuns.append((self._tick, t.id, tuple(b.id for b in near)))
        if st.wall_break_radius:
            for w in tuple(self._walls):
                if w.hp > 0 and w.dist_to(t.x, t.y) <= st.wall_break_radius:
                    self._damage_building(w, w.hp)
        self._trip_traps(t)

    def _spawn_later(self, tick: int) -> None:
        while self._later and self._later[0][0] <= tick:
            _, x, y, unit = self._later.pop(0)
            t = self._spawn(unit, x, y)
            t.summoned = True

    def _tantrum(self, u: Troop) -> float:
        """A baby dragon's hit: in a tantrum (no other flying unit of his side
        within `tantrum_radius`) it is stronger and the next one comes sooner."""
        st = u.stats
        r2 = st.tantrum_radius ** 2
        pool = [d for d in self._out if d.stats.flying] if u.defender else self._air
        alone = not any(o is not u and o.hp > 0 and o.owner is not u and not o.egg
                        and (o.x - u.x) ** 2 + (o.y - u.y) ** 2 <= r2 for o in pool)
        if alone:
            u.cooldowns = self._timers.get(("tantrum", st.tantrum_speed))
            if u.cooldowns is None:
                u.cooldowns = self._timers[("tantrum", st.tantrum_speed)] = _countdown(st.tantrum_speed, False)
            return st.tantrum_hit
        u.cooldowns = self._countdowns(st)[0]
        return st.damage_per_hit

    def _raise_skeletons(self, tick: int) -> None:
        """A witch raises `summon` skeletons every `summon_interval` seconds
        (the first wave when she comes out, UNVERIFIED), never more than
        `summon_max` of hers alive at once. They appear on a circle around her
        and fight for her side (a defending witch's defend like her)."""
        keep = []
        for w in self._witches:
            if w.hp <= 0:
                continue
            keep.append(w)
            if tick < w.summon_tick:
                continue
            st = w.stats
            w.summon_tick = tick + int(round(st.summon_interval / TICK))
            mine = w.raised = [s for s in (w.raised or []) if s.hp > 0]
            n = min(st.summon, st.summon_max - len(mine))
            if n <= 0:
                continue
            unit = stats.troop(st.summons, st.summon_level)
            r = self.mechanics.hero_summon_radius
            for k in range(n):
                a = 2.0 * math.pi * k / n
                x, y = w.x + r * math.cos(a), w.y + r * math.sin(a)
                if not self._open_cell(x, y):
                    x, y = w.x, w.y
                if w.defender:
                    s = Troop(id=len(self.defenders), stats=unit, x=x, y=y, hp=unit.hp,
                              deployed_at=self.time, search_at=self.time, clock=self._clock, defender=True,
                              home=w.home, leash2=w.leash2, sight2=w.sight2)
                    s.cooldowns, s.windups = self._countdowns(unit)
                    self.defenders.append(s)
                    self._out.append(s)
                else:
                    s = self._spawn(unit, x, y)
                    s.summoned = True
                mine.append(s)
        self._witches = keep

    def _send_orb(self, hero: Troop, ab: stats.HeroAbility) -> None:
        """The minion prince's dark orb: it flies straight ahead of him (toward
        what he is after; toward the middle of the map if nothing)."""
        if hero.foe is not None:
            gx, gy = hero.foe.x, hero.foe.y
        elif hero.target is not None:
            gx, gy = hero.target.cx, hero.target.cy
        else:
            gx = gy = MAP_SIZE / 2
        dx, dy = gx - hero.x, gy - hero.y
        d = math.hypot(dx, dy)
        if d < _EPS:
            dx, dy, d = 1.0, 0.0, 1.0
        self._orbs.append([hero.x, hero.y, dx / d, dy / d, self.mechanics.orb_range, ab, set()])
        self._orb_hits(self._orbs[-1])

    def _fly_orbs(self) -> None:
        step = self.mechanics.orb_speed * TICK
        keep = []
        for orb in self._orbs:
            move = min(step, orb[4])
            orb[0] += orb[2] * move
            orb[1] += orb[3] * move
            orb[4] -= move
            self._orb_hits(orb)
            if orb[4] > _EPS:
                keep.append(orb)
        self._orbs = keep

    def _orb_hits(self, orb: list) -> None:
        """Everything of the base the orb passes near takes its damage once
        and is slowed (buildings: walls left out; units: the base's)."""
        x, y, ab, hit = orb[0], orb[1], orb[5], orb[6]
        r = ab.orb_radius
        until = self._tick + int(round(ab.orb_slow_time / TICK))
        for b in self._buildings_near(x, y, r):
            if b.is_wall or b.hidden or b.id in hit:
                continue
            hit.add(b.id)
            self._damage_building(b, ab.orb_damage)
            if b.hp > 0 and (b.stats.is_defense or b.awake):
                if b.chill_until <= self._tick:
                    self._chilled.append(b)
                b.chill = max(b.chill, ab.orb_slow)
                b.chill_until = max(b.chill_until, until)
        r2 = r * r
        for d in tuple(self._out):
            if d.hp > 0 and ("u", d.id) not in hit and (d.x - x) ** 2 + (d.y - y) ** 2 <= r2:
                hit.add(("u", d.id))
                self._hurt(d, ab.orb_damage)
                if d.hp > 0:
                    if d.chill_until <= self._tick:
                        self._chilled.append(d)
                    d.chill = max(d.chill, ab.orb_slow)
                    d.chill_until = max(d.chill_until, until)

    # ------------------------------------------------------- town hall 14

    def _ice_block(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-16: the attacker's units inside when it lands (center inside;
        not siege machines, not a miner underground) stand still for a while
        and take less damage meanwhile; their next hit waits as long."""
        until = self._tick + int(round(sp.block_time / TICK))
        r2 = sp.radius * sp.radius
        for u in self._live:
            if u.hp > 0 and not u.stats.siege and not u.under and (u.x - px) ** 2 + (u.y - py) ** 2 <= r2:
                if u.frozen < until:
                    u.fire_tick += until - max(u.frozen, self._tick)
                    u.frozen = until
                if u.block_until <= self._tick or u.block_cut < sp.reduction:
                    u.block_cut = sp.reduction
                u.block_until = max(u.block_until, until)
                u.wake = 0

    def _titan_aura(self, tick: int) -> None:
        """MISC-12: every `aura_speed` seconds an electro titan's aura hits
        every building (not walls) whose footprint is within `aura_radius` of
        her and every unit of the base whose center is. Not while she stands
        frozen or ice-blocked (ASSUMPTION)."""
        keep = []
        for t in self._titans:
            if t.hp <= 0:
                continue
            keep.append(t)
            if tick < t.aura_tick:
                continue
            st = t.stats
            t.aura_tick = tick + max(1, int(round(st.aura_speed / TICK)))
            if t.frozen > tick:
                continue
            for b in self._buildings_near(t.x, t.y, st.aura_radius):
                if not b.is_wall:
                    self._damage_building(b, st.aura_damage)
            if self._out:
                r2 = st.aura_radius ** 2
                for d in tuple(self._out):
                    if d.hp > 0 and (d.x - t.x) ** 2 + (d.y - t.y) ** 2 <= r2:
                        self._hurt(d, st.aura_damage)
        self._titans = keep

    def _become(self, t: Troop) -> None:
        """MISC-13: a druid becomes a bear of his level, at full hit points,
        where he stands."""
        bear = self._spawn(stats.troop(t.stats.transforms_into, t.stats.level), t.x, t.y)
        bear.damage_mult, bear.speed_add, bear.boost_until = t.damage_mult, t.speed_add, t.boost_until
        if t.boost_until > self._tick:
            self._boosted.append(bear)          # a rage on the druid goes on on the bear
        self.transforms.append((self._tick, t.id, bear.id))

    def _update_druid(self, t: Troop, tick: int) -> None:
        """MISC-13: a druid walks (over walls and, simplified, through
        buildings) to the nearest damaged unit of the attacker and heals it
        and up to `heal_chain` - 1 more, each the nearest damaged one within
        `heal_bounce` tiles of the one before, until it is his time to turn
        into a bear. The unicorn (MISC-11) heals its hero only, while he
        lives, the same way with a chain of one."""
        st = t.stats
        if t.turn_at and tick >= t.turn_at:
            self._kill_troop(t, death_damage=False, lost=False)    # he turns (in _kill_troop)
            return
        patient = t.patient
        if patient is not None and (patient.hp <= 0 or patient.ejected):
            patient = t.patient = None
        if self.time + _EPS >= t.search_at:
            t.search_at = self.time + self._search_interval
            patient = t.patient = self._druid_target(t)
        if patient is None:
            return
        dx, dy = patient.x - t.x, patient.y - t.y
        r = st.range
        if dx * dx + dy * dy <= r * r:
            if tick >= t.fire_tick:
                self._druid_heal(t, patient, tick)
                t.hit_tick = tick
                t.fire_tick = tick + max(1, int(round(st.attack_speed / TICK)))
            return
        v = st.speed + t.speed_add + t.haste_add
        if t.chill:
            v *= 1.0 - t.chill
        self._step_toward(t, patient.x, patient.y, v * TICK)
        grid = self._ground_trap_grid
        if grid is not None and st.triggers_traps:
            traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
            if traps is not None:
                self._check_traps(t, traps)

    def _druid_target(self, t: Troop) -> Troop | None:
        """The unit a druid (or unicorn) goes to: the unicorn's own live hero;
        else the nearest damaged unit of the attacker (not a siege machine,
        not himself), else the nearest unit (ASSUMPTION: the game's choice is
        not documented beyond "allied troops")."""
        if t.stats.pet_rule == "heal_hero" and t.owner is not None and t.owner.hp > 0:
            return t.owner
        best, best_key = None, None
        for u in self._live:
            if u is t or u.hp <= 0 or u.stats.siege or u.under or u.stats.spawns:
                continue
            key = (u.hp >= u.stats.hp, (u.x - t.x) ** 2 + (u.y - t.y) ** 2, u.id)
            if best_key is None or key < best_key:
                best, best_key = u, key
        return best

    def _druid_heal(self, t: Troop, patient: Troop, tick: int) -> None:
        """One heal: the patient, then on along the chain. A druid's heal on a
        unit other healers and druids work on is smaller, by the healers'
        table (AIR-6; the wiki gives the druid the same one); a unicorn's is
        not."""
        st = t.stats
        stack = self.mechanics.heal_stack if st.heal_chain else None
        stale = 2 * max(1, int(round(st.attack_speed / TICK)))     # two heal periods
        hit = {patient.id}
        u = patient
        healed: list[int] = []
        if st.heal_chain:
            self.heal_chains.append((tick, t.id, healed))
        for k in range(max(1, st.heal_chain)):
            if k:
                r2 = st.heal_bounce ** 2
                nxt, best_d = None, _INF
                for v in self._live:
                    if v.id in hit or v is t or v.hp <= 0 or v.hp >= v.stats.hp or v.stats.siege or v.under \
                            or v.stats.spawns:
                        continue
                    d = (v.x - u.x) ** 2 + (v.y - u.y) ** 2
                    if d <= r2 and d < best_d:
                        nxt, best_d = v, d
                if nxt is None:
                    return
                u = nxt
                hit.add(u.id)
            share = 1.0
            if stack is not None:
                marks = u.healers
                if marks is None:
                    marks = u.healers = {}
                for key in [key for key, last in marks.items() if tick - last > stale]:
                    del marks[key]
                marks[t.id] = tick
                rank = list(marks).index(t.id)
                share = stack[rank] if rank < len(stack) else stack[-1]
            if u.hp < u.stats.hp:
                gain = (st.heal_hero if u.stats.hero and st.heal_hero else st.heal) * t.damage_mult * share
                u.hp = min(u.hp + gain, u.stats.hp)
                healed.append(u.id)

    def _bring_pet(self, hero: Troop, x: float, y: float) -> None:
        """MISC-11: a hero's pet comes down with him. A pet still on the field
        (its hero was recalled) goes back to him instead."""
        name = hero.stats.name
        pet = self._pets_out.get(name)
        if pet is None:
            kind = self.pets[name]
            level = self.troop_levels.get(kind) or max(1, stats.pet_level_at_th(kind, self.attacker_th or 0))
            pet = self._spawn(stats.troop(kind, level), x, y)
            pet.summoned = True
            if pet.stats.revive_time:
                # MISC-18: a phoenix starts as an egg nothing can see or hurt.
                pet.egg = 1
                pet.under = True
                pet.cloak = _NEVER
            if pet.stats.invisible:
                pet.summon_tick = self._tick            # MISC-22: a spirit fox hides at once
                self._foxes.append(pet)
            if pet.stats.boogers:
                pet.summon_tick = self._tick            # MISC-26: Sneezy's first booger comes later
                pet.raised = []
            if pet.stats.brainwash:
                # MISC-23: an angry jelly: its hero goes for defenses, and no
                # defense, defending unit or trap goes for it, for a while.
                end = self._tick + int(round(pet.stats.brainwash / TICK))
                hero.washed_until = end
                pet.cloak = end
                hero.search_at = self.time
            self._pets_out[name] = pet
        elif pet.hp <= 0:
            return
        pet.owner = hero
        hero.pet = pet

    def _pet_search(self, t: Troop) -> bool:
        """MISC-11: what a pet goes for while its hero fights: his target
        ("hero_target"), or ("near") his target if it is within `pet_radius`
        tiles of him, else the building nearest him within that, else his
        target anyway. False when it has no hero (it then looks like any
        troop)."""
        h = t.owner
        if h is None or h.hp <= 0:
            return False
        st = t.stats
        aim = h.target if h.target is not None and h.target.hp > 0 and not h.target.hidden else None
        t.aim = h.target
        b = aim
        if st.pet_rule == "resources_near":
            # MISC-27: a greedy raven: the resource building nearest its hero
            # within `pet_radius`, else his target.
            best_key = None
            for c in self._resources:
                if c.hp > 0:
                    d = c.dist_to(h.x, h.y)
                    if d <= st.pet_radius and (best_key is None or (d, c.id) < best_key):
                        b, best_key = c, (d, c.id)
        if st.pet_rule == "near" and (aim is None or aim.dist_to(h.x, h.y) > st.pet_radius):
            best_key = None
            for c in self._scored:
                if c.hp > 0:
                    d = c.dist_to(h.x, h.y)
                    if d <= st.pet_radius and (best_key is None or (d, c.id) < best_key):
                        b, best_key = c, (d, c.id)
        if b is None:
            return False
        t.target = b
        if not st.flying:
            _, wall, path = self._plan(t, b)
            t.blocking_wall, t.path, t.path_i = wall, path, 0
        return True

    def _fling(self, t: Troop, victim: Building) -> None:
        """MISC-14: a flame flinger throws a burst at a defense: the shots
        land on its center `burst_gap` seconds apart."""
        st = t.stats
        gap = int(round(st.burst_gap / TICK))
        for k in range(st.burst):
            self._shells.append([self._tick + k * gap, victim.cx, victim.cy, st.damage_per_hit * t.damage_mult,
                                 st, t.id])
        self._shells.sort(key=lambda s: s[0])

    def _update_flingers(self, tick: int) -> None:
        """MISC-14: flame flingers lose hit points; their shots land, each
        hitting the buildings around and leaving a fire; buildings and the
        base's ground units in a fire burn (once a tick, however many fires
        they stand in, at the strongest's rate)."""
        if self._flingers:
            keep = []
            for t in self._flingers:
                if t.hp > 0:
                    t.hp -= t.stats.decay * TICK      # not stopped by the eternal tome
                    if t.hp <= 0:
                        self._kill_troop(t)
                    else:
                        keep.append(t)
            self._flingers = keep
        while self._shells and self._shells[0][0] <= tick:
            _, x, y, dmg, st, tid = self._shells.pop(0)
            self.flings.append((tick, tid, x, y))
            for b in self._buildings_near(x, y, st.splash_radius):
                self._damage_building(b, dmg)
            # Buildings do not move: the ones a fire reaches are found once.
            self._fires.append([tick + int(round(st.fire_time / TICK)), x, y, st.fire_radius, st.fire_dps,
                                self._buildings_near(x, y, st.fire_radius)])
        if not self._fires:
            return
        self._fires = [f for f in self._fires if f[0] > tick]
        burn = self._burn
        if self._burn_of != self._fires:
            # Which buildings burn, and how fast, changes with the fires only.
            self._burn_of = list(self._fires)
            burn = self._burn = {}
            for _, _, _, _, dps, near in self._fires:
                for b in near:
                    if burn.get(b.id, 0.0) < dps:
                        burn[b.id] = dps
        hurt: dict[int, float] = {}         # id() of a defending unit -> dps
        if self._out:
            for _, x, y, r, dps, _ in self._fires:
                r2 = r * r
                for d in self._out if core is None else core.near(self._out, x, y, r2):
                    if (d.hp > 0 and not d.stats.flying and (d.x - x) ** 2 + (d.y - y) ** 2 <= r2
                            and hurt.get(id(d), 0.0) < dps):
                        hurt[id(d)] = dps
        buildings = self.buildings
        for bid, dps in burn.items():
            b = buildings[bid]
            if b.hp > 0:
                self._damage_building(b, dps * TICK)
        if hurt:
            for d in tuple(self._out):
                if id(d) in hurt and d.hp > 0:
                    self._hurt(d, hurt[id(d)] * TICK)

    # ------------------------------------------------------- town hall 15

    def _update_tower(self, b: Building) -> None:
        """DEF-28: a rage or poison spell tower casts once attacking units
        (not hidden, not underground) have been within its range for `dwell`
        seconds without a break, the spell's area centered on the tower
        (rage) or on the nearest of them (poison). An invisibility tower
        waits for a hit nearby (`_sound_alarm`)."""
        st = b.stats
        tick = self._tick
        if st.mode == "invisibility" or tick < b.ready_at or self._alive == 0:
            return
        cx, cy = b.cx, b.cy
        r2 = st.range * st.range
        near, best = None, _INF
        for pool in (self._ground, self._air):
            for t in pool:
                if t.hp > 0 and t.cloak <= tick:
                    d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                    if d <= r2 and d < best:
                        near, best = t, d
        if near is None:
            b.dwell_from = -1
            return
        if b.dwell_from < 0:
            b.dwell_from = tick
        if (tick - b.dwell_from) * TICK + 1e-6 < st.dwell:
            return
        self._tower_cast(b, near)

    def _tower_cast(self, b: Building, unit: Troop | None) -> None:
        """DEF-28: a spell tower casts its spell; it can cast again `recharge`
        seconds after the spell ends (ASSUMPTION: the wiki does not say
        whether the wait starts at the cast or at the end)."""
        st = b.stats
        tick = self._tick
        b.dwell_from = -1
        end = tick + int(round(st.duration / TICK))
        b.ready_at = end + int(round(st.recharge / TICK))
        mode = st.mode
        if mode == "poison":
            x, y = unit.x, unit.y
            # The TH14 Giga Inferno's cloud (DEF-26) with the tower's numbers.
            self._clouds.append([end, x, y, st.spell_radius ** 2, st.poison_dps, st.poison_slow, tick])
        else:
            x, y = b.cx, b.cy
            r2 = st.spell_radius ** 2
            if mode == "rage":
                self._rages.append([end, x, y, r2, st.boost])
                for d in self._defenses + self._cloaked:
                    if (d.cx - x) ** 2 + (d.cy - y) ** 2 <= r2:
                        if d.raged_until <= tick or st.boost >= d.rage_boost:
                            d.rage_boost = st.boost
                        d.raged_until = max(d.raged_until, end)
            else:
                self._cloak_around(b, end)
        self.tower_casts.append((tick, b.id, mode, x, y))

    def _sound_alarm(self, b: Building) -> None:
        """DEF-28: a building was hit: a ready invisibility tower whose range
        reaches its center casts at the end of the tick."""
        tick = self._tick
        for tw in self._invis_towers:
            if tw.hp > 0 and tick >= tw.ready_at and tw.stun <= 0.0 and tw not in self._alarms \
                    and (b.cx - tw.cx) ** 2 + (b.cy - tw.cy) ** 2 <= tw.stats.range ** 2:
                self._alarms.append(tw)

    def _cloak_around(self, tw: Building, end: int) -> None:
        """DEF-28: an invisibility tower hides the buildings (not walls) whose
        center is within its spell radius until tick `end`: no troop targets
        or damages them (those after one look again), defenses among them
        keep shooting. Not a hidden tesla still underground or a tangled
        building."""
        x, y = tw.cx, tw.cy
        r2 = tw.stats.spell_radius ** 2
        tick = self._tick
        hid = False
        for b in self.buildings:
            if b.is_wall or b.hp <= 0 or b.hidden or b.grown_until > tick:
                continue
            if (b.cx - x) ** 2 + (b.cy - y) ** 2 > r2:
                continue
            b.hidden = True
            b.cloaked_until = end
            hid = True
            self._cloaked.append(b)
            for pool in (self._scored, self._defenses, self._resources, self._air_defenses):
                if b in pool:
                    pool.remove(b)
            for t in b.watchers:
                t.wake = 0
            b.watchers = []
            if self.damaged is not None:
                self.damaged.append(b)
            for t in self._live:
                if t.hp > 0 and t.target is b and t.stats.targets != "walls" and not t.stats.siege:
                    self._search_after(t, 0.0)
        if hid:
            self._box_cache.clear()
            self.cloakings += 1

    def _uncloak(self, tick: int) -> None:
        """DEF-28: buildings an invisibility tower hid show again."""
        keep = []
        back = False
        for b in self._cloaked:
            if b.cloaked_until > tick and b.hp > 0:
                keep.append(b)
                continue
            b.cloaked_until = 0
            if b.hp <= 0:
                continue
            b.hidden = False
            back = True
            for pool, belongs in ((self._scored, True), (self._defenses, b.stats.is_defense or b.awake),
                                  (self._resources, b.stats.resource_target),
                                  (self._air_defenses, b.stats.name == "air_defense")):
                if belongs and b not in pool:
                    pool.append(b)
                    pool.sort(key=_BUILDING_ID)
            if self.damaged is not None:
                self.damaged.append(b)
        self._cloaked = keep
        if back:
            self._box_cache.clear()
            self.cloakings += 1

    def _tower_rage(self, u: Troop) -> float:
        """DEF-28: the damage multiplier of a unit of the base inside a rage
        spell tower's area (a hero gets half the boost)."""
        tick = self._tick
        self._rages = [r for r in self._rages if r[0] > tick]
        best = 0.0
        for _, x, y, r2, boost in self._rages:
            if boost > best and (u.x - x) ** 2 + (u.y - y) ** 2 <= r2:
                best = boost
        if u.stats.hero:
            best *= 0.5
        return 1.0 + best

    def _hero_extras(self, hero: Troop) -> None:
        """What a hero's equipment keeps doing while he is on the field: the
        Grand Warden's aura (HERO-4), the fire heart's healing (HERO-8)."""
        st = hero.stats
        ab = stats.hero_ability(st.name, st.level, self.attacker_th, self._gear(st.name))
        if st.support:
            self._wardens.append((hero, ab))
        if ab.self_heal > 0.0:
            self._menders.append((hero, ab.self_heal * TICK))

    def _mend(self) -> None:
        """HERO-8: the fire heart heals its hero a little every tick."""
        keep = []
        for hero, gain in self._menders:
            if hero.hp <= 0:
                continue
            keep.append((hero, gain))
            if hero.hp < hero.stats.hp:
                hero.hp = min(hero.stats.hp, hero.hp + gain)
        self._menders = keep

    def _defeat_blast(self, t: Troop, ab: stats.HeroAbility) -> None:
        """HERO-8: the fire heart goes off where its hero is knocked out: the
        buildings (not walls) within reach of its radius and the base's units
        whose center is inside take `defeat_damage`."""
        for b in self._buildings_near(t.x, t.y, ab.defeat_radius):
            if not b.is_wall:
                self._damage_building(b, ab.defeat_damage)
        r2 = ab.defeat_radius ** 2
        for d in tuple(self._out):
            if d.hp > 0 and (d.x - t.x) ** 2 + (d.y - t.y) ** 2 <= r2:
                self._hurt(d, ab.defeat_damage)

    def _breathe(self, hero: Troop, ab: stats.HeroAbility) -> None:
        """HERO-8: the flame blower: a cone of fire from the hero toward what
        he fights (else the nearest building) does `cone_damage` to every
        building (not walls) and unit of the base whose center is within
        `cone_radius` and `cone_angle` / 2 degrees of that line."""
        hx, hy = hero.x, hero.y
        if hero.foe is not None and hero.foe.hp > 0:
            ax, ay = hero.foe.x, hero.foe.y
        elif hero.target is not None and hero.target.hp > 0:
            ax, ay = hero.target.cx, hero.target.cy
        else:
            b = self._nearest(self._scored, hx, hy)
            if b is None:
                return
            ax, ay = b.cx, b.cy
        ang = math.atan2(ay - hy, ax - hx)
        half = math.radians(ab.cone_angle) / 2.0
        r2 = ab.cone_radius ** 2

        def inside(px: float, py: float) -> bool:
            dx, dy = px - hx, py - hy
            d2 = dx * dx + dy * dy
            if d2 > r2:
                return False
            if d2 < 1e-12:
                return True
            return abs((math.atan2(dy, dx) - ang + math.pi) % (2.0 * math.pi) - math.pi) <= half + 1e-9

        for b in tuple(self._scored):
            if b.hp > 0 and inside(b.cx, b.cy):
                self._damage_building(b, ab.cone_damage)
        for d in tuple(self._out):
            if d.hp > 0 and inside(d.x, d.y):
                self._hurt(d, ab.cone_damage)
        self.breaths.append((self._tick, hero.id, ang))

    def _revive(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-17: the knocked-out hero who fell nearest to where the spell
        lands, within its radius, is back where he fell with a share of his
        hit points, his ability as it was and his pet (if it lives). Not a
        hero that was recalled, or one a phoenix is holding up."""
        r2 = sp.radius ** 2
        best, best_d = None, _INF
        holding = {id(item[1]) for item in self._doomed}
        for name, h in self._heroes.items():
            if h.hp > 0 or h.ejected or self.army_left.get(name, 0) > 0 or id(h) in holding:
                continue
            d = (h.x - px) ** 2 + (h.y - py) ** 2
            if d <= r2 and d < best_d:
                best, best_d = h, d
        if best is None:
            return
        name = best.stats.name
        hero = self._heroes[name] = self._spawn(best.stats, best.x, best.y)
        hero.hp = best.stats.hp * sp.revive_share
        hero.ability_used = best.ability_used
        pet = best.pet
        if pet is not None and pet.hp > 0:
            pet.owner = hero
            hero.pet = pet
        self._hero_extras(hero)
        self.revives.append((self._tick, name, "spell"))

    def _anger_pulse(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-18: units of the attacker inside that do not go for defenses
        go for them for `anger_time` seconds from now, and look for a target
        at once the first time (unless they already hit a defense or fight a
        unit). Not healers, pets, siege machines, the Grand Warden or wall
        breakers."""
        r2 = sp.radius ** 2
        tick = self._tick
        until = tick + int(round(sp.anger_time / TICK))
        for pool in (self._ground, self._air):
            for u in pool:
                st = u.stats
                if u.hp <= 0 or st.targets not in _ANGERS or st.pet or st.siege or st.heal \
                        or st.heal_chain or st.support or st.suicide:
                    continue
                if (u.x - px) ** 2 + (u.y - py) ** 2 > r2:
                    continue
                fresh = u.angry_until <= tick
                u.angry_until = until
                if fresh and u.foe is None and (u.target is None or
                                                not (u.target.stats.is_defense or u.target.awake)):
                    self._search_after(u, 0.0)

    def _phoenix_revive(self, hero: Troop, egg: Troop) -> None:
        """MISC-18: a hero with an unhatched phoenix is knocked out: he is
        back with all his hit points and takes no damage for `revive_time`
        seconds; then he falls for good and the phoenix hatches."""
        n = int(round(egg.stats.revive_time / TICK))
        hero.hp = hero.stats.hp
        hero.immune = max(hero.immune, self._tick + n)
        egg.egg = 2
        self._doomed.append((self._tick + n, hero, egg))
        self.revives.append((self._tick, hero.stats.name, "phoenix"))

    def _fall_for_good(self, tick: int) -> None:
        keep = []
        for item in self._doomed:
            end, hero, egg = item
            if end > tick:
                keep.append(item)
                continue
            self._hatch(egg)
            if hero.hp > 0:
                hero.immune = 0
                self._kill_troop(hero)
        self._doomed = keep

    def _hatch(self, egg: Troop) -> None:
        if egg.hp > 0 and egg.egg:
            egg.egg = 0
            egg.under = False
            egg.cloak = 0
            egg.wake = 0
            self._search_after(egg, 0.0)

    def _update_egg(self, t: Troop, tick: int) -> None:
        """MISC-18: an egg stays with its hero. If he leaves the field another
        way (recalled) it hatches (ASSUMPTION)."""
        h = t.owner
        if h is not None and (h.hp > 0 or t.egg == 2):
            t.x, t.y = h.x, h.y
            t.wake = tick + 1
            return
        self._hatch(t)

    # ------------------------------------------------------- town hall 16

    def _update_ruin_witch(self, t: Troop, tick: int) -> None:
        """MISC-20: a ruin witch walks to rubble, clears it, and a ruin knight
        comes out of it a little later. She never attacks."""
        st = t.stats
        b = t.rubble
        if b is not None:
            if t.vac_end:
                if tick < t.vac_end:
                    t.wake = t.vac_end
                    return
                # Cleared: the knight comes out `summon_delay` later, even if
                # she falls meanwhile.
                t.vac_end = 0
                t.rubble = None
                t.knights += 1
                due = tick + int(round(st.summon_delay / TICK))
                self._knights_due.append((due, b.cx, b.cy, stats.troop(st.rubble_summons, st.summon_level), t.id))
                self._knights_due.sort(key=lambda e: (e[0], e[4]))
                if st.summon_max and t.knights >= st.summon_max:
                    self._kill_troop(t, lost=False)     # her work is done: she is gone
                    return
                self._search_after(t, 0.0)
                return
            px, py = t.x, t.y
            dx = max(b.kx0 - px, 0.0, px - b.kx1)
            dy = max(b.ky0 - py, 0.0, py - b.ky1)
            if dx * dx + dy * dy < st.range * st.range:
                t.waypoint = None
                t.vac_end = tick + max(1, int(round(st.vacuum_time / TICK)))
                t.wake = t.vac_end
                return
            self._walk(t, b)
            grid = self._ground_trap_grid
            if grid is not None and st.triggers_traps:
                traps = grid[int(t.x + RING) * _TS + int(t.y + RING)]
                if traps is not None:
                    self._check_traps(t, traps)
            return
        if t.search_at is not None and self.time + _EPS < t.search_at:
            t.wake = self._tick_at(t.search_at)
            return
        # The nearest rubble (straight line to its footprint; ties: destroyed
        # first) no one has taken that she can walk to without breaking a wall.
        taken = self._rubble_taken
        px, py = t.x, t.y
        free = []
        for i, r in enumerate(self._rubble):
            owner = taken.get(r.id)
            if owner is not None and (owner.hp > 0 or owner.rubble is not r):
                continue
            dx = max(r.kx0 - px, 0.0, px - r.kx1)
            dy = max(r.ky0 - py, 0.0, py - r.ky1)
            free.append((dx * dx + dy * dy, i, r))
        free.sort(key=lambda e: (e[0], e[1]))
        best, best_plan = None, None
        for _, _, r in free:
            plan = self._plan(t, r)
            if plan[0] < _INF and plan[1] is None:
                best, best_plan = r, plan
                break
        t.last_search = self.time
        if best is None:
            t.search_at = self.time + self._search_interval
            t.wake = self._tick_at(t.search_at)
            return
        taken[best.id] = t
        t.rubble = best
        t.search_at = None
        t.path, t.path_i, t.blocking_wall = best_plan[2], 0, None

    def _raise_knights(self, tick: int) -> None:
        while self._knights_due and self._knights_due[0][0] <= tick:
            _, x, y, unit, wid = self._knights_due.pop(0)
            k = self._spawn(unit, x, y)
            k.summoned = True
            self.knights.append((tick, wid, k.id))

    def _update_troop_launcher(self, t: Troop, tick: int) -> None:
        """MISC-21: a troop launcher throws its barrels at the biggest group of
        attacking ground units, the first once a big enough unit is on the
        field, the rest evenly over its lifetime; it loses its hit points
        evenly over that time and breaks apart when it is done."""
        st = t.stats
        start = t.summon_tick
        if start < 0 and self._big_unit(t):
            start = t.summon_tick = tick
        if start >= 0:
            step = st.lifetime / st.barrels
            due = min(st.barrels, 1 + int((tick - start) * TICK / step + 1e-6))
            while t.spawned < due:
                t.spawned += 1
                self._throw_barrel(t)
            if t.spawned >= st.barrels:
                self._break_apart(t)
                return
        if self.time - t.deployed_at + TICK >= st.lifetime - 1e-6:
            self._break_apart(t)
            return
        t.hp -= st.decay * TICK
        if t.hp <= 0.0:
            self._kill_troop(t)

    _NOT_BIG = frozenset({"spell_skeleton", "bat", "furnace", "firemite"})

    def _big_unit(self, launcher: Troop) -> bool:
        """MISC-21: is an attacking unit of 2 or more housing space (or a
        hero) on the field?"""
        for u in self._live:
            st = u.stats
            if u is not launcher and u.hp > 0 and (st.housing >= 2 or st.hero) \
                    and st.name not in self._NOT_BIG and not st.siege:
                return True
        return False

    def _throw_barrel(self, t: Troop) -> None:
        st = t.stats
        r2 = st.group_radius * st.group_radius
        ground = [u for u in self._ground if u.hp > 0 and u is not t and not u.stats.siege]
        best, best_key = None, None
        for u in ground:
            weight = 0
            for v in ground:
                if (v.x - u.x) ** 2 + (v.y - u.y) ** 2 <= r2:
                    weight += v.stats.housing or v.stats.trap_housing
            key = (-weight, u.id)
            if best_key is None or key < best_key:
                best, best_key = u, key
        x, y = (best.x, best.y) if best is not None else (t.x, t.y)
        units = [stats.troop(name, st.barrel_level) for name, n in st.barrel for _ in range(n)]
        if t is self._carrier and self._castle_left:
            # One clan castle troop rides in each barrel, the smallest first.
            k = min(range(len(self._castle_left)), key=lambda i: (self._castle_left[i].housing, i))
            units.append(self._castle_left.pop(k))
        self.barrels.append((self._tick, t.id, x, y, t.stats.name))
        self._cargo.append((x, y, units))

    def _totem(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-19: a totem lands. The defenses with any part inside and the
        base's units inside stop for `landing_stun` seconds and drop their
        targets; then every defense may go for the totem until it falls."""
        st = stats.troop(sp.summons, sp.level)
        t = Troop(id=len(self.troops), stats=st, x=px, y=py, hp=st.hp, deployed_at=self.time,
                  search_at=None, clock=self._clock)
        t.cooldowns, t.windups = self._countdowns(st)
        t.summoned = True
        self.troops.append(t)
        self._totems.append(t)
        n = int(round(sp.landing_stun / TICK))
        for b in self._buildings_near(px, py, sp.radius):
            if (b.stats.is_defense or b.awake) and not b.hidden:
                b.stun = max(b.stun, sp.landing_stun)
                b.target = None
                b.beams = ()
                b.ramp_at = -1.0
                b.search_at = 0.0
        r2 = sp.radius * sp.radius
        until = self._tick + n
        for d in self._out:
            if d.hp > 0 and (d.x - px) ** 2 + (d.y - py) ** 2 <= r2:
                if d.frozen < until:
                    d.fire_tick += until - max(d.frozen, self._tick)
                    d.frozen = until
                d.foe = None
                d.search_at = self.time

    def _update_totems(self) -> None:
        keep = []
        for t in self._totems:
            if t.hp > 0:
                t.hp -= t.stats.decay * TICK
                if t.hp <= 0.0:
                    self._kill_troop(t)
                else:
                    keep.append(t)
        self._totems = keep

    def _fox_cloaks(self, tick: int) -> None:
        """MISC-22: a spirit fox hides itself and its hero for a while, at
        once and then every `invisible_every` seconds while it lives."""
        keep = []
        for fox in self._foxes:
            if fox.hp <= 0:
                continue
            keep.append(fox)
            if tick < fox.summon_tick:
                continue
            st = fox.stats
            end = tick + int(round(st.invisible / TICK))
            hero = fox.owner if fox.owner is not None and fox.owner.hp > 0 and fox.owner.pet is fox else None
            for u in (fox, hero):
                if u is not None and u.cloak < end:
                    seen = u.cloak <= tick
                    u.cloak = end
                    if seen:
                        self._let_go(u)
            fox.summon_tick = tick + int(round(st.invisible_every / TICK))
            self.fox_cloaks.append((tick, fox.id, hero.id if hero is not None else -1))
        self._foxes = keep

    # ------------------------------------------------------- town hall 17

    def _update_artillery(self, b: Building, cd: float) -> None:
        """DEF-33: the inferno artillery fires a volley of `max_targets`
        homing fireballs every `attack_speed` seconds at the nearest
        attacking units in range, ground or air, shared out nearest first
        (four or more: one each; three: two at the nearest; two: two each;
        one: all of them). The first volley comes one wind-up after a unit
        is in range (DEF-3)."""
        st = b.stats
        if self._alive == 0 and not self._totems:
            b.target = None
            return
        if b.target is None:
            now = self.time
            if now + _EPS < b.search_at:
                return
            b.search_at = now + self._search_interval
            picks = self._volley_targets(b)
            if not picks:
                return
            b.target = picks[0]
            b.windup = 0.0 if cd > 0.0 else st.windup
            return
        w = b.windup
        if w > 0.0:
            w -= TICK
            if w > _EPS:
                b.windup = w
                return
            b.windup = 0.0
        elif cd > 0.0:
            return
        picks = self._volley_targets(b)
        if not picks:
            b.target = None
            return
        b.target = picks[0]
        k = len(picks)
        for i in range(st.max_targets):
            self._fire(b, picks[i % k])
        b.cooldown = st.attack_speed / (1.0 - b.chill) if b.chill else st.attack_speed

    def _volley_targets(self, b: Building) -> list[Troop]:
        """The up to `max_targets` nearest visible attacking units (and
        totems) in reach of a defense, nearest first (ties: deployed first)."""
        cx, cy, rmin, rmax = b.cx, b.cy, b.min_reach2, b.reach2
        tick = self._tick
        ranked = []
        for pool in b.pools:
            for t in pool:
                if t.hp > 0 and t.cloak <= tick and not t.under:
                    d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                    if rmin <= d <= rmax:
                        ranked.append((d, t.id, t))
        for t in self._totems:
            if t.hp > 0:
                d = (t.x - cx) ** 2 + (t.y - cy) ** 2
                if rmin <= d <= rmax:
                    ranked.append((d, t.id, t))
        ranked.sort(key=lambda r: (r[0], r[1]))
        return [t for _, _, t in ranked[:b.stats.max_targets]]

    def _update_pools(self, tick: int) -> None:
        """DEF-33: the attacker's ground units in an inferno artillery's fire
        pools burn. The damage a second climbs from 0 to the pools' `fire_dps`
        over `fire_ramp` seconds spent in fire; standing in several only
        makes it climb faster (they do not add up). A unit out of every pool
        cools down at once (ASSUMPTION)."""
        pools = self._pools
        if pools[0][0] <= tick or pools[-1][0] <= tick:
            pools = self._pools = [q for q in pools if q[0] > tick]
        for t in tuple(self._ground):
            if t.hp <= 0 or t.under:
                continue
            n = 0
            dps = ramp = 0.0
            for _, x, y, r2, top, up in pools:
                if (t.x - x) ** 2 + (t.y - y) ** 2 <= r2:
                    n += 1
                    dps, ramp = top, up
            if n:
                t.burn += n * TICK
                heat = t.burn / ramp if ramp > 0.0 else 1.0
                self._damage_troop(t, dps * (heat if heat < 1.0 else 1.0) * TICK)
            elif t.burn:
                t.burn = 0.0

    def _burst(self, b: Building, tgt: Troop, raw: float, wound: bool) -> None:
        """DEF-34, DEF-35: a defense that fires in bursts: `burst_shots`
        shots `attack_speed` apart, then a pause of `burst_pause` seconds. A
        gap shorter than a tick (the firespitter's 0.064 s) means several
        shots in one tick, each on its exact time."""
        st = b.stats
        due = 0.0 if wound else max(raw, -TICK)   # when this shot was due, from now
        slow = 1.0 / (1.0 - b.chill) if b.chill else 1.0
        while due <= _EPS:
            if tgt.hp <= 0:
                b.target = None
                break
            if b.shells <= 0:
                b.shells = st.burst_shots       # a new burst
            self._fire(b, tgt)
            b.shells -= 1
            due += (st.attack_speed if b.shells else st.burst_pause) * slow
        b.cooldown = due if due > 0.0 else 0.0

    def _in_arc(self, b: Building, t: Troop) -> bool:
        """DEF-35: is the unit within the arc a firespitter turns in?"""
        return self._turn(math.atan2(t.y - b.cy, t.x - b.cx), b.facing) <= b.arc + 1e-9

    def _spit(self, b: Building, tgt: Troop, dmg: float) -> None:
        """DEF-35: a firespitter's fireball flies along the line from the
        firespitter through its target and burns the first `line_targets`
        attacking units on it (within `line_width` tiles of the line, out to
        its reach), ground or air, its target or not. It lands at once."""
        st = b.stats
        if tgt.stats.decoy:
            self._damage_troop(tgt, dmg)          # SPELL-19: a totem
            return
        cx, cy = b.cx, b.cy
        ux, uy = tgt.x - cx, tgt.y - cy
        n = math.hypot(ux, uy)
        if n < _EPS:
            self._damage_troop(tgt, dmg)
            return
        ux, uy = ux / n, uy / n
        reach = math.sqrt(b.reach2)
        w = st.line_width
        tick = self._tick
        hits = []
        for pool in b.pools:
            for u in pool:
                if u.hp > 0 and u.cloak <= tick and not u.under:
                    dx, dy = u.x - cx, u.y - cy
                    along = dx * ux + dy * uy
                    if 0.0 <= along <= reach and abs(dx * uy - dy * ux) <= w:
                        hits.append((along, u.id, u))
        hits.sort(key=lambda h: (h[0], h[1]))
        for _, _, u in hits[:st.line_targets]:
            self._damage_troop(u, dmg)

    def _crowd(self, trap: Trap) -> int:
        """TRAP-9: housing space of the attacking units (that set off traps)
        within a giga bomb's trigger radius."""
        r2 = trap.stats.trigger_radius ** 2
        tick = self._tick
        n = 0
        for pool in (self._ground, self._air):
            for u in pool:
                st = u.stats
                if u.hp > 0 and st.triggers_traps and not u.under \
                        and not (u.cloak > tick and st.brainwash) \
                        and (u.x - trap.cx) ** 2 + (u.y - trap.cy) ** 2 <= r2:
                    n += st.trap_housing
        return n

    def _giga_bomb(self, trap: Trap) -> None:
        """TRAP-9: a giga bomb goes off: every attacking unit, ground and air,
        within its blast takes the damage and is knocked `knockback` tiles
        straight away from its center (a ground unit only onto open ground;
        not a siege machine), and looks for a new target."""
        st = trap.stats
        cx, cy, r2, push = trap.cx, trap.cy, st.splash_radius ** 2, st.knockback
        pushed = []
        for pool, air in ((self._ground, False), (self._air, True)):
            for t in tuple(pool):
                if t.hp <= 0 or t.under:
                    continue
                dx, dy = t.x - cx, t.y - cy
                d2 = dx * dx + dy * dy
                if d2 > r2:
                    continue
                self._damage_troop(t, st.damage)
                if t.hp <= 0 or t.stats.siege:
                    continue
                d = math.sqrt(d2)
                if d < _EPS:
                    dx, dy, d = 1.0, 0.0, 1.0
                nx, ny = t.x + dx / d * push, t.y + dy / d * push
                lo, hi = -RING + 0.01, MAP_SIZE + RING - 0.01
                nx = lo if nx < lo else hi if nx > hi else nx
                ny = lo if ny < lo else hi if ny > hi else ny
                if air or self._open_cell(nx, ny):
                    t.x, t.y = nx, ny
                pushed.append(t.id)
                if t.foe is None and not t.rejoin and not t.stats.pet:
                    self._search_after(t, 0.0)
                else:
                    t.wake = self._tick + 1
        self.knockbacks.append((self._tick, trap.id, pushed))
        trap.state = SPENT

    def _hurl(self, t: Troop, victim: Building) -> None:
        """MISC-24: a meteor golem has thrown a meteormite at what it hit: it
        comes apart, at the end of the tick, into two meteormites with half
        the hit points it has then, one where the throw landed and one where
        it stood."""
        px, py = victim.nearest_point(t.x, t.y)
        self.hurls.append((self._tick, t.id, px, py))
        self._meteors.append(("split", t, px, py))

    def _walk_back(self, t: Troop) -> None:
        """MISC-24: the meteormite left behind walks straight to the other
        half (over walls and buildings), and once near enough they join. If
        that one fell it pairs with another lone meteormite, or fights on."""
        p = t.partner
        if p is None or p.hp <= 0:
            p, best = None, math.inf
            for u in self._ground:
                if u is not t and u.hp > 0 and u.golem is not None and not u.rejoin \
                        and (u.partner is None or u.partner.hp <= 0):
                    d = (u.x - t.x) ** 2 + (u.y - t.y) ** 2
                    if d < best:
                        p, best = u, d
            if p is None:
                t.rejoin = False
                t.partner = None
                self._search_after(t, 0.0)
                return
            t.partner = p
            p.partner = t
        self._step_toward(t, p.x, p.y, t.speed * TICK)
        self._trip_traps(t)
        r = t.golem.rejoin_radius
        if (t.x - p.x) ** 2 + (t.y - p.y) ** 2 <= r * r:
            t.rejoin = False
            self._meteors.append(("join", t, p))

    def _meteor_turns(self) -> None:
        """MISC-24: golems that came apart or meteormites that joined this tick."""
        waiting, self._meteors = self._meteors, []
        for item in waiting:
            if item[0] == "split":
                _, g, px, py = item
                if g.hp <= 0:
                    continue                    # it fell before it came apart
                hp = g.hp
                self._kill_troop(g, death_damage=False, effects=False, lost=False)
                st = stats.troop(g.stats.hurls, g.stats.level)
                if not self._open_cell(px, py):
                    # It lands on the near side of what it hit.
                    dx, dy = g.x - px, g.y - py
                    d = math.hypot(dx, dy)
                    for k in range(1, 7):
                        f = min(0.25 * k / d, 1.0) if d > _EPS else 1.0
                        if self._open_cell(px + dx * f, py + dy * f):
                            break
                    px, py = px + dx * f, py + dy * f
                thrown = self._spawn(st, px, py)
                stay = self._spawn(st, g.x, g.y)
                for m in (thrown, stay):
                    m.hp = hp / 2.0
                    m.golem = g.stats
                    m.summoned = True
                thrown.partner, stay.partner = stay, thrown
                stay.rejoin = True
                self._hand_over((g,), stay)
            else:
                _, a, b = item
                if a.hp <= 0 or b.hp <= 0:
                    if a.hp > 0:
                        a.rejoin = True         # it got there too late: look again
                    continue
                st = a.golem
                g = self._spawn(st, b.x, b.y)
                g.hp = min(a.hp + b.hp, st.hp)
                g.summoned = True
                g.immune = self._tick + 1 + int(round(st.rejoin_shield / TICK))
                self._hand_over((a, b), g)
                for m in (a, b):
                    self._kill_troop(m, death_damage=False, effects=False, lost=False)

    def _hand_over(self, old: tuple, new: Troop) -> None:
        """MISC-24: a golem that came apart, or meteormites that joined, are
        the same body to what was after them: defenses (single and multi
        targets), shots in flight and the base's units go on with the
        meteormite that stayed, or with the golem they became (ASSUMPTION)."""
        for b in self._defenses:
            if b.target in old:
                b.target = new
            if b.beams and any(u in old for u in b.beams):
                b.beams = tuple(dict.fromkeys(new if u in old else u for u in b.beams))
        for p in self.projectiles:
            if p.target in old:
                p.target = new
        for d in self._out:
            if d.foe in old:
                d.foe = new

    def _wagon_barrel(self, t: Troop, victim: Building) -> None:
        """MISC-25: a sky wagon throws a barrel at its target: the hit, then
        its units come out where it lands, with one clan castle troop it
        carries (the smallest first). After its last barrel it breaks
        apart."""
        st = t.stats
        self._damage_building(victim, st.damage_per_hit)
        px, py = victim.nearest_point(t.x, t.y)
        units = [stats.troop(name, level) for name, n, level in st.wagon for _ in range(n)]
        if t is self._carrier and self._castle_left:
            k = min(range(len(self._castle_left)), key=lambda i: (self._castle_left[i].housing, i))
            units.append(self._castle_left.pop(k))
        self.barrels.append((self._tick, t.id, px, py, t.stats.name))
        self._cargo.append((px, py, units))
        t.spawned += 1
        if t.spawned >= st.throws:
            self._break_apart(t)

    def _update_sneezy(self, t: Troop, tick: int) -> bool:
        """MISC-26: Sneezy sneezes a booger every `booger_every` seconds
        while fewer than `booger_max` of hers are alive. While her hero is up
        she does not attack: she flies after him, keeping within `keep_away`
        tiles. False once he is down (she then goes for defenses)."""
        st = t.stats
        every = int(round(st.booger_every / TICK))
        if tick - t.summon_tick >= every:
            t.summon_tick = tick
            t.raised = [u for u in t.raised or () if u.hp > 0]
            if len(t.raised) < st.booger_max:
                self._sneezes.append(t)
        h = t.owner
        if h is None or h.hp <= 0 or h.pet is not t:
            return False
        dx, dy = h.x - t.x, h.y - t.y
        d = math.hypot(dx, dy)
        if d > st.keep_away:
            self._step_toward(t, h.x, h.y, min(t.speed * TICK, d - st.keep_away))
            self._trip_traps(t)
        return True

    def _sneeze(self) -> None:
        waiting, self._sneezes = self._sneezes, []
        for t in waiting:
            if t.hp > 0:
                u = self._spawn(stats.troop(t.stats.boogers, t.stats.level), t.x, t.y)
                u.summoned = True
                t.raised.append(u)

    def _heroic_spell(self, sp: SpellStats, px: float, py: float) -> None:
        """SPELL-20: the attacker's units inside when it lands (not siege
        machines, not a miner underground) are faster, take less damage and
        (ground units) walk over walls for a while. The speed is a haste's
        (the larger stays), the damage cut an ice block's (the larger stays)."""
        tick = self._tick
        until = tick + int(round(sp.hero_time / TICK))
        r2 = sp.radius * sp.radius
        half = self.mechanics.rage_favorite_speed
        for u in self._live:
            st = u.stats
            if u.hp <= 0 or st.siege or u.under or (u.x - px) ** 2 + (u.y - py) ** 2 > r2:
                continue
            add = sp.speed_add * (sp.hero_factor if st.hero else 1.0 if st.targets == "any" else half)
            if u.haste_until <= tick:
                self._hasted.append(u)
                u.haste_add = add
            elif add > u.haste_add:
                u.haste_add = add
            u.haste_until = max(u.haste_until, until)
            if u.block_until <= tick or u.block_cut < sp.reduction:
                u.block_cut = sp.reduction
            u.block_until = max(u.block_until, until)
            if st.flying or st.jumps:
                continue
            if u.heroic_until <= tick:
                self._heroic.append(u)
            u.heroic_until = max(u.heroic_until, until)
            if (u.blocking_wall is not None or u.path is not None) and u.target is not None \
                    and u.target.hp > 0 and u.foe is None and st.targets != "walls":
                self._route(u, u.target)       # the walls in the way are open ground now
                u.engaged = None
                u.wake = tick

    # ------------------------------------------------------- town hall 18

    def _death_rage(self, u: Troop) -> None:
        """DEF-36: a fallen smasher leaves a rage spell for the base where he
        fell, like a rage spell tower's (DEF-28)."""
        st = u.stats
        tick = self._tick
        end = tick + int(round(st.death_rage_time / TICK))
        x, y, r2, boost = u.x, u.y, st.death_rage_radius ** 2, st.death_rage_boost
        self._rages.append([end, x, y, r2, boost])
        for d in self._defenses + self._cloaked:
            if (d.cx - x) ** 2 + (d.cy - y) ** 2 <= r2:
                if d.raged_until <= tick or boost >= d.rage_boost:
                    d.rage_boost = boost
                d.raged_until = max(d.raged_until, end)

    def _log(self, u: Troop, victim: Troop, dmg: float) -> None:
        """DEF-36: a logger's log lands on its target and rolls on `log_roll`
        tiles the way it was thrown: every attacking unit, ground or air,
        within `splash_radius` of its path takes the hit once and is knocked
        `pushback` tiles along it (a ground unit only onto open ground; not a
        siege machine), and looks again for what to do."""
        st = u.stats
        x0, y0 = victim.x, victim.y
        dx, dy = x0 - u.x, y0 - u.y
        n = math.hypot(dx, dy)
        if n < _EPS:
            dx, dy, n = 1.0, 0.0, 1.0
        dx, dy = dx / n, dy / n
        r2, roll, push = st.splash_radius ** 2, st.log_roll, st.pushback
        lo, hi = -RING + 0.01, MAP_SIZE + RING - 0.01
        hit = []
        for pool, air in ((self._ground, False), (self._air, True)):
            for t in tuple(pool):
                if t.hp <= 0 or t.under:
                    continue
                ax, ay = t.x - x0, t.y - y0
                along = ax * dx + ay * dy
                along = 0.0 if along < 0.0 else roll if along > roll else along
                if (ax - along * dx) ** 2 + (ay - along * dy) ** 2 > r2 + _EPS:
                    continue
                self._damage_troop(t, dmg)
                hit.append(t.id)
                if t.hp <= 0 or t.stats.siege or not push:
                    continue
                nx, ny = t.x + dx * push, t.y + dy * push
                nx = lo if nx < lo else hi if nx > hi else nx
                ny = lo if ny < lo else hi if ny > hi else ny
                if air or self._open_cell(nx, ny):
                    t.x, t.y = nx, ny
                if t.foe is None and not t.rejoin and not t.stats.pet:
                    self._search_after(t, 0.0)
                else:
                    t.wake = self._tick + 1
        self.guardian_logs.append((self._tick, u.id, hit))

    def _revenge_stage(self) -> None:
        """DEF-37: a building fell: a revenge tower moves to the stage the
        number of buildings destroyed has reached (it keeps its target)."""
        n = self.destroyed_scored
        for b in self._revenge:
            k = sum(1 for v in b.stats.stage_at if n >= v)
            if k > b.stage:
                b.stage = k
                st = b.stats = stats.building(b.stats.name, b.stats.level, f"stage_{k}")
                b.pools = ((self._ground,) if st.hits_ground else ()) + ((self._air,) if st.hits_air else ())
                b.reach2 = (st.range + self.mechanics.defense_range_bonus) ** 2
                b.min_reach2 = st.min_range ** 2
                b.kind, b.most = b._defense_kind()
                b.judged = st
                per = st.attack_speed / TICK
                b.carry = per > 0 and abs(per - round(per)) > 1e-6
                if b.search_at < self.time:
                    b.search_at = self.time
        self._revenge = [b for b in self._revenge if b.hp > 0 and b.stage < len(b.stats.stage_at)]

    def _zap(self, b: Building, tgt: Troop, dmg: float) -> None:
        """DEF-38: a super wizard tower's bolt: its target takes the hit, then
        up to `chain_targets` - 1 more attacking units within `chain_distance`
        tiles of the target, ground or air, the nearest first (ties: the one
        deployed first), each `chain_decay` less. It lands at once."""
        st = b.stats
        tick = self._tick
        px, py = tgt.x, tgt.y
        near = []
        r2 = st.chain_distance ** 2 + _EPS
        for pool in b.pools:
            for t in pool:
                if t is not tgt and t.hp > 0 and t.cloak <= tick:
                    d = (t.x - px) ** 2 + (t.y - py) ** 2
                    if d <= r2:
                        near.append((d, t.id, t))
        near.sort(key=lambda e: (e[0], e[1]))
        hit = [tgt] + [t for _, _, t in near[:st.chain_targets - 1]]
        self._damage_troop(tgt, dmg)
        rest = dmg * (1.0 - st.chain_decay)
        for t in hit[1:]:
            self._damage_troop(t, rest)
        self.zaps.append((tick, b.id, [t.id for t in hit]))

    # ------------------------------------------------------- town hall 19

    def _spiky_watch(self, b: Building) -> None:
        """DEF-40: a spiky tower wakes `spin_up` seconds after an attacking
        unit (an invisible one too) first comes within its range."""
        if b.spiky_from >= 0:
            return
        bx, by, r2 = b.cx, b.cy, b.reach2
        for pool in b.pools:
            for t in pool:
                if t.hp > 0 and (t.x - bx) ** 2 + (t.y - by) ** 2 <= r2:
                    b.spiky_from = self._tick + int(round(b.stats.spin_up / TICK))
                    return

    def _spike(self, t: Troop) -> None:
        """DEF-40: the spiky towers `t`'s attack just hit answer, each hit with
        a spike of `retaliate` of the unit's full hit points that lands at
        once, frozen or not, boosts or not."""
        hit, self._spiked = self._spiked, []
        for b in hit:
            if t.hp <= 0:
                break
            dmg = t.stats.hp * b.stats.retaliate
            self._damage_troop(t, dmg)
            self.spikes.append((self._tick, b.id, t.id, dmg))

