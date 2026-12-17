"""Loads troop, spell, building and town hall data from the TOML files in `data/`.

Keeping every number in data files (not code) is what makes the 1:1 goal
tractable: calibrating the sim against the real game is mostly editing TOML.
Where each number comes from is recorded in `data/SOURCES.md`.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Movement speed: the game files store a speed where 100 units = 1 tile per
# second. The number shown in the game is that value / 12.5 (rounded), so one
# tile per second is about 8 displayed units, but not exactly (the barbarian
# shows 18 and moves 2.2 tiles/s). The data files carry both numbers; the sim
# uses the game-file one. There is no conversion from the displayed number.
INTERNAL_SPEED_TO_TILES = 1.0 / 100.0


@dataclass(frozen=True)
class TroopStats:
    name: str
    level: int
    hp: float
    dps: float
    housing: int
    speed: float  # tiles per second
    range: float
    attack_speed: float
    targets: str  # any | defenses | resources | walls
    splash_radius: float
    wall_damage_mult: float
    suicide: bool
    damage_per_hit: float = 0.0
    flying: bool = False
    favorite_damage_mult: float = 1.0
    death_damage: float = 0.0
    death_radius: float = 0.0
    barracks: int = 1   # barracks level that unlocks the troop
    lab: int = 0        # laboratory level this troop level needs
    windup: float = 0.0   # seconds from coming into range to the first hit
    wall_cost_mult: float = 1.0   # multiplier on what a wall costs this troop's path search
    hits_air: bool = False     # can hit flying units (every troop can hit ground units)
    trap_housing: int = 0      # housing space a trap counts it as (a hero: 25)
    hero: bool = False
    recovery: float = 0.0      # hero: hit points its ability restores
    search_radius: float = 0.0   # hero: how far it looks for a target when defending
    heal: float = 0.0          # healer: hit points per pulse to a troop (splash_radius around her patient)
    heal_hero: float = 0.0     # the same to a hero
    jumps: bool = False        # walls are not in its way (hog rider, PATH-10)

    @property
    def is_spell(self) -> bool:
        return False


@dataclass(frozen=True)
class HeroAbility:
    """What a hero's ability does (the sum of its two pieces of equipment)."""
    recovery: float            # hit points restored
    rage_mult: float           # the hero's damage multiplier while enraged
    rage_speed: float          # tiles per second added while enraged
    rage_duration: float
    summons: str               # troop it summons ("" = none)
    summoned: int
    summon_mult: float         # the same three for the summoned troops
    summon_speed: float
    summon_duration: float


@dataclass(frozen=True)
class SpellStats:
    name: str
    level: int
    housing: int
    effect: str
    radius: float
    damage: float
    stun: float
    spell_factory: int = 1
    lab: int = 0
    heal: float = 0.0            # hit points per pulse to every troop of the attacker inside
    pulses: int = 1              # a lasting spell acts this many times, the first at once
    pulse_interval: float = 0.0  # seconds between pulses
    hero_factor: float = 1.0     # share of a healing (or of a rage's boosts) a hero gets
    damage_mult: float = 1.0     # rage: damage of a boosted troop, times normal (1 + increase)
    speed_add: float = 0.0       # rage: tiles per second a boosted troop is faster
    boost_time: float = 0.0      # rage: seconds one pulse's boost lasts

    @property
    def is_spell(self) -> bool:
        return True

    @property
    def duration(self) -> float:
        return (self.pulses - 1) * self.pulse_interval


@dataclass(frozen=True)
class BuildingStats:
    name: str
    level: int
    category: str
    size: int
    hp: float
    # Defense-only fields (zero for non-defenses).
    dps: float = 0.0
    range: float = 0.0
    min_range: float = 0.0
    attack_speed: float = 0.0
    splash_radius: float = 0.0
    hits_ground: bool = False
    hits_air: bool = False
    damage_per_hit: float = 0.0
    resource_target: bool = False    # goblins' favorite target
    lightning_immune: bool = False
    capacity: int = 0                # army camp / spell factory / spring trap
    th: int = 1                      # town hall level that allows this level
    # Trap-only fields.
    trigger_radius: float = 0.0
    delay: float = 0.0
    damage: float = 0.0
    speed: float = 0.0
    # How a defense's shot flies (data/mechanics.toml). Speed 0 = hits at once.
    projectile_speed: float = 0.0
    projectile_homing: bool = True
    windup: float = 0.0   # seconds from picking a target to the first shot
    core_inset: float = 0.0   # the solid core is the footprint shrunk by this on every side
    # Air sweeper: tiles it pushes air troops back, degrees it can turn in all,
    # degrees one gust covers.
    push: float = 0.0
    cone: float = 0.0
    gust_arc: float = 0.0
    hidden: bool = False     # cannot be seen, targeted or damaged until an attacker is within trigger_radius
    min_housing: int = 0     # trap: smallest unit (housing space) that sets it off

    @property
    def is_defense(self) -> bool:
        return self.category == "defense"

    @property
    def is_wall(self) -> bool:
        return self.category == "wall"

    @property
    def is_trap(self) -> bool:
        return self.category == "trap"


@dataclass(frozen=True)
class Mechanics:
    """Behavior constants from `data/mechanics.toml` (rule IDs and confidence
    are next to each value there). Pass a changed copy to `World(mechanics=...)`
    to try other values."""
    # [targeting]
    target_list_size: int
    wall_path_penalty: float
    search_interval: float
    retarget_delay_min: float
    retarget_delay_max: float
    forget_target_time: float
    # [walls]
    wall_cost_base: float
    wall_cost_health: float
    wall_cost_random: float
    wall_selected_discount: float
    wall_selected_time: float
    wall_cost_refresh: float
    wall_research_delay_max: float
    # [wall_cost_mult]: unit name -> multiplier
    wall_cost_mult: tuple[tuple[str, float], ...]
    # [wall_breaker]
    wb_smart_radius: float
    wb_smart_count: int
    wb_smart_limit: int
    wb_min_neighbors: int
    wb_blast_radius: float
    wb_death_radius: float
    # [geometry]
    deploy_ring: int
    env_tap_scatter: float
    core_inset: float
    core_inset_override: tuple[tuple[str, float], ...]
    # [combat]
    windup_cap: float
    defense_range_bonus: float
    air_troop_range_bonus: float
    # [clan_castle]
    cc_release_interval: float = 0.32
    cc_search_radius: float = 9.0
    alert_radius: float = 7.0
    alert_unit_radius: float = 7.0
    # [heroes]
    hero_auto_ability: bool = True
    hero_summon_radius: float = 1.0
    # [healer]
    heal_stack: tuple[float, ...] = (1.0,)
    healer_switch_factor: float = 1.5
    healer_area: float = 3.0
    # [hidden], [rage]
    reveal_interval: float = 0.5
    reveal_when_alone: bool = False
    reveal_at_destruction: float = 51.0
    reveal_retargets: bool = True
    hidden_red_zone: bool = False
    rage_favorite_speed: float = 0.5
    # [first_attack_delay]: unit name -> seconds
    first_attack_delay: tuple[tuple[str, float], ...] = ()
    # [projectiles]: defense name -> (speed, homing)
    projectiles: tuple[tuple[str, float, bool], ...] = ()

    def inset(self, name: str) -> float:
        """How far the solid core of a building is inside its footprint (U-6)."""
        return dict(self.core_inset_override).get(name, self.core_inset)

    def windup(self, name: str, attack_speed: float) -> float:
        """Seconds between a unit coming into range and its first hit (U-8)."""
        for n, delay in self.first_attack_delay:
            if n == name:
                return delay
        return min(attack_speed, self.windup_cap)

    def projectile(self, name: str) -> tuple[float, bool]:
        for n, speed, homing in self.projectiles:
            if n == name:
                return speed, homing
        return 0.0, True


@cache
def _load(filename: str) -> dict:
    with open(DATA_DIR / filename, "rb") as f:
        return tomllib.load(f)


@cache
def mechanics() -> Mechanics:
    raw = _load("mechanics.toml")
    tgt, walls, combat, wb = raw["targeting"], raw["walls"], raw["combat"], raw["wall_breaker"]
    geo = raw["geometry"]
    cc, heroes, healer = raw.get("clan_castle", {}), raw.get("heroes", {}), raw.get("healer", {})
    insets = [float(geo["core_inset"]), *map(float, geo.get("core_inset_override", {}).values())]
    if any(v < 0 or (2 * v) % 1 for v in insets):
        raise ValueError("core insets must be multiples of half a tile")
    return Mechanics(
        target_list_size=int(tgt["target_list_size"]),
        wall_path_penalty=float(tgt["wall_path_penalty"]),
        search_interval=float(tgt["search_interval"]),
        retarget_delay_min=float(tgt["retarget_delay_min"]),
        retarget_delay_max=float(tgt["retarget_delay_max"]),
        forget_target_time=float(tgt["forget_target_time"]),
        wall_cost_base=float(walls["cost_base"]),
        wall_cost_health=float(walls["cost_health"]),
        wall_cost_random=float(walls["cost_random"]),
        wall_selected_discount=float(walls["selected_discount"]),
        wall_selected_time=float(walls["selected_time"]),
        wall_cost_refresh=float(walls["cost_refresh"]),
        wall_research_delay_max=float(walls["research_delay_max"]),
        wall_cost_mult=tuple((n, float(v)) for n, v in raw.get("wall_cost_mult", {}).items()),
        wb_smart_radius=float(wb["smart_radius"]),
        wb_smart_count=int(wb["smart_count"]),
        wb_smart_limit=int(wb["smart_limit"]),
        wb_min_neighbors=int(wb["min_neighbors"]),
        wb_blast_radius=float(wb["blast_radius"]),
        wb_death_radius=float(wb["death_radius"]),
        deploy_ring=int(raw["map"]["deploy_ring"]),
        env_tap_scatter=float(raw["map"]["env_tap_scatter"]),
        core_inset=float(geo["core_inset"]),
        core_inset_override=tuple((n, float(v)) for n, v in geo.get("core_inset_override", {}).items()),
        windup_cap=float(combat["windup_cap"]),
        defense_range_bonus=float(combat["defense_range_bonus"]),
        air_troop_range_bonus=float(combat["air_troop_range_bonus"]),
        cc_release_interval=float(cc.get("release_interval", 0.32)),
        cc_search_radius=float(cc.get("search_radius", 9.0)),
        alert_radius=float(cc.get("alert_radius", 7.0)),
        alert_unit_radius=float(cc.get("unit_radius", 7.0)),
        hero_auto_ability=bool(heroes.get("auto_ability", True)),
        hero_summon_radius=float(heroes.get("summon_radius", 1.0)),
        heal_stack=tuple(float(v) / 100.0 for v in healer.get("stack_percent", (100,))),
        healer_switch_factor=float(healer.get("switch_factor", 1.5)),
        healer_area=float(healer.get("area", 3.0)),
        reveal_interval=float(raw.get("hidden", {}).get("reveal_interval", 0.5)),
        reveal_when_alone=bool(raw.get("hidden", {}).get("reveal_when_alone", False)),
        reveal_at_destruction=float(raw.get("hidden", {}).get("reveal_at_destruction", 51)),
        reveal_retargets=bool(raw.get("hidden", {}).get("reveal_retargets", True)),
        hidden_red_zone=bool(raw.get("hidden", {}).get("red_zone", False)),
        rage_favorite_speed=float(raw.get("rage", {}).get("favorite_speed_factor", 0.5)),
        first_attack_delay=tuple((n, float(v)) for n, v in raw.get("first_attack_delay", {}).items()),
        projectiles=tuple((n, float(v["speed"]), bool(v["homing"]))
                          for n, v in raw.get("projectiles", {}).items()),
    )


_FILES = {"troop": "troops.toml", "spell": "spells.toml", "building": "buildings.toml"}

# ------------------------------------------------------------------- names


def troop_names() -> list[str]:
    """Every troop, in barracks unlock order, then the heroes."""
    return list(_load("troops.toml").keys())


def hero_names() -> list[str]:
    return [n for n, raw in _load("troops.toml").items() if raw.get("hero")]


def is_hero(name: str) -> bool:
    return bool(_load("troops.toml").get(name, {}).get("hero"))


# The speed shown in the game (and used by "moves N faster" bonuses) is the
# game-file speed / 12.5; the sim moves game-file speed / 100 tiles per second.
SHOWN_SPEED_TO_TILES = 12.5 * INTERNAL_SPEED_TO_TILES


def spell_names() -> list[str]:
    return list(_load("spells.toml").keys())


def unit_names() -> list[str]:
    """Everything an attacker can deploy: troops, then spells."""
    return troop_names() + spell_names()


def is_spell(name: str) -> bool:
    return name in _load("spells.toml")


def building_names(category: str | None = None) -> list[str]:
    table = _load("buildings.toml")
    return [n for n, raw in table.items() if category is None or raw["category"] == category]


def defense_names() -> list[str]:
    return building_names("defense")


def trap_names() -> list[str]:
    return building_names("trap")


# ------------------------------------------------------------------ levels


def max_level(kind: str, name: str) -> int:
    """Highest level in the data files (kind: troop | spell | building)."""
    return len(_load(_FILES[kind])[name]["levels"])


def _hero_rows(name: str, level: int, th: int | None) -> tuple[dict, list[dict]]:
    """(the hero's level row, his equipment's level rows), with the weaker
    numbers of town halls 4 and 5 put in when `th` is one of them."""
    raw = _load("troops.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    row = dict(raw["levels"][level - 1])
    gear = []
    for piece in raw.get("equipment", ()):
        e = _load("equipment.toml")[piece]
        g = {k: v for k, v in e.items() if k not in ("levels", "low_th")}
        g.update(e["levels"][0])
        gear.append((e, g))
    if th is not None and level == 1:
        for low in raw.get("low_th", ()):
            if low["th"] == th:
                row.update(low)
        for e, g in gear:
            for low in e.get("low_th", ()):
                if low["th"] == th:
                    g.update(low)
    return row, [g for _, g in gear]


@cache
def hero_ability(name: str, level: int = 1, th: int | None = None) -> HeroAbility:
    """The ability of a hero with his default equipment. `th` is the
    attacker's town hall (the hero is weaker at town halls 4 and 5)."""
    row, gear = _hero_rows(name, level, th)
    recovery = float(row.get("recovery", 0.0)) + sum(float(g.get("recovery", 0.0)) for g in gear)
    out = dict(recovery=recovery, rage_mult=1.0, rage_speed=0.0, rage_duration=0.0, summons="",
               summoned=0, summon_mult=1.0, summon_speed=0.0, summon_duration=0.0)
    for g in gear:
        mult = 1.0 + float(g.get("damage_increase", 0.0)) / 100.0
        speed = float(g.get("speed_increase", 0.0)) * SHOWN_SPEED_TO_TILES
        if g.get("summons"):
            out.update(summons=g["summons"], summoned=int(g["summoned"]), summon_mult=mult,
                       summon_speed=speed, summon_duration=float(g["rage_duration"]))
        else:
            out.update(rage_mult=mult, rage_speed=speed, rage_duration=float(g["duration"]))
    return HeroAbility(**out)


@cache
def hero(name: str, level: int = 1, th: int | None = None) -> TroopStats:
    """A hero as he fights for an attacker of town hall `th` (None = full
    strength): his own numbers plus what his equipment adds."""
    base = troop(name, level)
    row, gear = _hero_rows(name, level, th)
    hp = float(row["hp"]) + sum(float(g.get("hp", 0.0)) for g in gear)
    dps = float(row["dps"]) + sum(float(g.get("dps", 0.0)) for g in gear)
    return replace(base, hp=hp, dps=dps, damage_per_hit=dps * base.attack_speed,
                   recovery=hero_ability(name, level, th).recovery)


@cache
def troop(name: str, level: int = 1) -> TroopStats:
    """A troop's stats. For a hero these are his own full-strength numbers,
    without equipment; `hero()` gives the ones he fights with."""
    raw = _load("troops.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    lv = raw["levels"][level - 1]
    attack_speed = float(raw["attack_speed"])
    suicide = bool(raw["suicide"])
    # For a suicide troop `dps` is the damage of its one explosion.
    dps = float(lv["dps"])
    targets = raw["targets"]
    fav = float(raw.get("wall_damage_mult" if targets == "walls" else "favorite_damage_mult", 1.0))
    mech = mechanics()
    splash_radius = float(raw["splash_radius"])
    death_radius = float(raw.get("death_radius", 0.0))
    if targets == "walls":
        # The blast of a wall breaker is a behavior constant (PATH-8).
        splash_radius, death_radius = mech.wb_blast_radius, mech.wb_death_radius
    return TroopStats(
        name=name,
        level=level,
        hp=float(lv["hp"]),
        dps=dps,
        housing=int(raw["housing"]),
        speed=raw["speed_internal"] * INTERNAL_SPEED_TO_TILES,
        range=float(raw["range"]),
        attack_speed=attack_speed,
        targets=targets,
        splash_radius=splash_radius,
        wall_damage_mult=fav if targets == "walls" else 1.0,
        suicide=suicide,
        damage_per_hit=dps if suicide else dps * attack_speed,
        flying=bool(raw.get("flying", False)),
        favorite_damage_mult=fav,
        death_damage=float(lv.get("death_damage", 0.0)),
        death_radius=death_radius,
        barracks=int(raw.get("barracks", 1)),
        lab=int(lv.get("lab", 0)),
        windup=mech.windup(name, attack_speed),
        wall_cost_mult=dict(mech.wall_cost_mult).get(name, 1.0),
        hits_air=bool(raw.get("hits_air", False)),
        trap_housing=int(raw.get("trap_housing", raw["housing"])),
        hero=bool(raw.get("hero", False)),
        recovery=float(lv.get("recovery", 0.0)),
        search_radius=float(raw.get("search_radius", 0.0)),
        heal=float(lv.get("heal", 0.0)) * attack_speed,
        heal_hero=float(lv.get("heal_hero", lv.get("heal", 0.0))) * attack_speed,
        jumps=bool(raw.get("jumps_walls", False)),
    )


@cache
def spell(name: str, level: int = 1) -> SpellStats:
    raw = _load("spells.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    lv = raw["levels"][level - 1]
    return SpellStats(
        name=name,
        level=level,
        housing=int(raw["housing"]),
        effect=raw["effect"],
        radius=float(raw["radius"]),
        damage=float(lv.get("damage", 0.0)),
        stun=float(raw.get("stun", 0.0)),
        spell_factory=int(raw.get("spell_factory", 1)),
        lab=int(lv.get("lab", 0)),
        heal=float(lv.get("heal", 0.0)),
        pulses=int(raw.get("pulses", 1)),
        pulse_interval=float(raw.get("pulse_interval", 0.0)),
        hero_factor=float(raw.get("hero_percent", 100.0)) / 100.0,
        # The listed percentage is an increase: 130 means 2.3 times the damage.
        damage_mult=1.0 + float(lv.get("damage_percent", 0.0)) / 100.0,
        speed_add=float(lv.get("speed_increase", 0.0)) * SHOWN_SPEED_TO_TILES,
        boost_time=float(raw.get("boost_time", 0.0)),
    )


def unit(name: str, level: int = 1) -> TroopStats | SpellStats:
    return spell(name, level) if is_spell(name) else troop(name, level)


@cache
def building(name: str, level: int = 1) -> BuildingStats:
    raw = _load("buildings.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    lv = raw["levels"][level - 1]
    dps = float(lv.get("dps", 0.0))
    attack_speed = float(raw.get("attack_speed", 0.0))
    shot_speed, shot_homing = mechanics().projectile(name)
    size = int(raw["size"])
    inset = mechanics().inset(name)
    if raw["category"] == "trap" or 2 * inset >= size:
        inset = 0.0
    return BuildingStats(
        name=name,
        level=level,
        category=raw["category"],
        size=int(raw["size"]),
        hp=float(lv.get("hp", 0.0)),
        dps=dps,
        range=float(raw.get("range", 0.0)),
        min_range=float(raw.get("min_range", 0.0)),
        attack_speed=attack_speed,
        splash_radius=float(lv.get("radius", raw.get("splash_radius", 0.0))),
        hits_ground=bool(raw.get("hits_ground", False)),
        hits_air=bool(raw.get("hits_air", False)),
        damage_per_hit=dps * attack_speed,
        resource_target=bool(raw.get("resource_target", False)),
        lightning_immune=bool(raw.get("lightning_immune", False)),
        capacity=int(lv.get("capacity", 0)),
        th=int(lv.get("th", 1)),
        trigger_radius=float(raw.get("trigger_radius", 0.0)),
        delay=float(raw.get("delay", 0.0)),
        damage=float(lv.get("damage", 0.0)),
        speed=float(raw.get("speed", 0.0)),
        projectile_speed=shot_speed,
        projectile_homing=shot_homing,
        windup=mechanics().windup(name, attack_speed),
        core_inset=inset,
        push=float(lv.get("push", 0.0)),
        cone=float(raw.get("cone", 0.0)),
        gust_arc=float(raw.get("gust_arc", 0.0)),
        hidden=bool(raw.get("hidden", False)),
        min_housing=int(raw.get("min_housing", 0)),
    )


# -------------------------------------------------------------- town halls


def th_levels() -> list[int]:
    """Town hall levels the data files describe."""
    return sorted(int(k[2:]) for k in _load("town_halls.toml"))


def building_counts(th: int) -> dict[str, int]:
    """How many of each building (walls included, traps not) a town hall allows."""
    return dict(_load("town_halls.toml")[f"th{th}"].get("buildings", {}))


def trap_counts(th: int) -> dict[str, int]:
    return dict(_load("town_halls.toml")[f"th{th}"].get("traps", {}))


@cache
def building_level_at_th(name: str, th: int) -> int:
    """Highest level of a building or trap at a town hall (0 = not available)."""
    if name == "town_hall":
        return min(th, max_level("building", name))
    levels = _load("buildings.toml")[name]["levels"]
    return sum(1 for lv in levels if lv.get("th", 1) <= th)


@cache
def troop_level_at_th(name: str, th: int) -> int:
    """Highest level of a troop or spell at a town hall (0 = not unlocked):
    limited by the barracks / spell factory and by the laboratory."""
    if is_spell(name):
        raw = _load("spells.toml")[name]
        unlocked = building_level_at_th("spell_factory", th) >= raw.get("spell_factory", 1)
    else:
        raw = _load("troops.toml")[name]
        if raw.get("hero"):
            # A hero needs his hero hall; his levels are capped by the town hall.
            if building_level_at_th("hero_hall", th) < raw.get("hero_hall", 1):
                return 0
            return sum(1 for lv in raw["levels"] if lv.get("th", 1) <= th)
        if "dark_barracks" in raw:
            unlocked = building_level_at_th("dark_barracks", th) >= raw["dark_barracks"]
        else:
            unlocked = building_level_at_th("barracks", th) >= raw.get("barracks", 1)
    if not unlocked:
        return 0
    lab = building_level_at_th("laboratory", th)
    return sum(1 for lv in raw["levels"] if lv.get("lab", 0) <= lab)


def hero_defends(name: str, th: int) -> bool:
    """Does this hero defend a base of this town hall (he attacks from an
    earlier one)?"""
    raw = _load("troops.toml")[name]
    return bool(raw.get("hero")) and th >= raw.get("defends_from_th", 1) and troop_level_at_th(name, th) > 0


def units_at_th(th: int) -> list[str]:
    """Troops and spells unlocked at a town hall."""
    return [n for n in unit_names() if troop_level_at_th(n, th) > 0]


def max_level_at_th(kind: str, name: str, th: int) -> int:
    """`max_level` limited to what a town hall allows (kind: troop | spell | building)."""
    if kind == "building":
        return building_level_at_th(name, th)
    return troop_level_at_th(name, th)


def camp_capacity(th: int) -> int:
    """Total troop housing space of a maxed set of army camps."""
    n = building_counts(th).get("army_camp", 0)
    lvl = building_level_at_th("army_camp", th)
    return n * building("army_camp", lvl).capacity if n and lvl else 0


def spell_capacity(th: int) -> int:
    n = building_counts(th).get("spell_factory", 0)
    lvl = building_level_at_th("spell_factory", th)
    return building("spell_factory", lvl).capacity if n and lvl else 0


def army_housing(army: dict[str, int]) -> tuple[int, int]:
    """(troop housing, spell housing) an army uses."""
    troops = sum(n * troop(k).housing for k, n in army.items() if not is_spell(k))
    spells = sum(n * spell(k).housing for k, n in army.items() if is_spell(k))
    return troops, spells


def army_problems(army: dict[str, int], th: int) -> list[str]:
    """Why an army could not be brought to an attack from this town hall
    (empty list = it is a legal army)."""
    out = []
    for name, n in army.items():
        if n > 0 and troop_level_at_th(name, th) == 0:
            out.append(f"{name} is not unlocked at town hall {th}")
        elif n > 1 and is_hero(name):
            out.append(f"there is only one {name}")
    troops, spells = army_housing(army)
    if troops > camp_capacity(th):
        out.append(f"troops need {troops} housing space, camps hold {camp_capacity(th)}")
    if spells > spell_capacity(th):
        out.append(f"spells need {spells} housing space, the spell factory holds {spell_capacity(th)}")
    return out
