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
    hits_ground: bool = True   # can hit ground units (an air-mode trap skeleton cannot)
    splash_around: bool = False   # its splash is centered on itself (valkyrie)
    death_hits_units: bool = False   # its death damage also hurts enemy ground units (golem)
    splits_into: str = ""      # troop it breaks into when it dies (golem: golemite) ...
    splits: int = 0            # ... and how many
    summoned_only: bool = False   # never trained: comes out of something else
    triggers_traps: bool = True   # a summoned skeleton sets off no trap (TRAP-2)
    splits_defense: int = 0       # lava hound: pups when it dies defending a base
    tantrum_radius: float = 0.0   # baby dragon: no other air unit of his side this near ...
    tantrum_hit: float = 0.0      # ... and each hit does this much ...
    tantrum_speed: float = 0.0    # ... this many seconds apart
    summons: str = ""             # witch: what she raises ...
    summon: int = 0               # ... how many at a time ...
    summon_max: int = 0           # ... at most this many of hers alive ...
    summon_level: int = 1         # ... of this level ...
    summon_interval: float = 0.0  # ... every this many seconds
    burrows: bool = False         # miner: underground between targets (no damage, no traps)
    bounce: float = 0.0           # bowler: tiles his boulder rolls on to a second splash
    resource_mult: float = 1.0    # bat: share of its damage it does to resource buildings
    # Town hall 11.
    chain_targets: int = 0        # electro dragon (AIR-8): buildings one hit chains through ...
    chain_distance: float = 0.0   # ... each within this many tiles of the one before ...
    chain_decay: float = 0.0      # ... each this share weaker
    strikes: int = 0              # electro dragon: bolts when it dies ...
    strike_damage: float = 0.0    # ... each doing this much ...
    strike_radius: float = 0.0    # ... landing within this many tiles of it ...
    strike_area: float = 0.0      # ... to buildings within this many tiles of the spot
    slow: float = 0.0             # ice golem (DEF-21): share of attack rate a defense it hits loses ...
    slow_time: float = 0.0        # ... for this many seconds
    freeze: float = 0.0           # ice golem: seconds it freezes what is around when it dies ...
    freeze_radius: float = 0.0    # ... within this many tiles (attacking) ...
    freeze_defense: float = 0.0   # ... and the same two when it defends
    freeze_radius_defense: float = 0.0
    super_of: str = ""            # super troop: its base troop
    mega_bomb: bool = False       # super wall breaker: its death damage goes off however it dies
    deploy_cloak: float = 0.0     # sneaky goblin: seconds no one sees it after it is dropped
    pierce: float = 0.0           # super archer: tiles her arrow flies, through buildings
    support: bool = False         # grand warden (HERO-4): follows the other troops
    aura_radius: float = 0.0      # grand warden: reach of his aura
    # Town hall 12.
    siege: bool = False           # a siege machine: no camp space, carries the clan castle troops
    workshop: int = 0             # siege machine: workshop level that makes it
    mites: int = 0                # yeti: yetimites he carries ...
    mite_first: float = 0.0       # ... the first jumps out after this much damage taken ...
    mite_every: float = 0.0       # ... and one more every this much after that
    town_hall_mult: float = 1.0   # yetimite: damage multiplier against the town hall
    poison_dps: float = 0.0       # headhunter: her hits poison: damage per second ...
    poison_slow: float = 0.0      # ... share of speed lost ...
    poison_attack: float = 0.0    # ... share of attack rate lost ...
    poison_time: float = 0.0      # ... for this many seconds after the last hit
    slam_radius: float = 0.0      # stone slammer: reach of the second blow ...
    slam_full: float = 0.0        # ... at full strength out to here ...
    slam_max: float = 0.0         # ... its damage there ...
    slam_min: float = 0.0         # ... and at the edge ...
    slam_wall_mult: float = 1.0   # ... and the multiplier on walls
    # Town hall 13.
    fights_units: bool = False    # royal champion (TGT-12): takes on the base's units too
    aura_hp: float = 0.0          # apprentice warden (HERO-6): percent more hit points in his aura
    lifetime: float = 0.0         # siege barracks (MISC-7): seconds it lasts ...
    spawns: tuple = ()            # ... and the (troop, how many) it lets out over that time
    decay: float = 0.0            # hit points lost every second (log launcher; siege barracks: hp / lifetime)
    log_range: float = 0.0        # log launcher (MISC-8): tiles a log rolls ...
    log_hits: int = 0             # ... buildings it hits at most ...
    point_blank: float = 0.0      # ... and the blast around the launcher with each log ...
    point_blank_radius: float = 0.0   # ... out to this many tiles
    # Town hall 14.
    aura_damage: float = 0.0      # electro titan (MISC-12): her aura's hit (aura_radius) ...
    aura_speed: float = 0.0       # ... every this many seconds
    heal_chain: int = 0           # druid (MISC-13): units one heal reaches ...
    heal_bounce: float = 0.0      # ... each within this many tiles of the one before
    transform_after: float = 0.0  # ... seconds until he turns into ...
    transforms_into: str = ""     # ... this unit (also when his hit points run out)
    pet: bool = False             # a pet (MISC-11): comes down with its hero ...
    pet_rule: str = ""            # ... "near", "hero_target" or "heal_hero" ...
    pet_radius: float = 0.0       # ... "near": what it goes for is within this of the hero
    rage_time: float = 0.0        # mighty yak: enraged this long when its hero falls ...
    rage_mult: float = 1.0        # ... with this damage multiplier ...
    rage_speed: float = 0.0       # ... and this many tiles per second faster
    burst: int = 0                # flame flinger (MISC-14): shots in a burst ...
    burst_gap: float = 0.0        # ... this many seconds apart ...
    fire_radius: float = 0.0      # ... each leaving a fire this wide ...
    fire_time: float = 0.0        # ... for this long ...
    fire_dps: float = 0.0         # ... doing this much a second
    # Town hall 15.
    wall_hit: float = 0.0         # root rider (MISC-15): her hit on a wall piece ...
    wall_speed: float = 0.0       # ... every this many seconds
    stun_time: float = 0.0        # battle drill (MISC-17), diggy (MISC-18): coming up it stuns defenses ...
    stun_radius: float = 0.0      # ... within this many tiles (0: only the one it came up at) ...
    wall_break_radius: float = 0.0   # ... and breaks the wall pieces this near (the drill)
    revive_time: float = 0.0      # phoenix (MISC-18): seconds its hero is back and unhurt
    # Town hall 16.
    rubble_summons: str = ""      # ruin witch (MISC-20): what she raises from rubble ...
    vacuum_time: float = 0.0      # ... after clearing it this long ...
    summon_delay: float = 0.0     # ... and waiting this long (summon_level, summon_max: which and how many)
    decoy: bool = False           # a totem (SPELL-19): every defense may target it, nothing else sees it
    barrel: tuple = ()            # troop launcher (MISC-21): (troop, how many) in a barrel ...
    barrels: int = 0              # ... barrels in all ...
    barrel_level: int = 1         # ... level of the troops in them ...
    group_radius: float = 0.0     # ... thrown at the unit with the most housing space this near it
    invisible: float = 0.0        # spirit fox (MISC-22): seconds it hides itself and its hero ...
    invisible_every: float = 0.0  # ... every this many seconds
    brainwash: float = 0.0        # angry jelly (MISC-23): seconds its hero goes for defenses
    # Town hall 17.
    hurls: str = ""               # meteor golem (MISC-24): what each attack throws (and it comes apart into) ...
    rejoin_radius: float = 0.0    # ... the two halves join again this near each other ...
    rejoin_shield: float = 0.0    # ... and the golem takes no damage for this long
    wagon: tuple = ()             # sky wagon (MISC-25): (troop, how many, level) in each barrel ...
    throws: int = 0               # ... barrels before it breaks apart
    boogers: str = ""             # sneezy (MISC-26): what she sneezes ...
    booger_every: float = 0.0     # ... every this many seconds ...
    booger_max: int = 0           # ... at most this many alive ...
    keep_away: float = 0.0        # ... and she keeps this far from her hero while he is up
    # Town hall 18. Guardians (DEF-36): the base's unit at the town hall (the
    # guardian shrine from town hall 19); it goes for attacking units this
    # near its post; this share of a poison's damage hurts it; a splash that
    # reaches both layers (the smasher); a death blast that reaches air units
    # (the longshot); the smasher's rage when the town hall falls (shown
    # speed in tiles a second, damage multiplier) and the rage spell he
    # leaves (radius, seconds, boost as a fraction); the logger's knockback
    # and how far its log rolls on.
    guardian: bool = False
    patrol_radius: float = 0.0
    poison_share: float = 1.0
    splash_both: bool = False
    death_air: bool = False
    hall_rage_speed: float = 0.0
    hall_rage_mult: float = 1.0
    death_rage_radius: float = 0.0
    death_rage_time: float = 0.0
    death_rage_boost: float = 0.0
    pushback: float = 0.0
    log_roll: float = 0.0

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
    summon_cloak: float = 0.0  # seconds the summoned troops cannot be seen (archer puppet)
    cloak_duration: float = 0.0   # seconds the hero cannot be seen (invisibility vial) ...
    cloak_bonus: float = 0.0      # ... and the damage added to each of her hits meanwhile
    summon_level: int = 0         # level of the summoned troops (0 = what the attacker researched)
    orb_damage: float = 0.0       # dark orb: damage to everything it passes ...
    orb_radius: float = 0.0       # ... within this many tiles ...
    orb_slow: float = 0.0         # ... which is slowed by this share ...
    orb_slow_time: float = 0.0    # ... for this many seconds
    tome_duration: float = 0.0    # eternal tome: seconds nothing in the aura takes damage ...
    tome_linger: float = 0.0      # ... and kept this long after leaving it
    aura_hp_percent: float = 0.0  # life gem: extra hit points of a unit in the aura, percent ...
    aura_hp_cap: float = 0.0      # ... at most this many ...
    aura_housing: int = 0         # ... for at most this much housing space at a time
    shield_damage: float = 0.0    # seeking shield (HERO-7): damage to each target ...
    shield_targets: int = 0       # ... and how many targets
    # Town hall 15 (HERO-8): the fire heart and the flame blower.
    self_heal: float = 0.0        # hit points a second the hero heals himself (passive)
    defeat_damage: float = 0.0    # damage around him when he is knocked out ...
    defeat_radius: float = 0.0    # ... within this many tiles
    cone_damage: float = 0.0      # the ability's cone of fire: damage ...
    cone_radius: float = 0.0      # ... reach ...
    cone_angle: float = 0.0       # ... and full width in degrees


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
    dark_spell_factory: int = 0  # dark spell factory level that unlocks it (0 = not a dark spell)
    max_dps: float = 0.0         # poison: highest damage per second ...
    ramp: float = 0.0            # ... reached after this many seconds in it
    linger: float = 0.0          # poison: seconds it keeps acting on a unit that left
    slow_speed: float = 0.0      # poison: share of its speed a unit loses
    slow_attack: float = 0.0     # poison: share added to the time between a unit's hits
    percent: float = 0.0         # earthquake: share of a building's hit points, in percent
    freeze: float = 0.0          # freeze: seconds the defenses and the base's units inside stop
    jump_time: float = 0.0       # jump: seconds the walls inside are open ground
    summons: str = ""            # skeleton spell: the unit it brings ...
    count: int = 0               # ... how many ...
    spawn_time: float = 0.0      # ... one after another over this many seconds
    summon_level: int = 1        # bat spell: level of the bats
    capacity: int = 0            # clone: housing space it copies in all ...
    lifespan: float = 0.0        # ... and seconds a copy lasts
    cloak_time: float = 0.0      # invisibility: seconds one pulse hides a unit for
    grow_time: float = 0.0       # overgrowth: seconds the buildings stay tangled
    block_time: float = 0.0      # ice block (SPELL-16): seconds the units inside stand still ...
    reduction: float = 0.0       # ... taking this share less damage
    revive_share: float = 0.0    # revive (SPELL-17): share of his hit points a hero comes back with
    anger_time: float = 0.0      # angry (SPELL-18): seconds a unit goes for defenses
    landing_stun: float = 0.0    # totem (SPELL-19): seconds it stuns what is inside as it lands ...
    eagle_weight: int = 0        # ... and what it counts toward waking the eagle artillery (0: 5 x housing)
    hero_time: float = 0.0       # heroic (SPELL-20): seconds its speed, damage cut and wall walk last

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
    capacity_siege: int = 0          # clan castle: siege machines it holds for an attack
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
    quake_immune: bool = False   # the earthquake spell does no damage to it
    death_damage: float = 0.0    # bomb tower: damage to attacking ground units ...
    death_radius: float = 0.0    # ... within this many tiles of its center ...
    death_delay: float = 0.0     # ... this long after it is destroyed (DEF-14)
    death_air: bool = False      # the blast hits air units too (the Giga Tesla's)
    wake_at: int = 0             # town hall weapon: wakes at this destruction percent (or when hit)
    spawned: int = 0             # skeleton trap: how many skeletons it lets out ...
    spawn_level: int = 1         # ... of this level ...
    spawn_interval: float = 0.0  # ... one every this many seconds
    air_speed: float = 0.0       # skeleton trap: tiles per second of a skeleton in air mode
    slots: int = 0               # hero hall: heroes that may attack, and that defend
    modes: tuple = ()            # x-bow: the modes a layout may name ...
    mode: str = ""               # ... and the one this is (its range and hits_air)
    # Inferno tower (DEF-16). Single mode: the damage per second steps up to
    # dps2 after ramp_times[0] and dps3 after ramp_times[1] seconds on one
    # target. Multi mode: up to max_targets targets at dps.
    ramp: bool = False
    dps2: float = 0.0
    dps3: float = 0.0
    ramp_times: tuple = ()
    multi: bool = False
    max_targets: int = 0
    # Eagle artillery (DEF-19): asleep until `activation` housing space of units
    # was put down; `burst` shells `attack_speed` apart every `burst_interval`
    # seconds, `shock_damage` out to `shock_radius` around each.
    activation: int = 0
    burst: int = 0
    burst_interval: float = 0.0
    shock_radius: float = 0.0
    shock_damage: float = 0.0
    # Tornado trap (TRAP-8): seconds it lasts, damage in all, pull in tiles per
    # second (on a unit of pull weight 1) and the factor for air units.
    duration: float = 0.0
    total_damage: float = 0.0
    pull: float = 0.0
    air_pull: float = 0.0
    # Town hall 13. The Giga Inferno's blast (DEF-23) also slows the attacking
    # units it reaches: `death_slow` off speed and attack rate for
    # `death_slow_time` seconds.
    death_slow: float = 0.0
    death_slow_time: float = 0.0
    # Scattershot (DEF-24): its shot hits the target, then a cone of
    # `scatter_cone` degrees behind it: from the hit's damage at the target to
    # `inner_min` `scatter_inner` tiles behind, then from `outer_max` there to
    # `outer_min` at `scatter_outer` tiles. Only the target's layer.
    scatter_cone: float = 0.0
    scatter_inner: float = 0.0
    scatter_outer: float = 0.0
    inner_min: float = 0.0
    outer_max: float = 0.0
    outer_min: float = 0.0
    # Town hall 14. The Giga Inferno's blast leaves a poison cloud (DEF-26):
    # up to `death_poison` damage a second for `death_slow_time` seconds.
    death_poison: float = 0.0
    # A builder's hut from level 2 (DEF-25, MISC-10): its builder repairs
    # `repair` hit points a second, in hits `repair_speed` seconds apart, on
    # damaged buildings within `repair_range` tiles of the hut; he walks at
    # `builder_speed` tiles a second.
    repair: float = 0.0
    repair_range: float = 0.0
    repair_speed: float = 0.0
    builder_speed: float = 0.0
    # Town hall 15. Spell tower (DEF-28): the spell it holds is `mode`
    # (rage, poison, invisibility); it casts it `spell_radius` wide for
    # `duration` seconds, then waits `recharge` seconds. Rage and poison go
    # off once an attacking unit has been within `range` for `dwell` seconds;
    # invisibility when a building within `range` is hit. Rage: defenses and
    # the base's units inside hit `boost` harder; poison: up to `poison_dps`,
    # `poison_slow` slower. Monolith (DEF-27): each shot also takes
    # `bonus_percent` percent of its target's hit points.
    tower: bool = False
    spell_radius: float = 0.0
    recharge: float = 0.0
    dwell: float = 0.0
    boost: float = 0.0
    poison_dps: float = 0.0
    poison_slow: float = 0.0
    bonus_percent: float = 0.0
    # Town hall 16. Ricochet cannon (DEF-30): a shot bounces on to
    # `chain_targets` - 1 more units, each within `chain_distance` tiles of
    # the one before, each `chain_decay` (a share) weaker. Multi-archer tower
    # (DEF-31): `archers` shots each volley, spread over the nearest units.
    chain_targets: int = 0
    chain_distance: float = 0.0
    chain_decay: float = 0.0
    archers: int = 0
    # Town hall 17. Inferno artillery (DEF-33): a town hall weapon that is a
    # defense from the start and fires volleys of `max_targets` fireballs,
    # each leaving a fire pool (`fire_radius` tiles, `fire_time` seconds, up
    # to `fire_dps`, reached after `fire_ramp` seconds in fire). Bursts
    # (DEF-34 multi-gear tower in fast mode, DEF-35 firespitter):
    # `burst_shots` shots `attack_speed` apart, then `burst_pause` seconds.
    # Firespitter: each shot hits the first `line_targets` units on its line
    # (`line_width` either side), and it turns only `arc` degrees. Giga bomb
    # (TRAP-9): set off by `group_housing` housing space in its trigger
    # radius, `visible` to the attacker, knocks units back `knockback` tiles.
    artillery: bool = False
    fire_dps: float = 0.0
    fire_time: float = 0.0
    fire_radius: float = 0.0
    fire_ramp: float = 0.0
    burst_shots: int = 0
    burst_pause: float = 0.0
    line_targets: int = 0
    line_width: float = 0.0
    arc: float = 0.0
    group_housing: int = 0
    visible: bool = False
    knockback: float = 0.0
    # Town hall 18. The guardians that may defend a town hall from level
    # `guardian_from` (DEF-36; names in troops.toml, the first the default).
    # Revenge tower (DEF-37): buildings destroyed for each of its stages
    # (it does nothing before the first). Super wizard tower (DEF-38): its
    # bolt chains to `chain_targets` - 1 more units near its target, each
    # taking the same share (`chain_flat`).
    guardians: tuple = ()
    guardian_from: int = 0
    stage_at: tuple = ()
    chain_flat: bool = False
    # Town hall 19. Spiky tower (DEF-40): it answers each hit with this share
    # of the hitter's full hit points, `spin_up` seconds after it wakes.
    # Firecracker tower (DEF-41): its cone reaches both layers. Town hall
    # troops (DEF-39): option name -> (count, group, min_level), the default
    # option (trigger_radius: how near an attacker brings them out).
    retaliate: float = 0.0
    spin_up: float = 0.0
    scatter_both: bool = False
    hall_troops: tuple = ()
    hall_default: str = ""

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
    orb_range: float = 10.0
    orb_speed: float = 5.0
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
        orb_range=float(heroes.get("orb_range", 10.0)),
        orb_speed=float(heroes.get("orb_speed", 5.0)),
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
    """Every troop an attacker can bring, in barracks unlock order, then the
    heroes. Units that only come out of something else (a golem's golemites,
    a skeleton trap's skeletons) are not among them."""
    return [n for n, raw in _load("troops.toml").items() if not raw.get("summoned_only")]


def pet_names() -> list[str]:
    """Pets (town hall 14, MISC-11): they come to an attack with a hero."""
    return [n for n, raw in _load("troops.toml").items() if raw.get("pet")]


def is_pet(name: str) -> bool:
    return bool(_load("troops.toml").get(name, {}).get("pet"))


@cache
def pet_level_at_th(name: str, th: int) -> int:
    """Highest level of a pet at a town hall (0 = its pet house level is not
    there yet): each level row names the town hall its pet house level needs,
    and a row's own `pet_house` (the pet's when left out) the pet house level."""
    raw = _load("troops.toml")[name]
    house = building_level_at_th("pet_house", th)
    first = raw.get("pet_house", 1)
    if house < first:
        return 0
    return sum(1 for lv in raw["levels"] if lv.get("th", 1) <= th and lv.get("pet_house", first) <= house)


# The pairing each pet's wiki page recommends (strategy sections, revisions in
# SOURCES.md): the yak breaks walls for the king, the unicorn heals a queen
# walk, the owl adds damage to the warden, L.A.S.S.I jumps walls with the
# champion. From town hall 15 the Dragon Duke takes the phoenix, the first of
# the two pets his page calls by far the most common with him (the other, the
# angry jelly, comes at town hall 16). The town hall 15 and 16 pets' own pages
# recommend heroes that already have a pet here (frosty and the warden, diggy
# and the spirit fox with the champion, the poison lizard and the angry jelly
# with the king), so those pairs stay.
_PET_PAIRS = {"barbarian_king": "mighty_yak", "archer_queen": "unicorn",
              "grand_warden": "electro_owl", "royal_champion": "lassi",
              "dragon_duke": "phoenix"}


def hero_flies(name: str, modes: dict[str, str] | None = None) -> bool:
    """Whether a hero flies on attack: the Minion Prince and the Dragon Duke
    always, the Grand Warden in his air mode."""
    return bool(_load("troops.toml").get(name, {}).get("flying")) or (modes or {}).get(name) == "air"


def pet_walled(name: str) -> bool:
    """A pet that walks and is stopped by walls (it neither flies, jumps
    walls nor burrows): the mighty yak, frosty, the poison lizard, the spirit
    fox. Behind a hero that flies it is left on the far side of every wall."""
    raw = _load("troops.toml").get(name, {})
    return not (raw.get("flying") or raw.get("jumps_walls") or raw.get("burrows"))


def default_pets(th: int, heroes, modes: dict[str, str] | None = None) -> dict[str, str]:
    """Which pet goes with which hero when the attacker does not say. Of all
    the ways to share out the pets the town hall has, the one that gives a
    pet to as many heroes as it can; then puts a pet that walls stop
    (`pet_walled`) with a hero that flies (`hero_flies`, `modes` the heroes'
    modes) as few times as it can; then keeps as many of the pairs
    the pets' wiki pages recommend (`_PET_PAIRS`) as it can; then gives the
    heroes, in the order given, the pets first in the data. So with no hero
    that flies each takes his recommended pet and the others the pets left
    in data order. An assumption: the player chooses."""
    heroes = tuple(dict.fromkeys(h for h in heroes if is_hero(h)))
    fly = tuple(h for h in heroes if hero_flies(h, modes))
    return dict(_default_pets(int(th), heroes, fly))


def _pairing_cost(pairs, fly) -> tuple:
    """How a pairing (a hero -> pet dict) ranks in `default_pets`: lower is
    better, by the rules there in order (the data-order tie-break aside)."""
    return (-len(pairs), sum(1 for h, p in pairs.items() if h in fly and pet_walled(p)),
            -sum(1 for h, p in pairs.items() if _PET_PAIRS.get(h) == p))


@cache
def _default_pets(th: int, heroes: tuple, fly: tuple) -> tuple:
    from itertools import permutations
    pets = [p for p in pet_names() if pet_level_at_th(p, th) > 0]
    if not heroes or not pets:
        return ()
    order = {p: i for i, p in enumerate(pets)}
    slots = pets + [None] * max(len(heroes) - len(pets), 0)
    best, best_key = None, None
    for pick in permutations(slots, len(heroes)):
        pairs = {h: p for h, p in zip(heroes, pick) if p is not None}
        key = _pairing_cost(pairs, fly) + (tuple(len(pets) if p is None else order[p] for p in pick),)
        if best_key is None or key < best_key:
            best, best_key = pairs, key
    return tuple(best.items())


def pet_pairings(th: int, heroes, modes: dict[str, str] | None = None) -> list[dict[str, str]]:
    """The pairings worth trying besides `default_pets` (first in the list):
    that one with two heroes' pets swapped, or one hero's pet traded for a
    pet nobody brings; never one with more pets that walls stop behind
    heroes that fly than `default_pets` has."""
    heroes = [h for h in dict.fromkeys(heroes) if is_hero(h)]
    first = default_pets(th, heroes, modes)
    fly = {h for h in heroes if hero_flies(h, modes)}
    spare = [p for p in pet_names() if pet_level_at_th(p, th) > 0 and p not in first.values()]
    out = [first]
    with_pet = [h for h in heroes if h in first]
    for i, a in enumerate(with_pet):
        for b in with_pet[i + 1:]:
            out.append({**first, a: first[b], b: first[a]})
        for p in spare:
            out.append({**first, a: p})
    worst = _pairing_cost(first, fly)[1]
    seen, keep = set(), []
    for pairs in out:
        k = tuple(sorted(pairs.items()))
        if k not in seen and _pairing_cost(pairs, fly)[1] <= worst:
            seen.add(k)
            keep.append(pairs)
    return keep


def summoned_names() -> list[str]:
    """Units that are never trained: they come out of a troop or a trap."""
    return [n for n, raw in _load("troops.toml").items() if raw.get("summoned_only")]


def summoner(name: str) -> str:
    """The unit a summoned-only unit is drawn as: what it comes out of (the
    hero, for a piece of equipment), or its entry's `layer`; "" for any other
    unit."""
    raw = _load("troops.toml").get(name, {})
    src = str(raw.get("layer", raw.get("summoned_by", "")))
    return str(_load("equipment.toml").get(src, {}).get("hero", src))


# Super troops (wiki Super_Troops): boosted from town hall 11, at most two kinds at a time.
SUPER_TROOP_TH = 11
MAX_SUPER_TROOPS = 2


def is_super_troop(name: str) -> bool:
    return bool(_load("troops.toml").get(name, {}).get("super_of"))


def hero_modes(name: str) -> list[str]:
    """The modes an attacker can set a hero to (the Grand Warden: ground, air)."""
    return list(_load("troops.toml").get(name, {}).get("modes", ()))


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
    """Defenses, and buildings that become one at a higher level (a builder's
    hut from level 2, DEF-25)."""
    table = _load("buildings.toml")
    return [n for n, raw in table.items()
            if raw["category"] == "defense" or raw.get("weapon", {}).get("category") == "defense"]


def trap_names() -> list[str]:
    return building_names("trap")


# ------------------------------------------------------------------ levels


def max_level(kind: str, name: str) -> int:
    """Highest level in the data files (kind: troop | spell | building)."""
    return len(_load(_FILES[kind])[name]["levels"])


def equipment_names(hero_name: str) -> list[str]:
    """The pieces of equipment a hero carries on attack (his default ones)."""
    return list(_load("troops.toml")[hero_name].get("equipment", ()))


@cache
def equipment_level_at_th(piece: str, th: int) -> int:
    """Highest level of a piece of hero equipment at a town hall: limited by
    the blacksmith (none below town hall 8, so level 1 there)."""
    smith = building_level_at_th("blacksmith", th) if "blacksmith" in _load("buildings.toml") else 0
    return max(1, sum(1 for lv in _load("equipment.toml")[piece]["levels"] if lv.get("blacksmith", 0) <= smith))


def _hero_rows(name: str, level: int, th: int | None, gear_levels: tuple = ()) -> tuple[dict, list[dict]]:
    """(the hero's level row, his equipment's level rows), with the weaker
    numbers of town halls 4 and 5 put in when `th` is one of them.
    `gear_levels` are the levels of his pieces, in order (missing: 1)."""
    raw = _load("troops.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    row = dict(raw["levels"][level - 1])
    gear = []
    for k, piece in enumerate(raw.get("equipment", ())):
        e = _load("equipment.toml")[piece]
        g = {key: v for key, v in e.items() if key not in ("levels", "low_th")}
        lv = gear_levels[k] if k < len(gear_levels) else 1
        g.update(e["levels"][max(1, min(int(lv), len(e["levels"]))) - 1])
        gear.append((e, g))
    if th is not None and level == 1 and not any(int(v) > 1 for v in gear_levels):
        for low in raw.get("low_th", ()):
            if low["th"] == th:
                row.update(low)
        for e, g in gear:
            for low in e.get("low_th", ()):
                if low["th"] == th:
                    g.update(low)
    return row, [g for _, g in gear]


@cache
def hero_ability(name: str, level: int = 1, th: int | None = None, gear: tuple = ()) -> HeroAbility:
    """The ability of a hero with his default equipment. `th` is the
    attacker's town hall (the hero is weaker at town halls 4 and 5); `gear`
    the levels of his pieces of equipment, in order (missing: level 1)."""
    row, pieces = _hero_rows(name, level, th, gear)
    recovery = float(row.get("recovery", 0.0)) + sum(float(g.get("recovery", 0.0)) for g in pieces)
    out = dict(recovery=recovery, rage_mult=1.0, rage_speed=0.0, rage_duration=0.0, summons="",
               summoned=0, summon_mult=1.0, summon_speed=0.0, summon_duration=0.0)
    for g in pieces:
        mult = 1.0 + float(g.get("damage_increase", 0.0)) / 100.0
        speed = float(g.get("speed_increase", 0.0)) * SHOWN_SPEED_TO_TILES
        if g.get("summons"):
            out.update(summons=g["summons"], summoned=int(g["summoned"]), summon_mult=mult,
                       summon_speed=speed, summon_duration=float(g.get("rage_duration", 0.0)),
                       summon_cloak=float(g.get("invisible", 0.0)), summon_level=int(g.get("summon_level", 0)))
            if "invisible_hero" in g:
                out.update(cloak_duration=float(g["invisible_hero"]))
        elif "orb_damage" in g:
            out.update(orb_damage=float(g["orb_damage"]), orb_radius=float(g["orb_radius"]),
                       orb_slow=float(g["slow"]) / 100.0, orb_slow_time=float(g["slow_duration"]))
        elif "shot_damage" in g:
            out.update(cloak_duration=float(g["duration"]), cloak_bonus=float(g["shot_damage"]))
        elif "damage_increase" in g:
            out.update(rage_mult=mult, rage_speed=speed, rage_duration=float(g["duration"]))
        elif "tome_duration" in g:
            out.update(tome_duration=float(g["tome_duration"]), tome_linger=float(g.get("tome_linger", 0.0)))
        elif "shield_damage" in g:
            out.update(shield_damage=float(g["shield_damage"]), shield_targets=int(g["shield_targets"]))
        elif "cone_damage" in g:
            out.update(cone_damage=float(g["cone_damage"]), cone_radius=float(g["cone_radius"]),
                       cone_angle=float(g["cone_angle"]))
        elif "self_heal" in g:
            out.update(self_heal=float(g["self_heal"]), defeat_damage=float(g.get("defeat_damage", 0.0)),
                       defeat_radius=float(g.get("defeat_radius", 0.0)))
        elif "aura_hp_percent" in g:
            out.update(aura_hp_percent=float(g["aura_hp_percent"]), aura_hp_cap=float(g["aura_hp_cap"]),
                       aura_housing=int(g.get("aura_housing", 0)))
    return HeroAbility(**out)


@cache
def hero(name: str, level: int = 1, th: int | None = None, gear: tuple = ()) -> TroopStats:
    """A hero as he fights for an attacker of town hall `th` (None = full
    strength): his own numbers plus what his equipment adds. `gear`: the
    levels of his pieces of equipment, in order (missing: level 1). A hero
    that defends a base carries no equipment: that is `troop(name, level)`."""
    base = troop(name, level)
    row, pieces = _hero_rows(name, level, th, gear)
    hp = float(row["hp"]) + sum(float(g.get("hp", 0.0)) for g in pieces)
    dps = float(row["dps"]) + sum(float(g.get("dps", 0.0)) for g in pieces)
    out = replace(base, hp=hp, dps=dps, damage_per_hit=dps * base.attack_speed,
                  recovery=hero_ability(name, level, th, gear).recovery)
    raw = _load("troops.toml")[name]
    if raw.get("rampage_radius"):
        # HERO-8: the Dragon Duke's royal rampage, on attack only: the baby
        # dragon's tantrum with his own numbers.
        out = replace(out, tantrum_radius=float(raw["rampage_radius"]),
                      tantrum_hit=out.damage_per_hit * (1.0 + float(raw["rampage_damage"]) / 100.0),
                      tantrum_speed=out.attack_speed / (1.0 + float(raw["rampage_speed"]) / 100.0))
    return out


@cache
def troop(name: str, level: int = 1) -> TroopStats:
    """A troop's stats. For a hero these are his own full-strength numbers,
    without equipment; `hero()` gives the ones he fights with."""
    raw = _load("troops.toml")[name]
    # A super troop's levels start at its base troop's level `first_level`.
    first = int(raw.get("first_level", 1))
    index = max(1, min(level - first + 1, len(raw["levels"])))
    level = first + index - 1
    lv = raw["levels"][index - 1]
    attack_speed = float(raw["attack_speed"])
    suicide = bool(raw["suicide"])
    # For a suicide troop `dps` is the damage of its one explosion.
    dps = float(lv["dps"])
    targets = raw["targets"]
    fav = float(raw.get("wall_damage_mult" if targets == "walls" else "favorite_damage_mult", 1.0))
    mech = mechanics()
    splash_radius = float(raw["splash_radius"])
    death_radius = float(raw.get("death_radius", 0.0))
    if targets == "walls" and not raw.get("mega_bomb"):
        # The blast of a wall breaker is a behavior constant (PATH-8).
        splash_radius, death_radius = mech.wb_blast_radius, mech.wb_death_radius
    return TroopStats(
        name=name,
        level=level,
        hp=float(lv["hp"]) + float(lv.get("armor", 0.0)),
        dps=dps,
        housing=int(raw["housing"]),
        speed=raw["speed_internal"] * INTERNAL_SPEED_TO_TILES,
        range=float(raw["range"]),
        attack_speed=attack_speed,
        targets=targets,
        splash_radius=splash_radius,
        wall_damage_mult=fav if targets == "walls" else float(raw.get("wall_damage_mult", 1.0)),
        suicide=suicide,
        damage_per_hit=dps if suicide else float(lv.get("damage_per_hit", dps * attack_speed)),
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
        hits_ground=bool(raw.get("hits_ground", True)),
        splash_around=bool(raw.get("splash_around", False)),
        death_hits_units=bool(raw.get("death_hits_units", False)),
        splits_into=str(raw.get("splits_into", "")),
        splits=int(lv.get("splits", 0)),
        summoned_only=bool(raw.get("summoned_only", False)),
        triggers_traps=bool(raw.get("triggers_traps", True)),
        splits_defense=int(lv.get("splits_defense", lv.get("splits", 0))),
        tantrum_radius=float(raw.get("tantrum_radius", 0.0)),
        tantrum_hit=float(lv.get("tantrum_hit", 0.0)),
        tantrum_speed=float(lv["tantrum_hit"]) / float(lv["tantrum_dps"]) if "tantrum_hit" in lv else 0.0,
        summons=str(raw.get("summons", "")),
        summon=int(lv.get("summon", 0)),
        summon_max=int(lv.get("summon_max", 0)),
        summon_level=int(lv.get("summon_level", 1)),
        summon_interval=float(raw.get("summon_interval", 0.0)),
        burrows=bool(raw.get("burrows", False)),
        bounce=float(raw.get("bounce", 0.0)),
        resource_mult=float(raw.get("resource_damage_mult", 1.0)),
        chain_targets=int(raw.get("chain_targets", 0)),
        chain_distance=float(raw.get("chain_distance", 0.0)),
        chain_decay=float(raw.get("chain_decay", 0.0)) / 100.0,
        strikes=int(lv.get("strikes", 0)),
        strike_damage=float(lv.get("strike_damage", 0.0)),
        strike_radius=float(raw.get("strike_radius", 0.0)),
        strike_area=float(raw.get("strike_area", 0.0)),
        slow=float(raw.get("slow", 0.0)) / 100.0,
        slow_time=float(raw.get("slow_time", 0.0)),
        freeze=float(lv.get("freeze", 0.0)),
        freeze_radius=float(raw.get("freeze_radius", 0.0)),
        freeze_defense=float(lv.get("freeze_defense", 0.0)),
        freeze_radius_defense=float(raw.get("freeze_radius_defense", 0.0)),
        super_of=str(raw.get("super_of", "")),
        mega_bomb=bool(raw.get("mega_bomb", False)),
        deploy_cloak=float(raw.get("cloak", 0.0)),
        pierce=float(raw.get("pierce", 0.0)),
        support=bool(raw.get("support", False)),
        aura_radius=float(raw.get("aura_radius", 0.0)),
        siege=bool(raw.get("siege", False)),
        workshop=int(raw.get("workshop", 0)),
        mites=int(lv.get("mites", 0)),
        mite_first=float(raw.get("mite_first", 0.0)),
        mite_every=float(raw.get("mite_every", 0.0)),
        town_hall_mult=float(raw.get("town_hall_damage_mult", 1.0)),
        poison_dps=float(lv.get("poison_dps", 0.0)),
        poison_slow=float(lv.get("poison_slow", 0.0)) / 100.0,
        poison_attack=float(lv.get("poison_attack", 0.0)) / 100.0,
        poison_time=float(raw.get("poison_time", 0.0)),
        slam_radius=float(raw.get("slam_radius", 0.0)),
        slam_full=float(raw.get("slam_full", 0.0)),
        slam_max=float(lv.get("slam_max", 0.0)),
        slam_min=float(lv.get("slam_min", 0.0)),
        slam_wall_mult=float(raw.get("slam_wall_mult", 1.0)),
        fights_units=bool(raw.get("fights_units", False)),
        aura_hp=float(lv.get("aura_hp", 0.0)),
        lifetime=float(lv.get("lifetime", raw.get("lifetime", 0.0))),
        spawns=tuple(zip(raw.get("spawns", ()), lv.get("spawned", ()))) if raw.get("spawns") else (),
        decay=float(raw.get("decay", 0.0)) or (float(lv["hp"]) / float(lv.get("lifetime", raw.get("lifetime", 0.0)))
                                               if lv.get("lifetime", raw.get("lifetime")) else 0.0),
        log_range=float(raw.get("log_range", 0.0)),
        log_hits=int(raw.get("log_hits", 0)),
        point_blank=float(lv.get("point_blank", 0.0)),
        point_blank_radius=float(raw.get("point_blank_radius", 0.0)),
        aura_damage=float(lv.get("aura_damage", 0.0)),
        aura_speed=float(raw.get("aura_speed", 0.0)),
        heal_chain=int(raw.get("heal_chain", 0)),
        heal_bounce=float(raw.get("heal_bounce", 0.0)),
        transform_after=float(raw.get("transform_after", 0.0)),
        transforms_into=str(raw.get("transforms_into", "")),
        pet=bool(raw.get("pet", False)),
        pet_rule=str(raw.get("pet_rule", "")),
        pet_radius=float(raw.get("pet_radius", 0.0)),
        rage_time=float(raw.get("rage_time", 0.0)),
        rage_mult=1.0 + float(raw.get("rage_damage", 0.0)) / 100.0,
        rage_speed=float(raw.get("rage_speed", 0.0)) * SHOWN_SPEED_TO_TILES,
        burst=int(raw.get("burst", 0)),
        burst_gap=float(raw.get("burst_gap", 0.0)),
        fire_radius=float(raw.get("fire_radius", 0.0)),
        fire_time=float(raw.get("fire_time", 0.0)),
        fire_dps=float(lv.get("fire_dps", 0.0)),
        wall_hit=float(lv.get("wall_hit", 0.0)),
        wall_speed=float(raw.get("wall_speed", 0.0)),
        stun_time=float(lv.get("stun_time", raw.get("stun_time", 0.0))),
        stun_radius=float(raw.get("stun_radius", 0.0)),
        wall_break_radius=float(raw.get("wall_break_radius", 0.0)),
        revive_time=float(lv.get("revive_time", 0.0)),
        rubble_summons=str(raw.get("rubble_summons", "")),
        vacuum_time=float(raw.get("vacuum_time", 0.0)),
        summon_delay=float(raw.get("summon_delay", 0.0)),
        decoy=bool(raw.get("decoy", False)),
        barrel=tuple(zip(raw.get("barrel", ()), lv.get("barrel", ()))) if raw.get("barrel") else (),
        barrels=int(lv.get("barrels", 0)),
        barrel_level=int(lv.get("barrel_level", 1)),
        group_radius=float(raw.get("group_radius", 0.0)),
        invisible=float(lv.get("invisible", 0.0)),
        invisible_every=float(raw.get("invisible_every", 0.0)),
        brainwash=float(lv.get("brainwash", 0.0)),
        hurls=str(raw.get("hurls", "")),
        rejoin_radius=float(raw.get("rejoin_radius", 0.0)),
        rejoin_shield=float(raw.get("rejoin_shield", 0.0)),
        wagon=tuple(zip(raw.get("wagon", ()), lv.get("wagon", ()), lv.get("wagon_levels", ()))) if raw.get("wagon") else (),
        throws=int(lv.get("throws", 0)),
        boogers=str(raw.get("boogers", "")),
        booger_every=float(raw.get("booger_every", 0.0)),
        booger_max=int(raw.get("booger_max", 0)),
        keep_away=float(raw.get("keep_away", 0.0)),
        guardian=bool(raw.get("guardian", False)),
        patrol_radius=float(raw.get("patrol_radius", raw.get("search_radius", 0.0))) if raw.get("guardian") else 0.0,
        poison_share=float(raw.get("poison_share", 100.0)) / 100.0,
        splash_both=bool(raw.get("splash_both", False)),
        death_air=bool(raw.get("death_air", False)),
        hall_rage_speed=float(raw.get("hall_rage_speed", 0.0)) * SHOWN_SPEED_TO_TILES,
        hall_rage_mult=1.0 + float(raw.get("hall_rage_damage", 0.0)) / 100.0,
        death_rage_radius=float(raw.get("death_rage_radius", 0.0)),
        death_rage_time=float(raw.get("death_rage_time", 0.0)),
        death_rage_boost=float(raw.get("death_rage_boost", 0.0)) / 100.0,
        pushback=float(raw.get("pushback", 0.0)),
        log_roll=float(lv.get("log_roll", 0.0)),
    )


@cache
def trap_skeleton(level: int = 1, air: bool = False, air_speed: float = 0.0) -> TroopStats:
    """A skeleton a skeleton trap lets out: on the ground it fights ground
    units; in air mode it floats, fights only air units and moves at
    `air_speed` tiles per second."""
    st = troop("trap_skeleton", level)
    if not air:
        return st
    return replace(st, flying=True, hits_air=True, hits_ground=False, speed=air_speed or st.speed)


@cache
def spell(name: str, level: int = 1) -> SpellStats:
    raw = _load("spells.toml")[name]
    level = max(1, min(level, len(raw["levels"])))
    lv = raw["levels"][level - 1]
    poison = raw["effect"] == "poison"
    interval = float(raw.get("pulse_interval", 0.0))
    pulses = int(raw.get("pulses", 1))
    if "duration" in lv and interval > 0.0 and raw["effect"] in ("haste", "invisibility", "angry"):
        pulses = int(float(lv["duration"]) / interval + 1e-9) + 1   # a pulse every interval, from the cast on
    return SpellStats(
        name=name,
        level=level,
        housing=int(raw["housing"]),
        effect=raw["effect"],
        radius=float(lv.get("radius", raw["radius"])),
        damage=float(lv.get("damage", 0.0)),
        stun=float(raw.get("stun", 0.0)),
        spell_factory=int(raw.get("spell_factory", 1)),
        lab=int(lv.get("lab", 0)),
        heal=float(lv.get("heal", 0.0)),
        pulses=pulses,
        pulse_interval=interval,
        hero_factor=float(raw.get("hero_percent", 100.0)) / 100.0,
        # The listed percentage is an increase: 130 means 2.3 times the damage.
        damage_mult=1.0 + float(lv.get("damage_percent", 0.0)) / 100.0 if raw["effect"] == "rage" else 1.0,
        speed_add=float(lv.get("speed_increase", 0.0)) * SHOWN_SPEED_TO_TILES,
        boost_time=float(raw.get("boost_time", 0.0)),
        dark_spell_factory=int(raw.get("dark_spell_factory", 0)),
        max_dps=float(lv.get("max_dps", 0.0)),
        ramp=float(raw.get("ramp_seconds", 0.0)),
        linger=float(raw.get("linger", 0.0)),
        slow_speed=float(lv.get("speed_decrease", 0.0)) / 100.0 if poison else 0.0,
        slow_attack=float(lv.get("attack_rate_decrease", 0.0)) / 100.0 if poison else 0.0,
        percent=float(lv.get("damage_percent", 0.0)) if raw["effect"] == "quake" else 0.0,
        freeze=float(lv.get("freeze", 0.0)),
        jump_time=float(lv.get("duration", 0.0)) if raw["effect"] == "jump" else 0.0,
        summons=str(raw.get("summons", "")),
        count=int(lv.get("count", 0)),
        spawn_time=float(raw.get("spawn_time", 0.0)),
        summon_level=int(lv.get("summon_level", 1)),
        capacity=int(lv.get("capacity", 0)),
        lifespan=float(raw.get("lifespan", 0.0)),
        cloak_time=float(raw.get("cloak_time", 0.0)),
        grow_time=float(lv.get("duration", 0.0)) if raw["effect"] == "overgrowth" else 0.0,
        block_time=float(lv.get("duration", 0.0)) if raw["effect"] == "ice_block" else 0.0,
        reduction=float(lv.get("reduction", 0.0)) / 100.0,
        revive_share=float(lv.get("hero_percent", 0.0)) / 100.0 if raw["effect"] == "revive" else 0.0,
        anger_time=float(lv.get("anger_time", 0.0)),
        landing_stun=float(raw.get("landing_stun", 0.0)),
        eagle_weight=int(raw.get("eagle_weight", 0)),
        hero_time=float(lv.get("duration", 0.0)) if raw["effect"] == "heroic" else 0.0,
    )


def unit(name: str, level: int = 1) -> TroopStats | SpellStats:
    return spell(name, level) if is_spell(name) else troop(name, level)


@cache
def building(name: str, level: int = 1, mode: str | None = None) -> BuildingStats:
    """A building's stats. `mode`: for a building with modes (the X-Bow) the
    one it is set to (None: its default)."""
    raw = _load("buildings.toml")[name]
    modes = raw.get("modes", {})
    stages = raw.get("stages", {})
    if stages and mode is not None:
        # DEF-37: a revenge tower's stage (not a mode the defender sets).
        if mode not in stages:
            raise ValueError(f"a {name}'s stage is one of {sorted(stages)}, not {mode!r}")
        raw = {**raw, **stages[mode]}
    elif modes:
        mode = mode or raw["default_mode"]
        if mode not in modes:
            raise ValueError(f"a {name}'s mode is one of {sorted(modes)}, not {mode!r}")
        raw = {**raw, **modes[mode]}
        if level < raw.get("min_level", 1):
            raise ValueError(f"a level {level} {name} cannot be set to {mode!r} "
                             f"(from level {raw['min_level']})")
    elif mode is not None:
        raise ValueError(f"a {name} has no mode")
    level = max(1, min(level, len(raw["levels"])))
    lv = raw["levels"][level - 1]
    if mode and isinstance(lv.get(mode), dict):
        lv = {**lv, **lv[mode]}       # DEF-34: what a level does in this mode
    weapon = raw.get("weapon")
    if weapon is not None and weapon["from_level"] <= level <= weapon.get("to_level", level):
        # The town hall's weapon (DEF-22: the Giga Tesla), with what its level
        # changes (DEF-23: the Giga Inferno of level 13); a builder's hut's
        # crossbow (DEF-25), which makes it a defense.
        raw = {**raw, **weapon, **lv.get("weapon", {})}
    hall = raw.get("hall_troops")
    if hall is not None and level >= hall["from_level"]:
        # DEF-39: a town hall that holds defending troops brings them out
        # when an attacker comes this near.
        raw = {**raw, "trigger_radius": hall["trigger_radius"]}
    else:
        hall = None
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
        damage_per_hit=float(lv.get("damage_per_hit", dps * attack_speed)),
        resource_target=bool(raw.get("resource_target", False)),
        lightning_immune=bool(raw.get("lightning_immune", False)),
        capacity=int(lv.get("capacity", 0)),
        capacity_siege=int(lv.get("siege", 0)),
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
        quake_immune=bool(raw.get("quake_immune", False)),
        death_damage=float(lv.get("death_damage", 0.0)),
        death_radius=float(raw.get("death_radius", 0.0)),
        death_delay=float(raw.get("death_delay", 0.0)),
        death_air=bool(raw.get("death_air", False)),
        wake_at=int(raw.get("wake_at", 0)),
        spawned=int(lv.get("spawned", 0)),
        spawn_level=int(lv.get("skeleton_level", 1)),
        spawn_interval=float(raw.get("spawn_interval", 0.0)),
        air_speed=float(raw.get("air_speed", 0.0)) * SHOWN_SPEED_TO_TILES,
        slots=int(lv.get("slots", 0)),
        modes=tuple(modes),
        mode=mode or "",
        ramp=bool(raw.get("ramp", False)),
        dps2=float(lv.get("dps2", 0.0)),
        dps3=float(lv.get("dps3", 0.0)),
        ramp_times=tuple(float(v) for v in raw.get("ramp_times", ())) if raw.get("ramp") else (),
        multi=bool(raw.get("multi", False)),
        max_targets=int(lv.get("max_targets", 0)) if raw.get("multi") or raw.get("artillery") else 0,
        activation=int(raw.get("activation", 0)),
        burst=int(raw.get("burst", 0)),
        burst_interval=float(raw.get("burst_interval", 0.0)),
        shock_radius=float(raw.get("shock_radius", 0.0)),
        shock_damage=float(lv.get("shock_damage", 0.0)),
        duration=float(lv.get("duration", raw.get("duration", 0.0))),
        total_damage=float(lv.get("total_damage", 0.0)),
        pull=float(raw.get("pull", 0.0)),
        air_pull=float(raw.get("air_pull", 0.0)),
        death_slow=float(raw.get("death_slow", 0.0)),
        death_slow_time=float(raw.get("death_slow_time", 0.0)),
        scatter_cone=float(raw.get("scatter_cone", 0.0)),
        scatter_inner=float(raw.get("scatter_inner", 0.0)),
        scatter_outer=float(raw.get("scatter_outer", 0.0)),
        inner_min=float(lv.get("inner_min", 0.0)),
        outer_max=float(lv.get("outer_max", 0.0)),
        outer_min=float(lv.get("outer_min", 0.0)),
        death_poison=float(raw.get("death_poison", 0.0)),
        repair=float(lv.get("repair", 0.0)),
        repair_range=float(raw.get("repair_range", 0.0)),
        repair_speed=float(raw.get("repair_speed", 0.0)),
        builder_speed=float(raw.get("builder_speed", 0.0)) * SHOWN_SPEED_TO_TILES,
        tower=bool(raw.get("spell_tower", False)),
        spell_radius=float(raw.get("spell_radius", 0.0)),
        recharge=float(raw.get("recharge", 0.0)),
        dwell=float(raw.get("dwell", 0.0)),
        boost=float(raw.get("boost", 0.0)) / 100.0,
        poison_dps=float(raw.get("poison_dps", 0.0)),
        poison_slow=float(raw.get("poison_slow", 0.0)) / 100.0,
        bonus_percent=float(lv.get("bonus_percent", 0.0)),
        chain_targets=int(raw.get("chain_targets", 0)),
        chain_distance=float(raw.get("chain_distance", 0.0)),
        chain_decay=float(raw.get("chain_decay", 0.0)) / 100.0,
        archers=int(raw.get("archers", 0)),
        artillery=bool(raw.get("artillery", False)),
        fire_dps=float(raw.get("fire_dps", 0.0)),
        fire_time=float(raw.get("fire_time", 0.0)),
        fire_radius=float(raw.get("fire_radius", 0.0)),
        fire_ramp=float(raw.get("fire_ramp", 0.0)),
        burst_shots=int(raw.get("burst_shots", 0)),
        burst_pause=float(raw.get("burst_pause", 0.0)),
        line_targets=int(raw.get("line_targets", 0)),
        line_width=float(raw.get("line_width", 0.0)),
        arc=float(raw.get("arc", 0.0)),
        group_housing=int(raw.get("group_housing", 0)),
        visible=bool(raw.get("visible", False)),
        knockback=float(raw.get("knockback", 0.0)),
        guardians=tuple(raw.get("guardians", ()))
        if raw.get("guardian_from", 1) <= level <= raw.get("guardian_to", level) else (),
        guardian_from=int(raw.get("guardian_from", 0)),
        stage_at=tuple(int(v) for v in raw.get("stage_at", ())),
        chain_flat=bool(raw.get("chain_flat", False)),
        retaliate=float(lv.get("retaliate", 0.0)) / 100.0,
        spin_up=float(raw.get("spin_up", 0.0)),
        scatter_both=bool(raw.get("scatter_both", False)),
        hall_troops=tuple((k, int(o["count"]), int(o.get("group", 1)), int(o.get("min_level", 1)))
                          for k, o in hall["options"].items()) if hall else (),
        hall_default=hall["default"] if hall else "",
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
        if "dark_spell_factory" in raw:
            unlocked = building_level_at_th("dark_spell_factory", th) >= raw["dark_spell_factory"]
        else:
            unlocked = building_level_at_th("spell_factory", th) >= raw.get("spell_factory", 1)
    else:
        raw = _load("troops.toml")[name]
        if raw.get("summoned_only"):
            return 0
        if raw.get("super_of"):
            # A super troop: from town hall 11, at its base troop's level once
            # that has reached the first one it has.
            base = troop_level_at_th(raw["super_of"], th) if th >= SUPER_TROOP_TH else 0
            first = int(raw.get("first_level", 1))
            return min(base, first + len(raw["levels"]) - 1) if base >= first else 0
        if raw.get("siege"):
            # A siege machine is made in the workshop (town hall 12).
            if building_level_at_th("workshop", th) < raw.get("workshop", 1):
                return 0
            lab = building_level_at_th("laboratory", th)
            return sum(1 for lv in raw["levels"] if lv.get("lab", 0) <= lab)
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


@cache
def guardian_level_at_th(name: str, th: int) -> int:
    """Highest level of a guardian (DEF-36) at a town hall (0: none there)."""
    raw = _load("troops.toml")[name]
    if not raw.get("guardian") or th < _load("buildings.toml")["town_hall"].get("guardian_from", 1 << 30):
        return 0
    return sum(1 for lv in raw["levels"] if lv.get("th", 1) <= th)


def guardian_names() -> list[str]:
    """The guardians a town hall can have (DEF-36), the default first."""
    return list(_load("buildings.toml")["town_hall"].get("guardians", ()))


def hero_slots(th: int) -> int:
    """How many heroes an attacker of this town hall may bring, and how many
    defend a base of it: the hero hall's slots (0 before the hero hall)."""
    level = max_level_at_th("building", "hero_hall", th)
    return building("hero_hall", level).slots if level > 0 else 0


def default_guards(th: int) -> list[str]:
    """The heroes that defend a base of this town hall when its layout does
    not say: as many as the hero hall has slots, in the order the heroes are
    listed (king, queen, prince). An assumption: the player chooses."""
    return [n for n in hero_names() if hero_defends(n, th)][:hero_slots(th)]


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
    """Spell housing space: the spell factory's and the dark spell factory's
    together (one pool)."""
    total = 0
    for name in ("spell_factory", "dark_spell_factory"):
        n = building_counts(th).get(name, 0)
        lvl = building_level_at_th(name, th) if n else 0
        if lvl:
            total += building(name, lvl).capacity
    return total


def is_siege(name: str) -> bool:
    """Is this a siege machine (made in the workshop, no army camp space)?"""
    return bool(_load("troops.toml").get(name, {}).get("siege", False))


def siege_names() -> list[str]:
    return [n for n in troop_names() if is_siege(n)]


def siege_capacity(th: int) -> int:
    """Siege machines an attacker of this town hall may bring: the slots of
    his clan castle, once he has a workshop to make them."""
    if not building_counts(th).get("workshop", 0):
        return 0
    level = building_level_at_th("clan_castle", th)
    return building("clan_castle", level).capacity_siege if level else 0


def castle_capacity(th: int) -> int:
    """Housing space of the attacker's clan castle troops."""
    level = building_level_at_th("clan_castle", th)
    return building("clan_castle", level).capacity if level else 0


def army_housing(army: dict[str, int]) -> tuple[int, int]:
    """(troop housing, spell housing) an army uses. Siege machines take
    none (they come from the workshop)."""
    troops = sum(n * troop(k).housing for k, n in army.items() if not is_spell(k) and not is_siege(k))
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
    heroes = sum(1 for name, n in army.items() if n > 0 and is_hero(name) and troop_level_at_th(name, th) > 0)
    if heroes > hero_slots(th):
        out.append(f"{heroes} heroes, the hero hall has {hero_slots(th)} slot(s)")
    supers = sorted(name for name, n in army.items() if n > 0 and is_super_troop(name))
    if len(supers) > MAX_SUPER_TROOPS:
        out.append(f"{len(supers)} kinds of super troop ({', '.join(supers)}), at most {MAX_SUPER_TROOPS} can be boosted")
    sieges = sum(n for name, n in army.items() if n > 0 and is_siege(name))
    if sieges > siege_capacity(th):
        out.append(f"{sieges} siege machines, the clan castle holds {siege_capacity(th)}")
    troops, spells = army_housing(army)
    if troops > camp_capacity(th):
        out.append(f"troops need {troops} housing space, camps hold {camp_capacity(th)}")
    if spells > spell_capacity(th):
        out.append(f"spells need {spells} housing space, the spell factory holds {spell_capacity(th)}")
    return out
