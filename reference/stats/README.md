# Reference stats

Machine-readable stats of the real game's home village, recorded from public
sources. This is the ground truth the simulator's own data files
(`src/clashrl/data/*.toml`) are checked against. Nothing here is read by the
simulator at run time.

Where the numbers came from, what was cross-checked, what disagrees between
sources and what is missing: see [`../SOURCES.md`](../SOURCES.md).

Validate the files and compare them to the simulator's data with:

```
uv run python scripts/check_reference.py          # mismatches only
uv run python scripts/check_reference.py --all    # every compared value
```

## Files

| File | Contents |
| --- | --- |
| `defenses.json` | Cannon, Archer Tower, Mortar, Air Defense, Wizard Tower, Air Sweeper, Hidden Tesla, Bomb Tower, X-Bow, Inferno Tower, Eagle Artillery, Scattershot, Spell Tower, Monolith, Multi-Archer Tower, Ricochet Cannon, Multi-Gear Tower, Firespitter, Revenge Tower, Super Wizard Tower, Spiky Tower, Firecracker Tower, Crafting Station |
| `traps.json` | Bomb, Spring Trap, Giant Bomb, Air Bomb, Seeking Air Mine, Skeleton Trap, Tornado Trap |
| `buildings.json` | Town Hall (with its Town Hall 12-17 weapons: the Giga Tesla, the Town Hall 13-16 Giga Inferno and the Inferno Artillery; the Town Hall 18 Guardians; the Town Hall 19 defending troops), Guardian Shrine, Wall, resource collectors and storages, army buildings (including the Workshop and the Pet House), Clan Castle, huts and every other non-defense building available by Town Hall 19 |
| `troops.json` | Elixir and dark elixir troops unlockable by Town Hall 19 (none new at 18 or 19), plus the units they spawn or turn into (golemite, skeleton, lava pup, bat, spell skeleton, yetimite, bear, firemite, ruin knight, meteormite); a second object, `super_troops`, with the 17 super troops |
| `spells.json` | Elixir and dark spells unlockable by Town Hall 19 (none new at 18 or 19) |
| `heroes.json` | Barbarian King, Archer Queen, Minion Prince, Grand Warden, Royal Champion, Dragon Duke, and their common equipment obtainable by Town Hall 19 |
| `siege_machines.json` | Siege machines available by Town Hall 19 (none new at 18 or 19): Wall Wrecker, Battle Blimp, Stone Slammer, Siege Barracks, Log Launcher, Flame Flinger, Battle Drill, Troop Launcher, Sky Wagon |
| `pets.json` | Pets available by Town Hall 19 (Pet House levels 1-12; none new at 19): L.A.S.S.I, Electro Owl, Mighty Yak, Unicorn, Frosty, Diggy, Poison Lizard, Phoenix, Spirit Fox, Angry Jelly, Sneezy, Greedy Raven |
| `town_halls.json` | Per Town Hall 1-19: building, wall and trap counts; max level of every building, trap, troop, spell, hero, siege machine, equipment and pet; army, spell and Clan Castle capacity |
| `constants.json` | Battle timer, star rules, destruction percentage, unit conversions, map size |

Scope: entities available at Town Hall 19 (the newest Town Hall in the live
game when the sources were read) or lower. For those entities every
level the source lists is recorded (so a cannon has all its levels, each tagged
with the Town Hall it needs); the per-Town-Hall tables stop at Town Hall 19.
Supercharge levels (temporary extra levels some defenses get at the highest
Town Halls) are not recorded. Squads (the Squad Barracks' troop groups) are
recorded only as the Squad Barracks' `unlocks`; their make-up is not. Super troops
(boostable from Town Hall 11) are recorded with their base troop, boost
requirement and per-level stats. The Crafting Station is recorded as a
building; the crafted defenses it hosts change every few months and their
stats are not recorded.

## Envelope

Every file is one JSON object:

```
{
  "schema_version": 1,
  "category": "defenses",              // same as the file name
  "retrieved": "2026-12-15",           // date the sources were fetched (a source added later carries its own "retrieved")
  "game_update": { "version": ..., "update_date": ..., "stated_by_source": true, "source": url, "note": ... },
  "sources": [ { "id": "wiki:Cannon/Home_Village", "url": ..., "revision_id": ..., "revision_timestamp": ... }, ... ],
  "cross_check": { "second_source": {...}, "note": ... },   // stat files only
  "entries": { "<name>": { ... }, ... }
}
```

`game_update` is the newest game update the source knew about when it was
fetched. Stat pages do not state a game version themselves; the revision id and
timestamp in `sources` pin down exactly which page version was read.

## Conventions

- Names are snake_case and match the simulator where it already has a name
  (`town_hall`, `archer_tower`, `wall_breaker`, `gold_storage`, `builder_hut`, ...).
  `display_name` is the in-game name.
- Field names match the simulator's TOML where it has the field: `hp`, `dps`,
  `range`, `min_range`, `attack_speed`, `splash_radius`, `size`, `housing`,
  `speed`, `hits_ground`, `hits_air`.
- Units: distances and radii in tiles; times in seconds; `speed` is the number
  shown in game; `speed_tiles_per_second` is the converted value (see
  `constants.json` -> `units`); `*_percent` fields are percentages (0-100);
  `*_mult` fields are plain multipliers.
- **No nulls.** A value the source does not state is left out, and listed under
  "Missing" in `SOURCES.md`.
- `levels` is a list of objects with `level` running 1, 2, 3, ... without gaps.
  Values that are the same at every level sit on the entry, not in `levels`.
- Text in `notes` is written for this project; it is not source text.

## Fields on every entry

| Field | Meaning |
| --- | --- |
| `name` | Same as the entry's key |
| `display_name` | In-game name |
| `category` | `defense`, `trap`, `town_hall`, `wall`, `resource`, `other`, `troop`, `spell`, `hero`, `hero_equipment`, `siege_machine`, `pet` |
| `verified` | `true`: every value was read from a fetched source. `false`: the entry contains values that could not be fetched (none at present) |
| `sources` | Ids from the file's `sources` list that this entry was built from |
| `field_sources` | Optional. Field name -> source id, for fields that did not come from the entry's primary source |
| `notes` | Optional list of behaviour notes |
| `conflicts` | Optional list of places where the sources contradict each other for this entry |
| `recent_changes` | Optional list of `{date, summary}`: balance changes since 2025 taken from the source's history section |
| `cross_check` | Optional. Present only when the second source differs: `{second_source, differences: [{field, level?, reference, second_source, status, note}]}` with `status` `explained` (a dated balance change accounts for it) or `unresolved` |
| `unlock_town_hall` | Lowest Town Hall at which the entity is available |

## Attack fields (defenses, troops, heroes, siege machines, pets)

| Field | Meaning |
| --- | --- |
| `range`, `min_range` | Attack range and blind-spot radius, tiles |
| `attack_speed` | Seconds between attacks |
| `damage_type` | `single`, `splash`, `multi_target`, `heal_splash`, `chain` (Electro Dragon, see `chain`) or `none` |
| `splash_radius` | Splash radius in tiles; `0` for single-target |
| `hits_ground`, `hits_air` | What it can attack |
| `favorite_target` | `none`, `defenses`, `walls`, `resources`, `air_defense`, `highest_housing_space`, `heroes` (Headhunter), `town_hall` (Wall Wrecker, Battle Blimp), `rubble` (Ruin Witch: the remains of destroyed buildings) |
| `favorite_target_damage_mult` | Damage multiplier against the favorite target, where one exists |
| per level: `dps` | Damage per second |
| per level: `damage_per_hit` | Damage of one attack (= `dps` x `attack_speed`; for a defense that fires in bursts, = `dps` x `time_between_bursts` / `shots_per_burst`, or, where `time_between_bursts_is_pause` is true (the pause after a burst whose shots are `attack_speed` apart), = `dps` x (`time_between_bursts` + (`shots_per_burst` - 1) x `attack_speed`) / `shots_per_burst`). Where the source's own two columns do not agree, the entry has `damage_per_hit_matches_dps: false` and a `conflicts` line (Flame Flinger) |
| per level: `hp` | Hitpoints |
| per level: `town_hall_required` | Town Hall needed for this level |

### Modes

A defense that can switch behaviour has a `modes` object. Each mode repeats the
attack fields that differ from (or are absent on) the entry, and may carry its
own `levels` list starting at `min_level`:

- `cannon`, `archer_tower`, `mortar`: `geared_up` (needs the building level given by `min_level`).
- `x_bow`: `ground` and `ground_and_air` (different range and targets, same damage).
- `inferno_tower`: `single` (damage ramps: `dps_initial`, `dps_after_1_5s`,
  `dps_after_5_25s`) and `multi` (`max_targets`).
- `skeleton_trap` (in `traps.json`): `ground` and `air`, with the stats of the
  skeletons it spawns.
- `multi_gear_tower`: `long_range` and `fast_attack` (bursts, with
  `time_between_bursts_is_pause`); the attack is only in the modes, the
  entry's own levels hold `hp` and `town_hall_required`.
- `revenge_tower`: `stage_1`, `stage_2`, `stage_3` (it becomes stronger as
  buildings are destroyed: `stage_thresholds_buildings_destroyed`; inactive
  before the first); stages 2-3 bounce (`chain`, per level `chain_damage`,
  `chain_damage_2`). The entry's own levels hold `hp` and `town_hall_required`.
- `spell_tower`: one mode per spell it can be loaded with (`rage`, `poison`,
  `invisibility`, `earthquake`; `min_level` is the tower level that unlocks
  it). It has no attack of its own: each mode gives `range` (activation radius),
  `spell_radius`, `recharge_time`, `trigger`, `cast_at` (`tower` or `target`),
  `hits_ground` / `hits_air` (whom the spell affects) and the spell's numbers
  (`duration`, `damage_increase_percent`, `max_dps`, `speed_decrease_percent`,
  `attack_rate_decrease_percent`, `troop_damage_percent`).

## Per-category fields

**Defenses**: `size` (footprint side, tiles), plus entity-specific fields such as
`trigger_range` and `hidden` (Hidden Tesla), `death_damage` per level with
`death_damage_radius` (Bomb Tower), `push_strength` per level,
`facing_directions` and `gust_arc_degrees` (Air Sweeper).
Eagle Artillery: `min_range`, `shots_per_burst` shells `attack_speed` apart
every `time_between_bursts`, `splash_radius`, `shockwave_radius` with per level
`shockwave_damage`, `activation_housing_space` and `activation_weights` (how
heroes, spells and siege machines count toward it), `rounds`. Crafting Station:
`crafted_defense_host: true` (no attack fields of its own), `crafted_defense`
(module and level limits) and `crafting_phase_at_retrieval`. Scattershot:
`min_range`, `rounds`, `damages_one_layer_per_shot` (a shot hits ground or air,
not both), `splash_shape` (a 90-degree cone behind the target, inner hitbox 1
tile, outer 5 tiles; `splash_radius` is the outer reach); per level
`damage_per_hit` (on the initial target), `inner_splash_damage_min` (1 tile
behind it), `outer_splash_damage_max` / `_min` (1 and 5 tiles behind).
Spell Tower: see Modes; per level `unlocks` (the mode it adds). Monolith: per
level `bonus_damage_percent_of_target_max_hp` (added to `damage_per_hit` on
every shot). Merged defenses (Multi-Archer Tower, Ricochet Cannon) have
`merged_from` (which building, how many, at what level). Multi-Archer Tower:
`max_targets` (three archers; `dps` is per archer). Ricochet Cannon:
`damage_type: chain` with `chain` (`max_targets` 2, `damage_decay_percent`,
`chain_distance`) and per level `chain_damage` (the ricochet's damage).
Multi-Gear Tower: see Modes. Firespitter: bursts (`time_between_bursts_is_pause`),
`max_targets_per_shot` (each projectile pierces), `facing_directions` and
`arc_degrees` (it covers one direction). Revenge Tower: see Modes. Super Wizard
Tower: `damage_type: chain` (`chain.max_targets` counts the first target),
per level `chain_damage`, `merged_from`. Spiky Tower: `retaliates_only: true`
(it never attacks on its own and has no `attack_speed`; `range` is the range
at which it wakes), `activation_delay`, `works_when_frozen`, `hits_invisible`,
`damage_boosts_apply`; per level `damage_percent_of_attacker_max_hp` (each hit
it takes sends back that share of the attacker's maximum hitpoints).
Firecracker Tower: Scattershot-like splash fields (`splash_shape`,
`inner_splash_damage_min`, `outer_splash_damage_max` / `_min`) with
`damages_one_layer_per_shot: false` and no `min_range`, `merged_from` (one
Archer Tower and one Scattershot).

**Traps**: `size`, `trigger_radius`, `damage_radius` (constant or per level),
`hits_ground`, `hits_air`; per level `damage`, `spring_capacity` (Spring Trap,
in housing space), `spawned_units` (Skeleton Trap), `min_target_housing`
(Seeking Air Mine). Giga Bomb: `trigger_housing_space` (housing space
needed within `trigger_radius`), `visible`, `knockback`. Tornado Trap: `dps`, per level `duration` and
`total_damage`, `pull_weight` (how strongly each kind of unit is pulled).

**Buildings**: `size`, `counts_toward_destruction` (false only for walls),
`role`; per level `hp`, `town_hall_required` and, where relevant, `capacity`
(resources), `troop_capacity`, `spell_capacity`, `siege_capacity`, `unlocks`,
`hero_slots`, `hero_level_caps`, `siege_machine_storage` (Workshop). The Town
Hall's defensive weapon is under `weapon` and only exists from Town Hall 12:
`weapon.giga_tesla` (Town Hall 12), `weapon.giga_inferno_th13`,
`weapon.giga_inferno_th14`, `weapon.giga_inferno_th15` and
`weapon.giga_inferno_th16` (the Giga Inferno has a different stat line at each
Town Hall), and `weapon.inferno_artillery` (Town Hall 17: `fire_pool`
`max_dps` / `duration`, `activates_when.battle_start`, `merged_from`; no death
damage). From Town Hall 18 the Town Hall has no weapon; `guardians` holds the
Guardians that defend it (`longshot`, `smasher`, `logger`): troop-like constants
(`speed`, `attack_speed`, `range`, `damage_type`, `splash_radius`, targets,
`trigger_radius`, `patrol_radius` / `search_radius`), `death_damage_radius`
(Longshot), `rage_when_town_hall_destroyed` and `death_rage_spell` (Smasher),
`pushback` (Logger; it has no `splash_radius`, the wiki gives none),
per level `dps`, `damage_per_hit`, `hp`, `death_damage` (Longshot),
`log_roll_distance` (Logger) and `town_hall_required` where the wiki gives it.
From Town Hall 19 the Guardian stands on the Guardian Shrine
(`guardian_shrine`, role `guardian`) and the Town Hall has
`town_hall_troops`: `from_level`, `trigger_radius`, `default` and `options`
(per troop `count`, `group_size`, `requires_troop_level`), the defending troops
it releases like a Clan Castle. Each is one stat line: `town_hall_level`, attack fields plus
`max_targets`, `death_damage`, `death_damage_radius`, `hp` (the Town Hall's at
that level), `activates_when`; the Giga Inferno also has `death_effect`
(slow at Town Hall 13, poison at 14: `speed_decrease_percent`,
`attack_rate_decrease_percent`, `duration`, `poison_max_dps`); from Town Hall
15 the lines are `weapon.giga_inferno_th<N>`. The Builder's
Hut becomes a defense at higher levels (`dps`, `repair_per_second`); below that
it is a plain building. Pet House: per level `unlocks` (the pet) and
`pet_level_caps` (highest level of each pet that level allows, as the wiki's
table gives it).

**Troops**: `resource` (`elixir` / `dark_elixir`), `flying`, `housing`, `speed`,
`speed_internal`, `speed_tiles_per_second`, `barracks_required` /
`dark_barracks_required`, `suicide`, `death_damage_radius`, `abilities`,
`summoned_by` (for spawned units, which have no unlock of their own; a Bear is
`summoned_by` the Druid it turns from);
per level also `laboratory_required`, and unit-specific values such as `damage`
and `damage_vs_walls` (Wall Breaker: one explosion, not a per-second figure),
`death_damage`, `heal_per_second`, `dps_vs_resources`, `golemites_spawned`,
`max_skeletons`, `death_strikes`, `death_freeze_time_offense` /
`_defense`, `yetimites`, `dps_vs_heroes`, `poison_*`. `chain` (Electro Dragon):
`max_targets`, `damage_decay_percent` per jump, `chain_distance`. Electro
Titan: `aura` (`radius`, `attack_speed`) with per level `aura_dps` /
`aura_damage_per_hit`. Apprentice Warden: `aura_radius`, per level
`aura_hp_increase_percent`. Druid: `damage_type: none` (heals), `attack_speed`
is the heal speed, `heal_chain_targets`, `transform_after` (seconds) and
`transforms_into`, per level `heal_per_second` / `heal_per_pulse` /
`heal_per_second_heroes`, plus `stacking_efficiency` like the Healer. Root
Rider: `attack_speed_vs_walls`, per level `dps_vs_walls` / `damage_vs_walls`.
Furnace: does not move or attack (`speed` 0, `damage_type: none`,
`hits_ground` / `hits_air` false, no `attack_speed` / `range`), `lifetime`,
`spawns`, per level `firemites_spawned`. Firemite (`summoned_by` the Furnace):
`suicide` (it is used up by its jump attack), `flame_duration`, per level
`damage`, `flame_max_dps_offense` / `_defense`. Ruin Witch: no attack on
offense (`damage_type: none`, `favorite_target: rubble`), `spawns`, per level
`ruin_knight_level`, `max_ruin_knights`, `dps_on_defense` /
`damage_per_hit_on_defense`. Ruin Knight (`summoned_by` the Ruin Witch):
`walls_damage_mult`, per level `damage_vs_walls`. Meteor Golem: `walls_damage_mult`,
`spawns` (it splits into two Meteormites when it attacks), per level
`damage_per_hit` only (one throw per `attack_speed`). Meteormite (`summoned_by`
the Meteor Golem).

`troops.json` also has `super_troop_rules` and `super_troops`. A super troop
entry has `base_troop`, `base_level_required` (base-troop level needed to boost
it), `earliest_town_hall`, troop constants, `attack_type_text` and
`special_ability` as the wiki words them, and `levels` numbered by the base
troop's level (starting at `base_level_required`, not at 1).

**Spells**: `resource`, `housing`, `radius` (constant or per level), `duration`,
`pulses`, `pulse_interval`, `spell_factory_required` /
`dark_spell_factory_required`; per level the effect numbers of that spell
(`damage`, `total_heal`, `heal_per_pulse`, `damage_percent`, `speed_increase`,
`freeze_time`, `clone_capacity`, `max_dps`, `building_damage_percent`,
`skeletons`, `bats`, `recall_capacity`, `damage_reduction_percent`, ...),
`laboratory_required`, `town_hall_required`. Recall Spell: `recall_housing`
(housing space a hero / pet counts as). Revive Spell: `radius` is the
trigger radius, per level `hero_heal_percent`. Angry Spell: per level
`anger_duration` (how long units keep targeting defenses) and `duration`.
Totem Spell: `totem_hp_decay_per_second`, `totem_counts_as_housing`,
`totem_eagle_activation_housing`, per level `totem_hp`. Heroic Spell: per level
`duration`, `speed_increase`, `damage_reduction_percent`.
`no_damage_to` lists buildings a damaging spell cannot hurt.

**Heroes**: troop-like constants plus `search_radius`; per level `hp`, `dps`,
`damage_per_hit`, `health_recovery` (hp restored by the ability),
`hero_hall_required`, `town_hall_required`. `low_town_hall_scaling` holds the
stat scaling the Barbarian King has at Town Halls 4 and 5. Since the equipment
rework a hero's ability numbers live on the equipment: `heroes.json` has a
second top-level object, `equipment`, with one entry per common equipment piece
(`hero`, `ability_type`, `rarity`, `unlock`, `constants`, per-level bonuses;
the hero's passive bonuses are always named `hero_dps_increase`,
`hero_hp_increase`, `hero_hp_recovery_increase`, whatever the wiki's column is
called).
The Grand Warden has `modes` (`ground` / `air`: whether he flies). The Dragon
Duke has `abilities.royal_rampage` (his passive bonus when no other friendly
air unit is near). Equipment `constants` can hold `damage_radius`,
`chain_damage_decay_percent`, `chain_distance`, `max_targets`,
`hero_invisibility_seconds`.

**Siege machines** (`siege_machines.json`): troop-like constants (`flying`,
`housing`, `speed`, `attack_speed`, `range`, `damage_type`, `splash_radius`,
`hits_ground`, `hits_air`, `favorite_target`), `workshop_required`,
`unlock_town_hall`; per level `dps`, `damage_per_hit`, `hp`,
`laboratory_required`, `town_hall_required` and machine-specific values
(`damage_vs_walls`, `death_damage`, `secondary_damage_min` / `_max`,
`point_blank_damage`, `lifetime`, `flame_max_dps`, `spawned_pekkas` /
`spawned_wizards`). A machine without an attack (Siege Barracks) has
`damage_type: none`, `hits_ground` / `hits_air` false and no `dps`. A machine
that fires in bursts (Flame Flinger) has `time_between_bursts` and
`shots_per_burst` instead of `attack_speed`. Others: `lifetime` (Siege
Barracks), `hp_decay_per_second`, `walls_damage_mult`, `point_blank_radius` and
`log` (Log Launcher), `fire_area_duration` (Flame Flinger), `abilities.burrows`
(Battle Drill). Troop Launcher: no attack (`damage_type: none`), `heal` (a
small heal splash: `heal_per_second`, `heal_per_hit`, `attack_speed`,
`radius`, targets), per level `lifetime`, `barrels` and per barrel
`barrel_barbarians` / `_archers` / `_giants` / `_wall_breakers` at
`barrel_troop_level`. Sky Wagon: flies, per level `barrels` and per barrel
`barrel_minions` / `_balloons` / `_baby_dragons` with their levels.

**Pets** (`pets.json`): troop-like constants (`flying`, `speed`,
`speed_internal`, `speed_tiles_per_second`, `attack_speed`, `range`,
`damage_type`, `splash_radius`, `hits_ground`, `hits_air`, `favorite_target`),
`pet_house_required`, `unlock_town_hall`, `target_rule` (how the pet picks
targets relative to its hero); per level `hp`, `dps` / `damage_per_hit` (or
`heal_per_second` / `heal_per_pulse` for the Unicorn), `pet_house_required`,
`town_hall_required` (the Town Hall that Pet House level needs) and
pet-specific values (`damage_vs_walls`). `chain` (Electro Owl),
`rage_when_hero_down` and `attack_speed_first` / `_second` (Mighty Yak);
`summon_cooldown`, per level `frostmites_per_summon` / `max_frostmites`
(Frosty); per level `stun_duration` (Diggy); per level `poison_max_dps`,
`poison_speed_decrease_percent`, `poison_attack_rate_decrease_percent` (Poison
Lizard); per level `revive_duration` (Phoenix); `invisibility_cooldown`, per level
`invisibility_duration` (Spirit Fox); per level `brainwash_duration` (Angry
Jelly); `booger` (the units Sneezy spawns: constants) with per level
`booger_dps` / `booger_hp`, and `rage_when_hero_down` as an object
(`duration`, `damage_increase_percent`) (Sneezy); per level `dps_vs_resources`
(Greedy Raven). The
file-level `pet_rules` says how pets are unlocked and used.

## town_halls.json

`entries` is keyed by Town Hall level as a string (`"1"` ... `"19"`):

```
{
  "town_hall": 6,
  "counts": { "buildings": { name: n, ... }, "walls": n, "traps": { name: n, ... } },
  "max_levels": { "buildings": {...}, "traps": {...}, "troops": {...}, "spells": {...}, "heroes": {...}, "siege_machines": {...}, "equipment": {...}, "pets": {...} },
  "army_camp_capacity": 150,          // all camps at their max level for this Town Hall
  "spell_capacity": 4,
  "clan_castle_capacity": { "troops": 20, "spells": 0, "siege_machines": 0 },
  "totals": { "buildings": 43, "traps": 11, "wiki_buildings": 42, "wiki_traps": 11 }
}
```

A name is absent from `counts` / `max_levels` until the Town Hall that unlocks
it. From Town Hall 11: `crafted_defense_max_level` (highest crafted-defense
level allowed; the Crafting Station itself has one level) and
`super_troops_boostable` (super troops whose base troop can reach the boost
level at that Town Hall); from Town Hall 12: `town_hall_weapon`
(`{name, level}`, `name` is a key of `buildings.json` `town_hall.weapon`:
`giga_tesla`, `giga_inferno_th13` ... `giga_inferno_th16`; the weapon is not
counted as a separate building); from Town Hall 14: `max_levels.pets`. From
Town Hall 16 the counts of Cannons and Archer Towers are those left after all
merges (the wiki table's convention; the entry's `notes` give the count before
merging), so they can drop from one Town Hall to the next; at Town Hall 17
the Eagle Artillery is merged into the Town Hall's Inferno Artillery and has no
count; at Town Hall 18 Wizard Towers merge into Super Wizard Towers; at Town
Hall 19 the remaining Archer Towers and the Scattershots merge into Firecracker
Towers (both have no count). From Town Hall 18: `guardian_max_levels` (highest
level of each Guardian; there is no `town_hall_weapon`) and
`walls_at_max_level_limit` (how many Walls may reach the top Wall level). Supercharges ("+ 2" in the wiki's table) are not counted
in the max levels. `totals.buildings` is the sum of `counts.buildings` (everything that counts
toward destruction); `totals.wiki_*` is the total the source states, kept so the
two can be compared. The file-level `wiki_internal_conflicts` and
`second_source_differences` lists record every place they or the sources
disagree; `source_markup_notes` lists cells of the wiki's tables whose markup
was broken and how they were read. An entry's `notes` say where a value was
taken from another source than the Town Hall page's table (Town Hall 13 walls;
the Spell Factory level from Town Hall 16, the Barracks and Blacksmith levels
from Town Hall 17, the Giant Bomb, Seeking Air Mine and Giga Bomb levels from
Town Hall 18, the Air Bomb level and the resource and army building counts at
Town Hall 19, where the page's count tables end at 18; see
`wiki_internal_conflicts`).

## constants.json

`battle` (time limit, scouting time), `stars`, `destruction` (percentage formula
and what is not counted), `units` (speed conversion), `map`.
