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
| `defenses.json` | Cannon, Archer Tower, Mortar, Air Defense, Wizard Tower, Air Sweeper, Hidden Tesla, Bomb Tower, X-Bow, Inferno Tower |
| `traps.json` | Bomb, Spring Trap, Giant Bomb, Air Bomb, Seeking Air Mine, Skeleton Trap |
| `buildings.json` | Town Hall, Wall, resource collectors and storages, army buildings, Clan Castle, huts and every other non-defense building available by Town Hall 10 |
| `troops.json` | Elixir and dark elixir troops unlockable by Town Hall 10, plus the units they spawn (golemite, skeleton, lava pup, bat, spell skeleton) |
| `spells.json` | Elixir and dark spells unlockable by Town Hall 10 |
| `heroes.json` | Barbarian King, Archer Queen, Minion Prince, and their common equipment |
| `town_halls.json` | Per Town Hall 1-10: building, wall and trap counts; max level of every building, trap, troop, spell, hero and equipment; army, spell and Clan Castle capacity |
| `constants.json` | Battle timer, star rules, destruction percentage, unit conversions, map size |

Scope: entities available at Town Hall 10 or lower. For those entities every
level the source lists is recorded (so a cannon has all its levels, each tagged
with the Town Hall it needs); the per-Town-Hall tables stop at Town Hall 10.
Entities that first appear above Town Hall 10 are not included.

## Envelope

Every file is one JSON object:

```
{
  "schema_version": 1,
  "category": "defenses",              // same as the file name
  "retrieved": "2026-12-15",           // date the sources were fetched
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
| `category` | `defense`, `trap`, `town_hall`, `wall`, `resource`, `other`, `troop`, `spell`, `hero`, `hero_equipment` |
| `verified` | `true`: every value was read from a fetched source. `false`: the entry contains values that could not be fetched (none at present) |
| `sources` | Ids from the file's `sources` list that this entry was built from |
| `field_sources` | Optional. Field name -> source id, for fields that did not come from the entry's primary source |
| `notes` | Optional list of behaviour notes |
| `conflicts` | Optional list of places where the sources contradict each other for this entry |
| `recent_changes` | Optional list of `{date, summary}`: balance changes since 2025 taken from the source's history section |
| `cross_check` | Optional. Present only when the second source differs: `{second_source, differences: [{field, level?, reference, second_source, status, note}]}` with `status` `explained` (a dated balance change accounts for it) or `unresolved` |
| `unlock_town_hall` | Lowest Town Hall at which the entity is available |

## Attack fields (defenses, troops, heroes)

| Field | Meaning |
| --- | --- |
| `range`, `min_range` | Attack range and blind-spot radius, tiles |
| `attack_speed` | Seconds between attacks |
| `damage_type` | `single`, `splash`, `multi_target`, `heal_splash` or `none` |
| `splash_radius` | Splash radius in tiles; `0` for single-target |
| `hits_ground`, `hits_air` | What it can attack |
| `favorite_target` | `none`, `defenses`, `walls`, `resources`, `air_defense`, `highest_housing_space` |
| `favorite_target_damage_mult` | Damage multiplier against the favorite target, where one exists |
| per level: `dps` | Damage per second |
| per level: `damage_per_hit` | Damage of one attack (= `dps` x `attack_speed`) |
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

## Per-category fields

**Defenses**: `size` (footprint side, tiles), plus entity-specific fields such as
`trigger_range` and `hidden` (Hidden Tesla), `death_damage` per level with
`death_damage_radius` (Bomb Tower), `push_strength` per level,
`facing_directions` and `gust_arc_degrees` (Air Sweeper).

**Traps**: `size`, `trigger_radius`, `damage_radius` (constant or per level),
`hits_ground`, `hits_air`; per level `damage`, `spring_capacity` (Spring Trap,
in housing space), `spawned_units` (Skeleton Trap), `min_target_housing`
(Seeking Air Mine).

**Buildings**: `size`, `counts_toward_destruction` (false only for walls),
`role`; per level `hp`, `town_hall_required` and, where relevant, `capacity`
(resources), `troop_capacity`, `spell_capacity`, `siege_capacity`, `unlocks`,
`hero_slots`, `hero_level_caps`. The Town Hall's defensive weapon is under
`weapon` and only exists from Town Hall 12. The Builder's Hut becomes a defense
at higher levels (`dps`, `repair_per_second`); below that it is a plain building.

**Troops**: `resource` (`elixir` / `dark_elixir`), `flying`, `housing`, `speed`,
`speed_internal`, `speed_tiles_per_second`, `barracks_required` /
`dark_barracks_required`, `suicide`, `death_damage_radius`, `abilities`,
`summoned_by` (for spawned units, which have no housing or unlock of their own);
per level also `laboratory_required`, and unit-specific values such as `damage`
and `damage_vs_walls` (Wall Breaker: one explosion, not a per-second figure),
`death_damage`, `heal_per_second`, `dps_vs_resources`, `golemites_spawned`,
`max_skeletons`.

**Spells**: `resource`, `housing`, `radius` (constant or per level), `duration`,
`pulses`, `pulse_interval`, `spell_factory_required` /
`dark_spell_factory_required`; per level the effect numbers of that spell
(`damage`, `total_heal`, `heal_per_pulse`, `damage_percent`, `speed_increase`,
`freeze_time`, `clone_capacity`, `max_dps`, `building_damage_percent`,
`skeletons`, `bats`, ...), `laboratory_required`, `town_hall_required`.
`no_damage_to` lists buildings a damaging spell cannot hurt.

**Heroes**: troop-like constants plus `search_radius`; per level `hp`, `dps`,
`damage_per_hit`, `health_recovery` (hp restored by the ability),
`hero_hall_required`, `town_hall_required`. `low_town_hall_scaling` holds the
stat scaling the Barbarian King has at Town Halls 4 and 5. Since the equipment
rework a hero's ability numbers live on the equipment: `heroes.json` has a
second top-level object, `equipment`, with one entry per common equipment piece
(`hero`, `ability_type`, `rarity`, `unlock`, `constants`, per-level bonuses).

## town_halls.json

`entries` is keyed by Town Hall level as a string (`"1"` ... `"10"`):

```
{
  "town_hall": 6,
  "counts": { "buildings": { name: n, ... }, "walls": n, "traps": { name: n, ... } },
  "max_levels": { "buildings": {...}, "traps": {...}, "troops": {...}, "spells": {...}, "heroes": {...}, "equipment": {...} },
  "army_camp_capacity": 150,          // all camps at their max level for this Town Hall
  "spell_capacity": 4,
  "clan_castle_capacity": { "troops": 20, "spells": 0, "siege_machines": 0 },
  "totals": { "buildings": 43, "traps": 11, "wiki_buildings": 42, "wiki_traps": 11 }
}
```

A name is absent from `counts` / `max_levels` until the Town Hall that unlocks
it. `totals.buildings` is the sum of `counts.buildings` (everything that counts
toward destruction); `totals.wiki_*` is the total the source states, kept so the
two can be compared. The file-level `wiki_internal_conflicts` and
`second_source_differences` lists record every place they or the sources
disagree.

## constants.json

`battle` (time limit, scouting time), `stars`, `destruction` (percentage formula
and what is not counted), `units` (speed conversion), `map`.
