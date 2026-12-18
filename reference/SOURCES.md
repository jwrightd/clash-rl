# Sources for `reference/stats/`

Retrieved: 2026-12-15 (Town Hall 1-10); 2026-12-17 (extension to Town Hall
11-12, see "Town Hall 11-12 extension" below, and to Town Hall 13-14, see
"Town Hall 13-14 extension"); 2026-12-18 (extension from Town Hall 15, see
"Town Hall 15+ extension").

Game update at retrieval: on all three dates the newest entry of the wiki's Version
History page was "Version 19", the Town Hall 19 update of 2026-11-16. Stat pages do not
state a game version themselves; each file records the revision id and
timestamp of every page it was built from.

Only numbers and facts were recorded. Notes in the JSON files are written for
this project and are not source text.

## Primary source: Clash of Clans wiki (Fandom)

Base URL: `https://clashofclans.fandom.com/wiki/<page>`

Read as page source through the wiki's API (`api.php?action=query&prop=revisions`),
then parsed table by table. 88 pages on 2026-12-15 (the pages read on
2026-12-17 for Town Hall 11-12 are listed in their own section below):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Air_Defense/Home_Village` | 626597 | 2026-11-19 | defenses |
| `Air_Sweeper` | 626043 | 2026-11-13 | defenses |
| `Archer_Tower/Home_Village` | 626096 | 2026-11-14 | defenses |
| `Bomb_Tower/Home_Village` | 626587 | 2026-11-19 | defenses |
| `Cannon/Home_Village` | 626093 | 2026-11-14 | defenses |
| `Hidden_Tesla/Home_Village` | 626599 | 2026-11-19 | defenses |
| `Inferno_Tower/Home_Village` | 626612 | 2026-11-19 | defenses |
| `Mortar` | 626607 | 2026-11-19 | defenses |
| `Wizard_Tower` | 626701 | 2026-11-21 | defenses |
| `X-Bow/Home_Village` | 626604 | 2026-11-19 | defenses |
| `Air_Bomb` | 626946 | 2026-11-30 | traps |
| `Bomb` | 626615 | 2026-11-19 | traps |
| `Giant_Bomb` | 626616 | 2026-11-19 | traps |
| `Seeking_Air_Mine` | 626618 | 2026-11-19 | traps |
| `Skeleton_Trap` | 626915 | 2026-11-28 | traps |
| `Spring_Trap/Home_Village` | 626914 | 2026-11-28 | traps |
| `Army_Camp/Home_Village` | 626619 | 2026-11-19 | buildings, town_halls |
| `B.O.B's_Hut` | 624826 | 2026-07-27 | buildings, town_halls |
| `Barracks` | 626620 | 2026-11-19 | buildings, troops |
| `Blacksmith` | 627095 | 2026-12-10 | buildings, heroes, town_halls |
| `Builder's_Hut` | 626797 | 2026-11-26 | buildings |
| `Clan_Castle` | 626623 | 2026-11-19 | buildings, town_halls |
| `Dark_Barracks` | 626754 | 2026-11-25 | buildings, troops |
| `Dark_Elixir_Drill` | 626785 | 2026-11-26 | buildings |
| `Dark_Elixir_Storage` | 626678 | 2026-11-21 | buildings |
| `Dark_Spell_Factory` | 626593 | 2026-11-19 | buildings, spells, town_halls |
| `Elixir_Collector/Home_Village` | 626637 | 2026-11-19 | buildings |
| `Elixir_Storage/Home_Village` | 626675 | 2026-11-21 | buildings |
| `Gold_Mine/Home_Village` | 626636 | 2026-11-19 | buildings |
| `Gold_Storage/Home_Village` | 626625 | 2026-11-19 | buildings |
| `Helper_Hut` | 626123 | 2026-11-14 | buildings |
| `Hero_Hall` | 626892 | 2026-11-27 | buildings, heroes, town_halls |
| `Laboratory` | 626315 | 2026-11-16 | buildings, troops, spells, town_halls |
| `Spell_Factory` | 626592 | 2026-11-19 | buildings, spells, town_halls |
| `Squad_Barracks` | 626880 | 2026-11-27 | buildings |
| `Town_Hall` | 626898 | 2026-11-28 | buildings, town_halls |
| `Wall/Home_Village` | 626630 | 2026-11-19 | buildings |
| `Category:Air_Troops` | - | - | troops, heroes |
| `Category:Ground_Troops` | - | - | troops |
| `Archer` | 626270 | 2026-11-16 | troops |
| `Baby_Dragon/Home_Village` | 627078 | 2026-12-10 | troops |
| `Balloon` | 627116 | 2026-12-12 | troops |
| `Barbarian/Home_Village` | 626269 | 2026-11-16 | troops |
| `Bat_Spell/Bat` | 626890 | 2026-11-27 | troops |
| `Bowler` | 627015 | 2026-12-05 | troops |
| `Dragon` | 626977 | 2026-12-02 | troops |
| `Giant` | 627122 | 2026-12-12 | troops |
| `Goblin` | 627118 | 2026-12-12 | troops |
| `Golem` | 627111 | 2026-12-12 | troops |
| `Golem/Golemite` | 627113 | 2026-12-12 | troops |
| `Healer` | 627133 | 2026-12-14 | troops |
| `Hog_Rider` | 627011 | 2026-12-05 | troops |
| `Lava_Hound` | 627062 | 2026-12-09 | troops |
| `Lava_Hound/Lava_Pup` | 625525 | 2026-10-02 | troops |
| `Miner` | 627132 | 2026-12-14 | troops |
| `Minion` | 627117 | 2026-12-12 | troops |
| `P.E.K.K.A` | 627020 | 2026-12-06 | troops |
| `Skeleton_Spell` | 626767 | 2026-11-25 | troops, spells |
| `Troop_Movement_Speed` | 625858 | 2026-11-07 | troops, heroes, constants |
| `Valkyrie` | 626712 | 2026-11-21 | troops |
| `Wall_Breaker` | 627075 | 2026-12-10 | troops |
| `Witch` | 626716 | 2026-11-21 | troops |
| `Witch/Skeleton` | 624632 | 2026-07-18 | troops |
| `Wizard` | 626287 | 2026-11-16 | troops |
| `Bat_Spell` | 626888 | 2026-11-27 | spells |
| `Clone_Spell` | 626423 | 2026-11-17 | spells |
| `Earthquake_Spell` | 626760 | 2026-11-25 | spells |
| `Freeze_Spell` | 626422 | 2026-11-17 | spells |
| `Haste_Spell` | 626761 | 2026-11-25 | spells |
| `Healing_Spell/Home_Village` | 626762 | 2026-11-25 | spells |
| `Jump_Spell/Home_Village` | 626421 | 2026-11-17 | spells |
| `Lightning_Spell/Home_Village` | 626764 | 2026-11-25 | spells |
| `Poison_Spell` | 626766 | 2026-11-25 | spells |
| `Rage_Spell/Home_Village` | 626432 | 2026-11-17 | spells |
| `Archer_Puppet` | 621670 | 2026-02-22 | heroes |
| `Archer_Queen` | 626966 | 2026-12-01 | heroes |
| `Barbarian_King` | 627123 | 2026-12-13 | heroes |
| `Barbarian_Puppet` | 623371 | 2026-05-27 | heroes |
| `Dark_Orb` | 622302 | 2026-03-19 | heroes |
| `Earthquake_Boots` | 626504 | 2026-11-18 | heroes |
| `Giant_Arrow` | 623346 | 2026-05-26 | heroes |
| `Henchmen_Puppet` | 621392 | 2026-02-18 | heroes |
| `Invisibility_Vial` | 626503 | 2026-11-18 | heroes |
| `Metal_Pants` | 625669 | 2026-10-11 | heroes |
| `Minion_Prince` | 626492 | 2026-11-18 | heroes |
| `Rage_Vial` | 626501 | 2026-11-18 | heroes |
| `Vampstache` | 621314 | 2026-02-14 | heroes |
| `Multiplayer_Battles` | 625177 | 2026-09-01 | constants |

The two category pages have no revision of their own; they were read as
category member lists and are used only for the `flying` flag.

Also read, but not recorded as a per-entry source: `Version_History` (game
update at retrieval) and each page's history section (for `recent_changes`).

## Second source: game-file extract in coc.py

`https://raw.githubusercontent.com/mathsman5133/coc.py/master/coc/static/static_data.json`
(repository `mathsman5133/coc.py`, file last committed 2025-12-01, commit
`12e8230dbdc93afcf65dde937cdf75dcbe11e506`, 2025-12-01T03:49:47Z; downloaded
again on 2026-12-17, byte-identical).

This is a dump of the game's own data tables, independent of the wiki, but about
one year older than the wiki pages. It is used in two ways:

1. Cross-check of everything both sources have (see below).
2. To fill seven fields the wiki's tables do not state. These are marked with
   `field_sources` in the JSON:
   - `x_bow.size` (the wiki page has no footprint)
   - `miner.hits_ground` / `hits_air`, `bowler.hits_ground` / `hits_air`
   - `barbarian_king.flying`, `archer_queen.flying`

   The Town Hall 11-12 extension adds twelve more (see that section):
   `headhunter.hits_ground` / `hits_air`; `wall_wrecker.flying`, `range`,
   `hits_ground`, `hits_air`; `battle_blimp.housing`, `range`, `hits_ground`,
   `hits_air`; `stone_slammer.housing`, `range`.

Its units differ from the wiki's (speed as the internal number, attack speed in
milliseconds, range in hundredths of a tile); values were converted before
comparing.

## Other sources

- Map size: International Business Times report on the December 2015 update,
  `https://ibtimes.com.au/clash-clans-sneak-peek-new-44x44-village-map-extended-attack-times-1487700`
  (village grew from 40x40 to 44x44 tiles). Old and secondary; see "Missing".

## Cross-check result

Every value present in both sources was compared: hitpoints, dps, Town Hall
requirement and capacity per level; range, attack speed, speed, housing space,
footprint and targeting per entity; building and trap counts per Town Hall.

- 2865 values agree.
- 63 raw differences, which collapse to the items below.
- 105 items could not be compared: levels added after the extract was made, and
  six entities it does not contain (`squad_barracks`, `golemite`, `skeleton`,
  `lava_pup`, `bat`, `spell_skeleton`).

Differences are also recorded on the affected entries (`cross_check`).

### Explained: the wiki is newer (dated balance changes in the wiki's history)

| Entity | Change | Date |
| --- | --- | --- |
| `pekka` | dps raised at levels 8-13 (610 -> 660 ... 940 -> 1015) | 2026-10-20 |
| `miner` | hp level 11 1750 -> 1850, level 12 2050 -> 2150 | 2026-10-20 |
| `hog_rider` | hp raised at levels 8-15 (810 -> 870 ... 1500 -> 1600) | 2026-10-20 |
| `bowler` | level 10 dps 156 -> 160, hp 850 -> 860 | 2026-04-27 |
| `air_defense` | level 16 hp 2000 -> 2050 | 2026-11-16 |
| `hero_hall` | unlock moved from Town Hall 7 to 4; hp levels 1-3 2000/2400/2800 -> 800/1600/2400 | 2026-05-26 |
| `barbarian_king` | unlock moved from Town Hall 7 to 4 (level 1 only, scaled stats, until Town Hall 7) | 2026-05-26 |

The reference records the newer (wiki) values.

### Unresolved: no dated change explains the difference

The reference records the wiki value; treat these as uncertain until checked in
game.

| Entity | Field | Wiki | Extract |
| --- | --- | --- | --- |
| `wall_breaker` | range | 1 | 0.5 |
| `balloon` | range | 0.5 | 0 |
| `healer` | range | 5 | 4.5 |
| `dragon` | range | 3 | 2.5 |
| `baby_dragon` | range | 2.75 | 2.25 |
| `minion` | range | 2.75 | 2.25 |
| `lava_hound` | range | 1 | 0.25 |
| `miner` | range | 0.5 | 0.6 |
| `minion_prince` | range | 3.5 | 4.5 |
| `skeleton_spell` | radius | 3.5 | 2.2 |
| `bat_spell` | radius | 3.5 | 2.2 |
| `cannon`, `gold_mine`, `elixir_collector` level 2; `barracks` levels 2-3 | Town Hall required | 1 | 2 |
| `clan_castle` level 1 | Town Hall required | 2 | 3 |
| `clan_castle` | count at Town Hall 1 and 2 | 0 | 1 |

Most of the range rows differ by exactly half a tile, which suggests the two
sources measure range from a different point rather than that one is wrong; the
wiki does not say so, so this is a guess. The Clan Castle rows are about the
ruin that stands on the map before it is rebuilt: the extract counts it from
Town Hall 1, the wiki counts the Clan Castle from Town Hall 3.

Not counted as differences: the extract stores a placeholder Town Hall
requirement for level 1 of the Town Hall and of every trap.

## Conflicts inside the wiki

- **Barbarian King cap at Town Hall 4-6**: the Hero Hall table gives level 10,
  the hero's own page says he stays at level 1 until Town Hall 7. The reference
  uses 1.
- **Building totals at Town Hall 4-6**: the Town Hall page states 29 / 36 / 42;
  its own per-building table sums to 30 / 37 / 43. The stated totals predate
  the Hero Hall moving to Town Hall 4 (2026-05-26). Both numbers are in
  `town_halls.json` (`totals`). At every other Town Hall the sums match the
  stated totals, and trap totals match at all ten.
- **Cannons at Town Hall 1**: the Town Hall page's table says 1, the Cannon
  page's header says 2. The reference uses 1 (the extract agrees).
- **Baby Dragon speed**: own page 20, Troop Movement Speed page 16. The
  reference uses 20 (the extract's internal speed, 250, agrees) and leaves out
  `speed_internal` / `speed_tiles_per_second`.
- **Bat speed**: own page 56, Troop Movement Speed page 57 (internal 700). The
  reference uses 56 and leaves out the converted speed.

## Recent changes worth knowing

Recorded per entry as `recent_changes`. Those that touch low Town Halls:

- 2026-05-26: Hero Hall and Barbarian King available from Town Hall 4.
- 2026-11-16: Squad Barracks added (available from Town Hall 8).
- 2025-10-06: Spring Trap reworked (ejects a single unit).
- 2025-06-16: Barbarian speed 16 -> 18.
- 2025-03-24: Seeking Air Mine only triggers on units of 5+ housing space.

## Spot check

After the files were built, pages were fetched again through a different route
(the wiki's rendered HTML, `api.php?action=parse`, rather than page source) and
read with a separate, simpler table reader.

- Two random samples over all recorded values: 45 and 40 checked, 0 disagreed.
- One random value from each of 71 entities: 69 checked automatically, 2 read
  by hand (table layouts the simple reader could not follow), 0 disagreed.

Total 156 values, 0 disagreements. This guards against transcription and
parsing mistakes; it cannot catch an error in the wiki itself, which is what
the cross-check above is for.

## Missing

Values the task wanted that no fetched source states, or that were left out on
purpose. Nothing in the files is filled in from memory, and no entry is marked
`"verified": false`.

Not found in any source:

- **Map**: width of the deployment border around the buildable area, and so the
  full map size. The 44x44 buildable area comes from a 2015 news report, not
  from a current primary source.
- **Bowler**: splash radius of the boulder.
- **Air Sweeper**: how long a push takes (the push distance, the 90 degree
  turning arc and the roughly 10 degree gust are recorded).
- **Spring Trap**: length of the activation delay and of the stun (the wiki
  only calls both "short").
- **Lightning Spell**: stun length is recorded (0.1 s) but not how retargeting
  after the stun works.
- **Inferno Tower**: the ramp times are recorded; the wiki says the ramp resets
  when the beam is interrupted but gives no further timing.
- **Baby Dragon, Bat**: speed in tiles per second (the wiki's pages disagree,
  see above).
- **Clan Castle ruin**: whether the un-rebuilt Clan Castle counts as a building
  for destruction at Town Hall 1-2.
- Retargeting rules, pathfinding and hit-box details. The wiki describes these
  in prose only; they are not stats and are not recorded.

Stated only by the second source (recorded, marked with `field_sources`):

- X-Bow footprint; Miner and Bowler ground/air targeting; whether the Barbarian
  King and Archer Queen fly.

Left out on purpose:

- Costs, build and research times, experience.
- Anything first available above Town Hall 14 (Town Hall 15 alone brings new
  troops, spells, pets, a siege machine and defenses such as the Spell Tower
  and Monolith). Town Hall 11-14 entities are now included.
- Squads (the Squad Barracks itself is recorded as a building).
- Epic (event) hero equipment; only the common pieces obtainable by Town Hall
  14 are recorded.
- Defending Clan Castle troops and loot amounts.
- Per-Town-Hall tables above Town Hall 14. (Per-level stats of in-scope
  entities do run to their top level.)
- Stats of the crafted defenses the Crafting Station hosts (they change with
  every crafting phase; phase 4 ends 2026-12-31).

## Town Hall 11-12 extension, 2026-12-17

Same method as above: page source through `api.php?action=query&prop=revisions`
(one request at a time, at least 1.5 s apart), tables converted by script.
Game update at retrieval: Version 19 (2026-11-16); `Version_History` revision
622035 and `Version_History/2026` revision 626855 (2026-11-27) were read for
this.

Pages read (revision, last edit). Pages marked "re-read" were fetched again and
had the same revision as on 2026-12-15:

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Town_Hall` | 626898 | 2026-11-28 | town_halls (re-read: Town Hall 11-12 tables) |
| `Hero_Hall` | 626892 | 2026-11-27 | buildings (Grand Warden caps), town_halls (re-read) |
| `Laboratory` | 626315 | 2026-11-16 | troops, spells, siege_machines (re-read) |
| `Blacksmith` | 627095 | 2026-12-10 | town_halls (re-read) |
| `Barracks` | 626620 | 2026-11-19 | troops, town_halls (re-read) |
| `Dark_Barracks` | 626754 | 2026-11-25 | troops, town_halls (re-read) |
| `Spell_Factory` | 626592 | 2026-11-19 | spells, town_halls (re-read) |
| `Dark_Spell_Factory` | 626593 | 2026-11-19 | spells, town_halls (re-read) |
| `Clan_Castle` | 626623 | 2026-11-19 | town_halls (re-read) |
| `Army_Camp/Home_Village` | 626619 | 2026-11-19 | town_halls (re-read) |
| `Troop_Movement_Speed` | 625858 | 2026-11-07 | troops, heroes, siege_machines (re-read) |
| `Eagle_Artillery` | 626348 | 2026-11-16 | defenses |
| `Crafting_Station` | 627173 | 2026-12-16 | defenses, town_halls |
| `Tornado_Trap` | 619079 | 2025-11-23 | traps |
| `Town_Hall/Giga_Tesla` (asked for as `Giga_Tesla`, a redirect) | 626909 | 2026-11-28 | buildings (`town_hall.weapon.giga_tesla`) |
| `Workshop` | 626632 | 2026-11-19 | buildings, siege_machines, town_halls |
| `Electro_Dragon` | 627079 | 2026-12-10 | troops |
| `Ice_Golem` | 626687 | 2026-11-21 | troops |
| `Yeti` | 627046 | 2026-12-08 | troops |
| `Yeti/Yetimite` | 627030 | 2026-12-07 | troops |
| `Headhunter` | 627146 | 2026-12-15 | troops |
| `Invisibility_Spell` | 626507 | 2026-11-18 | spells |
| `Overgrowth_Spell` | 626765 | 2026-11-25 | spells |
| `Grand_Warden` | 626948 | 2026-12-01 | heroes |
| `Eternal_Tome` | 621300 | 2026-02-13 | heroes |
| `Life_Gem` | 626775 | 2026-11-25 | heroes |
| `Rage_Gem` | 626774 | 2026-11-25 | heroes |
| `Healer_Puppet` | 621291 | 2026-02-13 | heroes |
| `Noble_Iron` | 621029 | 2026-02-07 | heroes |
| `Wall_Wrecker` | 626732 | 2026-11-21 | siege_machines |
| `Battle_Blimp` | 626725 | 2026-11-21 | siege_machines |
| `Stone_Slammer` | 626731 | 2026-11-21 | siege_machines |
| `Super_Troops` | 613574 | 2025-03-31 | troops (`super_troop_rules`), town_halls |
| `Super_Barbarian/Home_Village` | 626661 | 2026-11-21 | troops (`super_troops`) |
| `Super_Archer` | 626658 | 2026-11-21 | troops (`super_troops`) |
| `Super_Giant/Home_Village` | 626273 | 2026-11-16 | troops (`super_troops`) |
| `Sneaky_Goblin` | 626274 | 2026-11-16 | troops (`super_troops`) |
| `Super_Wall_Breaker` | 626715 | 2026-11-21 | troops (`super_troops`) |
| `Rocket_Balloon/Home_Village` | 626660 | 2026-11-21 | troops (`super_troops`) |
| `Super_Wizard/Home_Village` | 626718 | 2026-11-21 | troops (`super_troops`) |
| `Super_Dragon/Home_Village` | 626665 | 2026-11-21 | troops (`super_troops`) |
| `Inferno_Dragon/Home_Village` | 626659 | 2026-11-21 | troops (`super_troops`) |
| `Super_Miner/Home_Village` | 626706 | 2026-11-21 | troops (`super_troops`) |
| `Super_Yeti` | 626724 | 2026-11-21 | troops (`super_troops`) |
| `Super_Minion` | 626709 | 2026-11-21 | troops (`super_troops`) |
| `Super_Hog_Rider` | 626682 | 2026-11-21 | troops (`super_troops`) |
| `Super_Valkyrie` | 626713 | 2026-11-21 | troops (`super_troops`) |
| `Super_Witch` | 626717 | 2026-11-21 | troops (`super_troops`) |
| `Ice_Hound` | 626689 | 2026-11-21 | troops (`super_troops`) |
| `Super_Bowler` | 626663 | 2026-11-21 | troops (`super_troops`) |
| `Hero_Equipment` | 627124 | 2026-12-13 | read only (which equipment exists, by hero) |
| `Siege_Machines` | 623486 | 2026-06-04 | read only (which siege machines exist) |
| `Super_Miner` | 620353 | 2026-01-17 | read only (a disambiguation page) |
| `Category:Air_Troops`, `Category:Ground_Troops` | - | - | `flying` of the new units (member lists) |

Unlock levels were read from the building pages, not assumed: Electro Dragon
Barracks 13 (Town Hall 11), Yeti Barracks 14 (12), Ice Golem Dark Barracks 8
(11), Headhunter Dark Barracks 9 (12), Invisibility Spell Factory 6 (11),
Overgrowth Dark Spell Factory 6 (12), Grand Warden Hero Hall 5 (11), Workshop
Town Hall 12 with Wall Wrecker / Battle Blimp / Stone Slammer at Workshop 1 / 2
/ 3 (Siege Barracks needs Workshop 4, Town Hall 13), Rage Gem Blacksmith 4 (11),
Healer Puppet and Noble Iron Blacksmith 5 (12), Eagle Artillery and Tornado
Trap Town Hall 11, Giga Tesla Town Hall 12, Crafting Station Town Hall 11 (since
2026-08-01). Super troops: Town Hall 11 and the base troop's level (each super
troop's page). No pets: the Pet House needs Town Hall 14.

Town Hall 1-10 entries of `town_halls.json` were rebuilt by the same script and
came out identical.

### Cross-check against the extract (Town Hall 11-12 additions)

Compared as above, for the new entities, the new Town Hall 11-12 counts, the
Giga Tesla and the super troops: 855 values agree, 99 raw differences (listed on
the entries' `cross_check` blocks), 49 values not compared (levels added after
the extract, the Yetimite and the Crafting Station's levels, which the extract
lacks). The extract has no Town Hall 11-12 count that disagrees.

Explained (dated change in the wiki's history, after the extract):

| Entity | Change | Date |
| --- | --- | --- |
| `electro_dragon` | hp and dps raised at levels 1-9 (level 1: 3200 -> 3400, 240 -> 260); levels 8-9 again | 2026-01-12, 2026-07-14 |
| `wall_wrecker` | levels 5-6 hp and dps raised (the wiki marks the date "January 12?, 2026") | 2026-01-12 |
| `life_gem` | hero dps bonus +1/+2 at levels 4-18 | 2026-01-12 |
| `super_archer` | hp raised at levels 10-13 | 2026-01-28 |
| `super_giant` | level 14 hp and dps raised | 2026-01-12 |
| `super_wizard` | hp raised at all levels | 2026-01-28 |
| `super_miner` | hp raised at levels 11-12 | 2026-10-20 |
| `super_hog_rider` | hp raised at all levels | 2026-10-20 |
| `super_witch` | level 7 hp and dps raised | 2026-01-12 |
| `super_bowler` | level 10 hp and dps raised | 2026-04-27 |

Unresolved (the reference keeps the wiki value):

| Entity | Field | Wiki | Extract |
| --- | --- | --- | --- |
| `eagle_artillery` | dps | 67.5 ... 157.5 | 20 ... 50 (equals the wiki's shockwave damage at every level; the field means something else there) |
| `electro_dragon` | range | 3 | 2.5 |
| `headhunter` | speed | 32 | 24 (internal 300) |
| `super_dragon` | dps | 401 ... 516 | 80 ... 103 (about a fifth at every level; probably counts one fire pulse) |
| `super_hog_rider` | dps levels 10-11 | 180, 200 | 190, 210 |
| `rocket_balloon`, `super_wizard`, `inferno_dragon`, `super_valkyrie`, `ice_hound` | range | 0.5, 3, 4, 0.6, 0.75 | 0, 3.5, 3.5, 0.5, 0.25 |
| every super troop | base-troop level needed to boost | e.g. Barbarian 8 | one lower for all 17 (`original_min_level`; probably a different convention) |

### Conflicts inside the wiki (Town Hall 11-12)

- **Building totals at Town Hall 11-12**: the Town Hall page states 90 / 93;
  its per-building table sums to 91 / 94. The stated totals' hidden breakdown
  (what each level adds) does not list the Crafting Station, which moved to
  Town Hall 11 on 2026-08-01. Both numbers are in `totals`. Trap totals (31 /
  36) match.
- **Electro Dragon speed**: own page 13 (its history: raised from 12 to 13 on
  2022-02-16), Troop Movement Speed page 12 (internal 150). The extract has 160,
  i.e. 13. The reference uses 13 and leaves out the converted speed.
- **Headhunter speed**: own page 32 (it also says she moves as fast as
  Goblins, Minions and Miners), Troop Movement Speed page 24 (internal 300),
  extract 300. The
  reference keeps 32 and leaves out the converted speed; treat as uncertain.
- **Inferno Dragon speed**: own page 18, Troop Movement Speed page 20. **Super
  Valkyrie speed**: own page 24 (its history: lowered from 28 to 24 on
  2022-06-27), Troop Movement Speed page 20. The extract agrees with the own
  pages in both cases; own page values kept, converted speed left out.
- **Wall Wrecker / Battle Blimp target**: the stat tables say "Walls (Damage
  x10)" / "None"; the summaries say both head for the Town Hall. Recorded as
  `town_hall` (Wall Wrecker also `walls_damage_mult` 10).

### Missing (Town Hall 11-12)

Not found in any fetched source, left out:

- **Crafting Station**: the crafted defenses' stats (phase 4: Hot Candle, Hero
  Hunter, Cake-A-Pult; they change every phase). Only the empty station's hp,
  the module/level limits and the per-Town-Hall level cap are recorded.
- **Wall Wrecker** splash radius; **Battle Blimp** bomb radius. Their range
  comes from the extract only.
- **Stone Slammer** level 6 second-hit damage (the wiki shows "350?-700?").
- **Grand Warden** aura radius (Life Gem, Rage Gem, Eternal Tome): the wiki
  describes it in prose only.
- **Super troops**: one range for Super Archer (wiki: 6 to target, 12 for the
  projectile), Super Minion (4 normal, 10.25 Long Shot) and Super Bowler ("3
  tiles from first target"); attack speed of Super Wall Breaker (explodes once)
  and Super Dragon (not given); ability numbers given only in prose; stats of
  units they spawn (Super Yeti's electromites, Ice Hound's pups, the Super Hog
  Rider's split); damage type and ground/air targeting, which are kept only as
  the wiki's text (`attack_type_text`). Event-only levels (marked * on the
  wiki) are left out.
- **Town Hall weapons above Town Hall 12** (Giga Inferno and later). The
  Town Hall 13 and 14 Giga Inferno were added later, see the Town Hall 13-14
  extension.

## Town Hall 13-14 extension, 2026-12-17

Same method as above: page source through `api.php?action=query&prop=revisions`
(one request at a time, at least 1.5 s apart, about 45 requests), tables
converted by script. Game update at retrieval: Version 19 (2026-11-16),
`Version_History` revision 622035. Town Hall 15 was not added: it brings many
new units and buildings at once (see "Left out on purpose").

Pages read (revision, last edit). The hub pages of the Town Hall 11-12
extension (`Town_Hall`, `Hero_Hall`, `Laboratory`, `Blacksmith`, `Barracks`,
`Dark_Barracks`, `Spell_Factory`, `Dark_Spell_Factory`, `Workshop`,
`Clan_Castle`, `Army_Camp/Home_Village`, `Troop_Movement_Speed`,
`Crafting_Station`, `Siege_Machines`, `Hero_Equipment`) were fetched again and
had the same revisions as listed there; they were read again for their Town
Hall 13-14 rows.

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Scattershot` | 627042 | 2026-12-08 | defenses |
| `Pet_House` | 626628 | 2026-11-19 | buildings, pets, town_halls |
| `Town_Hall/Giga_Inferno_(TH13)` | 626901 | 2026-11-28 | buildings (`town_hall.weapon.giga_inferno_th13`), town_halls |
| `Town_Hall/Giga_Inferno_(TH14)` | 626902 | 2026-11-28 | buildings (`town_hall.weapon.giga_inferno_th14`), town_halls |
| `Wall/Home_Village` | 626630 | 2026-11-19 | town_halls (Town Hall 13 wall count; fetched 2026-12-15, see "Wiki text read for behavior") |
| `Dragon_Rider` | 627029 | 2026-12-07 | troops |
| `Electro_Titan` | 627177 | 2026-12-17 | troops |
| `Apprentice_Warden` | 626782 | 2026-11-26 | troops |
| `Druid` | 627121 | 2026-12-12 | troops |
| `Druid/Bear` | 626999 | 2026-12-03 | troops (`bear`) |
| `Recall_Spell` | 626424 | 2026-11-17 | spells |
| `Ice_Block_Spell` | 626763 | 2026-11-25 | spells |
| `Royal_Champion` | 626494 | 2026-11-18 | heroes |
| `Royal_Gem` | 621038 | 2026-02-07 | heroes |
| `Seeking_Shield` | 625869 | 2026-11-09 | heroes |
| `Hog_Rider_Puppet` | 625848 | 2026-11-05 | heroes |
| `Healing_Tome` | 621304 | 2026-02-13 | heroes |
| `Siege_Barracks` | 626728 | 2026-11-21 | siege_machines |
| `Log_Launcher` | 626729 | 2026-11-21 | siege_machines |
| `Flame_Flinger` | 626727 | 2026-11-21 | siege_machines |
| `L.A.S.S.I` | 622251 | 2026-03-13 | pets |
| `Electro_Owl` | 626768 | 2026-11-25 | pets |
| `Mighty_Yak` | 627039 | 2026-12-07 | pets |
| `Unicorn` | 626773 | 2026-11-25 | pets |
| `Pets` | 621456 | 2026-02-20 | read only (which pets exist, by Pet House level) |
| `Town_Hall/Giga_Inferno` (asked for as `Giga_Inferno`, a redirect) | 616218 | 2025-07-31 | read only (a disambiguation page) |
| `Category:Air_Troops`, `Category:Ground_Troops` | - | - | `flying` of the new units (member lists) |

Unlock levels were read from the building pages, not assumed: Dragon Rider
Barracks 15 (Town Hall 13), Electro Titan Barracks 16 (14), Apprentice Warden
Dark Barracks 10 (13), Druid Dark Barracks 11 (14), Recall Spell Factory 7 (13),
Ice Block Dark Spell Factory 7 (14), Siege Barracks Workshop 4 and Log Launcher
Workshop 5 (13), Flame Flinger Workshop 6 (14), Royal Champion Hero Hall 7 (13),
Healing Tome Blacksmith 6 (13), Hog Rider Puppet Blacksmith 7 (14; Royal Gem
and Seeking Shield come with the Royal Champion), Pet House Town Hall 14 with
L.A.S.S.I, Electro Owl, Mighty Yak and Unicorn at Pet House 1-4, Scattershot
Town Hall 13, Laboratory 11 / 12 at Town Hall 13 / 14. A pet level's Town Hall
is that of the Pet House level it needs (Pet House 1-4: Town Hall 14, 5-8: 15,
9-10: 16, 11: 17); the pets' own Pet House columns were checked against the Pet
House's level-cap table.

Town Hall 1-12 entries of `town_halls.json` were rebuilt by the same script and
came out identical.

### Cross-check against the extract (Town Hall 13-14 additions)

Compared as above, for the new entities, the Giga Inferno lines and the new
Town Hall 13-14 counts: 856 values agree, 84 differences (74 explained, 10
unresolved; listed on the entries' `cross_check` blocks), 18 groups of values
not compared (levels added after the extract: Scattershot 7, Pet House 12,
Dragon Rider 7, Electro Titan 5-6, Druid 6-7, Siege Barracks / Log Launcher /
Flame Flinger 6, Recall Spell 7, Ice Block Spell 6, Royal Champion 56-60; the
Bear, which the extract lacks). The extract has no Town Hall 13-14 count that
disagrees with the reference.

Explained (dated change in the wiki's history, after the extract):

| Entity | Change | Date |
| --- | --- | --- |
| `dragon_rider` | level 6 hp and dps lowered (extract 6200 hp / 520 dps, wiki now 5900 / 490; changed twice) | 2026-05-26, 2026-07-14 |
| `electro_titan` | level 4 hp raised (8400 -> 8700) | 2026-01-28 |
| `druid` | heal per second raised at all levels (level 1: 65 -> 80), level 5 again | 2026-01-12, 2026-07-14 |
| `lassi` | hp and dps raised at all levels (level 1: 2700 -> 2800, 150 -> 160) | 2026-01-12 |
| `hog_rider_puppet` | one more Hog Rider, one level higher, at every level | 2026-01-12 |

Unresolved (the reference keeps the wiki value):

| Entity | Field | Wiki | Extract |
| --- | --- | --- | --- |
| `dragon_rider` | range | 4 | 3.5 |
| `electro_owl` | range | 6 | 5.5 |
| `flame_flinger` | range | 11 | 10.05 |
| `flame_flinger` | dps (levels 1-5) | 126 ... 183 | 45 ... 65 (about a third at every level; probably counts something else) |
| `log_launcher` | speed | 5 | internal 70 (5.6) |
| `mighty_yak` | speed | 20 (internal 250, own page and Troop Movement Speed page) | internal 300 (24) |

### Conflicts inside the wiki (Town Hall 13-14)

- **Building totals at Town Hall 13-14**: the Town Hall page states 95 / 96;
  its per-building table sums to 96 / 97. As at Town Hall 11-12, the stated
  totals' hidden breakdown ("+2 Scattershots", "+1 Pet House") does not count
  the Crafting Station. Both numbers are in `totals`. Trap totals (39 / 44)
  match.
- **Town Hall 13 wall count**: the Town Hall page's table has one row for Town
  Hall 13-15 with 325 Walls. The Wall page's header gives 300 up to Town Hall
  13 and 325 from Town Hall 14, and its history says 25 Walls were added with
  Town Hall 14; the extract also has 300. The reference uses 300 (noted on the
  Town Hall 13 entry).
- **Town Hall 13 Builder's Hut**: the cell is written `|1` in the page source
  (a stray `|`); read as 1 (`source_markup_notes`).
- **Druid transform time**: the Druid page's table says 30 s (its history: 25
  -> 30 s on 2026-01-12); the Bear page's summary still says 25 s. 30 is
  recorded.
- **Log Launcher target**: the stat table says "Walls (Damage x4)", the summary
  says it heads for the Town Hall. Recorded as `town_hall` with
  `walls_damage_mult` 4.
- **Log Launcher and Flame Flinger speed**: the Troop Movement Speed page's
  rows (5 / internal 70, 6 / internal 80) do not follow the page's own
  conversion (internal / 12.5). The own pages' speeds are kept, the converted
  speeds left out.
- **Flame Flinger damage**: the table gives dps 126 and 225 damage per hit at
  level 1 with 3 shots every 5 s, which would be 135 per second; the same gap
  at every level. Both are recorded as given
  (`damage_per_hit_matches_dps: false`).

### Spot check (Town Hall 13-14)

The rendered HTML of 10 pages (`api.php?action=parse`, 10 more requests, same
revisions as above) was read with a separate, simple table reader and 30 random
values were compared with the files: Scattershot, Royal Champion, Electro
Titan, Mighty Yak, Log Launcher, Recall Spell, Druid, Pet House, Hog Rider
Puppet (3 each) and the Town Hall 14 Giga Inferno (3). All 30 agree.

### Missing (Town Hall 13-14)

Not found in any fetched source, left out or taken from the extract:

- **Log Launcher** range (from the extract, `field_sources`) and the log's
  splash width; **Flame Flinger** splash and fire-area radius.
- **Healing Tome** radius (prose only).
- **Apprentice Warden** converted speed: not on the Troop Movement Speed page.
- **Dragon Rider** ground/air targeting (`hits_ground` / `hits_air`) and
  **Royal Champion** `flying`: the wiki pages do not state them; taken from
  the extract (`field_sources`).
- **Giga Inferno**: no damage ramp is given (dps is one value per target).
- **Town Hall weapons above Town Hall 14** (Town Hall 15 Giga Inferno and
  later), the Royal Champion's epic equipment, and pets above Pet House 4.
  Levels of in-scope pets above Pet House 4 are recorded (each with its Town
  Hall), as for other entities.

## Town Hall 15+ extension, 2026-12-18

Same method as above: page source through `api.php?action=query&prop=revisions`
(one request at a time, at least 1.5 s apart), tables converted by script;
category member lists through `api.php?action=query&list=categorymembers`.
Game update at retrieval: still Version 19, the Town Hall 19 update of
2026-11-16 (`Version_History` revision 622035, which includes
`Version_History/2026` revision 626855 of 2026-11-27; both fetched again on
2026-12-18, same revisions). Town Hall 19 is the newest Town Hall in the live
game per these pages.

The hub pages were fetched again and had the same revisions as recorded
before; they were read for their Town Hall 15+ rows: `Town_Hall` (626898),
`Hero_Hall` (626892), `Laboratory` (626315), `Barracks` (626620),
`Dark_Barracks` (626754), `Spell_Factory` (626592), `Dark_Spell_Factory`
(626593), `Workshop` (626632), `Pet_House` (626628), `Blacksmith` (627095),
`Clan_Castle` (626623), `Army_Camp/Home_Village` (626619),
`Troop_Movement_Speed` (625858), `Hero_Equipment` (627124, read only: which
equipment exists), `Siege_Machines` (623486, read only), `Pets` (621456, read
only), `Crafting_Station` (627173). `Category:Air_Troops` and
`Category:Ground_Troops` were fetched again for the `flying` flag of the new
units.

### Town Hall 15

Pages read (revision, last edit):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Spell_Tower` | 626656 | 2026-11-21 | defenses, town_halls |
| `Monolith` | 626321 | 2026-11-16 | defenses, town_halls |
| `Town_Hall/Giga_Inferno_(TH15)` | 626903 | 2026-11-28 | buildings (`town_hall.weapon.giga_inferno_th15`), town_halls |
| `Root_Rider` | 627175 | 2026-12-16 | troops |
| `Furnace` | 626674 | 2026-11-21 | troops |
| `Furnace/Firemite` | 625356 | 2026-09-14 | troops (`firemite`) |
| `Revive_Spell` | 626425 | 2026-11-17 | spells |
| `Angry_Spell` | 626757 | 2026-11-25 | spells |
| `Battle_Drill` | 626726 | 2026-11-21 | siege_machines |
| `Dragon_Duke` | 626495 | 2026-11-18 | heroes |
| `Haste_Vial` | 621283 | 2026-02-13 | heroes (equipment) |
| `Fire_Heart` | 625757 | 2026-10-21 | heroes (equipment) |
| `Flame_Blower` | 624519 | 2026-07-16 | heroes (equipment) |
| `Frosty` | 626769 | 2026-11-25 | pets |
| `Diggy` | 625907 | 2026-11-11 | pets |
| `Poison_Lizard` | 627038 | 2026-12-07 | pets |
| `Phoenix` | 626784 | 2026-11-26 | pets |

Unlock levels were read from the building pages: Root Rider Barracks 17,
Furnace Dark Barracks 12, Revive Spell Spell Factory 8, Angry Spell Dark Spell
Factory 8, Battle Drill Workshop 7, Dragon Duke Hero Hall 9, Haste Vial
Blacksmith 8 (the Dragon Duke starts with the Fire Heart and Flame Blower),
Frosty, Diggy, Poison Lizard and Phoenix Pet House 5-8, Laboratory 13; all
at Town Hall 15. Spell Tower and Monolith from the Town Hall page's defense
table. The Hero Hall levels got the Dragon Duke's caps from the same Hero Hall
table (the caps of the other heroes were checked unchanged).

Town Hall 1-14 entries of `town_halls.json` were rebuilt by the same script
and came out identical; no existing value in any file was changed (only scope
notes were updated).

Cross-check against the extract (Town Hall 15 additions; the TH15 Giga Inferno
line and the Town Hall 15 counts included): 355 values agree, 21 raw
differences, all explained:

| Entity | Change | Date |
| --- | --- | --- |
| `battle_drill` | hp raised at levels 1-5 (level 1: 4600 -> 4800) | 2026-01-12 |
| `poison_lizard` | hp raised at all levels (level 1: 1250 -> 1400), range 3.5 -> 4.5 tiles | 2026-01-28 |

Not compared: levels added after the extract (Spell Tower 4, Monolith 5, Root
Rider 4-5, Battle Drill 6, Diggy 11-15, Revive Spell 5) and what the extract
does not have (Firemite, Angry Spell, Dragon Duke, Fire Heart, Flame Blower).
The extract has no Town Hall 15 count that disagrees.

Conflicts inside the wiki (Town Hall 15):

- **Building total**: the Town Hall page states 99; its per-building table
  sums to 100 (the stated total does not count the Crafting Station, as at
  Town Hall 11-14). Both are in `totals`.
- **Diggy's stun**: the summary says only defenses are stunned, the history
  entry of 2025-10-06 says all targets (heroes and Clan Castle troops too).
  Both are noted on the entry (`conflicts`).
- **Phoenix revive**: the summary describes the revive on the hero's first
  knock-out; the history entry of 2026-11-16 says it now revives "without
  having to be knocked out first with a delay". Noted on the entry.
- **Fire Heart**: its history lowers a passive damage-per-second bonus on
  2026-05-26, but the current table has no such column; nothing is recorded
  for it.

Missing (Town Hall 15):

- **Battle Drill** stun duration and stun radius (prose only, no numbers).
- **Phoenix** splash radius.
- **Frostmites** (Frosty's summons) and their stats: not recorded.
- **Firemite** converted speed: not on the Troop Movement Speed page.
- **Monolith** Supercharge levels (Town Hall 18): read, not recorded (as for
  every other defense).

### Town Hall 16

Pages read (revision, last edit; `Stun_Blaster` was fetched with the Town Hall
15 pages):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Multi-Archer_Tower` | 626590 | 2026-11-19 | defenses, town_halls |
| `Ricochet_Cannon` | 626589 | 2026-11-19 | defenses, town_halls |
| `Town_Hall/Giga_Inferno_(TH16)` | 626904 | 2026-11-28 | buildings (`town_hall.weapon.giga_inferno_th16`), town_halls |
| `Thrower` | 627147 | 2026-12-15 | troops |
| `Ruin_Witch` | 626854 | 2026-11-27 | troops |
| `Ruin_Witch/Ruin_Knight` (also asked for as `Ruin_Knight`, a redirect) | 626711 | 2026-11-21 | troops (`ruin_knight`) |
| `Totem_Spell` | 626323 | 2026-11-16 | spells |
| `Troop_Launcher` | 626020 | 2026-11-13 | siege_machines |
| `Stun_Blaster` | 627033 | 2026-12-07 | heroes (equipment) |
| `Spirit_Fox` | 626772 | 2026-11-25 | pets |
| `Angry_Jelly` | 626907 | 2026-11-28 | pets |

Unlock levels: Thrower Barracks 18, Ruin Witch Dark Barracks 13, Totem Spell
Spell Factory 9, Troop Launcher Workshop 8, Stun Blaster Blacksmith 9, Spirit
Fox and Angry Jelly Pet House 9-10, Laboratory 14; all at Town Hall 16. The
Multi-Archer Tower and Ricochet Cannon are built by merging two level 21
Archer Towers / Cannons; the Town Hall page's counts from Town Hall 16 assume
all merges are done (Cannons 3, Archer Towers 4), and the reference keeps
that convention (the entry's notes give the counts before merging).

Cross-check against the extract (Town Hall 16 additions and counts): 170
values agree, 16 raw differences:

| Entity | Difference | Status |
| --- | --- | --- |
| `thrower` | hp at levels 1, 2, 4 and dps at levels 2, 4 | explained: changed 2026-01-28, 2026-02-23 and 2026-09-22 |
| `totem_spell` | radius 5 (extract 6) | explained: lowered 2026-02-23 |
| Town Hall 16 counts | Cannons 3 (extract 7), Archer Towers 4 (extract 8) | explained: the extract counts the buildings before merging |
| `multi_archer_tower` | dps 100 ... 121 (extract 60 ... 73) | unresolved: the extract's value equals the wiki's damage per hit at every level; probably a different meaning of the field |
| `angry_jelly` | range 1.5 (extract 5) | unresolved: no history entry; the reference keeps the wiki value |

Not compared: Multi-Archer Tower 5, Ricochet Cannon 5, Thrower 5, Totem
Spell 5 and Angry Jelly 11-15 (newer than the extract); the Ruin Witch, Ruin
Knight and Stun Blaster are not in the extract.

Conflicts inside the wiki (Town Hall 16):

- **Spell Factory level**: the Town Hall page's table allows Spell Factory 8
  at Town Hall 16 (and 8, 9, 10 at Town Halls 17-19); the Spell Factory page
  puts level 9 (which unlocks the Totem Spell) at Town Hall 16 and level 10 at
  Town Hall 17, the Totem Spell page agrees (Spell Factory 9, Town Hall 16), and
  so does the extract. The reference uses 9 (recorded in
  `wiki_internal_conflicts` and the entry's notes).
- **Building total**: stated 95, summed 96 (the Crafting Station again).
- The Cannon and Archer Tower pages' headers count 7 and 8 at Town Hall 16
  (before merging); not a conflict once the merges are counted.

Missing (Town Hall 16):

- **Totem Spell** stun duration (prose only).
- **Troop Launcher** hitpoint loss per second while deployed (prose only).
- **Ruin Witch** attack speed on defense (the page gives damage per second and
  per hit only; they imply 2 s, not recorded as a field).
- **Ruin Knight** and Firemite converted speeds (not on the Troop Movement
  Speed page).
- Supercharge levels of the Multi-Archer Tower and Ricochet Cannon (Town Hall
  19): not recorded.

### Town Hall 17

Pages read (revision, last edit; `Electro_Fangs` was fetched with the Town Hall
15 pages):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Town_Hall/Inferno_Artillery` (asked for as `Inferno_Artillery`, a redirect) | 626908 | 2026-11-28 | buildings (`town_hall.weapon.inferno_artillery`), town_halls |
| `Multi-Gear_Tower` | 626707 | 2026-11-21 | defenses, town_halls |
| `Firespitter` | 626611 | 2026-11-19 | defenses, town_halls |
| `Giga_Bomb` | 626916 | 2026-11-28 | traps, town_halls |
| `Meteor_Golem` | 626831 | 2026-11-26 | troops |
| `Meteor_Golem/Meteormite` | 627185 | 2026-12-17 | troops (`meteormite`) |
| `Heroic_Spell` | 626882 | 2026-11-27 | spells |
| `Sky_Wagon` | 626730 | 2026-11-21 | siege_machines |
| `Sneezy` | 627034 | 2026-12-07 | pets |
| `Sneezy/Booger` | 625695 | 2026-10-16 | pets (`sneezy.booger`) |
| `Electro_Fangs` | 624750 | 2026-07-21 | heroes (equipment) |

Unlock levels: Meteor Golem Barracks 19, Heroic Spell Spell Factory 10, Sky
Wagon Workshop 9, Electro Fangs Blacksmith 10, Sneezy Pet House 11,
Laboratory 15; all at Town Hall 17. At Town Hall 17 the Town Hall 16 Giga
Inferno and a level 7 Eagle Artillery merge into the Inferno Artillery (the
Town Hall's weapon), the geared-up Cannon and Archer Tower merge into the
Multi-Gear Tower, and one more pair each of Cannons and Archer Towers is
merged (Town Hall page counts: Cannons 0, Archer Towers 2, Eagle Artillery 0,
all after merging; the entry's notes give the counts before merging).

Cross-check against the extract (Town Hall 17 additions and counts): 104
values agree, 11 raw differences:

| Entity | Difference | Status |
| --- | --- | --- |
| Town Hall 17 counts | Cannons 0 (extract 7), Archer Towers 2 (extract 9), Eagle Artillery 0 (extract 1) | explained: the extract counts the buildings before merging |
| `firespitter` | dps 410, 437 (extract 46, 49) | unresolved: the extract's value equals the wiki's damage per projectile |
| `inferno_artillery` | dps 60 (extract 0 for Town Hall level 17) | unresolved: the extract has no weapon stats for that level; its levels were folded into one on 2026-11-16 |
| `meteor_golem` | hp 15300 ... 20000 (extract 4000 ... 7000) | unresolved: the extract's values equal the wiki's table for the temporary event version (October 2025); the permanent troop also changed on 2026-01-28, 2026-07-14 and 2026-10-20 |
| `sneezy` | range 1.5 (extract 2.5) | unresolved: no history entry; the reference keeps the wiki value |

Not compared: Multi-Gear Tower 4, Firespitter 3, Giga Bomb 4 (newer than the
extract); the Meteormite, Heroic Spell, Sky Wagon and Electro Fangs are not
in the extract.

Conflicts inside the wiki (Town Hall 17):

- **Barracks level**: the Town Hall table allows Barracks 18 at Town Hall 17;
  the Barracks page puts level 19 (Meteor Golem) at Town Hall 17, and so does
  the extract. The reference uses 19.
- **Blacksmith level**: the Town Hall table allows Blacksmith 9 at Town Halls
  16-19; the Blacksmith page puts level 10 (Electro Fangs) at Town Hall 17 and
  level 11 at Town Hall 18, and the Electro Fangs page agrees. The reference
  uses 10.
- **Spell Factory level**: table 8, Spell Factory page 10 (Heroic Spell; the
  Heroic Spell page agrees: Spell Factory 10, Town Hall 17). The reference uses
  10.
- **Building total**: stated 94, summed 95 (the Crafting Station again).

Missing (Town Hall 17):

- **Inferno Artillery** fire pool radius.
- **Meteor Golem** splash radius; its Meteormites' converted speed is on the
  Troop Movement Speed page, the Booger's is not.
- **Sky Wagon** attack type of the barrel impact (recorded as single target,
  ground; an assumption, noted on the entry).
- **Booger level**: assumed equal to Sneezy's level (both pages list levels
  1-10; neither says so).
- **Firespitter** arc: "roughly 150 degrees" (recorded as 150).
- Supercharge levels of the Multi-Gear Tower and Firespitter: not recorded.

### Town Hall 18

Pages read (revision, last edit):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Revenge_Tower` | 626613 | 2026-11-19 | defenses, town_halls |
| `Super_Wizard_Tower` | 618175 | 2025-11-16 | (a hub page; read only to find the Home Village page) |
| `Super_Wizard_Tower/Home_Village` | 626602 | 2026-11-19 | defenses, town_halls |
| `Guardians` | 626342 | 2026-11-16 | buildings (`town_hall.guardians`) |
| `Longshot` | 626895 | 2026-11-28 | buildings (`town_hall.guardians.longshot`), town_halls |
| `Smasher` | 627071 | 2026-12-10 | buildings (`town_hall.guardians.smasher`), town_halls |
| `Greedy_Raven` | 627037 | 2026-12-07 | pets |

New at Town Hall 18: the Revenge Tower, the Super Wizard Tower (two level 17
Wizard Towers merged; Town Hall page counts Wizard Towers 2 after merging), the
Guardians that replace the Town Hall's weapon (Longshot by default, Smasher
or Logger; the Town Hall is no longer a defense; the Logger, added 2026-04-27,
was recorded in the Town Hall 19 step, see there) and the Greedy Raven (Pet House
12). No new troop, spell, siege machine, hero or equipment; Laboratory 16,
Hero Hall 12, Blacksmith 11. Supercharges ("+ 2" in the Town Hall table) are
not recorded.

Cross-check against the extract (Town Hall 18 additions and counts, the
extract has a `guardians` list): 83 values agree, 5 raw differences:

| Entity | Difference | Status |
| --- | --- | --- |
| `longshot` | range 11 (extract 12) | explained: lowered 2026-01-12 |
| Town Hall 18 counts | Cannons 0, Archer Towers 2, Wizard Towers 2, Eagle Artillery 0 (extract 7, 9, 6, 1) | explained: the extract counts the buildings before merging |

Not compared: Smasher levels 6-10 (Town Hall 19, newer than the extract); the
Greedy Raven is not in the extract; the Revenge Tower's attack is only in its
stage modes (the extract's dps 50 / 60 was not compared).

Conflicts inside the wiki (Town Hall 18):

- **Trap levels**: the Town Hall table allows Giant Bomb 11, Seeking Air Mine 7
  and Giga Bomb 3 at Town Hall 18; the trap pages put Giant Bomb 12, Seeking Air
  Mine 8 and Giga Bomb 4 there (the Giga Bomb history dates its level 4 to
  2026-02-23). The reference uses the trap pages (the extract predates these
  levels).
- **Spell Factory and Blacksmith levels**: table 9 and 9, pages 10 and 11 (as
  at Town Hall 17). The reference uses the pages.
- **Trap total**: stated 47, summed 48 (the table adds an eighth Air Bomb at
  Town Hall 18; the stated total did not change from Town Hall 17).

Missing (Town Hall 18):

- **Longshot** Town Hall requirement per level (no column; the extract gives
  Town Hall 18 for levels 1-5). The reference counts all five as available at
  Town Hall 18 (`guardian_max_levels`).
- **Revenge Tower** bounce distance: "~2 tiles" (recorded as 2).
- **Greedy Raven** converted speed (not on the Troop Movement Speed page).
- Supercharge levels (Revenge Tower, Super Wizard Tower and the older
  defenses): not recorded.

### Town Hall 19

Pages read (revision, last edit):

| Page | Revision | Last edited | Used in |
| --- | --- | --- | --- |
| `Spiky_Tower` | 627150 | 2026-12-16 | defenses, town_halls |
| `Firecracker_Tower` | 627109 | 2026-12-12 | defenses, town_halls |
| `Guardian_Shrine` | 626872 | 2026-11-27 | buildings, town_halls |
| `Logger` | 627043 | 2026-12-08 | buildings (`town_hall.guardians.logger`), town_halls |

Also used: `Town_Hall` (626898, its "Town Hall Troops" section, for
`town_hall.town_hall_troops`), `Guardians` (626342, the move to the Guardian
Shrine), `Version_History/2026` (626855: the Spiky Tower's 1 second spin-up,
the Barbarian as everyone's starting Town Hall troop, Air Bomb level 14 at
Town Hall 19) and `Wall/Home_Village` (626630, fetched 2026-12-15: how many
Walls may reach the top level, `walls_at_max_level_limit` at Town Halls 18
and 19).

New at Town Hall 19: the Spiky Tower (Dark Elixir; it only hits back, for a
share of the attacker's maximum hitpoints), the Firecracker Tower (one level 21
Archer Tower and one level 7 Scattershot merged; the Town Hall page counts
Archer Towers and Scattershots 0 after merging), the Guardian Shrine (the
Guardian moves there from the Town Hall), the Town Hall's own defending troops
(Barbarians, Archers or Wizards), a fifth Air Defense, a tenth Spring Trap and
350 Walls (only 150 can reach level 20). No new troop, spell, siege machine,
hero, pet or equipment: the higher levels the Town Hall 19 update added to
existing units were already recorded (every level the pages list is kept).
Also added: the Logger, a Town Hall 18 Guardian added on 2026-04-27 that the
Town Hall 18 step missed. Squads (Squad Barracks, from the same update) are
recorded only as the Squad Barracks' `unlocks`, as before.

Cross-check against the extract: nothing to compare. The extract (2025-12-01)
predates the Town Hall 19 update and the Logger; the Spiky Tower, Firecracker
Tower, Guardian Shrine and Logger are not in it (4 more skipped; totals for
the whole extension unchanged at 712 agreeing values and 53 raw differences).

Conflicts inside the wiki (Town Hall 19):

- **Counts of resource and army buildings**: the Town Hall page's two count
  tables end with rows "9-18" and "14-18" and have no Town Hall 19 row. The
  reference carries the Town Hall 18 counts over; the building pages' own count
  headers (read for all of them except the Clan Castle) give no change at
  Town Hall 19, and the summed building count (97) equals the page's stated
  total.
- **Air Bomb level**: table 13, Air Bomb page 14 at Town Hall 19 (also in the
  Town Hall 19 patch notes). The reference uses 14.
- **Blacksmith, Giant Bomb, Seeking Air Mine, Giga Bomb levels**: as at Town
  Hall 18 (table 9, 11, 7, 3; pages 11, 12, 8, 4). The reference uses the
  pages.
- **Trap total**: stated 48, summed 49 (the stated total is still one behind,
  as at Town Hall 18).
- **Firecracker Tower damage**: the patch notes in `Version_History/2026` say
  483 / 501 damage per rocket every 1.8 seconds; the Firecracker Tower page's
  table gives 537.6 / 555.52 on the initial target every 1.792 s (300 / 310
  damage per second). The reference uses the page's table. Hitpoints, range and
  the spark damage (365 / 385) agree.

Missing (Town Hall 19):

- **Logger** damage radius: the page gives "??" (no `splash_radius`
  recorded; UNVERIFIED). Its Town Hall requirement per level is not given; all
  five levels are counted as available at Town Hall 18.
- **Town Hall troops**: how the 4 Wizards are grouped when they come out.
- **Guardian Shrine**: whether destroying it counts toward destruction (assumed
  yes, like every building but Walls; UNVERIFIED). Its role in the Guardian's
  patrol is described only in words.
- **Spiky Tower**: speed of the returned spikes (whether they can miss a unit
  that moves away is not stated).
- Squad make-up and squad levels; supercharge levels.

## Wiki text read for behavior, 2026-12-17

The Fandom wiki's API (`api.php?action=query&prop=revisions&rvprop=content`)
returned page wikitext on this date, one request at a time. Text only; these
revisions back the corrections to `reference/mechanics.md` made that day
(DEF-13, SPELL-3, TRAP-3) and the facts in `reference/behavior_facts.toml`.

| Page | Revision |
|---|---|
| `Spring_Trap/Home_Village` | 626914 |
| `Hidden_Tesla/Home_Village` | 626599 |
| `Air_Sweeper` | 626043 |
| `Healer` | 627133 |
| `Hog_Rider` | 627011 |
| `Giant_Bomb` | 626616 |
| `Dragon` | 626977 |
| `Minion` | 627117 |
| `Seeking_Air_Mine` | 626618 |
| `Barbarian_King` | 627123 |
| `Wall/Home_Village` | 626630 |
| `Rage_Spell/Home_Village` | 626432 |
| `Healing_Spell/Home_Village` | 626762 |

## Hero Hall footprint, 2026-12-18

`hero_hall.size` is 3, not the 4 of the wiki infobox (`Hero_Hall` revision
626892) and the game-file extract (2025-12-01). Field source
`screenshots:th7_labels`: three labelled real Town Hall 7 screenshots
(`data/labels/th7_defence_247.json`, `th7_defence_250.json`,
`th7_farm_284.json`) put the hall in a gap exactly three tiles wide, bounded
by walls and buildings whose labelled footprints sit on their sprites when
drawn over the screenshot; no 4x4 placement covering the hall's sprite is free
in any of them. The extract predates the 2026-05-26 rework of the hall (moved
to Town Hall 4, lower hit points). Only hall level 1 was seen; the other levels
are assumed to keep the same footprint. Details in `src/clashrl/data/SOURCES.md`
("Hero Hall size").
