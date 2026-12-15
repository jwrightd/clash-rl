# Where the numbers come from

Every stat in `troops.toml`, `spells.toml`, `buildings.toml` and `town_halls.toml`
was read from the Clash of Clans Wiki on Fandom (`https://clashofclans.fandom.com/wiki/<page>`),
Home Village pages, **accessed 2026-12-15**. The wiki tracks the live game, so these
are the values after the November 16, 2026 update. Only numbers were taken.

The tables were pulled as wikitext through the wiki's API and converted by script,
not typed by hand. Anything that could not be confirmed there is marked
`# UNVERIFIED` next to it in the TOML and listed at the bottom of this file.

## Pages used

| Data | Wiki page |
|---|---|
| Barbarian, Archer, Giant, Goblin, Wall Breaker, Balloon, Wizard: hit points, damage, housing, speed, range, attack speed, favorite target, splash radius, death damage, barracks and laboratory level needed | `Barbarian/Home_Village`, `Archer`, `Giant`, `Goblin`, `Wall_Breaker`, `Balloon`, `Wizard` |
| Speed in tiles per second (game-file speed / 100) | `Troop_Movement_Speed` |
| Lightning spell: damage per level, radius, stun, housing, immune buildings | `Lightning_Spell/Home_Village` |
| Cannon, Archer Tower, Mortar, Air Defense, Wizard Tower: hit points, DPS, range, attack speed, splash radius, ground/air | `Cannon/Home_Village`, `Archer_Tower/Home_Village`, `Mortar`, `Air_Defense/Home_Village`, `Wizard_Tower` |
| Bomb, Spring Trap, Air Bomb: damage, trigger radius, damage radius, spring capacity, delay | `Bomb`, `Spring_Trap/Home_Village`, `Air_Bomb`, `Traps/Home_Village` |
| Walls: hit points, red zone rule, diagonal walls | `Walls/Home_Village` |
| Town hall hit points; number and maximum level of every building and trap per town hall | `Town_Hall` |
| Hit points and sizes of the other buildings; army camp and spell factory capacity | `Gold_Mine/Home_Village`, `Elixir_Collector/Home_Village`, `Gold_Storage/Home_Village`, `Elixir_Storage/Home_Village`, `Barracks`, `Army_Camp/Home_Village`, `Laboratory`, `Spell_Factory`, `Clan_Castle`, `Hero_Hall`, `Builder's_Hut` |
| Battle length, stars, how the damage percentage is rounded | `Multiplayer_Battles` |

## Check against the project's reference tables

The project keeps its own reference tables under `reference/stats/` (same wiki,
pinned page revisions, cross-checked against a game-file extract). Every value in
these TOML files that the reference also holds was compared with it on 2026-12-15:
hit points, damage, ranges, attack speeds, radii, sizes, housing, speeds, trap and
spell numbers, laboratory and town hall requirements, and for town halls 1-5 the
count and maximum level of every building, trap, troop and spell and the camp and
spell capacity. They agree, except where this file deliberately differs:

| Value | Here | Reference | Why |
|---|---|---|---|
| Cannon level 2 needs town hall | 2 | 1 | The level table says 1, but the `Town_Hall` page notes that this is only in the game files and normally cannot be done before town hall 2. The reference's second source (game-file extract) also says 2. |
| Barracks levels 2 and 3 need town hall | 2 | 1 | The `Barracks` table marks both rows "1*": in the game files, but impossible before town hall 2. The reference's second source also says 2. |
| Archer and giant at town hall 1 | not available | level 1 | Follows from the barracks rows above. A TH1 attacker has barbarians only. |
| Clan castle level 1 needs town hall | 3 | 2 | The reference itself counts the clan castle from town hall 3 (0 at TH1-2); the level row says 2 with a caveat (the ruin can only be rebuilt early with bought resources). |
| Town hall level N needs town hall | N | N-1 | Same fact, different convention: here `th` is the town hall level a building level exists at. |

Names follow the reference (`lightning_spell`, `air_defense`, `spring_trap`, ...).

Two ranges are uncertain in the reference (wiki versus game-file extract, half a
tile apart): wall breaker 1 versus 0.5 and balloon 0.5 versus 0. The wiki values
are used here.

## Things that differ from older descriptions of the game

These are easy to get wrong from memory or from old guides.

- **Speed.** The game files store speed with 100 units = 1 tile per second; the number
  shown in the game is that divided by 12.5 and rounded (so about 8 shown units = 1
  tile/s). The wiki calls this interpretation "believed". The sim uses the game-file
  value: barbarian 220, archer 300, giant 150, goblin 400, wall breaker 300,
  balloon 130, wizard 200.
- **Barbarian speed** went from 16 to 18 in the June 16, 2025 update.
- **Lightning spell** (reworked June 22, 2020): one bolt, 2 tile radius, 1 housing
  space, 0.1 s stun that makes a defense retarget. It does no damage to resource
  storages (since July 2015), the town hall (June 2020) or the clan castle (December 2020).
  Dropped on the middle of a tile it reaches a 5x5 block of tiles minus the corners,
  which is what "footprint within 2 tiles of the point" gives.
- **Spring trap** (reworked October 6, 2025): it ejects *one* troop, the one with
  the most housing space in its trigger radius, if that fits the spring capacity
  (10 at level 1). It no longer throws several small troops adding up to the
  capacity. A troop too big for it is thrown up and takes the trap's damage (0 at
  level 1) instead.
- **Hero Hall** is unlocked at town hall 4 since the May 26, 2026 update, so TH4 and
  TH5 bases have one more 4x4 building. The town hall page's "maximum number of
  buildings" (29 at TH4, 36 at TH5) had not been updated for it; the per-building
  table on the same page lists it, and that is what `town_halls.toml` follows
  (30 and 37 buildings).
- **Barracks** is a single building since October 10, 2022. **Army camps** are 4x4.
- **Unused spells**: a battle does not end automatically while the attacker still
  holds a lightning spell.
- **Damage percentage** is rounded up to a whole percent; the first star needs that
  number to reach 50.
- **Goblins** treat the town hall and the clan castle as resource buildings (target
  them, double damage).
- **Red zone**: every building and wall adds a one-tile border where troops cannot
  be dropped; traps add none. Spells can be dropped anywhere.
- **Diagonal walls**: troops walk between two walls that only touch at a corner.

## Notes on single values

- Cannon level 2 and barracks levels 2-3 are put at town hall 2, and the clan
  castle at town hall 3; see the table above.
- Bomb: the stat table gives a trigger radius of 1.5 tiles, the page text says
  "within 1 tile". The table value is used. The 1.5 s fuse is from the page
  (reduced from 2 s in October 2018).
- All five builder's huts are placed at every town hall level, as the town hall
  page counts them. Real low-level villages often have fewer.
- Levels in the data go one town hall past TH5 (buildings up to TH6, troops and
  spells up to laboratory level 4) so over-levelled tests are possible; the
  per-town-hall caps are computed from the `th` and `lab` fields.

## UNVERIFIED numbers

| Value | Where | Why |
|---|---|---|
| Spring trap `delay = 0.6` s | `buildings.toml` | The wiki only says there is "a short activation delay", that speed-32 troops cross the trap unharmed and speed-24 troops sometimes do. 0.6 s with a 1 tile radius reproduces both. |
| Air bomb `speed = 3.0` tiles/s | `buildings.toml` | Not on the wiki. Known only to be slower than a speed-32 troop (4 tiles/s). |
| Air bomb `delay = 0.0` s | `buildings.toml` | The time it takes to rise is not given. |
| Wall breaker `blast_radius = 0.8`, `death_radius = 1.5` | `mechanics.toml` | The wiki's 2 tiles does not match the game data; the sim uses the radii `reference/mechanics.md` recommends (PATH-8) in place of the two values in `troops.toml`. |
| Projectile speeds, first-hit delays, core sizes | `mechanics.toml` | Not in the reference stat tables. Each has its rule ID and confidence next to it. |

## Rules the sim follows, simplifies or assumes

These are behaviors, not numbers. The rules themselves are written down, with
their sources and how sure each one is, in `reference/mechanics.md`; the rule
IDs below (TGT-4, PATH-2, ...) are from there. Every constant a rule needs is
in `mechanics.toml`, next to its rule ID and confidence, so a recorded attack
that disagrees can be matched by changing a number.

Followed:

- **Target choice** (TGT-3, TGT-4): the 3 nearest candidates by straight line,
  then the one with the cheapest walk, where a walk costs its length plus 7 tiles
  per wall piece on it. A candidate already in range wins outright. Favorite
  targets narrow the candidates first.
- **Wall cost** (PATH-2, PATH-3): going through a wall piece costs 10 tiles plus
  up to 30 by its health, plus a small random amount fixed per piece; a piece a
  troop has chosen is cheaper for the next 4 s; wall breakers pay half.
- **Looking again** (PATH-5, TGT-7, U-9): when a wall piece falls the troops
  working on walls look again; a troop out of range of its target for 6 s gives it
  up; after a target dies a troop pauses 0.2 to 1.0 s before the next search.
  Units look for targets at most every 0.5 s.
- **Shots travel** (DEF-4, DEF-5, U-11): cannon, archer tower and air defense
  shots follow their target and are wasted if it dies first; mortar and wizard
  tower shots land where the target stood when they were fired, so they can miss,
  and only hurt the layer (ground or air) of that target.
- **Wind-up** (U-8, DEF-3): the first hit comes one attack period (at most 1.5 s)
  after the target is in range, the balloon's after 0.75 s.
- **Wall breakers** (PATH-7, PATH-8): go for the wall on the way to the nearest
  building walls are in the way of, among the 50 nearest within 25 tiles; more
  than 30 of them at once fall back to the nearest wall piece that has two
  neighbors. The blast is centered on the wall piece.
- **Building cores** (U-6, U-7): only the footprint less half a tile on every
  side is solid (the army camp: a full tile; walls: the whole tile). Ground troops
  measure range and "nearest" to the core, air troops center to center.
- **Straight lines** (PATH-1): a troop with nothing in the way walks straight.
- **Deploy area** (MAP-2, MAP-9): the 44x44 map plus a ring 3 tiles wide; a troop
  appears exactly where it is dropped. The 44x44 size is not on the wiki pages
  read; the reference tables take it from a 2015 news report on the update that
  grew the village from 40x40.

Simplified or assumed:

- **Projectile speeds** are estimates (`mechanics.toml`); the reference tables do
  not carry them. Troops' own ranged attacks land instantly.
- **Range half tile** (DEF-1, U-7): the 2017 logic adds half a tile to the reach of
  a defense and of an air troop. Not confirmed for the current game, so both are
  switches in `mechanics.toml`, off.
- **Where a troop stands** (TGT-6): it stops as soon as it is in range on its way
  to the nearest point of the target; attack positions spread around a building
  are not modeled, so troops can stand on the same spot.
- **Paths** are searched on a half-tile grid and walked cell to cell until the
  straight line is clear. A path search uses the wall costs of the moment it
  started; a piece is costed again when it has lost a quarter of its health.
- **No knockback** from mortar shells or bombs.
- **Spring trap** that springs after everyone has run past stays armed.
- **Air bomb** chases the troop that triggered it, or flies to where that troop died.
- **Lightning** lands the moment it is cast.
- **Splash from troops** is centered on the point of the target's footprint nearest
  the attacker and reaches buildings by their footprint.
- **Deployment rate** (MAP-11): the environment drops one unit per 0.1 s tick. The
  game has no limit in its logic; the rate of a held finger was not found.
- **Where the environment taps**: its deploy action names a 2x2-tile cell, which
  the game does not have. It taps the center of a tile in the cell, give or take
  0.2 tiles (`env_tap_scatter`). The ring around the map is only offered to the
  agent with `ClashAttackEnv(deploy_ring=True)`.
- **Not modeled**: clan castle defenders, heroes (since May 2026 the Barbarian King
  is available from town hall 4, both attacking and defending; the hero hall is in
  the data and on the bases as a plain building, the hero is not), healing, the
  30 s scouting timer, loot.
