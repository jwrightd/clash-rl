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
| Wall breaker `death_radius = 2.0` | `troops.toml` | The wiki gives the damage when a wall breaker is killed but not its radius; assumed equal to the normal blast radius. |

## Rules the sim simplifies or assumes

These are behaviors, not numbers. Each is the simplest version consistent with the
wiki text.

- **Shots land instantly.** Real projectiles travel (a mortar shell takes over a
  second at long range, so fast troops can outrun it). No travel speeds were found.
- **No knockback** from mortar shells or bombs.
- **Range** of a troop is measured to the edge of the target's footprint; range of
  a defense from its center to the troop. "Nearest target" is straight-line
  distance. None of these is stated on the wiki.
- **Wall breakers** lock onto the nearest building that walls are in the way of,
  meaning the cheapest walk to it (by the same path costs every ground troop uses)
  breaks a wall, and blow up on the first wall on that walk. When a wall goes down
  they check again. With no such building they hit the nearest building. The real
  rule (walls of at least three connected segments that fully or partially enclose
  a building) is more detailed.
- **Spring trap** that springs after everyone has run past stays armed.
- **Air bomb** chases the troop that triggered it, or flies to where that troop died.
- **Lightning** lands the moment it is cast, at the center of the chosen tile.
- **Splash from troops** is centered on the point of the target's footprint nearest
  the attacker.
- **Pathing**: buildings block movement over their whole footprint; the cost of
  breaking a wall versus walking around (`WALL_PENALTY`) is a guess.
- **Deploy area**: troops can only be dropped on the 44x44 village grid. The real
  map has an outer ring of grass around it where troops can also be dropped; its
  width was not found anywhere. The 44x44 size is not on the wiki pages read; the
  reference tables take it from a 2015 news report on the update that grew the
  village from 40x40.
- **First hit**: a troop or defense hits the moment its target is in range, then
  once per attack period. The wiki confirms this only for the balloon.
- **Not modeled**: clan castle defenders, heroes (since May 2026 the Barbarian King
  is available from town hall 4, both attacking and defending; the hero hall is in
  the data and on the bases as a plain building, the hero is not), healing, the
  30 s scouting timer, loot.
