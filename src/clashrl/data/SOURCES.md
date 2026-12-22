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
| Barbarian King and his default equipment: hit points, damage, recovery, the reduced numbers at town halls 4 and 5, ability numbers | taken from the project's reference table `reference/stats/heroes.json` (wiki pages `Barbarian_King`, `Barbarian_Puppet`, `Rage_Vial`, `Hero_Hall`) |
| Level of the barbarians the king's ability summons (the level the attacker has researched) | `Barbarian_Puppet`, page text, accessed 2026-12-16. Not in the reference tables and not cross-checked: UNVERIFIED |
| Clan castle trigger radius and troop capacity per level; which troops can hit air | `reference/stats/buildings.json`, `reference/stats/troops.json` |
| Town hall 6: air sweeper (hit points, push per level, range, period, turn to either side, gust arc), giant bomb (damage and radius per level, trigger radius, size), healer (hit points, healing per second for troops and heroes, range, period, radius, stacking table), healing spell (healing per pulse, pulses, interval, radius), level 6 town hall and the higher levels of everything else, counts and level caps | taken from the project's reference tables `reference/stats/defenses.json`, `traps.json`, `troops.json`, `spells.json`, `buildings.json`, `town_halls.json` (wiki pages `Air_Sweeper`, `Giant_Bomb`, `Healer`, `Healing_Spell`, `Town_Hall` and the building pages above, as pinned there), accessed 2026-12-16 |
| Giant bomb fuse, hero share of a healing spell, healer rules | `reference/mechanics.md` TRAP-3, SPELL-2, AIR-4 to AIR-7 (game data) |
| Town hall 7: hidden tesla (hit points, damage, range, period, trigger radius), seeking air mine (damage, trigger radius, size), dark elixir drill, dark elixir storage, dark barracks, dragon, minion, hog rider, rage spell (damage percent, speed increase, pulses, interval, radius, time a boost lasts), king levels 2 to 10 with his recovery times, level 2 spring trap (capacity 12, damage 250), level 7 town hall and the higher levels of everything else, counts and level caps | taken from the project's reference tables `reference/stats/defenses.json`, `traps.json`, `troops.json`, `spells.json`, `buildings.json`, `heroes.json`, `town_halls.json` (wiki pages `Hidden_Tesla`, `Seeking_Air_Mine`, `Dragon`, `Minion`, `Hog_Rider`, `Rage_Spell`, `Dark_Elixir_Drill`, `Dark_Elixir_Storage`, `Dark_Barracks`, `Barbarian_King`, `Town_Hall` and the building pages above, as pinned there), accessed 2026-12-17 |
| Hidden tesla rules, seeking air mine rules, who ignores walls, rage and its stacking, defending heroes | `reference/mechanics.md` DEF-12, DEF-13, TRAP-5, TRAP-6, PATH-10, SPELL-3, SPELL-11, HERO-3 (game data) |
| Town hall 8: bomb tower (hit points, damage, range, period, splash, death damage, its radius and delay), skeleton trap (skeletons per level, their level, trigger radius, the skeletons' numbers in both modes), dark spell factory, squad barracks, blacksmith, P.E.K.K.A, valkyrie, golem and golemite (death damage, radius, golemites per level), poison spell (max damage per second, slowing, radius, duration, lingering), earthquake spell (percent and radius per level), Archer Queen levels 1 to 10, king levels 11 to 20, archer puppet and invisibility vial, equipment levels 2 to 9 with the blacksmith level they need, level 8 town hall and the higher levels of everything else, counts and level caps | taken from the project's reference tables `reference/stats/*.json` (wiki pages `Bomb_Tower/Home_Village`, `Skeleton_Trap`, `P.E.K.K.A`, `Valkyrie`, `Golem`, `Poison_Spell`, `Earthquake_Spell`, `Archer_Queen`, `Archer_Puppet`, `Invisibility_Vial`, `Hero_Hall`, `Town_Hall`, as pinned there), accessed 2026-12-17 |
| Town hall 8 rules: bomb tower blast, skeleton trap fuse, death effects, poison, earthquake, queen | `reference/mechanics.md` DEF-4, DEF-14, TRAP-3, MISC-2, SPELL-7, SPELL-8, HERO-1, HERO-2; wiki page text read on 2026-12-17: `Poison_Spell` (revision 626766), `Earthquake_Spell` (626760), `Bomb_Tower/Home_Village` (626587), `Skeleton_Trap` (626915), `Golem` (627111), `Valkyrie` (626712), `P.E.K.K.A` (627020), `Archer_Queen` (626966), `Invisibility_Vial` (626503), `Archer_Puppet` (621670), `Hero_Hall` (626892) |

## Check against the project's reference tables

The project keeps its own reference tables under `reference/stats/` (same wiki,
pinned page revisions, cross-checked against a game-file extract). Every value in
these TOML files that the reference also holds was compared with it on 2026-12-15:
hit points, damage, ranges, attack speeds, radii, sizes, housing, speeds, trap and
spell numbers, laboratory and town hall requirements, and for town halls 1-5 the
count and maximum level of every building, trap, troop and spell and the camp and
spell capacity. Since 2026-12-16 `scripts/check_reference.py` makes the same
comparison by itself, town hall 6 included: trap numbers, the hero and his
equipment, healing numbers, the level each thing needs, and per town hall the
counts, level caps and capacities; since 2026-12-17 town hall 8 too (1868
values: death blasts, skeleton trap modes, golemites, dark spells, the queen and
equipment levels 1 to 9). They agree, except where this file
deliberately differs:

| Value | Here | Reference | Why |
|---|---|---|---|
| Cannon level 2 needs town hall | 2 | 1 | The level table says 1, but the `Town_Hall` page notes that this is only in the game files and normally cannot be done before town hall 2. The reference's second source (game-file extract) also says 2. |
| Barracks levels 2 and 3 need town hall | 2 | 1 | The `Barracks` table marks both rows "1*": in the game files, but impossible before town hall 2. The reference's second source also says 2. |
| Archer and giant at town hall 1 | not available | level 1 | Follows from the barracks rows above. A TH1 attacker has barbarians only. |
| Clan castle level 1 needs town hall | 3 | 2 | The reference itself counts the clan castle from town hall 3 (0 at TH1-2); the level row says 2 with a caveat (the ruin can only be rebuilt early with bought resources). |
| Town hall level N needs town hall | N | N-1 | Same fact, different convention: here `th` is the town hall level a building level exists at. |

These differences were looked at again on 2026-12-16 and kept. The reference
itself lists the first four as unresolved (`reference/SOURCES.md`: the wiki says
one town hall earlier than the game-file extract, "treat as uncertain until checked
in game"), and its town hall table carries a note that cannon level 2 at town hall 1
is normally not reachable. The sim keeps the later town hall, which is the
game-file extract's value: a real base can then never be "too good" for its town
hall in the sim, only the other way round, and that only at town halls 1 and 2.
`scripts/check_reference.py` lists the four as known differences. The last row is
a naming convention, not a difference in the game.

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
| Wall breaker `blast_radius = 0.8` | `mechanics.toml` | PATH-8 is marked unsure: game data 0.8, wikis 2. The spec says to use the data value until a recorded attack settles it. |
| Level of the summoned barbarians | `world.py` | From the wiki page text only (see the table of pages). |
| A hero's unused ability goes off when he falls (`[heroes] auto_ability`) | `mechanics.toml` | Not in the reference; from memory of the game. A switch, on. |
| Projectile speeds, first-hit delays, core sizes | `mechanics.toml` | Not in the reference stat tables. Each has its rule ID and confidence next to it. |
| Air sweeper `cone = 90` degrees | `buildings.toml` | Kept flagged after a second look (2026-12-17). DEF-11 is marked unsure and the sources disagree: the reference stat table says 45 degrees to either side (used here), the game data 105 in all. The wiki page `Air_Sweeper` (revision 626043) contradicts itself: "can rotate up to 45 degrees in either direction" and "a 90-degree arc" in two places, "a 120-degree sector" in a third. Two statements of the three for 90. Open question 16 of the spec. |
| Air sweeper `gust_arc = 10` degrees | `buildings.toml` | Kept flagged. The reference stat table's "about 10" from the wiki; the same wiki page also says the blast "cover[s] a 30-degree angle" and, in its trivia, "an angle of 60 degrees, a maximum width of 5 tiles, and length 14" (5 tiles wide at 14 tiles is about 20 degrees). Not in the game-data rule. |
| Healer `[healer] area = 3.0` | `mechanics.toml` | Not a number from the game: AIR-5 says she scores areas of the map and does not give their size. |
| Seeking air mine `speed = 2.5` | `buildings.toml` | The reference gives no speed for it ("then flies"); the air bomb's speed (TRAP-3) is used. |
| Dragon `range = 3.0` | `troops.toml` | The reference stat table (wiki) says 3, AIR-3 (game data) 2.5 "(3.0 in 2017)". The stat table is used; the wiki page `Dragon` (revision 626977) still says 3 tiles. |
| Defending king `search_radius = 9` | `troops.toml` | The reference hero table gives the king 9 tiles; HERO-3 (game data) says 10 for defending heroes in general. The hero table is used; the wiki page `Barbarian_King` (revision 627123) says "Search Radius 9 tiles". |
| A spring trap that springs on nobody stays armed | `world.py` | No source says whether it is spent. |
| Poison `ramp_seconds = 4` and `hero_percent = 50` | `spells.toml` | `Poison_Spell` (revision 626766) says only that the damage "slowly ramps up the longer a unit stays poisoned" and that it "deals much less damage against Heroes"; no formula or number in the reference or the spec. A straight ramp to the most damage in 4 s and half for heroes are guesses. |
| Poison slowing read as "speed x (1 - 26 %)" and "time between hits / (1 - 35 %)" | `world.py` | The reference gives "speed decrease 26 %" and "attack rate decrease 35 %" without saying of what. |
| Trap skeletons look for attackers within 9 tiles of themselves (`[clan_castle] search_radius`) | `world.py` | `Skeleton_Trap` (revision 626915) says they "attack nearby troops" of their mode; no radius anywhere. The clan castle troops' radius is used. |
| Golemites appear half a tile from where the golem fell, evenly around it | `world.py` | No source gives where they appear. |
| Invisibility bonus added after rage | `world.py` | `Invisibility_Vial` gives "damage per shot increase"; whether a rage multiplies it is not said. Here it is added to the enraged hit. |

No longer flagged (settled from `reference/mechanics.md` on 2026-12-16, and from the wiki text on 2026-12-17):

| Value | Now | Rule |
|---|---|---|
| Air bomb time to rise | 0.29 s (was 0.0) | TRAP-3 [likely], game data |
| Air bomb speed | 2.5 tiles/s (was 3.0) | TRAP-3 [likely], game data |
| Wall breaker death radius | 1.5 tiles | PATH-8 [likely], game data `DieDamageRadius` |
| Bomb fuse | 1.5 s (wiki page); the game data's 1.46 s is the same 15 ticks | TRAP-3 |
| Spring trap `delay` | 0.6 s, kept | Bounded by documented behavior. `Spring_Trap/Home_Village` (revision 626914): trigger radius 1 tile; "Units with a movement speed of 32 or above, such as the Goblin, can move across it unaffected unless they stop on top of the trap. Units that are slightly slower, such as an Archer, can also avoid the trap by simply passing over a corner". A speed-32 troop (4 tiles/s) is inside a 1-tile circle for 0.5 s on a straight run through the center and a speed-24 troop for 0.67 s, so the time from trigger to throw is between 0.5 and 0.67 s. The 0.21 s of TRAP-3 is the trap's animation frame (`ActionFrame`), not the whole delay: with it nothing in the game could cross. `reference/behavior_facts.toml` checks all four cases. |
| Healer `range` | 5 tiles, kept | The reference stat table and the wiki page `Healer` (revision 627133: "Range 5 tiles") against AIR-4's 4.5. Her heal radius of 1.5 tiles is on the same page ("Heal Splash; 1.5 Tiles", reduced from 2 on June 18, 2019). |
| Hidden teslas at 51 % destruction (`[hidden] reveal_at_destruction`) | 51, on (was off) | DEF-13. `Hidden_Tesla/Home_Village` (revision 626599) says in four places that a tesla appears "when 51% of the base is destroyed"; the game data constant is 50 ("more than 50"). |
| `[hidden] reveal_when_alone` | off (was on) | The same page: "If all revealed buildings are destroyed before reaching 51% (which is possible in certain Attack Challenges), any unrevealed Hidden Teslas will not reveal themselves, and all attacking units will remain in place if there are no other targets remaining." |
| Hidden tesla red zone | none (it used to make one) | MAP-6 and the same page: "Hidden Teslas do not expand your no-spawn zone, meaning that troops can be placed directly on top of a Hidden Tesla"; one being upgraded "still keeps the demerit of being unable to cause a no-spawn zone". |
| Troops look again when a tesla pops up (`[hidden] reveal_retargets`) | on (new) | The same page: "The Hidden Tesla forces to retarget all units if revealed". |
| Rage damage | 130 means 2.3 times the damage (was 1.3 times) | `Rage_Spell/Home_Village` (revision 626432): "After multiple independent tests, it has been confirmed that the increase is indeed additive, meaning that troops under the influence of a level 1 Rage Spell do 130% more damage", with the formula D x (100% + 130%). SPELL-3 called x1.3 "the usual reading; not verified". One source: [likely]. |
| Rage on heroes | half of both boosts (new) | The same page: "The Rage Spell has a reduced effect on Heroes, only granting 50% of its damage and speed boosts to them." The half speed for troops with a favorite target (SPELL-11) is on the same page too. |
| Rage on a healer | her healing is multiplied like damage (was not boosted) | The same page and `Healer`: "Rage Spells will increase the Healer's healing, just like how it increases any other troop's damage." |
| Air sweeper blast and the blind spot | the blast also pushes a troop nearer than 1 tile (it used to skip it) | `Air_Sweeper` (revision 626043): a balloon right above the sweeper is not pushed, but "if another air troop is in range of the Air Sweeper, then the air burst can still hit troops in the blind spot". The blind spot still decides what it can aim at. Found by `reference/behavior_facts.toml`. |
| Hog rider and buildings | he walks round buildings (he used to walk straight through) | PATH-10 lists him as ignoring walls only; `Hog_Rider` (revision 627011): "the ability to jump over enemy Walls". Buildings are in his way like in anyone's. |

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
- **Barbarian King** (HERO-1, HERO-2): deployed once like a troop, no camp space,
  25 housing space for traps (a spring trap cannot throw him; one that does
  damage hurts him half), no pause after a kill (U-9). His numbers are the level 1
  hero plus his two level 1 pieces of equipment, with the reduced rows at town
  halls 4 and 5; the attacker's town hall is `World(attacker_th=...)`, by default
  the town hall of the base. The ability (once per attack, `World.use_ability`, or
  dropping him a second time) gives back hit points, enrages him for 10 s and
  summons 8 barbarians enraged for 20 s. He does not defend below town hall 7
  (the reference says so), so a hero hall is a plain building here.
- **Clan castle troops** (CC-1 to CC-4, TGT-5, TGT-8): a layout can list the
  troops in a clan castle (`Placement.troops`; none by default). They come out
  one at a time when an attacker they can hit is within 12 tiles of the castle's
  center, chase attackers inside that radius and within 9 tiles of themselves,
  cross walls, and walk back when nobody is in reach. Attacking troops with no
  favourite target take a defender that is nearer than the nearest building, and
  turn on one within 7 tiles when a defender hits a troop within 7 tiles of them.
  Troops with a favourite target never react. Lightning hurts defenders.
- **Giant bomb** (TRAP-3): a 2x2 trap set off by a ground troop within 2 tiles of
  its center; 1.54 s later (the 16th tick) it hurts every ground troop within
  3 tiles (3.5 at level 2). Air troops neither set it off nor get hurt (TRAP-7).
- **Air sweeper** (DEF-11): no damage, air troops only, 1 to 15 tiles. It points
  one of eight ways (`Placement.facing`) and only turns 45 degrees to either
  side. It picks the nearest air troop it can turn to, and after the usual
  wind-up blows every 5 s: every air troop within the 10 degree gust around the
  target, the ones inside its 1 tile blind spot included, is thrown `push`
  tiles (1.6, 2.0) straight away from the sweeper. A
  troop blown out of range of its target flies back and winds up again. It is a
  defense for everything else (giants and balloons go for it, it counts in
  `defenses_alive`).
- **Healer** (AIR-4 to AIR-7, TRAP-6): flies, does no damage, has no target among
  the buildings. Every 0.5 s she scores the map by the housing space of the
  damaged ground troops and goes to the troop nearest the middle of the best
  area; she leaves the troop she is on only for an area with 1.5 times as much.
  Within range she pulses every 0.7 s: 36 hit points per second (19 to a hero)
  to every ground troop of the attacker within 1.5 tiles of her troop, never
  above full health, never air troops or healers. Several healers on one troop
  give 100, 100, 90, 90, 70, 40, 10, 0 percent in the order they started on it.
  Defenses that hit air shoot her, air traps go off under her.
- **Healing spell** (SPELL-2, SPELL-11, SPELL-12): 41 pulses 0.3 s apart (12 s),
  each giving every troop of the attacker inside 5 tiles, ground or air, its
  hit points per pulse (15, 20, 25), a hero 55 percent of that. Troops that
  walk in later get the pulses that are left; two spells add up.
- **End of the battle** (MAP-13, AIR-7): it ends when no live troop that deals
  damage is on the map and nothing is left to deploy but spells that do no
  damage. A healer on the map and a running healing spell do not keep it going.
- **Hidden tesla** (DEF-12, DEF-13, MAP-6): until it shows itself nothing can go
  for it or hurt it (troops, splash, lightning), it does not shoot, and it is
  not among the defenses; it counts in the destruction percentage all the
  same. It makes no red zone, hidden or not: where the buildings around leave
  room a troop can be dropped on top of it. Twice a second (every 5th tick) it
  looks for a live attacking unit, ground or air, within 6 tiles of its center
  and shows itself for good; every tesla also shows itself when the destruction
  the game displays reaches 51 %. Then: ground and air, range 7, a hit every
  0.6 s, no projectile. When one pops up every troop looks for a target again
  (wall breakers and healers excepted). Teslas that are still hidden when
  everything else is destroyed below 51 % stay hidden and the troops stand
  still until the time runs out.
- **Seeking air mine** (TRAP-5, TRAP-6): set off by an air unit of 5 housing
  space or more within 4 tiles (not a minion; a healer does), rises 0.29 s,
  flies at its unit and does 1500 to that unit only.
- **Spring trap level 2** (TRAP-4): throws out 12 housing space; a unit too big
  to throw takes its 250 damage (a hero half).
- **Dragon** (AIR-3): flies, no favorite target, hits ground and air, a breath
  every 1.25 s with 0.3 tiles of splash. **Minion**: flies, 2 housing space,
  range 2.75, hits ground and air.
- **Hog rider** (PATH-10): a ground troop that goes for defenses and ignores
  walls: his path search sees walls as open ground, and he picks among the 3
  nearest defenses by that walk like any ground troop (TGT-4). Buildings are
  in his way. Ground traps work on him.
- **Rage spell** (SPELL-3, SPELL-11): 60 pulses 0.3 s apart (17.7 s). Each pulse
  gives every troop of the attacker within 5 tiles its damage increase (+130 %
  to +160 %, so 2.3 to 2.6 times the damage) and speed (+20 to +26 on the
  game's scale, half of that for troops with a favorite target) for 1 s, so the
  boost outlasts the circle by up to a second. A hero gets half of both. An
  enraged healer heals that many times more. Boosts do not add up: the stronger
  one stays (the king's own rage beats the spell) and the other takes over if
  it is still running.
- **Defending king** (HERO-3, TGT-8): from town hall 7 the base's king stands at
  the middle of his hero hall and goes for ground troops that come within his
  search radius of it, over walls; he walks back when nobody is left. He has no
  ability when defending. Attackers react to him by the same alert rule as to
  clan castle troops. `Placement.troops` on the hero hall sets who defends:
  left out = every hero the town hall has, at his highest level there; `[]` =
  nobody (a hero being upgraded); `[["barbarian_king", 5]]` = that level.

Simplified or assumed:

- **Town hall 6, simplest readings** where the spec is silent:
  - *Air sweeper*: the push happens at once, on the tick it fires (no time for
    the gust to travel or for the troop to slide); it turns to a target at
    once (`AimRotateStep` is not modeled); a pushed troop is not stopped by
    anything and stays inside the deploy ring; clan castle troops in the air
    are not pushed. A layout without a facing gets a sweeper pointing away from
    the middle of the base (the mean of its buildings' centers), to the nearest
    of the eight directions: the generated bases and the fixtures rely on that.
  - *Healer*: an area is a 3-tile square of a fixed grid (`[healer] area`); the
    distance penalty of AIR-5 has no number, so distance only breaks ties
    between equal areas. Her first pulse comes one period (0.7 s) after she is
    in range, like any first hit (U-8). With nobody hurt she stays with her
    troop, or flies to the nearest ground troop if she has none; with no ground
    troop on the map she hovers. A healer's place in the stacking order is
    kept while she pulses on that troop and is given up after two missed
    pulses. She does not avoid air defenses.
  - *Healing spell*: the first pulse lands the moment it is cast, like
    lightning; 0.3 s is exactly 3 ticks.
  - *Battle end*: a healer still in the hand counts as "a troop left to
    deploy" (MAP-13 names troops without exception there and only excludes
    healers on the field).
  - *Random bases* (`basegen`): a 2x2 trap is placed like the others; when the
    random tries find no room on a crowded town hall 6 map the generator takes
    any free spot instead of giving up.
- **Projectile speeds** of defenses are the game-data values of DEF-4
  (`mechanics.toml`); the reference stat tables do not carry them.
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
- **Spring trap** that springs after everyone has run past stays armed (no
  source either way).
- **Wall costs after a wall falls**: until 2026-12-17 only the ordinary troops'
  cost list was cleared where a wall piece was destroyed, so a wall breaker's
  path search still paid for the hole. Fixed; attacks with wall breakers come
  out differently.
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
- **Clan castle troops, simplest readings** where the spec is silent: one comes
  out every 0.32 s, which is every fourth 0.1 s tick; defenders walk in straight
  lines over walls and buildings; troops still inside a castle that is destroyed
  are lost; a ground attacker only takes on a defender it can already reach or
  walk straight to (it does not path around walls to a unit that is coming for
  it anyway); the 1 s length of an alert is not modeled (the alerted troop picks
  its unit at once); wall breakers and healers cannot be put in a castle; a
  defending balloon does no crash damage. Defenders do not set off traps and
  defenses ignore them.
- **Hero ability, simplest readings**: the summoned barbarians appear on a circle
  1 tile around the king (`[heroes] summon_radius`); of two boosts on one unit the
  stronger stays and the weaker does not take over afterwards.
- **Attack positions** (TGT-6): still not modeled, after a second look on
  2026-12-17. What the rule fixes is already what happens here: a troop stops
  just inside its range of the core and troops dropped on one spot stand on one
  point at their first target. The part that is missing, the random offset
  that spreads a group around its second and later targets, has no size in the
  spec ("a small random offset"), comes only from the 2017 reconstruction (open
  question 18), and the wiki pages read say nothing about it. Any number would
  be made up, and it would change every attack. The environment's tap scatter
  (0.2 tiles) stands in for it.
- **Troops' own ranged shots** land instantly. Looked at again on 2026-12-17:
  `reference/stats/troops.json` has no projectile speed for any troop, the
  spec's DEF-4 table covers defenses only, and the wiki pages of the Archer,
  Wizard, Minion and Dragon give none. Nothing to implement it from.
- **Not modeled**: the 30 s scouting timer, loot.
- **Town hall 7, simplest readings** where the spec is silent:
  - *Hidden tesla*: it is solid while hidden (troops walk around it; one
    dropped on top of it walks straight off); the observation leaves it out of
    every layer until it shows itself. The look happens on ticks 0, 5, 10, ...
    of the battle clock for all teslas at once. A troop that looks again
    because a tesla popped up starts its wind-up over, also on the target it
    had.
  - *Seeking air mine*: it flies at the speed of the air bomb; if its unit dies
    on the way it is wasted. Defending clan castle troops do not set it off.
  - *Hog rider*: jumping a wall takes him no extra time.
  - *Rage*: a healing spell is not boosted; the first pulse lands the moment
    the spell is cast; summoned barbarians are boosted like any troop;
    defenders are not.
  - *Defending king*: he does not patrol (HERO-3 says within 3 tiles), stands
    still until someone comes near, has the hit points and damage of his
    level without any equipment (since 2026-12-17: `Archer_Queen`, revision
    626966, "does not use any Hero Equipment when defending", and the
    reference hero table: abilities "attack only; none when defending"; it
    used to add his equipment's bonus), and lightning hurts him. He never fights air troops (he cannot hit them).
    A layout made for a town hall below 7 has no defending king; a town hall 7
    layout without a hero hall has none either.
  - *Random bases and fixtures*: teslas are placed like other defenses, the
    seeking air mine like other traps.

## Town hall 8

Rules followed:

- **Bomb tower** (DEF-4, DEF-14): a splash defense for ground units only,
  range 6, a bomb every 1.1 s with a 1.5-tile blast, flying at 8 tiles per
  second to where the target stood (not homing). When it is destroyed it
  blows up one second later (`death_delay`) and hurts every attacking ground
  unit within 2.75 tiles of its center by its level's `death_damage`. Air
  units are not touched (`Bomb_Tower/Home_Village`, revision 626587).
- **Skeleton trap** (TRAP-3): set off by an attacking unit of its mode within 5
  tiles: ground (the default) or air (`Placement.mode = "air"`, `"mode"` in a
  layout file). The first skeleton comes out 2.14 s later (1.54 s + 0.6 s),
  then one every 0.15 s, on the next tick each time: 2 at level 1, 3 at level 2.
  Skeletons are defending units with no home: 30 hit points, 25 damage per
  second, a hit every 0.7 s, range 0.4; on the ground 3 tiles per second and
  only ground units as targets, in air mode they float, move 2.2 tiles per
  second and fight air units only (the reference's two modes). The trap's
  skeletons are `trap_skeleton` in `troops.toml`; the witch's skeletons are
  another unit (they hit once a second). Troops with a favorite target ignore
  them, the others take them on by the usual rules (TGT-5, TGT-8).
- **P.E.K.K.A**: a heavy ground troop with no favorite target; 25 housing
  space, so no spring trap of town hall 8 can throw her: she takes its damage.
- **Valkyrie**: her swing hits every building and wall piece whose footprint
  is within 1 tile of her (and, against units, every enemy unit of her layer
  within 1 tile of her), her target always included (`splash_around`;
  `Valkyrie`, revision 626712: she spins "attack multiple targets around them
  at once").
- **Golem, golemite** (MISC-2): a golem goes for defenses. When it dies it
  blows up (its level's death damage to buildings and walls within 1.5 tiles,
  and to enemy ground units there) and breaks into 2 golemites of its level
  (`splits`; `Golem`, revision 627111), which go for defenses too and blow up
  when they die (1.2 tiles). A golem thrown off by a spring trap does not
  split (none can be: it is too heavy). A defending golem's golemites defend
  like it did.
- **Archer Queen** (HERO-1, HERO-2): from town hall 8 (hero hall level 2). Ranged
  (5 tiles), hits air. Her ability comes from her two default pieces of
  equipment: the invisibility vial makes her invisible for its duration (no
  defense or defending unit picks her as a target; any that had her lets her
  go; shots already on the way, splash and traps still hurt her) and adds its
  damage to each of her hits meanwhile; the archer puppet summons archers of
  the level the attacker has researched, invisible for their own (shorter)
  time (`Invisibility_Vial`, revision 626503; `Archer_Puppet`, revision
  621670). She defends the base from town hall 8 like the king, with her
  search radius of 10, and fights air units too.
- **Equipment levels**: from town hall 8 the blacksmith raises them (level 9 at
  blacksmith 1). A World reads a piece's level from `troop_levels` under the
  piece's name (1 if it is not there); the environment and `scripted_attack`
  give every hero's pieces the highest level of the attacker's town hall.
  Heroes that defend carry no equipment.
- **Poison spell** (SPELL-7): touches defending units only (clan castle troops,
  heroes, skeletons), never buildings. 41 pulses 0.4 s apart (16 s), radius 4.
  See the UNVERIFIED table for how the damage grows; it lingers 6 s after the
  last pulse that reached the unit, which moves 26 % slower and hits 35 % less
  often meanwhile (level 1). Several clouds add up faster but not higher.
- **Earthquake spell** (SPELL-8): 5 pulses 0.4 s apart that together take 14.5 %
  (level 1, 17 % at level 2) of the maximum hit points of every building and
  wall piece within the radius (3.5, 3.8 at level 2), the town hall and the clan
  castle included. Storages (`quake_immune`) and hidden teslas still
  underground are not hurt. The n-th earthquake to reach a building does
  1 / (2n - 1) of the first; on a wall piece 1 / n of it plus 5 (n - 1)^2
  percent of its hit points, so four always break a wall and three never do
  (`Earthquake_Spell`, revision 626760). No damage to units (that comes at
  level 6).
- **Hero slots** (`Hero_Hall`, revision 626892): a hero hall has one hero slot
  up to level 2 and two from level 3 (town hall 9). An attacker brings at
  most that many heroes (`stats.army_problems`), and that many heroes defend,
  one per Hero Banner. At town hall 8 that is one of the king and the queen,
  not both (until 2026-12-17 both defended and `FULL_ARMIES[8]` had both; it
  now has the queen only). A layout's hero hall `troops` names the defenders
  and may not name more than the slots; left out, the first heroes in the
  order king, queen, prince defend (an assumption: the player chooses). Each
  defender stands at a Hero Banner (below) in layout order; one without a
  banner stands at the hero hall.
- **Spell space**: the dark spell factory adds its capacity to the spell
  factory's (6 + 1 = 7 at town hall 8). Poison and earthquake are unlocked by
  the dark spell factory (levels 1 and 2).
- **End of the battle** (MAP-13): poison and earthquake spells in the hand keep
  the battle going like lightning; an earthquake that is still shaking keeps
  it going too.
- **Squad barracks, blacksmith**: plain buildings in a battle.

Simplified or assumed:

- Defending troops do not run out of a poison cloud (the wiki says idle
  ones do since 2016).
- A valkyrie does not look for a spot between two buildings (the 2017 rework
  of her targeting); she picks targets like any troop with no favorite.
- The archer puppet's archers all appear at once on the summon circle (the
  game brings out 5 a second).
- A hero's unused ability still goes off as she falls, the summoned archers
  outlive her, and her own invisibility does not save her (the same reading as
  for the king).
- Random bases and fixtures set every second skeleton trap to air mode.
- Earthquake boots, giant arrow and the other pieces a hero can switch to are
  not modeled: heroes always carry their two default pieces.
- From town hall 8 the random base generator now and then runs out of room for
  the last big building; it then draws again with the same generator (town
  halls 1 to 7 never do, so their bases are unchanged).

## Town hall 9

Pages read (Fandom API, wikitext, one request a second): `X-Bow/Home_Village`
626604, `Baby_Dragon/Home_Village` 627078, `Witch` 626716, `Lava_Hound` 627062,
`Lava_Pup` 625525, `Jump_Spell/Home_Village` 626421, `Freeze_Spell` 626422,
`Haste_Spell` 626761, `Skeleton_Spell` 626767, `Minion_Prince` 626492,
`Henchmen_Puppet` 621392, `Henchmen_Puppet/Henchmen` 625871, `Dark_Orb` 622302,
`Helper_Hut` 626123, `Archer_Queen` 626966, `Hero_Hall` 626892. Every number
that the reference tables also hold is checked by `scripts/check_reference.py`
(0 mismatches); the henchmen are not in the reference (see below).

Rules followed:

- **X-Bow** (DEF-15): two modes, set like the skeleton trap's
  (`Placement.mode`, `"mode"` in a layout file): `ground` (the default), range
  14, ground units only; `ground_and_air`, range 11.5, both. One bolt per 0.128
  s. That period is not a whole number of 0.1 s ticks, so the part of a tick a
  shot had to wait past its time counts toward the next one: 78 shots in 10 s,
  not 50 (any defense slowed by a dark orb gets the same treatment). A bolt
  flies at 24 tiles per second and follows its target.
- **Baby dragon**: flies, splash 0.3, hits ground and air. When no other
  attacking flyer is within 4.5 tiles (`tantrum_radius`) it throws a tantrum:
  its level's enraged hit (170 at level 2) and a faster swing (0.7 s instead of
  1 s), from the reference's `tantrum` ability.
- **Witch** (summons): every 7 s she raises `summon` skeletons of her level
  around her (4 at level 2) until `summon_max` of them are alive (8); the
  first wave comes as she is deployed. Her skeletons do not set off traps.
- **Lava hound, lava pup** (MISC-2, TGT-2): the hound goes for air defenses
  first, then anything; it does not attack well (12 dps). When it dies it
  hurts buildings within 3.5 tiles by its death damage and breaks into lava
  pups (10 at level 2 on attack, 9 when defending, the reference's two counts),
  which fly and hit anything.
- **Jump spell** (SPELL-4, PATH-9): for its duration the walls inside it cost
  nothing to path through (their path cost drops to 0), so ground troops walk
  over them; a troop already hitting one of those walls looks for its target
  again. When it ends the walls block again and every route is worked out anew.
- **Freeze spell** (SPELL-5): defenses (hidden teslas still underground excepted)
  and defending units inside stop for its time (2.5 s, 3 s at level 2): no
  shots, no moves, their hits wait.
- **Haste spell** (SPELL-9, SPELL-11): like rage, but speed only: +28 speed
  (level 1, +34 at level 2) for troops in its radius of 4, pulses 0.3 s apart
  for 10 s (15 s), each boost lasting 1 s after the last pulse that reached the
  troop. Heroes get half (wiki: "only granting 50%"), troops with a favorite
  target half (SPELL-11). Two hastes do not add up; a haste and a rage do.
- **Skeleton spell** (SPELL-10): 12 skeletons of 30 hit points and 30 armor (60
  in all), one a second over 12 s, on open tiles inside the radius, the
  first at once. They do not set off traps.
- **Minion Prince** (HERO-1, HERO-2): from hero hall 3 (town hall 9); flies,
  range 3.5, hits ground and air. His default pieces: the henchmen puppet
  summons 2 henchmen (their level from the puppet's level) and hides him 1 s;
  the dark orb flies 10 tiles straight toward his target, and every building
  (walls excepted) and defending unit it passes within 5 tiles of takes its
  damage once and is slowed by its percentage for its time (longer gap between
  shots, lower speed). He defends from town hall 9 like the other heroes.
- **Hero slots**: two at town hall 9 (hero hall 3). Unless a layout names
  them, the king and the queen defend.
- **Helper hut**: a plain building (it is in the reference counts; its helpers
  do not fight).

Simplified or assumed:

- X-Bow mode: ground when a layout does not say. Random bases and fixtures set
  every second X-Bow to ground and air. Bolt speed 24 tiles a second and
  homing: UNVERIFIED (the wiki gives none).
- The witch's first wave comes when she is deployed (the wiki's video shows
  one soon after; the exact delay is not given).
- Skeleton spell: the spots are a sunflower spiral from the middle, each moved
  to the nearest open tile; armor is added to hit points (no armor rule
  elsewhere); the reference's radius (2.25 in the rule table, 3.5 in the
  stats) uses the stats value. Its skeletons hit resources like anything else.
- Haste: the 0.3 s pulse and the 1 s linger are taken from rage (the wiki gives
  neither for haste); a haste adds to a rage's speed.
- Freeze: a frozen defense's reload keeps running (it may fire as soon as the
  freeze ends); a frozen defending unit's hit waits for the freeze to end.
- Jump: walls cost 0 inside the spell, where PATH-9 reads "about one tile";
  no 1 s linger after it ends.
- Dark orb: it flies 5 tiles a second for 10 tiles (UNVERIFIED: neither is on
  the wiki page); it does not hit walls. The prince's
  invisibility does not save him, and his unused ability goes off as he falls
  (as for the king and queen).
- Henchmen: hit points 1600 / 1700 / 1750 / 1800 / 1950 / 2100 / 2500 and
  damage 102 / 110 / 118 / 126 / 134 / 142 / 150 per second by level, flying,
  range 1, a hit every 1.1 s, from `Henchmen_Puppet/Henchmen`, read again on
  2026-12-20 (the reference tables do not have them).
- Lava hound death damage: buildings only, radius 3.5 (from the page's
  history section; UNVERIFIED).
- **Hero Banner** (`hero_banner`; wiki `Hero_Banner`, revision 626643, read
  2026-12-17): the post a defending hero stands at and returns to. 2x2, one
  from town hall 7, two from 9, three from 11 (the page's NumberAvailable;
  four from 13). It cannot be targeted, has no hit points and does not count
  toward destruction, but no troop can be deployed on it or within a tile of
  it (the page: the only untargetable building that blocks deploying). Whether
  troops walk through it is not stated: here they do (UNVERIFIED). It is not in
  `reference/stats` (not a building there) and not in `town_halls.toml`: the
  caps are in `layouts.py`, and generated bases have none, so their heroes
  stand at the hero hall as before. Added 2026-12-17 because real TH7+
  screenshots show it.
- **Hero Hall size** is 4x4: wiki `Hero_Hall` (revision 626892) says
  BuildingSize 4x4 and the game-file extract (coc.py static data, 2025-12-01)
  gives width 4. From 2026-12-18 to 2026-12-21 it was 3x3 here, and that was
  a mistake. Three labelled Town Hall 7 screenshots (`th7_farm_284`,
  `th7_defence_250`, `th7_defence_247`) show "the hall" in a gap exactly three
  tiles wide, and that was taken to overrule both sources. The measurement was
  right, the building was not: the labels had two names swapped.
  - The dark structure with skulls or lava, on 3x3, is the **Dark Barracks**.
    It has no room for 4x4 in five labelled pictures (the three above,
    `th9_defence_258` and `th9_war_128`).
  - The red-roofed house with a crown sign, on a 4x4 grass patch, is the
    **Hero Hall**. A 4x4 footprint at its labelled anchor is free in every
    label that has it, except in `th9_war_128` and `th9_war_129`, where one
    wall piece that is not in the picture stands in the way.
  - The same house stands in a Town Hall 6 picture. A Dark Barracks needs town
    hall 7, a Hero Hall only 4, so the house cannot be the Dark Barracks.

  Two independent sources agreed against one reading of the pictures; the name
  on the label should have been doubted before them. The stored bases in
  `bases/` were made valid again at 4x4 (see the README there).
- Baby dragon tantrum: other attacking flyers only count, the defender's do not.

## The air attack, checked (2026-12-17)

The solver picks mass dragons with lightning spells at town halls 7 to 9.
`reference/behavior_facts.toml` now checks the numbers that decide it (23
facts, wiki pages `Dragon` 626977, `Air_Defense/Home_Village` 626597,
`Lightning_Spell/Home_Village` 626764, `Seeking_Air_Mine` 626618, `Air_Bomb`
626946, `Air_Sweeper` 626043, `Baby_Dragon/Home_Village` 627078, `Lava_Hound`
627062): air defense shots to kill a dragon of the same town hall (12, 10, 10),
dragon breaths to kill an air defense, dragon speed, lightning spells per air
defense at each town hall (the wiki's own examples: four level 5 for a level 6;
four level 4 and an earthquake), seeking air mines and air bombs on a dragon,
sweeper push on a dragon, baby dragon tantrum next to a lava hound, the hound's
target and pups. The stat values were already right (`scripts/check_reference.py`).

One rule was wrong and is fixed:

- **Attack periods that are not a whole number of ticks.** A dragon breathes
  every 1.25 s, 12.5 ticks; the sim rounded every wait up to 13 ticks, so a
  dragon hit 4 % too seldom (an air defense fell to its 5th breath at 6.6 s
  instead of 6.25 s). The same held for the Archer Queen (0.75 s: 8 ticks),
  the Minion Prince (0.85 s: 9 ticks) and the baby dragon's tantrum (2/3 s: 7
  ticks). Now the part of a tick a hit waited past its time counts toward the
  next one, as for the X-Bow: hits land on the tick their exact time falls in,
  and the rate comes out right. A poisoned or slowed defending unit keeps the
  old rounding. Every troop whose period is a whole number of ticks hits
  exactly as before.

Left as it was, flagged:

- The air sweeper's gust arc (10 degrees, UNVERIFIED above). The fact
  `air_sweeper_gust_takes_a_group` (informational) records that with the
  page's 30 degrees a gust would push a group of three dragons 1.5 tiles apart
  at 8 tiles, where the sim pushes one. Played out, it hardly matters: a plain
  mass-dragon attack (every dragon on one edge, the lightning spells on the
  nearest air defenses) on the 18 town hall 7 to 9 fixtures from all four
  sides gives the same 3-stars with 30 degrees (TH7 15/24 against 14/24, TH8
  and TH9 0/24 either way) and at most 1.5 points less destruction.
- Dragon range 3 (UNVERIFIED above); a dragon's splash on a building is
  centered on the footprint point nearest to it, so it reaches a wall piece
  touching that side (the wiki says splash hits walls; the fact is
  informational).

## Town hall 10

Pages (Fandom wikitext; dates of the reads in `reference/SOURCES.md`):
`Inferno_Tower/Home_Village` 626612, `Miner` 627132, `Bowler` 627015,
`Clone_Spell` 626423, `Bat_Spell` 626888, `Henchmen_Puppet/Henchmen` 625871.
Every level row added for town hall 10 (buildings and traps up to `th = 10`,
troops and spells up to laboratory 8, heroes to 40 / 40 / 20, equipment to
blacksmith 3) was generated from `reference/stats/*.json` and is checked by
`scripts/check_reference.py` (0 mismatches; the inferno's per-mode damage,
its ramp times and target count, the miner's burrow, the bat's resource
damage and the clone and bat spells' level values are compared too).
`reference/behavior_facts.toml` has 17 town hall 10 facts.

Rules followed:

- **Inferno tower** (DEF-16): two modes, set like the X-Bow's
  (`Placement.mode`, `"mode"` in a layout file). `single` (the default):
  range 9, one target, a hit every 0.128 s with nothing in flight; the damage
  per second is `dps` (40 at level 3), then `dps2` (120) from 1.5 s after the
  first hit on that target and `dps3` (1200) from 5.25 s. A new target starts
  it over, and so does anything that stops it (SPELL-1: a lightning bolt's
  0.1 s stun; SPELL-5: a freeze). `multi`: range 10, up to 5 targets (6 from
  level 8, not reached at town hall 10), each at a steady `dps`. Ground and air.
  The 0.128 s period carries its fraction of a tick like the X-Bow's.
- **Miner** (PATH-10): between targets he is underground: walls are not in his
  way (`jumps_walls`), no defense or defending unit can pick him, nothing hurts
  him (shots and blasts that reach him do nothing), a spring trap set off by
  someone else cannot throw him, and he sets off no trap.
  He comes up when he is in range of his target (or of the defending unit he is
  after); traps around him can go off then, and defenses can pick him. Spells
  (healing, rage, haste) still act on him underground (wiki: "still gain
  bonuses from Spells").
- **Bowler**: his boulder hits its target with a splash, rolls on `bounce`
  tiles the way it was thrown and hits again there with a splash, sparing the
  target it already hit ("hit again behind it"; "will only roll far enough to
  hit two targets").
- **Clone spell** (SPELL-6): for 18 s every troop of the attacker whose center
  is inside (3.5 tiles) is copied, the first deployed first, while the copy
  fits in the housing space the spell has left (22 / 24 / 26 by level). A
  single troop is copied again and again until the space is used up (wiki:
  "A single troop is sufficient"); copies can be copied; heroes are not. A
  copy has full health and vanishes 30 s later without its death effect (no
  balloon crash, no golemites) and without counting as lost.
- **Bat spell** (SPELL-10): 7 / 9 / 11 level 1 bats one after another over 4 s
  on open tiles inside the radius (as the skeleton spell). Bats fly, go for
  defenses, do 40 % of their damage to resource buildings (`resource_target`:
  mines, collectors, storages, the town hall, the clan castle), set off no
  trap and do not bring clan castle troops out. In the environment they are
  drawn on the minion layer.
- **Town hall 10 counts and capacities**: from the reference (240 army camp
  space, 11 spell space, clan castle 35 troops, 2 hero slots); B.O.B's hut is
  a plain building (the generators do not place it, like a village that has
  not unlocked it in the builder base).

Simplified or assumed:

- Inferno: the heat is timed from the first hit on the target (the wiki says
  "after 1.5 s" without saying from what); a multi-mode tower adds targets
  nearest first, at most once per search interval (0.5 s). The healing block on
  its targets is not modeled: the wiki's history says it was removed in
  December 2017.
- Miner: he walks round buildings like other ground troops (only walls are no
  obstacle); a defending (clan castle) miner walks above ground at his normal
  speed (the wiki says "a reduced pace" without a number).
- Bowler: splash radius 1 tile and bounce 3 tiles are UNVERIFIED (neither the
  wiki nor the game-file extract gives them); the bounce is not modeled
  against units (a boulder at a defending unit hits it once). His shorter first
  wind-up (U-8 names him, no value) is not modeled: 1.5 s like other slow
  hitters.
- Clone: it looks for troops every 0.3 s (UNVERIFIED: rage's pulse); a copy
  appears where its original stands (the wiki: "randomly within its radius");
  housing as in the data, so a lava pup counts 1 (the wiki: 2 for cloning).
- Bat spell: radius 3.5 from the reference stats (the rule table says 2.25,
  the game-file extract 2.2); bat speed 7 tiles a second (game files 700; the
  wiki's two pages say 56 and 57 on the shown scale).
- The clan castle's siege machine slot (one at town hall 10) is not modeled:
  there are no siege machines.
- Henchmen level 5: the henchmen puppet reaches level 12 at town hall 10. It
  summons level 6 from its level 15 and level 7 at level 18 (until 2026-12-20
  the data stopped at level 5 and those puppets summoned level 5).
- Golemites stop at level 5 (one per golem level).
- Environment threat layers count an inferno tower at its top rate (single
  mode 1200 a second at level 3, multi mode 5 x 40), not its starting rate.

## Town hall 11

Pages (Fandom wikitext; dates of the reads in `reference/SOURCES.md`):
`Eagle_Artillery` 626348, `Tornado_Trap` 619079, `Crafting_Station` 627173,
`Electro_Dragon` 627079, `Ice_Golem` 626687, `Grand_Warden` 626948,
`Eternal_Tome` 621300, `Life_Gem` 626775, `Invisibility_Spell` 626507,
`Sneaky_Goblin` 626274, `Super_Wall_Breaker` 626715, `Super_Archer` 626658,
`Hero_Banner` 626643, `Hero_Hall` 626892. Every level row added for town
hall 11 (buildings and traps up to `th = 11`, troops and spells up to
laboratory 9, heroes to 50 / 50 / 30 / 20, equipment to blacksmith 4) was
generated from `reference/stats/*.json` and is checked by
`scripts/check_reference.py` (0 mismatches; also the eagle's burst, burst
interval, shockwave radius and damage, activation and hero/spell weights,
the tornado's duration and damage, the electro dragon's chain and death bolts,
the ice golem's slow and freezes, the super troops against
`reference/stats/troops.json` `super_troops` with their base troop's level,
the Warden's modes and the tome and life gem rows).
`reference/behavior_facts.toml` has 9 town hall 11 facts.

Rules followed:

- **Eagle artillery** (DEF-19): asleep until the attacker has deployed 200
  housing spaces; a hero counts 25, each spell housing space 5 (wiki: "Each Hero
  is worth 25 troop housing spaces, and each spell housing space is worth 5").
  Units that appear without being deployed (summons, clones, golemites, bats
  of the bat spell) count nothing (the wiki: the spell counts, its units do
  not). Range 7 to 50, ground and air. A burst of 3 shells 0.75 s apart, a
  burst every 10 s; each shell does `damage_per_hit` inside its splash (0.75)
  and `shock_damage` out to the shockwave radius (3), to both layers.
- **Tornado trap** (TRAP-8): set off by an attacking unit of either layer;
  for `duration` s it does `total_damage` in all, the same share every tick,
  to every attacking unit within 3 tiles, and pulls it toward its center.
- **Crafting station**: a building with hit points that never shoots (its
  crafted defenses change every season and are not modeled; it is counted
  as a defense in the town hall table).
- **Electro dragon** (AIR-8): flies, range 3 (own page; the extract has 2.5),
  hits ground and air. Its bolt hits the target and jumps to the nearest
  building not hit yet within 3 tiles, up to 5 in all, each 20 % weaker (wiki:
  "up to 4 other targets ... each successive hit inflicting 20% less damage";
  ties: more hit points first). When it dies, 6 bolts of `strike_damage` land
  at random spots within 3 tiles (the world's seeded random generator).
- **Ice golem** (DEF-21): goes for defenses. A defense it hits fires 50 % as
  often for 2 s. When it dies every defense with any part of its footprint
  within 7.5 tiles is frozen for `freeze` s (4 at level 1) and defending units
  inside too; no damage. A defending ice golem's death freezes attacking
  units within 5.5 tiles for `freeze_defense` s.
- **Grand Warden** (HERO-4): from hero hall 5 (town hall 11). Set by the
  attacker to ground (walks, jumps walls) or air (flies), `World(hero_modes=
  {"grand_warden": "air"})`. He follows: he goes for the building that the
  most housing space of the troops near him (10 tiles) is attacking (wiki:
  "targets the building attacked by the highest-housing troops"), else the
  nearest. Life gem (default): the units inside his aura get extra hit points,
  `aura_hp_percent` % of their hit points, at most `aura_hp_cap`, biggest units
  first up to 260 housing space; hits take the extra first; it is gone when
  they leave. Eternal tome (his ability): he and the units in his aura take no
  damage for `tome_duration` s; the protection stays 1 s after leaving.
  As a defender the Warden has no aura (wiki: the Life Aura was removed from
  the defensive Warden).
- **Invisibility spell** (SPELL-13): radius 4; every 0.1 s for its duration
  the attacking units inside cannot be seen for 0.25 s: defenses drop them,
  and nothing picks them.
- **Super troops**: from town hall 11, at most 2 kinds in an army (an army
  with 3 is reported by `stats.army_problems`). A super troop's level is its
  base troop's level (the wiki's tables are indexed that way; the extract's
  `original_min_level` is one lower). Sneaky goblin: unseen for 5 s after it
  is deployed, double damage on resources. Super wall breaker: on reaching its
  wall it does its hit and its death damage (both x40 on walls) within 1.6
  tiles; killed or sprung, only the death damage (wiki). Super archer: her
  arrow flies on through her target to 11.5 tiles from her and hits every
  building it crosses (not walls).
- **Town hall 11 counts and capacities**: from the reference (260 army camp
  space, 11 spell space, 3 hero slots, 3 hero banners).

Simplified or assumed:

- Eagle: it aims at the attacking unit with the most attacking hit points
  within the shockwave radius of it (ties: deployed first), a new spot for
  each burst; shell speed 10 tiles a second, not homing (UNVERIFIED). The
  shockwave's knockback is not modeled.
- Tornado pull: 3 tiles a second for a unit of 1-3 housing, divided by
  ceil(housing / 3) capped at 5; flying units at half that; ground units are
  only pulled onto open ground (all UNVERIFIED: the wiki gives no speeds).
- Electro dragon: death bolts hit buildings within 1 tile of where they land
  (UNVERIFIED), walls are not chained or struck (UNVERIFIED).
- Grand Warden: aura radius 7 tiles (UNVERIFIED: the wiki describes it in
  prose only); the rage gem is not modeled (the life gem and tome are his
  defaults here).
- Invisibility: it hides attacking units only; the defender's units and
  buildings inside are not hidden.
- Not modeled: super barbarian and the other super troops, the crafted
  defenses. (Siege machines and the clan castle's siege slot came with town
  hall 12, below; a siege machine donated to a town hall 10-11 attacker is
  not modeled.)

## Town hall 12

Pages (Fandom wikitext; dates of the reads in `reference/SOURCES.md`):
`Town_Hall/Giga_Tesla` 626909, `Wall_Wrecker` 626732, `Battle_Blimp` 626725,
`Stone_Slammer` 626731, `Siege_Machines` 623486, `Template:PreferredTarget`
626985, `Yeti` 627046, `Headhunter` 627146, `Overgrowth_Spell` 626765,
`Hero_Banner` 626643 (TH11=3, TH13=4 banners, so 3 at TH12). Every level row
added for town hall 12 (buildings and traps up to `th = 12`, troops and spells
up to laboratory 10, heroes to 65 / 65 / 40 / 40, equipment to blacksmith 5,
the new units, the workshop and the town hall's weapon) was generated from
`reference/stats/*.json` and is checked by `scripts/check_reference.py`
(0 mismatches; also the Giga Tesla's range, targets, damage, blast and
activation, the clan castle's siege slot, the siege machines against
`siege_machines.json` with their workshop level, wall multipliers and the
slammer's second blow, the yeti's yetimite thresholds and counts, the
yetimite's town hall and resource multipliers, the headhunter's poison).
`reference/behavior_facts.toml` has 13 town hall 12 facts.

Decided reference conflicts:

- Headhunter speed: her own page says 32 (as fast as goblins); the Troop
  Movement Speed page and the game-file extract say internal 300 (shown 24).
  The simulator uses 300, as it uses game-file speeds everywhere, and two
  sources agree; `check_reference.py` lists it as KNOWN.
- Building count at town hall 12: the per-building counts add up to 94, the
  wiki's stated total is 93 because it leaves out the crafting station. The
  per-building counts are used (as at town hall 11).

Rules followed:

- **Giga Tesla** (DEF-22): the level 12 town hall's `weapon` (buildings.toml)
  applies from level 12. Asleep, the town hall is not a defense (giants,
  balloons and other defense-targeting troops do not pick it). It wakes on
  the first damage it takes or when the destruction reaches 51 %; awake it is
  a defense (targeted as one, frozen, slowed and stunned like one) and fires
  like a multi-mode inferno tower: up to 4 units at once, 70 every 0.5 s each,
  ground and air, range 10. When the town hall falls, 500 damage to every
  attacking unit within 4 tiles, both layers, 1 s later (a miner underground
  escapes it).
- **Siege machines** (MISC-5): no army camp space; at most the clan castle's
  siege slots (1 at clan castle 6-8) per army; available from workshop level
  1 / 2 / 3 (all at town hall 12), levels 2-3 need laboratory 10. Immune to
  the attacker's rage, heal, haste, invisibility and clone spells and to
  healers; the life gem and eternal tome work on them. A spring trap does half
  its damage to one and does not launch it; a tornado pulls one as weight 1;
  the eagle artillery counts one as 1 housing space.
  - Wall wrecker: walks a straight line to the town hall (or where it
    stood), hitting whatever building or wall piece is half a tile ahead
    (325 a hit at level 1, 10 times on walls); within 1.5 tiles of the
    town hall's core it breaks apart (not counted as lost).
  - Battle blimp: flies straight to the town hall, a bomb every 1.5 s on the
    buildings within 2 tiles under it (150 at level 1); within reach of the
    town hall's center it breaks apart, and every time it breaks its
    `death_damage` (700 at level 1) falls on buildings within 1.2 tiles.
  - Stone slammer: a defense-targeting flyer (range 0, a drop every 2.5 s):
    `damage_per_hit` (1000 at level 1) within 1 tile of where the boulder
    lands, plus a second blow: `slam_max` (200) within 2 tiles, falling in a
    straight line to `slam_min` (100) at 3 tiles, 25 times on walls. 500
    death damage within 1.2 tiles when destroyed.
- **The attacker's clan castle troops** (CC-6): `World(castle_troops=[...])`
  (names or [name, level]; without a level, `troop_levels` or the highest at
  the attacker's town hall), at most the clan castle's capacity (40 at town
  hall 12). The first siege machine dropped carries them; they come out on a
  small circle where it breaks, at the end of that tick. Without a siege
  machine in the army, `deploy("clan_castle", x, y)` puts them all down at
  once. `World.release_castle()` opens the carrying siege machine now. The
  env takes `castle_troops` too; it has no "clan_castle" action.
- **Yeti** (MISC-6): 8 / 9 yetimites at levels 1 / 2, of his level; one
  after 1200 damage taken and one per 600 more (several at once after a big
  hit), the rest when he dies (not when launched by a spring trap).
- **Yetimite**: goes for defenses, jumps walls, bursts on its first hit for
  its damage (56 at level 1) within 0.8 tiles: x4 on defenses (an awake town
  hall included), x2 on the town hall, x0.5 on resource buildings.
- **Headhunter** (TGT-11): looks for the nearest defending hero first and
  chases him straight, over walls; 4 times the damage on heroes. Each hit on
  a defending unit poisons it: slowed by 40 %, attacking 55 % less often and
  losing 220 a second (level 1) for 1 s after the last hit. With no defending
  hero she behaves like a troop with no favourite target.
- **Overgrowth spell** (SPELL-14): every building (not walls) with any part
  of its footprint within 6 tiles is taken out of every target pool for 22 s
  (level 1): nothing targets or damages it, a defense among them does not
  shoot; troops that were after one look for a new target. A hidden tesla
  that has not shown itself is left alone. A clan castle inside still lets its
  troops out.
- **Town hall 12 counts and capacities**: from the reference (280 army camp
  space, 11 spell space, 3 hero slots, 3 hero banners, clan castle 40 + 1
  siege machine).

Level of units summoned outside the army (checked 2026-12-17, no change):
the puppets' barbarians and archers are "of the level the attacker has
researched" (wiki `Barbarian_Puppet` 623371, `Archer_Puppet` 621670), the
henchmen and the witch's skeletons have a level of their own in the data, and
yetimites take their yeti's level. The World reads the attacker's research from
`troop_levels` and, for a troop it is not given, assumes the best the
attacker's town hall allows; the env passes a level for every deployable
troop: the same best level by default (equal for every troop at town halls
1-12), or `troop_level` when that is set, which stands for an attacker who
researched everything to that level. The two follow the same rule; they differ
only in what they are told, so neither was changed and no digest moved.

Simplified or assumed (UNVERIFIED unless a source is named):

- The Giga Tesla's blast delay (1 s, the bomb tower's) and its first-shot
  wind-up (0.5 s, the default for a defense: one attack period).
- Wall wrecker: a straight line rather than the game's path; it reaches half
  a tile ahead; single-target (the reference says splash but gives no radius).
- Battle blimp: bomb radius 2 tiles (the wiki compares one bomb to one
  lightning spell); death damage radius 1.2 (the balloon's); the crash damage
  also falls when it breaks at the town hall (which wakes the Giga Tesla).
- Stone slammer: the second blow falls off in a straight line; death radius
  1.2.
- Siege machines count as 30 housing space for traps (`trap_housing`; the
  wiki says donating one counts as 30 units); this matters for the seeking air
  mine's minimum and the spring trap's choice of what to throw.
- Clan castle troops come out all at once (the game lets them out one by
  one); a siege machine with no clan castle troops still breaks apart at its
  goal; the eagle artillery does not count clan castle troops (wiki: weight
  0).
- Headhunter: the poison's 1 s linger and its constant damage (the wiki says
  it "wears off extremely quickly" and does not ramp unless several stack);
  she walks straight at the hero through buildings while chasing him; a
  defending headhunter does not prefer heroes or poison attackers.
- A defending yeti lets out no yetimites.
- Overgrowth: an electro dragon's chain skips a tangled building rather than
  passing through it; tangled buildings keep their place on the env's grid.
- Not modeled: hero equipment beyond the defaults (healer puppet, noble iron
  and the rest), the crafted defenses, siege machines donated at town hall
  10-11. (The siege barracks and log launcher came with town hall 13, below.)

## Town hall 13

Numbers: every level row up to town hall 13 and laboratory 11, the
scattershot, the level 13 town hall's Giga Inferno, the dragon rider, the
apprentice warden, the siege barracks, the log launcher, the recall spell,
the Royal Champion (25 levels) with the royal gem and seeking shield (15
levels each), from the project's reference tables `reference/stats/*.json`
(as pinned there; `scripts/check_reference.py` compares every one, 0
mismatches). Rules, from wiki page text read 2026-12-17/18 through the API:

| Rule | Wiki page, revision, date |
|---|---|
| DEF-23 Giga Inferno | `Town_Hall/Giga_Inferno_(TH13)` 626901, 2026-11-28 |
| DEF-24 Scattershot | `Scattershot` 627042, 2026-12-08 |
| HERO-6 Apprentice Warden | `Apprentice_Warden` 626782, 2026-11-26 |
| HERO-7, TGT-12 Royal Champion | `Royal_Champion` 626494, 2026-11-18; `Seeking_Shield` 625869, 2026-11-09; `Royal_Gem` 621038 |
| MISC-7 Siege Barracks | `Siege_Barracks` 626728, 2026-11-21 |
| MISC-8 Log Launcher | `Log_Launcher` 626729, 2026-11-21 |
| MISC-9 Dragon Rider | `Dragon_Rider` 627029, 2026-12-07 |
| SPELL-15 Recall Spell | `Recall_Spell` 626424, 2026-11-17 |

Rules followed:

- **Giga Inferno** (DEF-23): the level 13 town hall's `weapon` row; asleep
  and awake as the Giga Tesla. Awake: up to 4 units at once, 28.16 every
  0.128 s each (220 a second), no ramp. When the town hall falls: 700 within
  4 tiles, both layers, 1 s later, and every attacking unit there is slowed
  by 50 % (movement and time between hits) for 8 s; the eternal tome keeps
  the damage off, not the slow.
- **Scattershot** (DEF-24): range 3 to 10, ground and air, the nearest unit, a
  rock every 3.2 s. The target takes `damage_per_hit`; other units of the
  target's layer within 5 tiles behind it, inside a 90 degree cone pointing
  away from the scattershot, take splash: from `damage_per_hit` down to
  `inner_min` over the first tile, then from `outer_max` down to `outer_min`
  at 5 tiles.
- **Apprentice warden** (HERO-6): every other attacking unit within 7 tiles
  (not siege machines) gets `aura_hp` % of its hit points as extra hit points,
  taken off first after the life gem's, gone when it leaves. Not added up
  across wardens; with a life gem the larger of the two.
- **Royal Champion** (TGT-12, HERO-7): goes for defenses, jumps walls, fights
  the defending units that come at her (as a troop with no favourite target
  does). Her ability with the seeking shield: 4 different targets, the
  nearest defense to her first and then the nearest defense to the last one
  hit; when the defenses run out, the nearest defending unit or other
  building. Recovery: 400 at level 1 plus the royal gem's. Not a default
  defender (the four hero slots at town hall 13 go to the king, queen,
  minion prince and warden, as before; `Placement.troops` can name her).
- **Siege barracks** (MISC-7): does not move or attack; the units come out
  one by one, evenly over its 30 s, the first at once, at the level the
  attacker has researched; it loses hp / 30 every second, which the eternal
  tome does not stop. When its time is up it breaks apart (not lost) and
  lets the clan castle troops out; destroyed earlier, they come out too.
- **Log launcher** (MISC-8): moves straight towards the town hall at speed
  0.7 and stops at whatever building is half a tile ahead (or in reach of the
  town hall). The first log goes at once, then one every 3 s: point blank
  damage to buildings (x4 to walls) and defending ground units within 1 tile,
  then a log along the line to the town hall: every building it crosses takes
  `damage_per_hit` (walls x4), up to 4 buildings that are not walls, or 20
  tiles. It loses 156 hit points a second.
- **Recall spell** (SPELL-15): the units of the attacker's own army (not
  siege machines) in its radius, heroes first, then the largest, then the
  earliest dropped, up to its capacity (a hero counts 25); they leave the
  field at once (not lost) and go back to the hand; dropped again, each comes
  back with the hit points it had (a hero with his ability used or not).
- **Dragon rider** (MISC-9): a defense-targeting flyer; death damage 700 at
  level 1 within 2 tiles (`death_damage_radius`).
- **Town hall 13 counts and capacities**: from the reference (300 army camp
  space, 11 spell space, 4 hero slots, 4 hero banners, clan castle 45 + 1
  siege machine, 2 scattershots, 300 walls).

Simplified or assumed (UNVERIFIED unless a source is named):

- Scattershot: the rock flies at 5 tiles a second, homing; the fall-off is a
  straight line; a unit standing exactly on the target counts as inside the
  cone.
- Giga Inferno: one share (50 %) for both movement and attack rate; the slow
  has the damage's radius (the wiki says the frost reaches slightly further,
  by an amount it does not give).
- Apprentice warden: speed 250 in game units (2.5 tiles a second; the
  reference gives 20 on the wiki's scale only); with a life gem the apprentice
  pool is what it gives beyond the gem's, used up after the gem's. The wiki
  page's strategy text says the aura works on siege machines; its summary
  says it does not, which is followed.
- Royal Champion: the shield hits at once (no flight time); among non-defense
  targets the nearest one to the last hit comes next.
- Siege barracks: spawn timing (lifetime / number of units apart); the units
  come out at its center.
- Log launcher: the log is a line of no width; walls do not count towards
  the 4 buildings; it does not break apart at the town hall (it keeps
  launching until its hit points run out).
- Recall spell: units the spell takes come back through their own deploy
  slot (the game puts them in one slot, deployed largest first); status
  effects are not kept; summoned units are not taken (the wiki says they can
  be).
- Dragon rider: speed 250 in game units from the reference.
- The env's `FULL_ARMIES[13]` and `CHALLENGE_ARMIES[13]` are made up for
  training (valid for town hall 13), not taken from a source.

## Town hall 14

Numbers: every level row up to town hall 14 and laboratory 12 (pet house 4,
blacksmith 7, workshop 6), the level 14 town hall's Giga Inferno, the armed
builder's hut (levels 2 to 4), the electro titan, the druid and his bear, the
flame flinger, the ice block spell, the pet house and the four pets (levels
1 to 10), from the project's reference tables `reference/stats/*.json` (as
pinned there; `scripts/check_reference.py` compares every one, 0 mismatches).
Rules, from wiki page text read 2026-12-17/18 through the API:

| Rule | Wiki page, revision, date |
|---|---|
| DEF-25, MISC-10 Builder's hut and its builder | `Builder's_Hut` 626797, 2026-11-26 |
| DEF-26 Giga Inferno (TH14) | `Town_Hall/Giga_Inferno_(TH14)` 626902, 2026-11-28 |
| MISC-11 Pets | `Pet_House` 626628, 2026-11-19; `L.A.S.S.I` 622251, 2026-03-13; `Electro_Owl` 626768, 2026-11-25; `Mighty_Yak` 627039, 2026-12-07; `Unicorn` 626773, 2026-11-25 |
| MISC-12 Electro Titan | `Electro_Titan` 627177, 2026-12-17 |
| MISC-13 Druid and Bear | `Druid` 627121, 2026-12-12; `Druid/Bear` 626999, 2026-12-03 |
| MISC-14 Flame Flinger | `Flame_Flinger` 626727, 2026-11-21 |
| SPELL-16 Ice Block Spell | `Ice_Block_Spell` 626763, 2026-11-25 |

Rules followed:

- **Builder's hut** (DEF-25): from level 2 it is a defense (troops that go
  for defenses go for it; it has a layer of its own in the env): one bolt
  every 0.4 s at one unit, ground and air, range 7.
- **Builder** (MISC-10): one per armed hut, starting at it. Every half
  second an idle builder looks for the damaged building (not a wall, not
  destroyed, not tangled) within 7 tiles of his hut that is nearest him,
  walks there (2.5 tiles a second, straight), and from one repair interval
  after he arrives gives it `repair_per_hit` (repair per second x 0.75)
  every 0.75 s until it is whole or destroyed. Attackers cannot hit him; he
  stops when his hut falls. `World.repairs` lists every repair for observers.
- **Giga Inferno, town hall 14** (DEF-26): as DEF-23 with 280 a second, a
  900 blast, a 12 s slow, and a poison cloud the blast's size that lasts the
  slow's 12 s: attacking units in it (ground and air) are poisoned as the
  base's units are by a poison spell (SPELL-7), up to 180 a second, and
  slowed by 50 % while it works.
- **Pets** (MISC-11): a pet is paired with a hero (`World(pets=...)`, the env
  likewise) and comes down with him at the same spot; it is not part of the
  army (no housing space, the eagle artillery does not count it). L.A.S.S.I
  and the mighty yak go for their hero's target when it is within 2.5 and 7
  tiles of him, else the building nearest him within that, else his target;
  the electro owl flies after his target and chains to one more building at
  80 %; the unicorn follows its hero and heals him 50 a second (level 1) in a
  pulse a second, within 2.5 tiles. A pet looks again whenever its hero picks
  a new target or is knocked out; after that it acts as a troop with no
  favourite target (the unicorn heals the nearest damaged unit). The yak does
  20 times its damage to walls, its first hit 0.5 s after it stops, and is
  enraged for 8 s (70 % more damage, 2 tiles a second faster) when its hero
  is knocked out (not when he is recalled). L.A.S.S.I and the unicorn jump
  walls; the owl sets off no trap. Pet levels: the pet house's (1 to 10 at
  town hall 14).
- **Electro titan** (MISC-12): a ground tank with no favourite target whose
  whip hits ground and air; every 0.4 s from her drop her aura hits every
  building (not walls) with any part within 3.5 tiles and every unit of the
  base whose center is, `aura_damage_per_hit` each.
- **Druid** (MISC-13): heals for 30 s from his drop (the wiki's Bear page
  still says 25; the Druid page's history moved it to 30 on 2026-01-12): a
  heal every second on the nearest damaged attacking unit (ground or air, not
  siege machines) within 5 tiles, bouncing to the nearest damaged unit within
  3 tiles of the last, 4 units in all; heroes get `heal_per_second_heroes`.
  The healers' stacking table (AIR-6) applies, the wiki giving the druid the
  same one. Then, or when his hit points run out first, he becomes a bear of
  his level at full hit points where he stands (not when a spring trap
  throws him); the bear goes for defenses and does not jump walls. He jumps
  walls himself. `World.transforms` lists every change.
- **Flame flinger** (MISC-14): a siege machine that goes for defenses and
  stops 11 tiles off; a burst every 5 s of 3 shots, each `damage_per_hit` to
  every building around where it lands and a fire that burns 22 s, hurting
  buildings and the base's ground units in it `flame_max_dps` a second. It
  loses 17 hit points a second and lets the clan castle troops out when it
  falls. `World.flings` lists every shot.
- **Ice block spell** (SPELL-16): the attacking units inside its 5 tiles when
  it lands (not siege machines or miners underground) stand still and do not
  attack for 7 s, and take 86 % (level 2: 88 %) less damage meanwhile; units
  that come in later are not touched. The eternal tome still keeps all damage
  off; it is not added to other reductions.
- **Town hall 14 counts and capacities**: from the reference (300 army camp
  space, 11 spell space, 4 hero slots, 4 hero banners, clan castle 45 + 1
  siege machine, one pet house, 325 walls, the trap counts).

Simplified or assumed (UNVERIFIED unless a source is named):

- Builder's hut: range 7, single target, ground and air come from a table the
  wiki page source keeps inside an HTML comment (attack speed 0.4 s also
  follows from the shown table); the bolt flies like an archer tower's arrow.
- Builder: walks straight, no path; picks the damaged building nearest him
  (the wiki does not say how he chooses); several builders on one building
  each repair fully (the wiki: up to 10 % less together); spells do nothing
  to him (the wiki: freeze stops him, poison slows him, lightning stuns him).
- Giga Inferno TH14: the cloud uses the poison spell's ramp (4 s), pulse
  (0.4 s), linger (6 s) and hero share (50 %), and the blast's 4 tile radius.
- Pets: which pet goes with which hero by default (`stats.default_pets`):
  king and mighty yak, queen and unicorn, warden and electro owl, champion
  and L.A.S.S.I, each pairing one the pet's own wiki page recommends; the
  player chooses in the game. A pet that walls stop (one that neither
  flies, jumps walls nor burrows: the yak, and from town hall 15 frosty, the
  poison lizard and the spirit fox) does not go with a hero that flies (the
  minion prince, the Dragon Duke, the warden in air mode) when another
  sharing gives every hero a pet: that comes before a recommended pair, so
  with no king the yak goes with the champion and L.A.S.S.I with the prince
  (it was the other way round, and the yak walked behind the prince hitting
  buildings, 22 tiles back in one replay). An assumption, from what the
  sim's pets do. When the solver chooses the army, refining also tries a few
  other pairings (`stats.pet_pairings`). The owl's chain reaches 3 tiles
  (the electro dragon's). The yak's second hit 1.6 s after the first is not modelled (2.1 s
  between all hits after the first). A spring trap sees a pet as 20 housing
  space (the wiki gives 20 only for the unicorn and the recall spell). A
  recall spell does not take pets (the wiki: it does); a pet left on the
  field goes back to its hero when he is dropped again. Pets do not defend.
- Electro titan: her aura stops while she is frozen or in an ice block.
- Druid: walks straight at his patient, through buildings as well as over
  walls; with no damaged unit he stays with the nearest one; druids and
  healers share one stacking order.
- Flame flinger: the wiki gives no splash or fire radius (1.5 tiles each,
  the mortar's), no gap between the shots of a burst (0.5 s), no extra damage
  to walls (the wiki says walls take more; none here), and its dps column does
  not match its per-hit column (the sim uses the per-hit 225 at level 1). The
  shots land at once on the defense's center. Fires do not add up: a building
  or unit burns at the strongest fire it stands in. Speed: the game files'
  80 (0.8 tiles a second; its page shows 6).
- Ice block: the frozen units' timers are pushed back by the freeze, like a
  freeze spell on the base's units.
- The env's `FULL_ARMIES[14]` and `CHALLENGE_ARMIES[14]` are made up for
  training (valid for town hall 14), not taken from a source.

## Town hall 15

Numbers: every level row up to town hall 15 and laboratory 13 (pet house 8,
blacksmith 8, workshop 7, hero hall 9), the level 15 town hall's Giga
Inferno, the monolith, the spell tower, the root rider, the furnace and its
firemites, the battle drill, the revive and angry spells, the Dragon Duke
with his two default pieces of equipment (fire heart, flame blower), the
frosty, diggy, poison lizard and phoenix pets, and L.A.S.S.I and the mighty
yak to level 15 (their levels 11 to 15 need pet house 5 and 7), from the
project's reference tables `reference/stats/*.json` (as pinned there;
`scripts/check_reference.py` compares every one, 0 mismatches). Rules, from
wiki page text as recorded in `reference/SOURCES.md` (Town Hall 15):

| Rule | Wiki page, revision, date |
|---|---|
| DEF-27 Monolith | `Monolith` 626321, 2026-11-16 |
| DEF-28 Spell Tower | `Spell_Tower` 626656, 2026-11-21 |
| DEF-29 Giga Inferno (TH15) | `Town_Hall/Giga_Inferno_(TH15)` 626903, 2026-11-28 |
| MISC-15 Root Rider | `Root_Rider` 627175, 2026-12-16 |
| MISC-16 Furnace and firemites | `Furnace` 626674, 2026-11-21; `Furnace/Firemite` 625356, 2026-09-14 |
| MISC-17 Battle Drill | `Battle_Drill` 626726, 2026-11-21 |
| MISC-18 Town hall 15 pets | `Frosty` 626769, 2026-11-25; `Diggy` 625907, 2026-11-11; `Poison_Lizard` 627038, 2026-12-07; `Phoenix` 626784, 2026-11-26 |
| HERO-8 Dragon Duke | `Dragon_Duke` 626495, 2026-11-18; `Fire_Heart` 625757, 2026-10-21; `Flame_Blower` 624519, 2026-07-16 |
| SPELL-17 Revive Spell | `Revive_Spell` 626425, 2026-11-17 |
| SPELL-18 Angry Spell | `Angry_Spell` 626757, 2026-11-25 |

Rules followed:

- **Monolith** (DEF-27): one unit, ground or air, range 11, a bolt every
  1.5 s of `damage_per_hit` plus `bonus_percent` of the target's full hit
  points (a hero's with his equipment's); a rage spell tower boosts only the
  first part.
- **Spell tower** (DEF-28): a defense (troops that go for defenses go for
  it) that never shoots; the defender loads one spell (`Placement.mode`,
  checked against the tower's level: rage from 1, poison from 2,
  invisibility from 3). Rage and poison go off once attacking units (ground
  or air, not underground or cloaked) have stayed within 9 tiles of it for
  1.2 s without a break. Rage is cast on the tower, 5 tiles wide, for 18 s:
  the defenses whose center is inside shoot 60 % harder (their shots and
  beams; the Giga weapons' blasts and clouds and the monolith's share are
  not boosted) and the base's units inside hit 60 % harder (heroes 30 %).
  Poison is cast on the nearest attacking unit: a cloud like the TH14 Giga
  Inferno's (DEF-26), 5 tiles wide, for 12 s, up to 60 a second. Invisibility
  goes off when a building (not a wall) whose center is within 4.5 tiles of
  the tower is damaged; at the end of that tick every building (not walls,
  not a hidden tesla still underground, not a tangled building) whose center
  is within 4.5 tiles is hidden for 4.5 s: no attacker targets or damages it
  (those after one look for another), it drops out of the defenses troops
  look for, and the defenses among them keep shooting. A tower casts again
  `recharge` seconds (70, invisibility 50) after its spell ends.
  `World.tower_casts` lists every cast; `World.cloakings` counts hides and
  reveals (the env's observation cache uses it).
- **Giga Inferno, town hall 15** (DEF-29): DEF-26 with 300 a second, a 1000
  blast, the blast and its poison cloud 4.5 tiles wide.
- **Root rider** (MISC-15): goes for defenses, ground only; on a wall piece
  she hits for `wall_hit` (4000) every 0.4 s with no wind-up, so she rides
  through; her walls cost the pathfinder a fifth of an ordinary troop's.
- **Furnace** (MISC-16): put down, it stands for 60 s and lets out its
  firemites (19 at level 1, 20 at level 2) evenly over that time, of its own
  level; then it is gone (not lost). Defenses shoot it; healers and the
  unicorn do not heal it (the healing spell does). A firemite has no
  favourite target, runs at the nearest one (ground or air units of the base
  too), blows up on it (its damage to everything within 0.8 tiles) and
  leaves a fire there (`fire_dps` a second for 10 s, the flame flinger's
  fire, MISC-14).
- **Battle drill** (MISC-17): a siege machine that goes for defenses and
  burrows like a miner (no traps, no one targets it underground). Each time
  it comes up it stuns the defenses whose footprint is within 2.5 tiles for
  2 s and breaks every wall piece within 1.5 tiles. `World.stuns` lists every
  stun.
- **Revive spell** (SPELL-17): brings back the knocked-out hero (of this
  attack; not one recalled, not one a phoenix holds up) who fell nearest to
  where it lands, within 8 tiles, at the spot where he fell, with
  `hero_percent` of his hit points (60 % at level 1), his ability as it was
  and his pet if it lives. `World.revives` lists every revive.
- **Angry spell** (SPELL-18): every 0.3 s for its 5 s, the attacking units
  inside its 6 tiles that do not go for defenses go for them for the next 7 s
  (they look for a target at once the first time, unless they already hit a
  defense or fight a unit). Not pets, healers, siege machines, the Grand
  Warden or wall breakers.
- **Dragon Duke** (HERO-8): a flying hero with no favourite target that hits
  ground and air at melee range. Royal rampage, attacking only: with no other
  flying unit of his side within 6 tiles (his own pet left out) his hits do
  twice the damage and come 1.5 times as often (the baby dragon's tantrum).
  Fire heart: he heals `self_heal` a second while on the field; when he is
  knocked out (not ejected), `defeat_damage` hits every building (not walls)
  within reach of 4 tiles and every unit of the base whose center is.
  Flame blower (his ability): `cone_damage` to every building (not walls) and
  unit of the base whose center is within 12 tiles and 30 degrees of the line
  to what he fights (else the nearest building). `World.breaths` lists every
  breath.
- **Pets** (MISC-18): frosty stays near its hero (4.5 tiles) and fights like
  a plain pet; diggy goes for its hero's target, burrows there and stuns it
  (a defense) as it comes up (2 s at level 1, 2.5 s at 5, 3 s at 10); the
  poison lizard goes first for the base's heroes and units near its hero,
  else its hero's target, and poisons what it spits on; the phoenix starts
  as an egg that goes with its hero and that nothing sees or hurts. When its
  hero is knocked out (not ejected) he is back at full health and takes no
  damage for `revive_time` seconds (6.5 at level 1); then he is knocked out
  for good (the fire heart goes off then) and the phoenix hatches, a flying
  pet that splashes its hero's target. If its hero leaves another way
  (recalled) the egg hatches. Default pets (`stats.default_pets`, an
  assumption, the player chooses): the town hall 14 pairs (king and mighty
  yak, queen and unicorn, warden and electro owl, champion and L.A.S.S.I),
  then every hero without one takes the first pet left in the data's order
  (L.A.S.S.I, then frosty, diggy, poison lizard, phoenix). From the sim
  round of town hall 16 the Dragon Duke takes the phoenix first: his page
  (`Dragon_Duke` 626495) calls the phoenix and the angry jelly by far the
  most common pets with him. With the env's king, queen, warden and Duke the
  pets are yak, unicorn, owl and phoenix (before: the Duke had L.A.S.S.I;
  the town hall 15 result digests changed with it, town hall 1-14 did not).
  The town hall 15 pets' own pages recommend heroes that already have a pet
  (frosty: warden; diggy: champion; poison lizard: king), so those pairs
  stay.
- **Town hall 15 counts and capacities**: from the reference (320 army camp
  space, 11 spell space, 4 hero slots, 4 hero banners, clan castle 50 + 1
  siege machine, two spell towers, one monolith, 325 walls, the trap counts
  of town hall 14).

Simplified or assumed (UNVERIFIED unless a source is named):

- Spell tower: the 1.2 s an attacker must stay in range comes from the
  reference's notes, not a number the wiki shows; the recharge counts from
  the end of the spell, not the cast; poison slows speed and attack rate by
  the same 35 % (the wiki: attack rate 25 %); the rage boost for units of
  the base is the rage spell's rule (heroes half); a spell tower with no mode
  holds rage. The fixtures and the generators load the first tower with
  invisibility, the second with rage, a third with poison (what players
  load is not in any source). Invisibility does not hide the base's units
  (the wiki: it does), and the tower itself is hidden with the rest. The
  earthquake tower (level 4, town hall 17) is not modelled.
- Monolith: its bolt flies at 18 tiles a second, homing (no source).
- Root rider: wall cost class 0.2 for the pathfinder (no source); her wall
  hits skip the wind-up of her other hits.
- Furnace: the interval between firemites is lifetime / count (the wiki says
  only "at a fixed interval"); damage to it does not cost firemites (the
  wiki: it does). Firemite: splash 0.8 tiles and fire radius 0.8 tiles (none
  given), speed 4 tiles a second (its page shows 32; no internal value),
  fire 10 s (`flame_duration`).
- Battle drill: stun 2 s, stun radius 2.5 tiles and wall break radius 1.5
  tiles are made up (the wiki gives no numbers).
- Angry spell: it lasts (pulses - 1) x 0.3 s = 4.8 s, not 5.
- Dragon Duke: the flame blower's cone is 60 degrees wide (the wiki gives
  only its reach); the trap damage cut of his rampage (20 %) is not
  modelled; the Haste Vial and his other non-default equipment are not
  modelled (only default pieces are). Defending, he is a plain flying hero
  (no rampage numbers are changed for defense here; he is not one of the
  default guards).
- Pets: frosty's frostmites and slow are not modelled; diggy stuns only a
  defense it targets (the page's summary; its history says all targets);
  the phoenix's splash is 1 tile (none given) and it revives on the first
  knock-out (the summary; the history's 2026-11-16 change is not modelled).
  Pet levels 11 to 15 of L.A.S.S.I and the mighty yak need pet house 5 and 7
  (the reference rows).
- The env's `FULL_ARMIES[15]` and `CHALLENGE_ARMIES[15]` are made up for
  training (valid for town hall 15), not taken from a source.

## Town hall 16

Numbers: every level row up to town hall 16 and laboratory 14 (pet house 10,
workshop 8, hero hall 10, spell factory 9, barracks 18, dark barracks 13),
the level 16 town hall and its Giga Inferno, the ricochet cannon, the
multi-archer tower, the thrower, the ruin witch and her ruin knight, the
troop launcher, the totem spell and its totem, the spirit fox and the angry
jelly, from the project's reference tables `reference/stats/*.json`
(`scripts/check_reference.py` compares every one: 9211 values, 0
mismatches). Rules, from wiki page text as recorded in
`reference/SOURCES.md` (Town Hall 16):

| Rule | Wiki page, revision, date |
|---|---|
| DEF-30 Ricochet Cannon | `Ricochet_Cannon` 626589, 2026-11-19 |
| DEF-31 Multi-Archer Tower | `Multi-Archer_Tower` 626590, 2026-11-19 |
| DEF-32 Giga Inferno (TH16) | `Town_Hall/Giga_Inferno_(TH16)` 626904, 2026-11-28 |
| MISC-19 Thrower | `Thrower` 627147, 2026-12-15 |
| MISC-20 Ruin Witch and Ruin Knight | `Ruin_Witch` 626854, 2026-11-27; `Ruin_Witch/Ruin_Knight` 626711, 2026-11-21 |
| MISC-21 Troop Launcher | `Troop_Launcher` 626020, 2026-11-13 |
| MISC-22 Spirit Fox | `Spirit_Fox` 626772, 2026-11-25 |
| MISC-23 Angry Jelly | `Angry_Jelly` 626907, 2026-11-28 |
| SPELL-19 Totem Spell | `Totem_Spell` 626323, 2026-11-16 |

Rules followed:

- **Ricochet cannon** (DEF-30): a ground-only cannon (range 9, a ball every
  0.8 s). When a ball hits its target, it bounces to the nearest other live,
  visible attacking ground unit within 3.5 tiles of where the target stood
  (it may be out of the cannon's range; ties: the one put down first) for
  30 % less (201.6 of a level 1 cannon's 288). No second unit, no bounce.
  `World.ricochets` lists every bounce (tick, cannon, first unit, second).
- **Multi-archer tower** (DEF-31): three archers, ground and air, range 10,
  every 0.6 s. Each archer keeps its target while it lives, stays in range
  and can be seen; free archers take the nearest new units (ties: put down
  first). With three targets each gets one arrow, with two the closer gets
  two, with one it gets all three. A volley counts as three shots.
- **Giga Inferno, town hall 16** (DEF-32): the town hall 15 weapon with more
  hit points (10000) and a 1100 blast; its other numbers are the reference's.
- **Thrower** (MISC-19): an ordinary ranged troop (range 6, ground and air,
  no favourite target, one target a hit).
- **Ruin witch** (MISC-20): never attacks on offense. She waits for a
  building (not a wall) to be destroyed, walks to the nearest rubble (straight
  line to its footprint) no one has used or taken that she can reach without
  breaking a wall, clears it for
  4 s, and 2 s later a ruin knight of level `summon_level` comes out at the
  rubble's center (also if she fell meanwhile). A rubble is used once. After
  `summon_max` knights she is gone (not lost). She keeps the battle going
  while she lives. `World.knights` lists every knight (tick, witch, knight).
- **Ruin knight**: melee, ground only, no favourite target, three times the
  damage on walls; summoned (not part of the army).
- **Troop launcher** (MISC-21): a siege machine that stands where it is put,
  never attacks and loses its hit points evenly over its lifetime. Once an
  attacking unit of 2 or more housing space or a hero is on the field (not a
  spell skeleton, bat, furnace, firemite or siege machine) it throws its
  first barrel, then the rest evenly over its lifetime (lifetime / barrels
  apart). Each barrel lands at once on the attacking ground unit with the
  most housing space within 5 tiles of it (ties: put down first; itself if
  there is none) and lets out the barrel's units (giant first, then
  barbarians, archers, wall breakers) at `barrel_level`, plus one clan castle
  troop (the smallest first) while any are left if it carries the castle.
  After its last barrel, when it falls or when its lifetime ends it breaks
  apart and lets out the castle troops left (the siege rule, MISC-7).
  `World.barrels` lists every barrel (tick, launcher, x, y).
- **Totem spell** (SPELL-19): puts a totem down where it lands. The defenses
  with any part within its 5 tiles (and a woken town hall) are stunned for
  1 s and drop their targets; the base's units inside freeze for 1 s and
  drop theirs. The totem never moves or attacks, sets off no trap, alerts
  no clan castle and no spell tower, and loses 334 hit points a second. Every
  defense (ground-only, air-only and both) may target it as one more unit at
  its position (the nearest is still chosen), and splash hits it. Its fall
  costs no troop and does not count toward the end of the battle; it holds
  the eagle artillery's count as 5 housing space.
- **Spirit fox** (MISC-22): a pet that fights near its hero (4.5 tiles, the
  "near" rule) on the ground. When it comes down, and every 6 s after while
  it lives, it hides itself and its hero (if he is up and still has it) for
  `invisible` seconds (3 at level 1, 4 at level 10): no defense or defending
  unit targets them and those on them let go. `World.fox_cloaks` lists
  every cloak (tick, fox, hero or -1).
- **Angry jelly** (MISC-23): a flying pet that hits its hero's target (ground
  and air). For `brainwash` seconds after it comes down (25 at level 1), or
  until its hero falls, its hero goes for defenses (and still fights the
  base's units that come at him), and no defense, defending unit or trap goes
  for the jelly; afterwards it is an ordinary flying pet.
- **Town hall 16 counts and capacities**: from the reference (320 army camp
  space, 11 spell space, 4 hero slots, clan castle 50 + 2 siege machines, 2
  ricochet cannons, 2 multi-archer towers, 3 cannons, 4 archer towers, 325
  walls, the trap counts of town hall 15). The cannon and archer tower counts
  are after merging (two level 21 cannons or archer towers make one of the
  new defenses).

Simplified or assumed (UNVERIFIED unless a source is named):

- Ricochet cannon and multi-archer tower: projectile speeds (12 and 18 tiles
  a second, homing) are made up. The bounce is instant from the impact and
  goes to the nearest unit (the wiki says only "within 3.5 tiles"). A
  multi-archer tower's archers all shoot at the same moment and share one
  wind-up; which archers take the closer of two targets does not matter here.
  Supercharge levels are not modelled.
- Ruin witch: the "not enclosed by walls" rule is read as "reachable without
  breaking a wall"; she does not count toward destruction and does not
  attack defending units; as a clan castle troop she does not fight (the
  wiki: 25 a second on defense). Ruin knight speed: the movement speed page
  does not list it; 14 is taken as 1.75 tiles a second (the usual 12.5 to 1).
- Troop launcher: the start rule leaves out "two 1-housing units close
  together"; the group radius (5 tiles) is made up; barrels land at once (no
  flight time); the decay rate is hit points / lifetime (none given); the
  heal it gives ground units within 1 tile (a hidden wiki stat) is not
  modelled.
- Totem: the landing stun (1 s) is made up (the wiki gives none); it is not
  healed and no spell but damaging ones touches it; the base's units do not
  target it.
- Spirit fox: the 6 s cycle counts from when it comes down, not from the end
  of each cloak.
- Angry jelly: it goes for its hero's target instead of "staying above the
  hero and attacking defenses in range"; range 1.5 tiles is the reference's.
- Equipment: the Stun Blaster (the Dragon Duke's, blacksmith 9) is not
  modelled (only default pieces are); the extra epic equipment levels of town
  hall 16 are not used.
- Default pets: the spirit fox's page recommends the champion and the angry
  jelly's the king, who already have a pet, so neither is a default; they are
  used only when asked for (`pets=`). The Duke keeps the phoenix (town hall
  15 section).
- The env's `FULL_ARMIES[16]` and `CHALLENGE_ARMIES[16]` are made up for
  training (valid for town hall 16), not taken from a source.

## Town hall 17

Numbers: every level row up to town hall 17 and laboratory 15 (pet house 11,
workshop 9, hero hall 11, spell factory 10, barracks 19, blacksmith 10), the
level 17 town hall and its Inferno Artillery, the multi-gear tower, the
firespitter, the giga bomb, the meteor golem and its meteormite, the heroic
spell, the sky wagon, Sneezy and her booger, from the project's reference
tables `reference/stats/*.json` (`scripts/check_reference.py` compares every
one: 10131 values, 0 mismatches). Rules, from wiki page text as recorded in
`reference/SOURCES.md` (Town Hall 17):

| Rule | Wiki page, revision, date |
|---|---|
| DEF-33 Inferno Artillery | `Town_Hall/Inferno_Artillery` 626908, 2026-11-28 |
| DEF-34 Multi-Gear Tower | `Multi-Gear_Tower` 626707, 2026-11-21 |
| DEF-35 Firespitter | `Firespitter` 626611, 2026-11-19 |
| TRAP-9 Giga Bomb | `Giga_Bomb` 626916, 2026-11-28 |
| MISC-24 Meteor Golem and Meteormite | `Meteor_Golem` 626831, 2026-11-26; `Meteor_Golem/Meteormite` 627185, 2026-12-17 |
| MISC-25 Sky Wagon | `Sky_Wagon` 626730, 2026-11-21 |
| MISC-26 Sneezy and Booger | `Sneezy` 627034, 2026-12-07; `Sneezy/Booger` 625695, 2026-10-16 |
| SPELL-20 Heroic Spell | `Heroic_Spell` 626882, 2026-11-27 |

What town hall 17 really added, and what comes later: the reference's town
hall table (`reference/stats/town_halls.json`, entries 17 to 19) gives the
first town hall of every item. At 17: the Inferno Artillery, the multi-gear
tower, the firespitter, the giga bomb, the meteor golem, the heroic spell, the
sky wagon, Sneezy and the Electro Fangs. Not before 18: the revenge tower, the
super wizard tower, the Guardians (they replace the town hall's weapon) and
the greedy raven; not before 19: the spiky tower, the firecracker tower and
the guardian shrine. Those stay out.

Rules followed:

- **Inferno Artillery** (DEF-33): the level 17 town hall's weapon, a defense
  from the start of the battle (troops that go for defenses take the town
  hall; a lightning spell or a totem stuns it). Every 3.5 s it fires a volley
  of four homing fireballs at the nearest attacking units within 12 tiles,
  ground or air, invisible units and miners underground left out (ties: put
  down first): with four or more each takes one, with three the nearest takes
  two, with two each takes two, with one it takes all four; 210 a fireball.
  The first volley comes one wind-up (1.5 s, DEF-3) after a unit is in range.
  Each fireball leaves a fire pool where it hits, for 6.8 s; the attacking
  ground units in a pool burn, the damage a second climbing to 75 with the
  seconds they have spent in fire, faster in several pools (they do not add
  up). No blast when the town hall falls (that is the giga bomb now).
- **Multi-gear tower** (DEF-34): one target at a time (DEF-2), ground and
  air. `long_range` (range 12): 350 every second (level 1). `fast_attack`
  (range 8): bursts of four shots 0.192 s apart, then a 0.383 s pause, 156 a
  shot. The defender sets the mode (`Placement.mode`).
- **Firespitter** (DEF-35): ground and air, range 16, bursts of 20 fireballs
  0.064 s apart (several in one tick when the gap is shorter than a tick),
  then a 1.0167 s pause; 46.03 a fireball. It takes targets only within 75
  degrees either side of where it faces; it faces one of four directions
  (`Placement.facing` 0, 2, 4 or 6; left out: away from the middle of the
  base, like an air sweeper). Each fireball flies along the line from the
  firespitter through its target and hits the first two attacking units on
  it, ground or air, its target or not.
- **Giga bomb** (TRAP-9): the attacker sees it (`Trap.revealed` is true from
  the start). It goes off once attacking units that set off traps of 18
  housing space or more in all (`trap_housing`) are within 3.5 tiles of its
  center, ground and air counted together (checked when one of them moves);
  1 s later every attacking unit within 4.5 tiles, ground and air, takes the
  damage (1100 at level 1) and those left standing are knocked straight away
  from its center (siege machines are not) and look for a new target.
  `World.knockbacks` lists every blast (tick, trap, units pushed).
- **Meteor golem** (MISC-24): range 5, one attack a second on any building
  (5 times the damage on walls), ground and air. Each attack throws a
  meteormite: its damage lands on the buildings around the near point of the
  target, and the golem comes apart into two meteormites of its level with
  half its hit points each, one where the throw landed and one where it
  stood. The one left behind walks straight to the other and when they meet
  they are a meteor golem again (hit points added up, at most the full
  amount) where the thrown one was, which then attacks again. A meteormite
  whose partner fell pairs with the nearest other lone meteormite, or fights
  on (melee, ground only, jumps walls). Coming apart or together loses no
  troop; a meteormite that falls is one troop lost. Defenses, shots in flight
  and the base's units that were after the golem go on with the meteormite
  that stayed; those after either meteormite go on with the golem they
  become (no new wind-up). `World.hurls` lists every throw (tick, golem, x,
  y).
- **Sky wagon** (MISC-25): a flying siege machine (2 tiles a second) that
  goes for defenses, range 5.5. Every 8 s it throws a barrel at its target: 8
  damage (level 1), and out come 2 minions (level 10), a balloon (9) and a
  baby dragon (8) (level 2: 3 minions 11, balloon 10, baby dragon 9), plus
  one clan castle troop it carries (the smallest first). After four barrels
  it breaks apart and lets the castle troops left out (the siege rule); spells
  and healers do nothing to it. Its barrels go in `World.barrels`.
- **Sneezy** (MISC-26): a flying pet. Every 10 s after she comes down she
  sneezes a booger of her level while fewer than two of hers are alive.
  While her hero is up and has her she does not attack and flies after him,
  keeping within 5.5 tiles. Once he is down she goes for defenses (range
  1.5, ground and air) and keeps sneezing.
- **Booger**: flies, goes for any building and fights the base's units
  (ground and air), 4 housing space, sets off no trap and no clan castle.
- **Heroic spell** (SPELL-20): the attacker's units inside its 5 tiles when
  it lands (not siege machines, not a miner underground) get, for 9.75 s
  (level 1): 5 faster on the game's speed scale (a hero or a unit with a
  favourite target half), 34 % less damage taken, and ground units walk over
  walls (they plan and walk like a unit that jumps walls; a unit walking to
  or hitting a wall plans again at once, and plans again when it wears off).
- **Town hall 17 counts and capacities**: from the reference (340 army camp
  space, 11 spell space, 4 hero slots, clan castle 55 + 3 spells + 2 siege
  machines, 1 multi-gear tower, 2 firespitters, 3 ricochet cannons, 3
  multi-archer towers, no cannons, 2 archer towers, no eagle artillery, 325
  walls, 8 giant bombs, 9 seeking air mines, 1 giga bomb).

Simplified or assumed (UNVERIFIED unless a source is named):

- Inferno Artillery: the pool radius (1.5 tiles), the climb to full heat (2 s
  in fire), the fireball speed (10 tiles a second, homing) are made up (the
  wiki gives none). Pools burn ground units only (they lie on the ground); a
  unit out of every pool cools down at once. A fireball whose target fell
  before it landed is lost with its pool (U-11). Its levels 2-5 are one stat
  line in the reference (folded on 2026-11-16).
- Multi-gear tower: `long_range` is the default mode (the wiki names none);
  its shots fly like a cannon's (12 tiles a second, homing; made up).
- Firespitter: the fireballs land at once, the line is 0.5 tiles wide either
  side, they do not scatter far away (the wiki: less accurate), and the
  facing is fixed for the battle.
- Giga bomb: the knockback distance (1 tile) is made up; a pushed ground unit
  stays put if the spot is not open ground; "about a second" is 1 s.
- Meteor golem: the splash radius (1 tile, the wiki gives none), the throw
  landing at once, the rejoin distance (1 tile), the 0.5 s without damage
  after joining ("briefly"), the straight walk back (over walls and through
  buildings) and that what was after it keeps the body as its target are
  made up. Next to its target the halves join again the tick after a throw,
  so it throws every 1.1 s there (one wind-up after joining), and is without
  damage for 0.5 s of each 1.1 s. Against the base's units it fights like a troop and does not come
  apart. A rage or other boost on the golem is not passed on to its halves.
- Sky wagon: barrels land at once at the near point of the target, and hit
  only the target (the reference's assumption); the units come out on a
  small circle there (as from a siege machine).
- Sneezy: her first booger comes 10 s after she does; while her hero is up
  she takes no part in the fight (defenses can still shoot her). Her +1 %
  rage when the hero falls is left out. She is not a default pet (no hero's
  page names her); she comes only when asked for (`pets=`).
- Booger: its level is Sneezy's (the reference's assumption) and its range,
  1 tile, is made up.
- Heroic spell: it acts once, on the units inside when it lands; its speed
  is a haste's (the larger stays; it adds to a rage's) and its damage cut an
  ice block's (the larger stays).
- Equipment: the Electro Fangs (blacksmith 10) are not modelled (only
  default pieces are).
- The env's `FULL_ARMIES[17]` and `CHALLENGE_ARMIES[17]` are made up for
  training (valid for town hall 17), not taken from a source.

## Town hall 18

Numbers: every level row up to town hall 19 and laboratory 17 (rows tagged
`th = 19` or `lab = 17` only come into play at town hall 19), the level 18
and 19 town hall (no weapon), the revenge tower, the super wizard tower, the
three guardians (longshot, smasher, logger) and the greedy raven, from the
project's reference tables `reference/stats/*.json` (`scripts/check_reference.py`
compares every one: 11427 values, 0 mismatches; the guardians against
`buildings.json` `town_hall.guardians`). Rules, from wiki page text as
recorded in `reference/SOURCES.md` (Town Hall 18 and 19):

| Rule | Wiki page, revision, date |
|---|---|
| DEF-36 Guardians | `Guardians` 626342, 2026-11-16; `Longshot` 626895, 2026-11-28; `Smasher` 627071, 2026-12-10; `Logger` 627043, 2026-12-08 |
| DEF-37 Revenge Tower | `Revenge_Tower` 626613, 2026-11-19 |
| DEF-38 Super Wizard Tower | `Super_Wizard_Tower/Home_Village` 626602, 2026-11-19 |
| MISC-27 Greedy Raven | `Greedy_Raven` 627037, 2026-12-07 |

What town hall 18 really added (the reference's town hall table, entry 18):
the revenge tower, the super wizard tower (two level 17 wizard towers merged:
2 wizard towers are left), the guardians in place of the town hall's weapon,
the greedy raven (pet house 12), an eighth air bomb, and higher levels of
what was there. No new troop, spell, siege machine, hero or equipment.

Rules followed:

- **Town hall 18** (DEF-36): from level 18 the town hall has no weapon
  (`weapon.to_level = 17`): it is a plain building, not a defense, that no
  troop that goes for defenses goes for. Its guardian stands at it: the one
  the layout's `mode` on the town hall names (`"longshot"`, the default,
  `"smasher"` or `"logger"`), at its highest level at the base's town hall
  (5 at town hall 18; the smasher 10 at 19).
- **Guardians** (DEF-36): the base's unit, out from the start of the battle
  (like a defending hero, HERO-3): it goes for the attacking units within its
  patrol radius of its post (longshot 17 tiles, smasher 12, logger 14), from
  any distance once it has one, and walks back to its post (also when the
  post is down). Attacking units fight it like a defending hero. Each takes
  30 % of a poison spell's damage (`poison_share`).
  - Longshot: range 11, 810 a hit every 1.8 s (level 5), splash 1 tile that
    hits only the layer of the unit it hits; when she falls she blows up for
    1000 on the attacking units, ground and air, within 3.5 tiles.
  - Smasher: range 1.25, 1260 a hit every 1.8 s (level 5), splash 2.5 tiles
    on ground and air units together (`splash_both`). When the town hall is
    destroyed he is enraged for the rest of the battle: 12 faster on the
    game's speed scale (1.5 tiles a second) and 60 % more damage. When he
    falls he leaves a rage spell for the base where he fell: the rage spell
    tower's (DEF-28: 5 tiles, 18 s, +60 % damage).
  - Logger: range 7, 875 a hit every 2.5 s (level 5). The log lands on its
    target and rolls on 5 tiles (levels 1-3) or 6 (levels 4-5) the way it was
    thrown: every attacking unit, ground or air, within 1 tile of that path
    takes the hit once and is knocked 1 tile along it (a ground unit only onto
    open ground, not a siege machine), and looks again for what to do.
    `World.guardian_logs` lists every log (tick, logger, units hit).
- **Revenge tower** (DEF-37): ground and air, range 11, a defense target from
  the start, but it does nothing until 5 buildings (walls not counted) are
  destroyed. Then stage 1: 450 every 1.2 s (level 1); from 25 destroyed stage
  2: 225 every 0.6 s, each shot bouncing on to the nearest other unit of the
  layer it hit within 2 tiles for 135 (40 % less); from 50 stage 3: every
  0.35 s, bouncing on from that unit to a third for 81. Bounces work like the
  ricochet cannon's (DEF-30) and go in `World.ricochets`.
- **Super wizard tower** (DEF-38): ground and air, range 8, a bolt every
  1.3 s: 377 on its target (level 1) and 150.8 (60 % less) on each of up to
  15 more attacking units within 4 tiles of the target, ground or air
  (invisible ones left out). `World.zaps` lists every bolt (tick, tower,
  units hit, its target first).
- **Greedy raven** (MISC-27): a flying pet, range 8, ground and air. It goes
  for the resource building (gold and elixir mines and storages, dark elixir
  drills and storage: what goblins go for) nearest its hero within 7 tiles
  of him, else for his target, and does five times its damage (325.5 a hit
  at level 10) to resource buildings. Without its hero it goes for resource
  buildings first, like a goblin.
- **Town hall 18 counts and capacities**: from the reference (352 army camp
  space, 11 spell space, 4 hero slots, clan castle 55 + 4 spells + 2 siege
  machines, 1 revenge tower, 2 super wizard towers, 2 wizard towers, 8 air
  bombs, 325 walls).

Simplified or assumed (UNVERIFIED unless a source is named):

- Guardians: the town hall requirement of the longshot's and the logger's
  levels (none given: all five at 18, as the reference counts them); their
  shown speeds turned into tiles a second like every other unit's (x 12.5 /
  100). The wider "alert" radius (longshot 19, smasher 14, logger 15) is not
  used: only the patrol radius. The logger's damage radius (the wiki: "??")
  is 1 tile, and its log lands and rolls at once. The smasher's rage spell
  has the rage spell tower's numbers (the wiki: "like the Spell Tower's").
  Spells that work on the base's units (a lightning spell, an earthquake)
  work on a guardian as on a defending hero.
- Revenge tower: its shots land at once; the bounce reach is the wiki's
  "~2 tiles"; a bounce goes to the nearest other unit of the layer it hit;
  it keeps its target when it changes stage.
- Super wizard tower: the bolt lands at once; it chains to the nearest units
  first (ties: put down first), ground and air alike.
- Greedy raven: "near the hero" is 7 tiles (the mighty yak's reach, MISC-11);
  it is not a default pet (no hero's page names it); it comes only when
  asked for (`pets=`).
- Level rows without a reference value: the stone slammer's level 6 slam
  (`slam_min`, `slam_max`) is level 5's (the wiki marks it uncertain); a
  siege barracks' own damage stays 0.
- Bug fixed with town hall 19 (2026-12-19): the units that come out of
  others had fewer level rows than the units they come out of (golemites 9
  of 16, yetimites 2 of 9, the druid's bear 3 of 7, ruin knights 2 of 5,
  meteormites 2 of 4), so a golemite of a level 10 golem, a yetimite of a
  level 3 yeti, a bear of a level 4 druid or a knight of a level 3 ruin witch
  had the last row's numbers. Every row is now there, from the reference
  (`check_reference.py` compares them). Attacks at town halls 13-17 that
  bring yetis, druids or ruin witches come out differently.
- The env's `FULL_ARMIES[18]` and `CHALLENGE_ARMIES[18]` are made up for
  training (valid for town hall 18), not taken from a source.

## Town hall 19

Numbers: the level 19 town hall and its troops, the guardian shrine, the
spiky tower, the firecracker tower, every level row up to town hall 19 and
laboratory 17 (added with town hall 18, see there), from the project's
reference tables `reference/stats/*.json` (`scripts/check_reference.py`
compares every one: 11659 values, 0 mismatches). Rules, from wiki page text
as recorded in `reference/SOURCES.md` (Town Hall 19):

| Rule | Wiki page, revision, date |
|---|---|
| DEF-36 Guardians (on the guardian shrine) | `Guardian_Shrine` 626872, 2026-11-27; `Guardians` 626342, 2026-11-16 |
| DEF-39 Town Hall troops | `Town_Hall` 626898, 2026-11-28 (its "Town Hall Troops" section); `Version_History/2026` 626855 |
| DEF-40 Spiky Tower | `Spiky_Tower` 627150, 2026-12-16; `Version_History/2026` 626855 (the spin-up) |
| DEF-41 Firecracker Tower | `Firecracker_Tower` 627109, 2026-12-12 |

What town hall 19 really added (the reference's town hall table, entry 19):
two spiky towers, two firecracker towers (each a level 21 archer tower and a
level 7 scattershot merged: no archer towers or scattershots are left), the
guardian shrine, the town hall's own troops, a fifth air defense, a tenth
spring trap, 350 walls, and higher levels of what was there (the smasher to
level 10). No new troop, spell, siege machine, hero, pet or equipment.

Rules followed:

- **Guardian shrine** (DEF-36): a plain 3x3 building (2000 hit points) that
  counts toward destruction; the guardian stands on it from the start of the
  battle and patrols around it as it did around the town hall at 18 (its
  `mode` names the guardian; the longshot without one). A level 19 town hall
  has no guardian; a base without a shrine has none.
- **Town hall troops** (DEF-39): a level 19 town hall holds the troops its
  `mode` names: `"barbarian"` (the default: 15, three at a time), `"archer"`
  (15, four at a time, the last three) or `"wizard"` (4), at their highest
  level at town hall 19 (barbarians 14, archers and wizards 15, the level the
  last two need). They come out like clan castle troops (CC-1, CC-2): one
  group every 0.32 s while an attacking unit that sets off traps is within
  13 tiles of the town hall's center (ground troops for any attacker, ones
  that cannot hit air only for ground attackers), and they chase within 13
  tiles of it. Freezing the town hall does not stop them; troops still
  inside when it falls are lost.
- **Spiky tower** (DEF-40): a defense (troops that go for defenses go for
  it) that never shoots. It wakes 1 s after an attacking unit (an invisible
  one too) first comes within 11 tiles of its center. From then on every hit
  it takes from an attacking unit's own attack (`World._troop_attack`:
  melee, shot or splash; a valkyrie's swing, a bowler's bounce, a stone
  slammer's slam, a sky wagon's barrel) sends that unit a spike for 6 %
  (level 2: 9 %) of the unit's full hit points (`stats.hp`), once the attack
  is over: an electro dragon's chain, spells, fire, auras and equipment
  abilities are not answered, nor is the hit that destroys it. It answers
  while frozen; rage and other boosts do not change the spike.
  `World.spikes` lists every spike (tick, tower, unit, damage).
- **Firecracker tower** (DEF-41): the scattershot's rule (DEF-24) with range
  0-10, a rocket every 1.792 s (537.6 on the target at level 1, then from 365
  down to 190 over the cone, the scattershot's straight-line fall-off), its
  cone reaching ground and air units behind the target whatever the
  target's layer.
- **Town hall 19 counts and capacities**: from the reference (352 army camp
  space, 11 spell space, 4 hero slots, clan castle 60 + 4 spells + 2 siege
  machines, the counts above).

Simplified or assumed (UNVERIFIED unless a source is named):

- Town hall troops: their level is the highest at town hall 19 (the wiki: the
  defender's researched level); the wizards come out one at a time (not
  given); a group comes out every clan castle release interval; they chase
  only within the 13 tiles that bring them out.
- Spiky tower: the spike lands at once (its speed is not given), takes no
  account of a hero's equipment hit points, and the spin-up starts from the
  first attacking unit within 11 tiles, even one it does not hit. Hero
  equipment that modifies basic attacks (answered in the game) is not
  modelled anyway.
- Firecracker tower: its rocket flies like the scattershot's rock (5 tiles a
  second, homing; made up), and the fall-off shape is the scattershot's
  UNVERIFIED straight line. The 2026-12-08 change that stops both hitboxes
  hurting a unit within 1 tile is how the simulator always worked (one
  hitbox by distance).
- Generated bases: on a crowded town hall 19 map a trap with no free tile
  makes the generator draw the base again (before, such a trap was left
  out; no stored base of town halls 1-18 changes).
- The env's `FULL_ARMIES[19]` and `CHALLENGE_ARMIES[19]` are made up for
  training (valid for town hall 19), not taken from a source.

