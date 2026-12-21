# Attack mechanics reference (home village, Town Hall 1-10)

How the real game behaves during an attack, written as rules an engineer can
implement. Numbers live in `reference/stats/`; this file is about behavior.
Researched 2026-12-15.

## Read this first: how far to trust it

**Web access worked only in part.** The Clash of Clans wiki on Fandom refused
automated reading (HTTP 402) and the Internet Archive was unreachable, so no
Fandom page was read directly. Fandom pages are cited only where a search
engine's summary of the page stated the rule, and are marked "(summary only)".
Official Supercell posts, the Spanish wiki on wiki.gg, GitHub and a few guide
sites could be read.

Because the wiki was mostly out of reach, two other sources carry much of this
document. Both are unofficial and you should know what they are:

- **[D26] Game data tables, client version 18.200.9.** The game's own
  configuration tables (`globals.csv`, `buildings.csv`, `characters.csv`,
  `traps.csv`, `spells.csv`, `projectiles.csv`, `obstacles.csv`, `heroes.csv`),
  extracted from the client by the community and published at
  <https://github.com/Enjoyop2/Clash-of-Clans-data-assets/tree/HEAD/v18.200.9/logic>.
  It was the newest version there on the research date. It lists Town Hall
  levels up to 18, so it predates the November 2026 update. **[D17]** is the
  same repository's `v9.256.20` (late 2017), used to see what changed.
- **[R17] A community reconstruction of the game's logic code, version 9.256
  (late 2017)**: <https://github.com/Mimi8298/Supercell.Magic>, folder
  `Supercell.Magic.Logic`. It is decompiled, not Supercell's source. It is nine
  years old, and a few functions are visibly mis-reconstructed (noted where it
  matters). It is the only source found for the *algorithms* (target choice,
  pathfinding, timing). Where a constant it uses still has the same value in
  [D26], the rule is more likely to be current.

Confidence tags:

- **[confirmed]**: stated by an official Supercell post, or by two independent
  sources that agree (for example today's data tables plus a wiki).
- **[likely]**: one good source (data tables, the reconstruction, or a wiki),
  consistent with what players widely report.
- **[unsure]**: sources conflict, the only source is old or looks faulty, or
  it is my inference. Each of these is also in "Open questions".

Units: distances in tiles, times in seconds. In the data tables distances are
hundredths of a tile and times are milliseconds. Inside the game one tile is
512 units and positions are integers [R17].

Source keys used below:

| Key | Source |
|---|---|
| D26, D17 | data tables, see above |
| R17 | logic reconstruction, see above; file names given per rule |
| SC-2020-12 | Supercell, "Coming soon" update notes, 2 Dec 2020: <https://supercell.com/en/games/clashofclans/blog/game-updates/coming-soon> |
| SC-2024-02 | Supercell, February 2024 patch notes: <https://supercell.com/en/games/clashofclans/blog/release-notes/february-2024-update-patch-notes/> |
| SC-2025-08 | Supercell, Spring Trap rework, 22 Aug 2025: <https://supercell.com/en/games/clashofclans/blog/news/upcoming-changes-to-spring-trap-th-weapon-level-removal> |
| SC-2026-11 | Supercell, November 2026 release notes: <https://supercell.com/en/games/clashofclans/blog/release-notes/the-clash-of-titans-update-is-rolling-out/> |
| SC-HERO | Supercell, "Introducing Hero Equipment" (seen as a search summary only): <https://supercell.com/en/games/clashofclans/blog/news/introducing-hero-equipment> |
| ES-WB | Spanish wiki, Wall Breaker, edited 31 Jan 2024: <https://clashofclans.wiki.gg/es/wiki/Rompemuros> |
| ES-MORTAR | Spanish wiki, Mortar, edited 22 Jan 2024: <https://clashofclans.wiki.gg/es/wiki/Mortero> |
| ES-BALLOON | Spanish wiki, Balloon, edited 3 Feb 2024: <https://clashofclans.wiki.gg/es/wiki/Globo_bomb%C3%A1stico> |
| ES-TRAPS | Spanish wiki, Traps, edited 24 Jan 2022: <https://clashofclans.wiki.gg/es/wiki/Trampas/Aldea> |
| F-WALLS | Fandom, a Walls page (summary only; the search engine did not say which Walls page): <https://clashofclans.fandom.com/wiki/Walls> |
| F-TRAPS | Fandom, Traps (summary only): <https://clashofclans.fandom.com/wiki/Traps> |
| F-WB | Fandom, Wall Breaker (summary only): <https://clashofclans.fandom.com/wiki/Wall_Breaker> |
| F-MORTAR | Fandom, Mortar (summary only): <https://clashofclans.fandom.com/wiki/Mortar> |
| F-FLAMMY | Fandom, Flammy's Strategy Guides, Advanced Base Defense (summary only): <https://clashofclans.fandom.com/wiki/Flammy%27s_Strategy_Guides/Advanced_Base_Defense> |
| G-APP4VN | Guide dated 23 Aug 2017 on deploy zones: <https://www.app4vn.com/archives/13588> |
| G-THERIA-WB | Theria Games Wall Breaker guide, 19 May 2025: <https://theriagames.com/clash-of-clans/guides/wall-breakers> |
| G-COCMAP-CC | cocmap.com Clan Castle page (summary only): <https://cocmap.com/wiki/units/Clan_Castle> |
| G-COCMAP-TESLA | cocmap.com Hidden Tesla page (summary only): <https://cocmap.com/coc/unit/buildings/hidden-tesla-home-village> |
| G-BLOXODES | bloxodes.com spell and defense pages (summary only): <https://bloxodes.com/wiki/clash-of-clans/spells> |
| N-2015 | News reports of the December 2015 sneak peek (44x44 map): <https://gamezone.com/news/clash-of-clans-update-sneak-peek-5-larger-village-map-3430340> |

---

## 1. Map and deployment

- **MAP-1 [confirmed]** Buildings can be placed on a 44 x 44 tile square. It was
  40 x 40 until the December 2015 update. Sources: N-2015; R17
  `LogicLevel` (play area is tiles 3..46 of the level).
- **MAP-2 [likely]** The level itself is 50 x 50 tiles: the 44 x 44 buildable
  square plus a ring 3 tiles wide on every side where nothing can be built.
  Attackers can be dropped anywhere on the 50 x 50, so the outer ring is always
  deployable. In this project's coordinates (0..44 on the buildable square) the
  deployable area runs from -3 to 47. Sources: R17 `LogicLevel`,
  `LogicPlaceAttackerCommand`; SC-2024-02 mentions troops "more than 3 tiles
  outside the play area".
- **MAP-3 [likely]** No-deploy zone ("red zone"): a troop cannot be dropped on a
  tile if any tile in the 3 x 3 block centred on it is covered by a live,
  non-hidden building. In other words each building footprint grown by 1 tile
  on every side, with square corners. Sources: R17 `LogicTileMap.IsValidAttackPos`
  (its loop bounds look mis-reconstructed; read literally it tests only the four
  diagonal neighbours, which gives the same result for any building 2 x 2 or
  larger); G-APP4VN.
- **MAP-4 [likely]** Walls create the zone too, the same 1 tile. Sources: R17
  (walls are buildings and are not excluded); F-FLAMMY (single spread-out wall
  pieces create a large no-spawn zone); G-APP4VN (buildings and walls have the
  zone). No source read says otherwise for the home village, but none is
  official, and the literal R17 code would leave the four orthogonal neighbours
  of an isolated single wall piece deployable. Implement the full 1-tile ring
  around walls; see Open questions.
- **MAP-5 [confirmed]** Traps create no zone, and troops can be dropped directly
  on a hidden trap. Sources: ES-TRAPS; F-TRAPS; R17 `LogicTrap.IsPassable`.
- **MAP-6 [likely]** Hidden Teslas create no zone while hidden (troops can be
  dropped on top of one). Sources: R17 `IsValidAttackPos` skips buildings whose
  data says hidden; G-APP4VN; a Theria guide (summary only). R17 skips them even
  after they are revealed; that part is **unsure**.
- **MAP-7 [confirmed]** Decorations and obstacles (trees, rocks) do not block
  deployment and attackers walk through them. This changed on 27 Feb 2024;
  before that they blocked both. Sources: SC-2024-02; D26 `obstacles.csv` and
  `decos.csv` (`IsFadedAndPassableInCombat`).
- **MAP-8 [likely]** The zone is recomputed from the buildings still standing.
  When a building or wall is destroyed its footprint and its margin open up at
  once, so troops can be dropped deep inside a base late in an attack. There is
  no rule that closes small enclosed gaps: any tile whose 3 x 3 block is free of
  buildings is deployable, even in the middle of the base. Sources: R17
  `LogicBuilding.IsPassable`, `DeathEvent`; G-APP4VN (gaps between walls and
  buildings let troops in).
- **MAP-9 [likely]** The troop appears at the exact point tapped, with no
  snapping to a tile and no random offset. The point must also be walkable (not
  inside the solid core of an object, see U-7). Source: R17
  `LogicPlaceAttackerCommand`.
- **MAP-10 [likely]** Spells can be cast anywhere on the 50 x 50 level,
  including on top of buildings and inside the red zone. Source: R17
  `LogicCastSpellCommand`. Widely known.
- **MAP-11 [unsure]** Deployment rate. The game logic has no limit: each drop is
  a command executed on a 16 ms step, and several fingers can drop several
  troops in the same step. Holding a finger down repeats drops at a client-side
  rate that was not found in any source. Since November 2026 "Squads" (Town
  Hall 8 and up) drop a fixed group with one tap. Sources: R17; SC-2026-11.
- **MAP-12 [confirmed]** Timing: 30 s to look at the base, then 180 s of attack.
  The first drop of anything (troop, spell, hero, clan castle) ends the 30 s
  early and starts the 180 s. Sources: D26 `ATTACK_LENGTH_SEC`,
  `ATTACK_PREPARATION_LENGTH_SEC`; R17 `LogicGameMode.EndAttackPreparation`.
- **MAP-13 [likely]** The attack ends at the first of:
  1. the clock reaches zero;
  2. every counted building (SCORE-1) is destroyed;
  3. the attacker can do no more damage: no living attacker that deals damage
     is on the field (Healers alone do not count), nothing is left to deploy
     (troops, damaging spells, clan castle troops, heroes), and no damaging or
     summoning spell is still running;
  4. the player ends the battle.
  The check runs when something dies or a spell finishes; there is no extra
  delay. Whether undeployed non-damaging spells (Heal, Rage) keep it alive: R17
  says no. Source: R17 `LogicLevel.UpdateBattleStatus`.
- **MAP-14 [likely]** Heroes and the attacker's clan castle follow the same zone
  rule as troops. Source: R17 `LogicPlaceHeroCommand`,
  `LogicPlaceAlliancePortalCommand`.

## 2. Scoring

- **SCORE-1 [confirmed]** Destruction counts buildings only. Walls and traps do
  not count and need not be destroyed for 100%. Decorations and obstacles do not
  count. Sources: F-WALLS; F-TRAPS; ES-TRAPS; R17 `LogicLevel.GetBuildingCount`.
- **SCORE-2 [likely]** Every counted building has equal weight: one Builder's Hut
  counts as much as the Town Hall. Counted: anything that is a building with hit
  points and is not a wall, so the Town Hall, Clan Castle, Builder's Huts, Army
  Camps, Barracks, Laboratory, storages, collectors, every defense including
  Hidden Teslas, and buildings under upgrade. Source: R17 `GetBuildingCount`,
  `UpdateBattleStatus`. One low-quality site claims the percentage is weighted
  by hit points (<https://cyberpost.co/how-are-clan-wars-calculated/>); implement
  equal weight.
- **SCORE-3 [likely]** The percentage is an integer: `100 - floor(100 * alive /
  total)`. Destroyed share is therefore rounded up: 37 of 75 destroyed (49.3%)
  shows 50%. It never goes down. Source: R17 `UpdateBattleStatus`.
- **SCORE-4 [confirmed]** Stars: one for 50% or more, one for destroying the Town
  Hall, one for 100%. Sources: R17 `LogicBattleLog.GetStars`; Fandom strategy
  guide (summary only); universal.
- **SCORE-5 [likely]** On timeout, or when the army is dead, the result is the
  stars and percentage at that moment. Shots already in the air when the battle
  ends do not count. Source: R17 `SetBattleOver` (simulation stops ticking).
- **SCORE-6 [unsure]** The unrebuilt Clan Castle ruin (every base has it until
  the owner rebuilds it at Town Hall 3) is a "locked" building. R17 counts
  locked buildings inconsistently (in the alive count but not the total).
  Whether the ruin counts, and whether troops target it, was not settled.

## 3. Units, time and geometry

- **U-1 [confirmed]** Speed: the number shown in the game and on wikis, divided
  by 8, is tiles per second. The data tables store it as hundredths of a tile
  per second (shown value x 12.5): Archer 24 is stored as 300 and moves 3
  tiles/s, Giant 12 is 150, Goblin 32 is 400. Sources: D26 `characters.csv`
  against the shown speeds already in this project's `troops.toml` (Archer 24,
  Giant 12); R17 `LogicCharacterData`.
  Note for the stats worker: D26 has Barbarian at 220 (2.2 tiles/s), up from 200
  in every earlier version checked.
- **U-2 [likely]** Movement uses integers and loses a little: speed is truncated
  to whole units per 16 ms step, so nominal 2 tiles/s is really 1.95 and 3 is
  2.93. Source: R17 `LogicMovementSystem.SetSpeed`.
- **U-3 [likely]** Time steps: movement, projectiles, spells and player commands
  advance every 16 ms. Combat timers, target searches and trap delays advance
  every 64 ms (every fourth step). Everything is deterministic integer math, so
  the same inputs replay identically. Source: R17 `LogicTime`,
  `LogicGameObjectManager`. Not checked against the 2026 client.
- **U-4 [likely]** Troops do not collide. Any number can stand on one point.
  Groups look spread out only because each troop picks a slightly different
  place to stand (TGT-6). Source: R17 `LogicMovementComponent` (no separation
  code; the `MovementOffset` data is unused).
- **U-5 [likely]** Hit points are integers stored at 100x. Damage per hit is
  DPS x attack interval, kept to a hundredth of a point and rounded down. A unit
  dies when it reaches exactly 0. Shown HP is rounded up. Source: R17
  `LogicHitpointComponent`, `LogicGamePlayUtil.DPSToSingleHit`.
- **U-6 [likely]** Buildings are not solid to the edge of their footprint. The
  solid core is the footprint shrunk by half a tile on every side (a full tile
  for the 4 x 4 Army Camp). Walls are solid over their whole tile. Ground troops
  walk through the rim. Consequences:
  - two buildings placed side by side leave a 1-tile corridor between them;
  - a building touching a wall leaves a half-tile corridor;
  - two wall pieces that touch only at corners can be passed diagonally.

  | Footprint | Solid core | Examples |
  |---|---|---|
  | 4 x 4 | 3 x 3 | Town Hall |
  | 4 x 4 | 2 x 2 | Army Camp |
  | 3 x 3 | 2 x 2 | Cannon, Archer Tower, Mortar, Air Defense, Wizard Tower, storages, collectors, Barracks, Clan Castle, Laboratory |
  | 2 x 2 | 1 x 1 | Builder's Hut, Hidden Tesla, Air Sweeper, Inferno Tower |
  | 1 x 1 | 1 x 1 | Wall |

  Sources: R17 `LogicTile.RefreshSubTiles`, `LogicBuilding.PassableSubtilesAtEdge`;
  D26 `buildings.csv` columns `Width` and `BuildingW`. Passability is stored on
  a grid of half tiles (100 x 100).
- **U-7 [likely]** Attack range of a ground troop against a building is measured
  from the troop's position to the nearest point of the building's solid core
  (U-6), and must be strictly less than the range. So a Barbarian (range 0.4)
  stands inside the footprint rim, and an Archer (3.5) can stand at most 3.0
  tiles from the footprint edge of a 3 x 3 building. For flying troops, and for
  anything shooting at a troop, range is centre to centre and the test is
  `distance <= range + 0.5 tile`. Source: R17
  `LogicCombatComponent.IsInRange`, `CalculateDistance`.
- **U-8 [likely]** Attacks have a wind-up. A unit that comes into range does not
  hit at once: the first hit lands one wind-up later, then hits repeat at the
  attack interval. Wind-up is the whole interval when the interval is 1.5 s or
  less, otherwise 1.5 s (the rest is recovery after the hit). So a Barbarian's
  first hit comes 1.0 s after arriving, a Giant's 1.5 s after arriving and then
  every 2.0 s. Once a swing has started it completes even if the target moves
  out of range. Three units have a shortened first wind-up
  (`NewTargetAttackDelay`): Balloon first bomb 0.75 s after arriving, Valkyrie,
  Bowler. Sources: R17 `LogicCombatComponent.Tick`, `LogicAttackerItemData`;
  D26 `characters.csv`. ES-BALLOON records a December 2016 change to the
  Balloon's first-attack timing.
- **U-9 [likely]** After its target dies a troop (not a hero) idles for a random
  0.2 to 1.0 s before looking for the next one, and target searches run at most
  once per 0.5 s per unit. Source: R17 `LogicCombatComponent.RefreshTarget`.
- **U-10 [confirmed]** Damage multipliers against a favourite target: Goblin x2
  against resource buildings (which include the Town Hall and Clan Castle),
  Wall Breaker x40 against walls. Giants, Balloons and Hog Riders get no bonus;
  their preference only steers them. Sources: D26 `PreferedTargetDamageMod`,
  `SecondaryTargetingClass`; ES-WB.
- **U-11 [likely]** Melee damage is applied on the hit. For a ranged attacker the
  damage amount is fixed when the shot leaves and applied when it arrives. A
  single-target shot whose target died in the meantime is wasted. Source: R17
  `LogicProjectile`.

## 4. Troop targeting

- **TGT-1 [confirmed]** Troops with no favourite (Barbarian, Archer, Wizard,
  Dragon, P.E.K.K.A, Minion, Valkyrie and so on) go for the nearest building of
  any kind. Walls are never chosen as a goal except by Wall Breakers.
  Sources: universal; ES-BALLOON, ES-WB (behavior once the favourite is gone);
  R17 `LogicCombatComponent.SearchTarget`.
- **TGT-2 [confirmed]** Troops with a favourite consider only that class while
  any of it stands, and ignore everything else, including defending troops and
  heroes that are attacking them:
  - Giant, Balloon, Hog Rider, Golem: defenses. The Clan Castle is not a
    defense. The Town Hall is not a defense below Town Hall 12. Traps are not.
    A Hidden Tesla counts only once revealed.
  - Goblin: resource buildings: mines, collectors, storages, and also the Town
    Hall and Clan Castle.
  - Wall Breaker: walls (section 5).
  - Lava Hound: Air Defenses specifically.

  When none of the favourite class is left they behave like TGT-1.
  Sources: D26 `PreferedTargetBuildingClass`, `BuildingClass`,
  `SecondaryTargetingClass`; ES-BALLOON; R17 `IsPreferredTarget`.
- **TGT-3 [likely]** "Nearest" is measured from the troop's position to the
  nearest point of the building's solid core (U-6) for ground troops, and centre
  to centre for flying troops. Source: R17 `CalculateDistance`. In 2017 moving
  troops used a cruder whole-tile centre distance
  (`MOVING_UNITS_USE_SIMPLE_SELECT` true); in D26 that switch is false, so the
  precise measure applies today.
- **TGT-4 [likely]** A ground troop does not simply take the nearest. It takes
  the 3 nearest candidates (`TARGET_LIST_SIZE`; it was 5 in 2017) and then:
  1. if one of them is already within attack range, takes the first such
     (nearest first), without moving. This is how Archers shoot a building over
     a wall;
  2. otherwise computes the real walking path to each and takes the lowest
     `path length + 7 tiles for every wall piece the path crosses`.

  So a building just behind a wall loses to a slightly farther one in the open,
  but if all three nearest are behind walls the troop goes through. Flying
  troops take the single nearest. Ties go to the nearer, then to the object
  created first. Sources: R17 `LogicTargetList.EvaluateTargets`,
  `LogicMovementComponent.EvaluateTargetCost` (the 7 tiles is hard-coded 3584
  units in 2017); D26 `TARGET_LIST_SIZE` = 3, `MAX_TARGET_LIST_SIZE` = 6 and
  `EXTRA_TARGET_PATH_COST_PENALTY` = 5 are newer constants whose exact use was
  not seen.
- **TGT-5 [likely]** Defending troops (clan castle troops, heroes, skeletons) are
  ordinary candidates for TGT-1 troops: one that is nearer than the nearest
  building gets attacked. They are never candidates for TGT-2 troops. Source:
  R17 `SearchTarget`, `LogicGameObjectFilter`.
- **TGT-6 [likely]** Where the troop stands. The troop walks to an "attack
  position", not to the building: a point just inside attack range (range minus
  1/16 tile) from the solid core, picked from points spaced about a tile apart
  around the core as the one closest to the troop. Positions in a different
  walled compartment from the troop are penalised. For a troop's first target
  there is no randomness, so troops dropped on one spot stack on one point. For
  later targets a small random offset is added, which is what spreads a group
  around a building. Ranged troops therefore stop at their full range from the
  core and do not walk closer. Source: R17
  `LogicMovementComponent.FindGoodAttackPosAround`; D26
  `USE_ATTACK_POS_RANDOM_ON_1ST_TARGET` false, `TIGHTER_ATTACK_POSITION` true,
  `BLOCKED_ATTACK_POSITION_PENALTY` 6.
- **TGT-7 [likely]** Troops keep a target until it is destroyed. They do not
  switch to a closer building on the way. The exceptions:
  - the target is destroyed (then U-9);
  - 6 s pass without the troop being in range of it (`FORGET_TARGET_TIME`
    6000): it searches again. This is the only way a troop that is walking
    notices a newly opened gap or a newly exposed building;
  - any wall piece anywhere is destroyed while the troop's current target is a
    wall: it searches again after 0 to 0.8 s (PATH-5);
  - a Jump Spell starts or stops affecting it;
  - a Hidden Tesla pops up with the troop in its range;
  - it is alerted by defending troops (TGT-8);
  - it is frozen.

  Sources: R17 `RefreshTarget`, `ForceNewTarget`, `LogicHitpointComponent.WallRemoved`;
  D26 `FORGET_TARGET_TIME`.
- **TGT-8 [likely]** Distraction by defenders. When a defending troop or hero
  hits an attacker, every attacking troop within 7 tiles of the victim that has
  no favourite and is not already fighting a unit is alerted for 1 s. An alerted
  troop drops its building and prefers defending units within 7 tiles of
  itself. Sources: R17 `StartAllianceAlert`; D26 `ALLIANCE_ALERT_RADIUS` 700,
  `CHAR_VS_CHAR_RADIUS_FOR_ATTACKER` 7; G-COCMAP-CC (troops with no favourite
  attack clan castle troops before buildings once aware of them).
- **TGT-9 [likely]** There is no logic that shares targets out across a group.
  Troops in the same place make the same choice. Random choice happens only
  between moving targets at nearly equal distance. Source: R17
  `EvaluateTargets`.
- **TGT-10 [likely]** Ranged troops shoot over walls: a building within range
  across a wall is attacked from outside (TGT-4 step 1). Sources: universal
  play experience; the Fandom Clan Capital walls page (summary only) says a gap
  between wall and building is needed to stop ranged units hitting the building
  directly, which describes the same behavior in another game mode. R17 also
  contains a wall line-of-sight test for troops lacking an `AttackOverWalls`
  flag, but no data table read has that column, so it is not specified here.
- **TGT-11 [likely]** Headhunter (Town Hall 12): goes for the base's heroes
  above everything while any is left, even under attack, jumping walls, and
  does 4 times her damage to them; with no hero left she is a troop with no
  favourite target. Her hits poison the unit hit: slower, attacking less
  often, a little damage that wears off quickly. Source: wiki `Headhunter`
  (revision 627146).
- **TGT-12 [likely]** Royal Champion (Town Hall 13): goes for defenses (an
  awake town hall weapon is one, the clan castle is not), jumping walls, but
  unlike other defense-targeting troops she attacks defending heroes and clan
  castle troops that come at her. Source: wiki `Royal_Champion` (revision
  626494, 2026-11-18).

## 5. Walls and pathfinding

- **PATH-1 [likely]** Ground troops path with A* over the tile grid, 8 directions,
  cost 100 per straight step and 141 per diagonal, then refine on the half-tile
  grid. If nothing solid lies on the straight line to the destination they just
  walk straight. Buildings' solid cores are impassable (U-6). Source: R17
  `LogicPathFinderNew`.
- **PATH-2 [likely]** Walls are not impassable to the path search; a wall piece
  is a very expensive tile. Cost of one piece, in units where a tile of walking
  is 100: `1000 + 3000 x (hp / max hp)`, plus a fixed per-piece random 0 to 255.
  That is about **40 tiles of walking for a full-health piece, falling to about
  10 as it nears destruction**. The health part is cut by a quarter while the
  piece is "selected" (some troop chose it within the last 4 s), so troops
  converge on a piece another troop already picked and on damaged pieces.
  Per-unit multipliers on the wall cost: normal attackers x1, Wall Breakers
  x0.5, wall jumpers x1/16. Sources: R17 `LogicBuilding.PathFinderCost`,
  `LogicMovementSystem.MoveTo`; D26 `WALL_COST_BASE` 1000, `SELECTED_WALL_TIME`
  4000 and Wall Breaker `WallMovementCost` 128 (out of 256) all agree with the
  2017 code.
- **PATH-3 [likely]** The detour rule, combining PATH-2 and TGT-4: once a target
  is chosen, the troop walks around a wall whenever the way around is less than
  roughly 40 tiles longer per full-health piece it would otherwise break (10 to
  40 depending on wall health). In practice a troop goes through a wall only
  when its target is fully enclosed or the opening is very far away. The choice
  *between* targets uses the much smaller 7 tiles per piece (TGT-4). The exact
  A* cost in R17 also folds a distance term into each step, which may be a
  decompilation artefact, so treat 40 as approximate.
- **PATH-4 [likely]** When the chosen path crosses a wall, the troop walks to
  the first wall piece on the path and that piece becomes its current target.
  It attacks the piece with its normal damage (walls take full damage from
  everyone). The original target is remembered. Source: R17
  `LogicMovementSystem.CheckWall`, `LogicCombatComponent.ObstacleToDestroy`; D26
  `REMEMBER_ORIGINAL_TARGET` true.
- **PATH-5 [likely]** When any wall piece anywhere is destroyed, every troop
  whose current target is a wall drops it and searches again after a random 0
  to 0.8 s. That is how a group hammering different pieces all pour through the
  first hole. Troops that are merely walking are not told; they keep their path
  until they reach their target or the 6 s rule of TGT-7 fires. Source: R17
  `LogicHitpointComponent.WallRemoved`; D26 `RETARGET_AFTER_DESTROYING_WALL`
  false (a newer switch whose code was not seen).
- **PATH-6 [likely]** Destroyed buildings become walkable at once.
- **PATH-7 [likely]** Wall Breaker target choice. It looks at the nearest
  buildings (not walls) within 25 tiles, nearest first, up to 50 of them, paths
  to each, and picks the first building whose path is blocked by a wall. Its
  target is the first wall piece on that path. Buildings it can reach without
  crossing a wall are skipped: this is the "goes for the nearest enclosed
  building" rule, and why walls that enclose nothing, or a compartment with a
  gap, do not attract it. If that search finds nothing it takes the nearest
  wall piece that has at least two neighbouring wall pieces. If there are no
  walls it acts as a normal troop. It changes target only when its wall piece
  is destroyed. The "smart" search is skipped when more than 30 wall-seeking
  units are alive. Sources: R17 `GetBestWallToBreak`, `SelectWall`; D26
  `WALL_BREAKER_SMART_RADIUS` 2500, `WALL_BREAKER_SMART_CNT_LIMIT` 30,
  `WALL_BREAKER_USE_ROOMS` false; ES-WB and G-THERIA-WB (needs at least 3
  connected pieces protecting a building; open compartments are skipped); F-WB.
  History from ES-WB: decoy-avoiding targeting since 12 March 2013; reworked for more
  consistent targeting on 26 October 2020. The 2017 code predates that rework.
- **PATH-8 [unsure]** Wall Breaker blast. It attacks once and dies. D26 gives a
  blast radius of 0.8 tile centred on the target wall piece, which reaches that
  piece and the 8 pieces touching it, at x40 damage to walls and x1 to
  buildings. Wikis say the radius is 2 tiles (ES-WB). Implement the data value;
  see Open questions. Since 26 October 2020 it also deals a small death damage
  in a 1.5 tile radius (D26 `DieDamageRadius`; ES-WB).
- **PATH-9 [likely]** Jump Spell: walls inside it cost about one tile to cross
  and are jumped; troops attacking a wall inside it retarget. Earthquake Spell
  damages walls heavily (SPELL-8). Sources: R17 `LogicLevel.AreaJump`; D26
  `USE_WALL_WEIGHTS_FOR_JUMP_SPELL`.
- **PATH-10 [confirmed]** Units that ignore walls: all flying units; Hog Riders
  (jump); Miners (tunnel); defending clan castle troops (jump). Sources: D26
  `IsFlying`, `IsJumper`, `ENABLE_DEFENDING_ALLIANCE_TROOP_JUMP`; G-COCMAP-CC;
  universal.

## 6. Defenses

Facts that apply to every defense first, then one line per defense.

- **DEF-1 [likely]** A defense targets the nearest enemy unit it is allowed to
  hit (ground, air or both) whose centre is within `range + 0.5 tile` of the
  defense's centre and outside its minimum range. Source: R17 `SearchTarget`,
  `IsInRange`. The extra half tile is from 2017 code and unverified today.
- **DEF-2 [likely]** It stays on that unit until the unit dies or leaves range.
  It does not switch to a closer or more dangerous unit. Then it picks the
  nearest again (searches at most every 0.5 s). Source: R17 `RefreshTarget`.
- **DEF-3 [likely]** The first shot at a new target comes one wind-up after
  acquiring it (U-8): Cannon 0.8 s, Archer Tower 0.5 s, Air Defense 1.0 s,
  Wizard Tower 1.3 s, Mortar 1.5 s then every 5 s. Splash defenses (Mortar,
  Wizard Tower, Bomb Tower) keep their firing rhythm when they change target
  rather than starting over. Sources: R17 `Tick`; D26 `AttackSpeed`,
  `RESTART_ATTACK_TIMER_ON_AREA_DAMAGE_TURRETS` false; ES-MORTAR (17 April 2013:
  the Mortar moves to a new target instead of restarting its cycle).
- **DEF-4 [likely]** Shots travel. Speeds from D26 `projectiles.csv`:

  | Defense | Shot speed (tiles/s) | Follows target |
  |---|---|---|
  | Cannon | 12 | yes |
  | Archer Tower | 18 | yes |
  | Air Defense | 8 | yes |
  | Mortar | 5 | no |
  | Wizard Tower | 5 | no |
  | Bomb Tower | 8 | no |
  | X-Bow | 23 to 25 | yes |
  | Hidden Tesla, Inferno Tower | no projectile, instant | - |

  A shot that follows its target cannot miss. A shot that does not is aimed at
  where the target stood when it was fired and explodes there, so a troop that
  walks on is missed entirely. A Mortar shell fired at 11 tiles is in the air
  2.2 s. Sources: D26 `Speed`, `DontTrackTarget`; R17 `LogicProjectile`;
  ES-MORTAR (moving troops dodge the shell).
- **DEF-5 [likely]** Splash does full damage, with no fall-off, to every enemy
  unit whose centre is within the radius of the impact point, but only units on
  the same layer as the original target: a shot fired at a ground unit never
  hurts flying units and the reverse. Radii: Mortar 1.5, Wizard Tower 1.0, Bomb
  Tower 1.5. Sources: R17 `LogicLevel.AreaDamage`; D26 `DamageRadius`.
- **DEF-6 [confirmed]** Cannon: ground only, range 9, one shot per 0.8 s.
  Sources: D26; this project's `buildings.toml` (taken from wiki values) agrees.
- **DEF-7 [likely]** Archer Tower: ground and air, range 10, one shot per
  0.5 s. Source: D26. This project's table agrees on the range but has 1.0 s.
- **DEF-8 [confirmed]** Mortar: ground only, range 4 to 11 (cannot hit anything
  within 4 tiles), one shell per 5 s, splash 1.5. Sources: D26; F-MORTAR;
  ES-MORTAR.
- **DEF-9 [likely]** Air Defense (Town Hall 4): air only, single target,
  range 10, one shot per 1.0 s. Source: D26.
- **DEF-10 [likely]** Wizard Tower (Town Hall 5): ground and air, range 7,
  one shot per 1.3 s, splash 1.0. Source: D26.
- **DEF-11 [unsure]** Air Sweeper (Town Hall 6): air only, no damage, range 1 to
  15. It faces a fixed direction set by the defender (8 possible directions)
  and only acts on units inside its arc. It fires a gust every 5 s that pushes
  flying units back 1.6 tiles at level 1, up to 4.0 at level 7. Arc width: D26
  says 105 degrees, wikis say 120. Sources: D26 `TargetingConeAngle`,
  `AimRotateStep`, `ShockwavePushStrength`; a wiki copy at 1337wiki (summary
  only).
- **DEF-12 [likely]** Hidden Tesla (Town Hall 7): invisible, untargetable and
  immune to all damage until revealed. Revealed when an attacking unit comes
  within 6 tiles of its centre (checked about twice a second). Then ground and
  air, range 7, one hit per 0.6 s, instant. It counts toward destruction even
  if never revealed. Sources: D26 `TriggerRadius` 600; R17
  `LogicBuilding.UpdateHidden`; G-COCMAP-TESLA.
- **DEF-13 [likely]** All Hidden Teslas also reveal when destruction reaches
  51%. D26 has the constant (`HIDDEN_BUILDING_APPEAR_DESTRUCTION_PERCENTAGE`
  50, read as "more than 50") and G-COCMAP-TESLA describes a 51% rule. Read
  directly on 2026-12-17: the Fandom page `Hidden_Tesla/Home_Village` (revision
  626599, edited 2026-11-19) says in four places that a tesla appears "when a
  ground or air unit gets close, or when 51% of the base is destroyed", and
  adds: "If all revealed buildings are destroyed before reaching 51% (which is
  possible in certain Attack Challenges), any unrevealed Hidden Teslas will not
  reveal themselves, and all attacking units will remain in place if there are
  no other targets remaining." The same page: "The Hidden Tesla forces to
  retarget all units if revealed", and (MAP-6) "Hidden Teslas do not expand
  your no-spawn zone, meaning that troops can be placed directly on top of a
  Hidden Tesla"; one being upgraded, which is visible, "still keeps the demerit
  of being unable to cause a no-spawn zone". My recollection that the rule was
  removed around 2015-2016 was wrong.
- **DEF-14 [likely]** Bomb Tower (Town Hall 8): ground only, range 6, one bomb
  per 1.1 s, splash 1.5. When destroyed it explodes 1.0 s later, damaging
  ground units within 2.75 tiles. Source: D26 `DieDamage`, `DieDamageRadius`,
  `DieDamageDelay`.
- **DEF-15 [likely]** X-Bow (Town Hall 9): set by the defender to ground only at
  range 14, or ground and air at range 11.5. One bolt per 0.128 s. Source: D26.
- **DEF-16 [likely]** Inferno Tower (Town Hall 10): set by the defender to
  single or multi. Single: range 9, one target; damage steps up after 1.5 s on
  the same target and again after 5.25 s (to more than 25x the starting rate),
  and resets whenever it changes target. Multi: range 10, up to 5 targets at
  once at the constant starting rate. Sources: D26 `Lv2SwitchTime`,
  `Lv3SwitchTime`, `DPSLv2`, `DPSLv3`, `AltNumMultiTargets`; R17
  `GetDamageLevel`; pocketgamer guide (summary only).
- **DEF-17 [likely]** The Town Hall has no weapon below Town Hall 12. From 12 up
  it carries a weapon that wakes when the Town Hall is first damaged, and from
  then on it counts as a defense for TGT-2. Builder's Huts shoot from Town Hall
  14. Source: D26 `Weapon`, `ActivateCombatOnDamageTaken`.
- **DEF-18 [likely]** A defense that is being upgraded does not shoot but still
  counts as a building. Geared-up Cannons, Archer Towers and Mortars have a
  second firing mode (shorter range, burst fire) chosen by the defender. Source:
  D26 `AltAttackMode`; R17 `GetBuildingCount`.
- **DEF-19 [likely]** Eagle Artillery (Town Hall 11): dormant until the
  attacker has deployed 200 housing spaces (a hero counts 25, each spell
  housing space 5; summoned and cloned units nothing). Range 7 to 50, ground
  and air. Bursts of 3 shells 0.75 s apart, one burst every 10 s; each shell
  splashes and sends out a weaker shockwave (3 tiles). Source: wiki
  `Eagle_Artillery` (revision 626348).
- **DEF-20** (free).
- **DEF-22 [likely]** Giga Tesla (Town Hall 12): inside the Town Hall, not a
  defense until the Town Hall takes damage or 51 % of the base is destroyed.
  Then range 10, ground and air, up to 4 targets at once at 140 damage per
  second each (a hit every 0.5 s). When the Town Hall falls it explodes after
  a short delay: 500 to units within 4 tiles, air included (miners
  underground escape it). Source: wiki `Town_Hall/Giga_Tesla` (revision
  626909).
- **DEF-23 [likely]** Giga Inferno (Town Hall 13): the Giga Tesla's wake-up
  rule, range 10 and 4 targets, but inferno beams: 220 damage per second per
  target, a hit every 0.128 s, no ramp. When the Town Hall falls: 700 to
  units within 4 tiles, both layers, and every attacking unit there moves and
  attacks 50 % slower for 8 s; the eternal tome stops the damage, not the
  slow. Sources: wiki `Town_Hall/Giga_Inferno_(TH13)` (revision 626901,
  2026-11-28); `reference/stats/buildings.json` town_hall.weapon.giga_inferno_th13.
- **DEF-24 [likely]** Scattershot (Town Hall 13): range 3 to 10, ground and
  air, a rock every 3.2 s at the nearest unit. Its target takes the full hit;
  units of the target's layer in a 90 degree cone behind it take splash that
  falls from the hit to `inner_splash_damage_min` over the first tile and from
  `outer_splash_damage_max` to `outer_splash_damage_min` over tiles 1 to 5.
  Units beside or in front of the target are not hit. Source: wiki
  `Scattershot` (revision 627042, 2026-12-08).
- **DEF-25 [likely]** Builder's Hut (Town Hall 14, levels 2 and up): becomes
  a defense (targeted by defense-seeking troops) with a small turret, 80 to
  120 damage per second at levels 2-4 in shots every 0.4 s; its builder
  repairs (MISC-10). Range 7, single target, ground and air come from a table
  the page source keeps commented out [unsure]. Source: wiki `Builder's_Hut`
  (revision 626797, 2026-11-26).
- **DEF-26 [likely]** Giga Inferno (Town Hall 14): DEF-23 with 280 damage per
  second per target and a 900 blast; the frost lasts 12 s and leaves a poison
  cloud that hurts attacking units up to 180 a second. Source: wiki
  `Town_Hall/Giga_Inferno_(TH14)` (revision 626902, 2026-11-28);
  `reference/stats/buildings.json` town_hall.weapon.giga_inferno_th14.
- **DEF-21 [likely]** Ice Golem (Town Hall 11): its hits slow the defense or
  unit it attacks to half the fire rate for 2 s; when it dies it freezes the
  defenses and units in a large radius (7.5 tiles attacking, smaller and
  shorter defending), without damage. Source: wiki `Ice_Golem` (revision
  626687).
- **DEF-27 [likely]** Monolith (Town Hall 15): one target, ground or air,
  range 11, a shot every 1.5 s of `damage_per_hit` plus a percentage of the
  target's maximum hit points (11 % at level 1); a rage spell tower boosts only
  the first part. Source: wiki `Monolith` (revision 626321, 2026-11-16).
- **DEF-28 [likely]** Spell Tower (Town Hall 15): holds one spell, chosen by
  the defender: rage (level 1 on: cast on the tower once attackers stay in its
  9 tile range, 5 tiles wide, 18 s, 60 % more damage), poison (level 2 on:
  cast on the attacker, 5 tiles, 12 s, up to 60 a second, 35 % slower, 25 %
  slower attacks) or invisibility (level 3: when a building within 4.5 tiles
  is hit, the buildings within 4.5 tiles cannot be targeted for 4.5 s); then it
  recharges (70 s, invisibility 50 s). It never shoots. How long attackers
  must stay in range before rage or poison goes off (1.2 s) and whether the
  recharge counts from the cast or the end are not given [unsure]. Source:
  wiki `Spell_Tower` (revision 626656, 2026-11-21).
- **DEF-29 [likely]** Giga Inferno (Town Hall 15): DEF-26 hitting harder (300
  a second, a 1000 blast), the blast and its poison cloud 4.5 tiles wide.
  Source: wiki `Town_Hall/Giga_Inferno_(TH15)` (revision 626903, 2026-11-28).
- **DEF-30 [likely]** Ricochet Cannon (Town Hall 16, two level 21 cannons
  merged): a ground-only cannon whose ball, after hitting its target,
  ricochets to one more ground unit within 3.5 tiles of it (possibly out of
  range) for 30 % less; nothing if there is none. Which unit and how soon
  are not given [unsure]. Source: wiki `Ricochet_Cannon` (revision 626589,
  2026-11-19).
- **DEF-31 [likely]** Multi-Archer Tower (Town Hall 16, two level 21 archer
  towers merged): three archers, ground and air. With three or more units in
  range each takes a different one; with two, two shoot the closer; with
  one, all three shoot it. Source: wiki `Multi-Archer_Tower` (revision
  626590, 2026-11-19).
- **DEF-32 [likely]** Giga Inferno (Town Hall 16): DEF-29 with more hit
  points and an 1100 blast. Source: wiki `Town_Hall/Giga_Inferno_(TH16)`
  (revision 626904, 2026-11-28).
- **DEF-33 [likely]** Inferno Artillery (Town Hall 17 weapon, the Giga
  Inferno and a level 7 eagle artillery merged): active from the start of the
  battle; every 3.5 s a volley of four homing fireballs at the closest units
  within 12 tiles, ground and air (four or more: one each; three: two at the
  nearest; two: two each; one: all four); each leaves a fire pool that burns
  units up to 75 a second for 6.8 s (pools do not stack, they only reach full
  strength faster; no slow). No death blast. The pool radius is not given
  [unsure]. Source: wiki `Town_Hall/Inferno_Artillery` (revision 626908,
  2026-11-28).
- **DEF-34 [likely]** Multi-Gear Tower (Town Hall 17, the geared-up cannon
  and archer tower merged): ground and air, two modes: long range (12 tiles,
  one shot a second) and fast attack (8 tiles, bursts of four shots 0.192 s
  apart, then a 0.383 s pause). Which mode a new one starts in is not given
  [unsure]. Source: wiki `Multi-Gear_Tower` (revision 626707, 2026-11-21).
- **DEF-35 [likely]** Firespitter (Town Hall 17): ground and air, range 16,
  bursts of 20 fireballs then a pause; each fireball can hit two units; it
  faces one of four directions and covers about 150 degrees. Projectile
  travel and spread are not given [unsure]. Source: wiki `Firespitter`
  (revision 626611, 2026-11-19).
- **DEF-36 [likely]** Guardians (Town Hall 18, in place of the town hall's
  weapon; the town hall is no longer a defense): one of the base's units
  stands at the town hall (from Town Hall 19 at the guardian shrine) and
  comes out for attacking units near its post, then walks back. Longshot
  (the default): ranged splash (range 11) that hits only the layer of the
  unit it hits, patrols 17 tiles; when she falls she blows up for 1000 on
  ground and air units within 3.5 tiles. Smasher: melee splash 2.5 tiles,
  ground and air, searches 12 tiles; enraged for good when the town hall
  falls (+12 speed, +60 % damage); when he falls he leaves a defensive rage
  spell like the spell tower's. Logger: throws a log at the closest unit
  (range 7, patrols 14) that hits ground and air units together, rolls on 5
  or 6 tiles after the hit and knocks units back 1 tile. All three take 30 %
  of a poison spell's damage. The logger's damage radius and the guardians'
  town hall requirement per level (longshot, logger) are not given [unsure].
  Sources: wiki `Guardians` (revision 626342, 2026-11-16), `Longshot`
  (626895, 2026-11-28), `Smasher` (627071, 2026-12-10), `Logger` (627043,
  2026-12-08).
- **DEF-37 [likely]** Revenge Tower (Town Hall 18): ground and air, range
  11; does nothing until 5 buildings are destroyed, then stage 1 (one shot
  every 1.2 s); from 25 destroyed stage 2 (half the damage twice as often,
  each shot bouncing to one more unit within about 2 tiles for 40 % less);
  from 50 stage 3 (every 0.35 s, a second bounce for 40 % less again). Which
  unit a bounce takes and whether walls count are not given [unsure].
  Source: wiki `Revenge_Tower` (revision 626613, 2026-11-19).
- **DEF-38 [likely]** Super Wizard Tower (Town Hall 18, two level 17 wizard
  towers merged): ground and air, range 8, a bolt every 1.3 s that hits its
  target and chains to up to 15 more units within 4 tiles of the target
  (which may be outside the tower's range) for 60 % less each. Which units
  the chain picks and in what order are not given [unsure]. Source: wiki
  `Super_Wizard_Tower/Home_Village` (revision 626602, 2026-11-19).
- **DEF-39 [likely]** Town Hall troops (Town Hall 19): the town hall holds
  defending troops the defender picks (Barbarians by default: 15, out three
  at a time; Archers: 15, four at a time; Wizards: 4, grouping not given),
  at the defender's researched level; they come out like clan castle troops
  once an attacker (not a skeleton) is within 13 tiles; freezing or
  overgrowing the town hall does not stop them. From Town Hall 19 the
  guardian (DEF-36) stands on the Guardian Shrine instead of the town hall.
  Sources: wiki `Town_Hall` (revision 626898, 2026-11-28),
  `Guardian_Shrine` (626872, 2026-11-27), `Version_History/2026` (626855).
- **DEF-40 [likely]** Spiky Tower (Town Hall 19): never attacks; each hit it
  takes from a unit's own attack (melee, shot or splash; not spells, chain
  damage, auras, burns or most equipment) sends a spike back at that unit
  for 6 % (level 2: 9 %) of its maximum hit points, with no limit on how
  fast. It wakes when an enemy comes within 11 tiles, after a 1 s spin-up;
  it works frozen, hits invisible units, and boosts do not change it; the
  hit that destroys it is not answered. The spike's speed is not given
  [unsure]. Sources: wiki `Spiky_Tower` (revision 627150, 2026-12-16),
  `Version_History/2026` (626855).
- **DEF-41 [likely]** Firecracker Tower (Town Hall 19, a level 21 archer
  tower and a level 7 scattershot merged): a scattershot (DEF-24) with no
  blind spot (range 0-10) firing every 1.792 s, whose 90-degree cone behind
  the target reaches both layers. Source: wiki `Firecracker_Tower`
  (revision 627109, 2026-12-12).

## 7. Traps

- **TRAP-1 [confirmed]** Traps are invisible to the attacker until they go off,
  each works once per battle, they create no red zone and do not count toward
  destruction. Sources: ES-TRAPS; F-TRAPS; R17 `LogicTrap`.
- **TRAP-2 [likely]** A trap goes off when a unit of the right kind (ground or
  air) with at least the trap's minimum housing space has its position within
  the trigger radius of the trap's centre. Skeletons summoned by a Witch or a
  spell do not set traps off. Sources: R17 `LogicTriggerComponent.ObjectClose`;
  D26 `TriggerRadius`, `AirTrigger`, `GroundTrigger`, `MinTriggerHousingLimit`,
  `TriggersTraps`.
- **TRAP-3 [likely]** There is a fuse between trigger and effect, so fast troops
  can run clear of small bombs. Values from D26 (`ActionFrame`, in 1/24 s):

  | Trap | Unlocks | Triggered by | Trigger radius | Fuse | Effect |
  |---|---|---|---|---|---|
  | Bomb | TH3 | ground | 1.5 | 1.46 s | damage to ground units within 3.0 |
  | Spring Trap | TH4 | ground | 1.0 | 0.21 s | TRAP-4 |
  | Air Bomb | TH5 | air | 4.0 | 0.29 s, then flies at 2.5 tiles/s | damage to air units within 3.0 of where it bursts |
  | Giant Bomb | TH6 | ground | 2.0 | 1.54 s | damage to ground units within 3.0 (3.5 at levels 2-3, 4.0 from level 4) |
  | Seeking Air Mine | TH7 | air, housing 5 or more | 4.0 | 0.29 s, then flies | heavy damage to one air unit |
  | Skeleton Trap | TH8 | ground (or air, set by defender) | 5.0 | 1.54 s + 0.6 s | 2 skeletons at level 1, one every 0.15 s |

  Unlock levels are from memory and belong to the stats tables. The Air Bomb
  radius was 5 and the Spring Trap radius 0.7 in 2017 [D17].
  The Spring Trap's 0.21 s cannot be the whole time from trigger to throw. The
  Fandom page `Spring_Trap/Home_Village` (revision 626914, read 2026-12-17)
  says units "with a movement speed of 32 or above, such as the Goblin, can
  move across it unaffected unless they stop on top of the trap", while
  slightly slower units such as an Archer escape only "by simply passing over a
  corner". Through the centre of a 1-tile circle a speed-32 unit is inside for
  0.5 s and a speed-24 unit for 0.67 s, so the effective delay lies between
  those; the simulator uses 0.6 s.
- **TRAP-4 [confirmed]** Spring Trap, as reworked in the update announced 22
  August 2025: it hits one troop, the one with the most housing space in its
  area. If that troop's housing space is within the trap's capacity (10 at
  level 1, up to 18) it is thrown off the map and removed. If the troop is
  bigger, it takes the trap's damage instead (none at level 1) and is tossed
  and stunned briefly; heroes take half. Before the rework a Spring Trap threw
  out every troop on it up to a total housing space of 15 to 19. Sources:
  SC-2025-08; D26 `TargetHighestHousing`, `EjectHousingLimit`, `Damage`,
  `HeroDamageReductionPercent`.
- **TRAP-5 [likely]** Seeking Air Mine ignores units under 5 housing space
  (Minions), chases one unit and cannot miss. Air Bomb: goes for the closest
  flying unit. Whether the Air Bomb follows its target is **unsure**: D26 marks
  its projectile as not following, R17 has it home in. Sources: D26; R17
  `LogicTrap.CreateProjectile`.
- **TRAP-6 [likely]** Healers set off air traps. Source: D17 `HealerTrigger`
  true for both air traps (the column no longer exists in D26, where nothing
  exempts her); a wondershare guide (summary only).
- **TRAP-7 [likely]** Trap damage ignores the other layer: ground traps never
  hurt flying units, air traps never hurt ground units. Source: R17
  `LogicTrap`.
- **TRAP-8 [likely]** Tornado Trap (Town Hall 11): set off by ground or air
  units; for several seconds it damages the attacking units around it and
  pulls them toward its center. Source: wiki `Tornado_Trap` (revision 619079);
  pull speeds not found.
- **TRAP-9 [likely]** Giga Bomb (Town Hall 17): visible to the attacker; set
  off by 18 housing space of attacking units within 3.5 tiles; about a second
  later it damages ground and air units within 4.5 tiles and knocks them back.
  The knockback distance is not given [unsure]. Source: wiki `Giga_Bomb`
  (revision 626916, 2026-11-28).

## 8. Air units

- **AIR-1 [confirmed]** Flying units move in a straight line to their target and
  ignore walls, buildings and ground traps. Only these can hurt them: Archer
  Tower, Air Defense, Wizard Tower, Hidden Tesla, X-Bow in air mode, Inferno
  Tower, Air Bombs, Seeking Air Mines, and defending units that can shoot up.
  Cannons, Mortars and Bomb Towers cannot. Sources: D26 `AirTargets`; R17
  movement code; ES-BALLOON.
- **AIR-2 [likely]** Balloon: favours defenses (TGT-2). It flies to the centre
  of the building (range 0 in D26, 0.5 in D17 and on wikis) and drops a bomb
  every 3 s, the first one 0.75 s after arriving. The bomb damages ground
  targets within 1.2 tiles of the Balloon. When shot down it falls and 0.4 s
  later damages ground targets within 1.2 tiles (25 at level 1). Sources: D26;
  ES-BALLOON.
- **AIR-3 [likely]** Dragon: no favourite, hits ground and air, range 2.5 (3.0 in
  2017), one breath per 1.25 s with a small splash of 0.3 tile. Source: D26.
- **AIR-4 [likely]** Healer: flies, deals no damage, and heals ground troops
  only, so not flying troops and not herself or other Healers. Range 4.5, one
  pulse per 0.7 s, healing every friendly ground troop within 1.5 tiles of her
  target. Sources: D26 (`AirTargets` false, `GroundTargets` true,
  `DamageRadius` 150); Theria and sportskeeda guides (summary only).
- **AIR-5 [likely]** Healer target choice: she scores areas of the map by how
  much damaged friendly housing space is there, less a penalty for distance,
  and heals the troop nearest the best area. She re-evaluates every 0.5 s and
  moves only if another area is clearly better (about 1.5x). Source: R17
  `SearchSmartHealerTarget`; D26 `USE_SMARTER_HEALER` true.
- **AIR-6 [likely]** Several Healers on one troop give diminishing returns. In
  order of arrival each heals for 100%, 100%, 90%, 90%, 70%, 40%, 10%, 0% of
  her normal amount. Healing on heroes is reduced (the per-level hero figure
  belongs in the stats tables; the old flat factor was 50%). Sources: D26
  `HEAL_STACK_PERCENT`; R17 `LogicHitpointComponent.CauseDamage`; D17
  `HERO_HEAL_MULTIPLIER`.
- **AIR-7 [likely]** A Healer does not keep the battle going: if only Healers
  are left alive the attack ends (MAP-13).
- **AIR-8 [likely]** Electro Dragon (Town Hall 11): flies, range 3, hits
  ground and air with chain lightning: after its target, up to 4 more,
  each the nearest not yet hit to the previous one, each 20 % weaker. When it
  dies bolts strike around it. Source: wiki `Electro_Dragon` (revision
  627079).

## 9. Spells

Timeline common to all: the spell lands about 0.8 s after the tap, then
applies its first pulse and repeats at a fixed spacing. Radius is measured from
the tap point; a troop is inside if its centre is, a building if any part of
its footprint is. Source: R17 `LogicSpell`, `AreaDamage`; values D26
`spells.csv`. Level-1 values shown; per-level numbers belong in the stats
tables.

| Rule | Spell (unlock) | Radius | Duration and pulses | Effect |
|---|---|---|---|---|
| **SPELL-1 [confirmed]** | Lightning (TH5) | 2.0 | one strike | 150 damage to every building and enemy unit in the radius. Does not damage storages, the Town Hall or the Clan Castle. Hidden Teslas are immune while hidden. Stops defenses for 0.1 s, which resets an Inferno. |
| **SPELL-2 [likely]** | Healing (TH6) | 5.0 | 12 s, 41 pulses 0.3 s apart | 15 HP per pulse (about 600 in total) to every friendly troop inside, ground or air. Heroes get 55%. |
| **SPELL-3 [likely]** | Rage (TH7) | 5.0 | 18 s, pulses 0.3 s apart | Troops inside move faster (+20 speed on the wiki scale) and get the damage boost the data lists as 130. That is an increase: x2.3 damage at level 1. The Fandom page `Rage_Spell/Home_Village` (revision 626432, read 2026-12-17): "After multiple independent tests, it has been confirmed that the increase is indeed additive, meaning that troops under the influence of a level 1 Rage Spell do 130% more damage". Heroes get half of the damage and speed boosts; troops with a favourite target get the full damage and half the speed (same page); a Healer's healing is increased like damage. The boost lingers 1 s after leaving. |
| **SPELL-4 [likely]** | Jump (TH9) | 3.5 | 20 s | Ground troops cross walls inside it (PATH-9). |
| **SPELL-5 [likely]** | Freeze (TH9) | 3.5 | 2.5 s | Defenses and defending units inside stop completely. |
| **SPELL-6 [likely]** | Clone (TH10) | 3.5 | 18 s | Copies troops that enter, up to 22 housing space in total; copies last 30 s. |
| **SPELL-7 [likely]** | Poison (TH8) | 4.0 | 16 s, pulses 0.4 s apart | Defending units only. Damage per second ramps up to 90 the longer they stay; slows movement 26% and attack rate 35%. No effect on buildings. |
| **SPELL-8 [likely]** | Earthquake (TH8) | 3.5 | 5 pulses 0.4 s apart | Each building loses 14.5% of its **maximum** HP in total. Repeat quakes on the same building do less each time (first full, second a third, third a fifth). Walls take far more: four quakes destroy any wall. No damage to storages. |
| **SPELL-9 [likely]** | Haste (TH9) | 4.0 | 10 s | Speed +28, no damage boost. |
| **SPELL-10 [likely]** | Skeleton (TH9), Bat (TH10) | 2.25 | summons over 12 s / 4 s | 12 skeletons / 7 bats appear at the point. |

Sources per rule: SPELL-1 D26 (`NumberOfHits` 1, `ImmunityStorages`,
`ImmunityTH_CC`), SC-2020-12 (no effect on the Clan Castle; storages already
immune), G-BLOXODES. It used to be several random strikes; it is now a single
strike, date of that change not found. SPELL-8 D26 `BuildingDamagePermil` 29 x 5
hits, R17 `ApplyDamagePermil`; the four-quake wall rule is widely repeated.
Unlock levels in this table are from memory and belong to the stats tables.

- **SPELL-11 [likely]** Stacking. Two Rage (or Haste) spells on the same troop
  do not add; the stronger applies and the other takes over when it ends.
  Healing from several Healing Spells does add. Troops with a favourite target
  (Giants, Balloons, Hog Riders) get half the speed boost from Rage and Haste.
  Source: R17 `LogicCombatComponent.Boost`, `LogicLevel.BoostGameObject`; D26
  `SpeedBoost2`.
- **SPELL-12 [likely]** A troop dropped into an active spell is affected by it.
  Source: D26 `APPLY_ACTIVE_SPELLS_FOR_DEPLOYED_TROOPS` true.
- **SPELL-13 [likely]** Invisibility (Town Hall 11): radius 4; attacking
  units inside cannot be targeted while they stay in it and for a moment
  after. Source: wiki `Invisibility_Spell` (revision 626507).
- **SPELL-14 [likely]** Overgrowth (Town Hall 12, dark, 2 housing): radius 6,
  22 s at level 1. Buildings inside cannot be targeted or damaged and defenses
  among them stop; walls, traps and the base's units are unaffected and a
  Clan Castle inside still releases its troops. Chain lightning passes
  through tangled buildings without damaging them; a Wall Wrecker stuck on
  one stays stuck. Source: wiki `Overgrowth_Spell` (revision 626765).
- **SPELL-15 [likely]** Recall (Town Hall 13, 2 housing): radius 5; takes the
  troops and heroes in it (not siege machines) off the field, up to its
  capacity (83 housing at level 1, a hero counting 25 and taken first), to be
  deployed again with the hit points they had. Source: wiki `Recall_Spell`
  (revision 626424, 2026-11-17).
- **SPELL-16 [likely]** Ice Block (Town Hall 14, dark, 1 housing): radius 5;
  friendly units inside when it lands are frozen in place for 7 s (no moving,
  no attacking) and take 86 % less damage (88 % at level 2); later arrivals,
  siege machines and burrowed units are not affected; it does not stack with
  other damage reduction (the Eternal Tome counts as 100 %); air sweepers and
  tornado traps still move frozen units. Source: wiki `Ice_Block_Spell`
  (revision 626763, 2026-11-25).
- **SPELL-17 [likely]** Revive (Town Hall 15, 2 housing): brings back the
  knocked-out hero closest to where it lands, within 8 tiles, with 60 % of
  his hit points (65 % at level 2); nothing if none is in range. Source: wiki
  `Revive_Spell` (revision 626425, 2026-11-17).
- **SPELL-18 [likely]** Angry (Town Hall 15, dark, 1 housing): friendly units
  in its 6 tiles (ground and air) switch to targeting defenses for 7 s; those
  that already go for defenses are not affected; the spell area stays 5 s.
  Source: wiki `Angry_Spell` (revision 626757, 2026-11-25).
- **SPELL-19 [likely]** Totem (Town Hall 16, 1 housing): drops a totem that
  briefly stuns the buildings and defending troops within its radius as it
  lands (no duration given [unsure]); defenses then target it as both a
  ground and an air unit (a closer unit can still be chosen). It does not
  attack, loses 334 hit points a second, sets off no traps, clan castle or
  spell tower, and counts as 5 housing space for the eagle artillery.
  Source: wiki `Totem_Spell` (revision 626323, 2026-11-16).
- **SPELL-20 [likely]** Heroic (Town Hall 17, 2 housing): friendly units
  inside for 9.75 s (level 1) move faster (5 on the game's scale, half for
  heroes and units with a favourite target), take 34 % less damage and, on
  the ground, pass over walls; it does not stack with effects of its kind.
  Whether units that enter later are affected is not given [unsure]. Source:
  wiki `Heroic_Spell` (revision 626882, 2026-11-27).

## 10. Clan castle and heroes

- **CC-1 [unsure]** Defending clan castle troops come out when an attacking
  unit gets close to the Clan Castle. Radius: 12 tiles according to wiki-derived
  pages; D26 `CLAN_CASTLE_RADIUS` is 13 and R17 measures it from the castle's
  corner, not its centre. Implement 12 from the centre until tested. Summoned
  skeletons do not trigger it. Sources: G-COCMAP-CC; D26 (also
  `SKELETON_OPEN_CC` false); R17 `LogicBunkerComponent`.
- **CC-2 [likely]** They come out one at a time, one every 0.32 s, in the order
  they are stored. If only flying attackers are in range, only troops that can
  hit air come out, and the same for ground. Source: R17 `LogicBunkerComponent`;
  D26 `BUNKER_SEARCH_TIME` 320.
- **CC-3 [likely]** Once out they jump walls, chase attackers within the castle
  radius and within 9 tiles of themselves, and return toward the castle when
  nothing is in reach. Sources: G-COCMAP-CC; D26
  `CASTLE_DEFENDER_SEARCH_RADIUS` 9.
- **CC-4 [likely]** Attackers react to them as in TGT-5 and TGT-8. Troops with a
  favourite target never do.
- **CC-5 [likely]** The contents of a defending Clan Castle cannot be seen
  before attacking.
- **CC-6 [likely]** The attacker's own clan castle troops (Town Hall 12 on
  here): with a siege machine in the army they ride inside it and come out
  where it breaks (destroyed, reaching its goal, or opened by the attacker);
  without one they are deployed by hand. Sources: wiki `Siege_Machines`
  (revision 623486), `Template:PreferredTarget` (revision 626985).
- **HERO-1 [likely]** Barbarian King: ground melee, 2 tiles/s, range 1.0, one
  hit per 1.2 s, no favourite. Archer Queen: ground, ranged 5.0, 3 tiles/s, one
  shot per 0.75 s, hits air. (Unlock levels, Town Hall 7 and 8 from memory,
  belong to the stats tables.) Each is deployed once, like a troop, and counts as 25
  housing space for traps. Source: D26 `heroes.csv`.
- **HERO-2 [unsure]** Hero abilities. Since December 2023 a hero's ability comes
  from its equipment, not from the hero. Defaults: King, summoned Barbarians
  plus a rage-and-heal; Queen, summoned Archers plus a few seconds of
  invisibility. Details were not researched. Source: SC-HERO.
- **HERO-3 [likely]** Defending heroes stand on their platform, patrol within 3
  tiles of it, and attack units that come within 10 tiles of it. They jump
  walls. A hero being upgraded does not defend. Source: D26
  `MaxSearchRadiusForDefender` 1000, `PatrolRadius` 300; R17
  `LogicHeroBaseComponent`.
- **HERO-4 [likely]** Grand Warden (Town Hall 11): set to ground or air by the
  attacker; ranged support hero who targets the building attacked by the
  highest-housing troops near him. Life gem aura: extra hit points for nearby
  units; Eternal Tome: he and the units in his aura are immune to damage for a
  few seconds. Source: wiki `Grand_Warden` (revision 626948), `Life_Gem`
  (626775), `Eternal_Tome` (621300).
- **HERO-6 [likely]** Apprentice Warden (Town Hall 13 troop): a life aura of 7
  tiles giving every other attacking unit (not siege machines) a percentage
  more hit points, uncapped. Auras do not add up: the strongest apprentice
  aura counts, and with the Grand Warden's life gem the larger of the two.
  Source: wiki `Apprentice_Warden` (revision 626782, 2026-11-26).
- **HERO-7 [likely]** Royal Champion (Town Hall 13, hero hall 7): with the
  seeking shield her ability throws a shield that hits 4 different targets
  at any distance for a fixed damage each: defenses first, then defending
  units and other buildings; she also gets hit points back. Sources: wiki
  `Royal_Champion` (626494), `Seeking_Shield` (625869, 2026-11-09),
  `Royal_Gem` (621038).
- **HERO-8 [likely]** Dragon Duke (Town Hall 15, hero hall 9): a flying hero
  that hits ground and air with no favourite target and, like a baby dragon,
  rages when no other friendly unit is near. Default equipment: the Fire
  Heart (heals him every second; when he is knocked out it blasts the area)
  and the Flame Blower (his ability: a long cone of fire ahead of him). The
  cone's width is not given [unsure]. Sources: wiki `Dragon_Duke` (626495),
  `Fire_Heart` (625757), `Flame_Blower` (624519).

## 11. Other things a simulator gets wrong by default

- **MISC-1 [likely]** Order of updates matters in edge cases (who is hit first
  when a splash cap applies, which troop a Spring Trap takes on a tie). The
  game processes units in creation order.
- **MISC-2 [likely]** Death effects: Balloon (AIR-2), Wall Breaker (PATH-8),
  Golem and Lava Hound (damage plus smaller units), Bomb Tower (DEF-14).
  Source: D26 `DieDamage`.
- **MISC-3 [likely]** A screenshot does not show: traps, Hidden Teslas, clan
  castle contents, X-Bow and Inferno modes (visible only on close inspection),
  Air Sweeper facing (visible), or whether a building is mid-upgrade (visible
  as scaffolding; such a defense does not shoot, DEF-18).
- **MISC-4 [unsure]** Splash and troops next to walls: D26 has an
  `AreaDamageIgnoresWalls` column for troops, which suggests troop splash can
  be blocked by walls in some cases. Not investigated.
- **MISC-5 [likely]** Siege machines (Town Hall 12, workshop). The Wall
  Wrecker (ground) and the Battle Blimp (air) head for the Town Hall, or where
  it stood, and break apart on reaching it; the Wrecker fights through the
  buildings and walls in its way (10 times the damage to walls), the Blimp
  drops bombs on the way. The Stone Slammer flies to defenses like a balloon,
  each drop hitting twice (a 1 tile blow, and a 3 tile one at 25 times the
  damage to walls) and does not break apart on its own. They take no army
  camp space (one per attack, the clan castle's siege slot), are immune to the
  attacker's spells and healers, and a Spring Trap does half its damage to
  them instead of launching them. Sources: wiki `Wall_Wrecker` (626732),
  `Battle_Blimp` (626725), `Stone_Slammer` (626731), `Siege_Machines`
  (623486), `Spring_Trap/Home_Village` (626914).
- **MISC-6 [likely]** Yeti (Town Hall 12): carries yetimites (8 at level 1);
  one jumps out after he has taken 1,200 damage and one more per 600 after
  that; the rest come out when he dies. Yetimites go for defenses (4 times the
  damage), do half to resource buildings and twice to the Town Hall, jump
  walls and burst on their target. Sources: wiki `Yeti` (revision 627046),
  `reference/stats/troops.json` yetimite.
- **MISC-7 [likely]** Siege Barracks (Town Hall 13): lands where dropped and
  stays; lets out P.E.K.K.As and then wizards (1 + 6 at level 1, 1 + 11 at
  level 4) over a 30 s lifetime, losing hit points all the while (the eternal
  tome does not stop that); the clan castle troops come out when it is gone,
  by any means. Source: wiki `Siege_Barracks` (revision 626728, 2026-11-21).
- **MISC-8 [likely]** Log Launcher (Town Hall 13): rolls towards the Town
  Hall; every 3 s it hits what is right in front of it point blank (2,900 at
  level 1) and launches a log that rolls on for up to 20 tiles or 4
  buildings, damaging each (walls 4 times); loses about 156 hit points a
  second. Source: wiki `Log_Launcher` (revision 626729, 2026-11-21).
- **MISC-9 [likely]** Dragon Rider (Town Hall 13): a defense-targeting flyer
  that explodes when it falls (700 at level 1, 2 tiles). Source: wiki
  `Dragon_Rider` (revision 627029, 2026-12-07).
- **MISC-10 [likely]** Battle Builder (Town Hall 14): each armed Builder's Hut
  has a builder who repairs damaged buildings within 7 tiles of the hut
  (never walls or destroyed buildings), repair_per_hit every 0.75 s, walking
  at speed 20; once on a building he stays until it is destroyed or full;
  attackers cannot hurt him; he retreats when his hut falls; several builders
  on one building lose up to 10 %. Freeze stops him, poison slows him,
  lightning stuns him. Source: wiki `Builder's_Hut` (revision 626797).
- **MISC-11 [likely]** Pets (Town Hall 14, Pet House): each hero can bring one
  pet, deployed with him; pets help on attack only. L.A.S.S.I attacks targets
  within 2.5 tiles of her hero and jumps walls; the Electro Owl flies, attacks
  its hero's target and chains to a second target at 80 %, and sets off no
  traps; the Mighty Yak stays within 7 tiles of its hero, does 20 times damage
  to walls and rages for 8 s when its hero is knocked out (not when he is
  recalled); the Unicorn heals its hero (ground or air) and jumps walls. Each
  pet retargets when its hero is knocked out. Sources: wiki `Pet_House`
  (626628), `L.A.S.S.I` (622251), `Electro_Owl` (626768), `Mighty_Yak`
  (627039), `Unicorn` (626773).
- **MISC-12 [likely]** Electro Titan (Town Hall 14): a slow ground tank whose
  whip hits ground and air; her aura hits every building (not walls) and enemy
  unit within 3.5 tiles every 0.4 s. Source: wiki `Electro_Titan` (revision
  627177, 2026-12-17).
- **MISC-13 [likely]** Druid (Town Hall 14): heals friendly ground and air
  units (not siege machines) with a heal that bounces to up to 4 units, heroes
  at a higher rate, with the Healer's stacking table; jumps walls; after 30 s,
  or when his hit points run out, he turns into a Bear (not if a spring trap
  takes him) that goes for defenses and cannot jump walls. Sources: wiki
  `Druid` (revision 627121, 2026-12-12), `Druid/Bear` (626999; its 25 s is
  older than the Druid page's 30 s).
- **MISC-14 [likely]** Flame Flinger (Town Hall 14 siege machine): goes for
  defenses, stays back at range 11 and lobs bursts of 3 fire spirits every
  5 s; each hit splashes and sets the ground on fire for 22 s, burning
  buildings and enemy ground units (more to walls); loses 17 hit points a
  second. Splash and fire radius are not given [unsure]. Source: wiki
  `Flame_Flinger` (revision 626727, 2026-11-21).
- **MISC-15 [likely]** Root Rider (Town Hall 15, 20 housing): goes for
  defenses, rides through walls with heavy separate wall hits (4000 every
  0.4 s). Source: wiki `Root_Rider` (revision 627175, 2026-12-16).
- **MISC-16 [likely]** Furnace (Town Hall 15, 18 housing, dark): a stationary
  troop that lets out firemites over 60 s (19 at level 1); a firemite runs at
  the nearest target, blows up and leaves flames. How often they come out is
  only "at a fixed interval" [unsure]. Sources: wiki `Furnace` (626674),
  `Furnace/Firemite` (625356).
- **MISC-17 [likely]** Battle Drill (Town Hall 15 siege machine): burrows to
  defenses like a miner, and coming up stuns the defenses near it and breaks
  the walls next to it; stun time and radius are not given [unsure]. Source:
  wiki `Battle_Drill` (revision 626726, 2026-11-21).
- **MISC-18 [likely]** Town Hall 15 pets (Pet House 5 to 8): Frosty (sends
  frostmites, slows), Diggy (burrows to its hero's target, stuns it as it
  comes up; whether heroes and castle troops are stunned too is in conflict
  on the page), Poison Lizard (prefers the defender's heroes and troops near
  its hero; its spit poisons and slows) and Phoenix (an egg nothing can hurt;
  when its hero is knocked out it brings him back unhurt for a few seconds,
  then he falls for good and it hatches and fights). Sources: wiki `Frosty`
  (626769), `Diggy` (625907), `Poison_Lizard` (627038), `Phoenix` (626784).
- **MISC-19 [likely]** Thrower (Town Hall 16, 16 housing): a long-range
  (6 tiles) single-target troop that hits ground and air, no favourite
  target. Source: wiki `Thrower` (revision 627147, 2026-12-15).
- **MISC-20 [likely]** Ruin Witch (Town Hall 16, 26 housing, dark): does not
  attack on offense; waits until a building is destroyed, walks to its
  rubble (not rubble enclosed by walls), clears it for 4 s, and 2 s later a
  Ruin Knight (melee, ground) comes out, even if she has fallen. Rubble is
  used once. After her last knight she is gone. Sources: wiki `Ruin_Witch`
  (626854), `Ruin_Witch/Ruin_Knight` (626711).
- **MISC-21 [likely]** Troop Launcher (Town Hall 16 siege machine): does not
  move or attack; once a unit of 2+ housing space is on the field it throws
  barrels (giant, barbarians, archers, wall breakers at its own level, plus
  one clan castle troop while any remain, the smallest first) at the
  attacking group with the most housing space, evenly over its lifetime,
  losing hit points slowly; then it breaks and drops the castle troops left.
  Source: wiki `Troop_Launcher` (revision 626020, 2026-11-13).
- **MISC-22 [likely]** Spirit Fox (Town Hall 16 pet): fights ground targets
  within 4.5 tiles of its hero; on coming down, and again every 6 s while it
  lives, it makes itself and its hero invisible for a few seconds (3 at
  level 1). Source: wiki `Spirit_Fox` (revision 626772, 2026-11-25).
- **MISC-23 [likely]** Angry Jelly (Town Hall 16 pet, flying): for a while
  after it comes down (25 s at level 1) or until its hero falls, the hero
  targets defenses first and no defense or trap targets the jelly; then it
  is an ordinary flying pet that attacks its hero's target. Source: wiki
  `Angry_Jelly` (revision 626907, 2026-11-28).
- **MISC-24 [likely]** Meteor Golem (Town Hall 17, 40 housing): range 5,
  splash, five times the damage on walls; each attack throws one of its two
  meteormites at the target and it splits, each half with half its current
  hit points; the halves join again (briefly invulnerable). Meteormites are
  melee, ground only and jump walls. Splash radius and how the halves find
  each other are not given [unsure]. Sources: wiki `Meteor_Golem` (revision
  626831, 2026-11-26), `Meteor_Golem/Meteormite` (revision 627185,
  2026-12-17).
- **MISC-25 [likely]** Sky Wagon (Town Hall 17 siege machine, flying): goes
  for defenses (range 5.5) and every 8 s throws a barrel that lets out
  minions, a balloon and a baby dragon (plus one clan castle troop per barrel,
  the smallest first); after its barrels it breaks and drops the castle
  troops left; spells do not affect it. Source: wiki `Sky_Wagon` (revision
  626730, 2026-11-21).
- **MISC-26 [likely]** Sneezy (Town Hall 17 pet, flying): while her hero
  fights she does not attack, stays about 5.5 tiles from him and sneezes a
  booger every 10 s (at most two alive); when he is down she attacks
  defenses. Boogers fly, attack anything, count 4 housing space and set off
  no traps. Sources: wiki `Sneezy` (revision 627034, 2026-12-07),
  `Sneezy/Booger` (revision 625695, 2026-10-16).
- **MISC-27 [likely]** Greedy Raven (Town Hall 18 pet, Pet House 12,
  flying): range 8, ground and air; goes for the resource buildings near its
  hero first and does five times its damage to resource buildings; otherwise
  it attacks other targets; without its hero it is a troop that prefers
  resource buildings. How near "near" is is not given [unsure]. Source: wiki
  `Greedy_Raven` (revision 627037, 2026-12-07).

---

## Where the current simulator differs

Ranked by expected effect on attack outcomes at Town Hall 1-5. "Sim" cites the
code as of commit `1365aec`.

| # | Impact | Sim today | Real game | Fix |
|---|---|---|---|---|
| 1 | high | `data/*.toml`: stats are approximations. Examples: wall level 1 has 300 HP, Cannon level 1 420 HP and 9 DPS, Town Hall 2 1600 HP, Archer Tower fires every 1.0 s, Wall Breaker range 1.0 and blast 2.0. | D26 has wall level 1 at 100 HP, Cannon level 1 at 300 HP and 7 DPS, Town Hall 2 at 800 HP, Archer Tower every 0.5 s, Wall Breaker range 0.5 and blast 0.8. The low-level hit points differ from long-standing wiki values, so they may be a recent rebalance; `reference/stats/` decides. | Load stats from the reference tables; fail a test on mismatch. |
| 2 | high | Missing entirely: flying troops, Goblin, Wizard, Balloon, Healer; Air Defense, Wizard Tower; Bomb, Spring Trap, Air Bomb; Lightning; clan castle defenders (`world.py`, `troops.toml`, `buildings.toml`). | Sections 6-10. | Milestone M2; use TGT-2, DEF-9/10, TRAP-3/4, AIR-1/2, SPELL-1. |
| 3 | high | `World._pick_target`: nearest building by straight line to the footprint edge, walls ignored. | Three nearest by distance to the solid core, then the cheapest by real path plus 7 tiles per wall piece; one already in range wins (TGT-3, TGT-4). | Keep a 3-candidate list and compare path costs. |
| 4 | high | `pathing.WALL_PENALTY = 10`: troops break a wall when the detour is over 10 tiles, regardless of wall health. | About 40 tiles for a full-health piece, down to 10 as it weakens; cheaper for a piece another troop already chose (PATH-2, PATH-3). | Make the wall cost `10 + 30 * hp/max` tiles with a discount for selected pieces. |
| 5 | high | `World._update_defense`: hits are instant and always land. | Shots take time; Mortar and Wizard Tower shots land where the target was and miss troops that moved (DEF-4). | Add projectiles with speed and a follows-target flag; apply splash at the impact point. |
| 6 | high | `World._update_troop` and `_update_defense`: the first hit lands the moment a unit is in range (cooldown starts at 0) and a new target is picked the same tick the old one dies. | First hit one wind-up after arriving (Barbarian 1.0 s, Giant 1.5 s, Cannon 0.8 s, Mortar 1.5 s); 0.2 to 1.0 s pause after each kill (U-8, U-9, DEF-3). | Add a wind-up timer reset on each new target and a retarget delay. |
| 7 | high | `_pick_target` for `targets = "walls"`: nearest wall piece of any kind. `_troop_attack`: blast of 2.0 tiles measured from the troop to footprint edges; no death damage. | Goes for the wall on the path to the nearest enclosed building; blast 0.8 tile from the wall piece's centre, about a 3 x 3 block of pieces (PATH-7, PATH-8). | Implement the enclosed-building search and the smaller blast. |
| 8 | medium | `pathing.compute_flow_field`: the whole footprint is impassable (`BLOCKED`), so troops cannot pass between adjacent buildings. `Building.dist_to` measures range to the footprint edge. `basegen` pads buildings by a tile "so troops can walk between them". | Only the core is solid: half-tile rim is walkable, adjacent buildings leave a 1-tile corridor, and range is measured to the core, so every ground troop must come half a tile closer (U-6, U-7). | Path on a half-tile grid with cores blocked; measure range to the core. |
| 9 | medium | `Troop.blocking_wall`: a troop attacking a wall keeps at it until that piece dies, even if a gap opens next to it. Paths change only when a wall dies (`_terrain_version`). | Any wall piece dying makes every wall-attacker re-search within 0.8 s; walking troops re-check only after 6 s out of range (PATH-5, TGT-7). | On any wall death, clear `blocking_wall` and re-target after a short random delay. |
| 10 | medium | `World._update_defense.in_range`: centre distance `<= range`. | `<= range + 0.5` (DEF-1, unverified for 2026). | Add the half tile once confirmed by a test. |
| 11 | medium | `World.can_deploy`: only tiles 0..43; `deploy` adds a random offset of 0.3 to 0.7 inside the tile; `env.py` allows one drop per 0.1 s tick on a grid of 2 x 2 tile cells. | Drops anywhere from -3 to 47 at the exact point; many per step (MAP-2, MAP-9, MAP-11). | Extend the deploy area by 3 tiles each side; drop at exact coordinates; let the policy drop several per tick. |
| 12 | medium | No defending units, so no distraction of attackers (`_pick_target` only knows buildings). | TGT-5, TGT-8, CC-1 to CC-4. | Add defending units as targets and the alert rule. |
| 13 | low | `World.stars`: one star at exactly `destroyed / total >= 0.5`. | Integer percentage rounded up; star at 50 (SCORE-3). | Compute `100 - (100 * alive) // total`. |
| 14 | low | `world.TICK = 0.1`; troops walk between tile centres (`World._move`), so diagonal-ish routes are up to 8% longer. | 16 ms and 64 ms steps; straight-line walking when nothing is in the way (U-3, PATH-1). | Smaller tick when accuracy matters; straight-line shortcut when the line is clear. |
| 15 | low | `_troop_attack` and `_update_defense` apply damage even if the shot was "in flight" conceptually; no wasted shots. | Single-target shots at a unit that died are wasted (U-11). | Falls out of fix 5. |
| 16 | low | `World.done`: ends when no troops are alive and none are left. | Also waits for unused damaging spells, heroes and clan castle troops; Healers alone do not count (MAP-13). | Extend when those units exist. |

Things the simulator already matches: 44 x 44 buildable area, 180 s attack, the
1-tile red zone including walls (MAP-3, MAP-4), the speed conversion of 1/8
(U-1), the three star conditions, equal-weight destruction that ignores walls,
defenses locking on until the target dies or leaves range, Giants preferring
defenses then falling back, Mortar range 4 to 11 and splash 1.5, Wall Breaker
x40 against walls.

## Open questions

Each can be settled by recording a short test in a friendly challenge or on a
second account, then comparing with a replay of the same plan in the simulator.

1. **Do walls create a red zone, and how far?** (MAP-4) Place one wall piece
   alone in the open, start a friendly challenge, select a troop and note
   exactly which tiles around the piece refuse a drop.
2. **Does the red zone reach exactly 1 tile, with square corners?** (MAP-3)
   Same test around a single Builder's Hut placed in the open.
3. **Do troops go through the outer 3 tiles beyond the grass?** (MAP-2) Push a
   building against the edge of the buildable area and try to drop behind it.
4. **Wall detour distance.** (PATH-2, PATH-3) Build a straight wall with one
   gap. Drop a Barbarian at increasing distances from the gap, with a single
   building behind the wall, and record at which distance it starts breaking
   the wall instead of walking round. Repeat with the wall pre-damaged.
5. **Three-candidate target choice.** (TGT-4) One building just behind a wall,
   a second 3 tiles farther in the open: which does a Barbarian choose? Vary
   the gap to find the switch-over and compare with 7 tiles per wall piece.
6. **Wall Breaker blast size.** (PATH-8) Drop one Wall Breaker on a long
   straight wall of level-1 pieces and count the pieces destroyed (3 expected
   from the data; a 2-tile radius would give 5).
7. **First-hit delay and retarget pause.** (U-8, U-9) Record a single Barbarian
   and a single Giant at 60 fps: frames from arriving to the first damage
   number, and from a kill to starting to walk.
8. **Defense range half tile.** (DEF-1) Stand an Archer just outside a Cannon's
   drawn range circle and see whether the Cannon fires; measure the distance.
9. **Mortar and Wizard Tower misses.** (DEF-4) Run Goblins straight past a
   lone Mortar, and past a lone Wizard Tower, and see whether shots land behind
   them.
10. **Spring Trap at level 1 after the 2025 rework.** (TRAP-4) Two Giants on a
    level-1 Spring Trap: is exactly one removed?
11. **Trap fuse times and trigger radii.** (TRAP-3) Frame-count from a troop
    entering the radius to the explosion, for Bomb and Giant Bomb.
12. **Does the Air Bomb follow its target?** (TRAP-5) Fly a Minion across one
    and watch whether the bomb curves.
13. **Hidden Teslas at 50% destruction.** (DEF-13) Destroy more than half of a
    Town Hall 7+ base without going near the Teslas and watch for them.
14. **Clan Castle trigger radius, and from which point.** (CC-1) Walk a troop
    toward a lone castle from two opposite sides and note where the troops
    come out.
15. **Does the unrebuilt Clan Castle ruin count toward destruction or get
    targeted?** (SCORE-6) Attack a Town Hall 1-2 base and count buildings
    against the percentage shown.
16. **Air Sweeper arc, 105 or 120 degrees.** (DEF-11)
17. **Deployment rate when holding a finger down.** (MAP-11) Frame-count drops
    while holding.
18. **Is the 2017 logic still current?** The tick lengths (U-3), target-search
    throttle (U-9) and the attack-position rules (TGT-6) come only from the
    2017 reconstruction. Tests 4 to 8 are the cheapest checks on it.
19. **Hero abilities and equipment** (HERO-2): needs its own research pass
    before milestone M5.
