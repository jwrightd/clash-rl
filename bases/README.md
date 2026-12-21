# Bases

Hand-style bases to benchmark the solver on, one file per town hall level and
design style. They are generated (deterministically) by `clashrl.layouts`, with
the real building counts for each town hall level and every wall piece used:

    uv run python -m clashrl.layouts export            # rewrite these files (all of them: see below)
    uv run python -m clashrl.layouts check bases/*.json
    uv run python -m clashrl.layouts render bases/*.json   # PNGs in renders/

From town hall 4 on, `export` no longer gives exactly the files stored here.
They were drawn while the simulator had the hero hall at 3x3 by mistake
(2026-12-18 to 2026-12-21, see `src/clashrl/data/SOURCES.md`). When it went back
to 4x4, 33 of the 96 bases with a hero hall had room for it as they stood; in
the other 63 the hall and what stood in its way moved by as little as possible
(219 pieces in all, 94 of them hero banners; walls in two bases). Drawing them
all again would have moved 20 to 60 pieces in most bases from town hall 8 on.

Format: a JSON list of `{"name", "x", "y", "level"}`; `x, y` is the top-left tile
of the footprint on the 44x44 map (see PLAN.md). Load one with
`clashrl.basegen.load_layout`. Two optional keys, which the bases here do not
use: `"facing"` on an air sweeper (where it points, 0 to 7 in steps of 45
degrees, 0 = +x, 2 = +y; without it the sweeper points away from the middle of
the base) or a firespitter (0, 2, 4 or 6: it turns in steps of 90 degrees, the
same default) and `"troops"` on a clan castle (the defending troops inside, names
or `[name, level]` pairs; none without it). A skeleton trap (town hall 8 on)
has `"mode"`: `"ground"` or `"air"`, the kind of attacker it lets its
skeletons out for; the bases here set every second one to air. An X-Bow (town
hall 9 on) has `"mode"`: `"ground"` (range 14, ground only) or
`"ground_and_air"` (range 11.5); the bases here set every second one to
ground and air. An inferno tower (town hall 10 on) has `"mode"`: `"single"`
(range 9, one target, the damage climbs the longer it stays on it) or `"multi"`
(range 10, several targets at a low steady damage); the bases here set every
second one to multi.

Town hall 11 adds the eagle artillery (4x4), the crafting station (3x3, a
defense that does not shoot here) and the tornado trap. A layout may also
have hero banners (`"hero_banner"`, 2x2, one from town hall 7, two from 9,
three from 11, four from 13): each defending hero stands at one. The town
hall 11 to 14 bases here have all of them, on the free spots closest to the
hero hall; the bases below town hall 11 have none, so their heroes stand at
the hero hall.

Town hall 12 adds the workshop (4x4, a plain building in battle) and the
Giga Tesla inside the town hall: it wakes when the town hall is hit or half
the base is down, then shoots like a multi-mode inferno tower.

Town hall 13 adds two scattershots (3x3, a rock that splashes in a cone
behind its target) and a fourth hero banner; the town hall's weapon is now
the Giga Inferno, whose blast also slows the attackers it reaches.

Town hall 14 adds the pet house (3x3, a plain building in battle) and arms
the builder's huts (level 2 on: a turret that shoots ground and air, and a
builder who walks out to repair damaged buildings nearby); the Giga
Inferno's blast now also leaves a poison cloud.

Town hall 15 adds the monolith (3x3, one heavy shot that also takes a share
of its target's hit points) and two spell towers (2x2, they never shoot).
A spell tower has `"mode"`, the spell it holds: `"rage"` (level 1 on),
`"poison"` (level 2 on) or `"invisibility"` (level 3); the bases here
load the first with invisibility and the second with rage. The Giga Inferno's
blast reaches further.

Town hall 16 adds two ricochet cannons (3x3, ground only: each ball bounces on
to a second unit near the first) and two multi-archer towers (3x3, three
archers that spread their arrows over up to three units). Each is made by
merging two level 21 cannons or archer towers, so the bases here have 3
cannons and 4 archer towers, the counts with every merge done.

Town hall 17 adds the multi-gear tower (3x3, ground and air; `"mode"`
`"long_range"`, the default the bases here use, or `"fast_attack"`: shorter
range, bursts of four shots), two firespitters (3x3, bursts of fireballs that
each burn the first two units on their line, only within 150 degrees of where
it faces) and the giga bomb trap (2x2, the attacker can see it). The town hall
shoots from the start (the Inferno Artillery: volleys of four fireballs that
leave fire pools), so there is no eagle artillery; with the last merges there
are no cannons, 2 archer towers, 3 ricochet cannons and 3 multi-archer towers.

Town hall 18 adds the revenge tower (3x3, ground and air: it does nothing until
5 buildings are down and gets stronger at 25 and 50) and two super wizard
towers (3x3, a bolt that chains to up to 15 more units near its target), each
merged from two level 17 wizard towers, so 2 wizard towers are left. The town
hall has no weapon any more: a guardian stands at it and comes out for
attackers nearby. Its `"mode"` names the guardian: `"longshot"` (the
default, which the bases here use), `"smasher"` or `"logger"`.

Town hall 19 adds two spiky towers (3x3: they never shoot, but answer every hit
a unit lands on them with a share of that unit's hit points), two firecracker
towers (3x3, a scattershot without its blind spot whose cone reaches ground and
air), each merged from a level 21 archer tower and a level 7 scattershot (so no
archer towers or scattershots are left), and the guardian shrine (3x3): the
guardian stands there now, and its `"mode"` names it. The town hall holds
defending troops that come out like clan castle troops; its `"mode"` names
them: `"barbarian"` (the default, which the bases here use), `"archer"` or
`"wizard"`.

Traps sit next to buildings, in front of doors and deeper in the base than
not; how deep is the base's trap style, an exponent drawn from 1, 2, 4 or 8
(column Traps: 1 spreads them over the base, 8 keeps them tight in the core).

| File | TH | Style | Buildings | Walls | Traps | Design idea |
|---|---|---|---|---|---|---|
| `th1_turtle.json` | 1 | turtle | 10 | 0 | - | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th1_farming.json` | 1 | farming | 10 | 0 | - | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th1_spread.json` | 1 | spread | 10 | 0 | - | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th1_corner.json` | 1 | corner | 10 | 0 | - | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th2_turtle.json` | 2 | turtle | 14 | 25 | - | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th2_compartment.json` | 2 | compartment | 14 | 25 | - | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th2_farming.json` | 2 | farming | 14 | 25 | - | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th2_funnel.json` | 2 | funnel | 14 | 25 | - | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th2_spread.json` | 2 | spread | 14 | 25 | - | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th2_corner.json` | 2 | corner | 14 | 25 | - | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th3_turtle.json` | 3 | turtle | 25 | 50 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th3_compartment.json` | 3 | compartment | 25 | 50 | 2 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th3_farming.json` | 3 | farming | 25 | 50 | 4 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th3_funnel.json` | 3 | funnel | 25 | 50 | 1 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th3_spread.json` | 3 | spread | 25 | 50 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th3_corner.json` | 3 | corner | 25 | 50 | 1 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th4_turtle.json` | 4 | turtle | 33 | 75 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th4_compartment.json` | 4 | compartment | 33 | 75 | 2 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th4_farming.json` | 4 | farming | 33 | 75 | 8 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th4_funnel.json` | 4 | funnel | 33 | 75 | 8 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th4_spread.json` | 4 | spread | 33 | 75 | 1 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th4_corner.json` | 4 | corner | 33 | 75 | 2 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th5_turtle.json` | 5 | turtle | 45 | 100 | 1 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th5_compartment.json` | 5 | compartment | 45 | 100 | 4 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th5_farming.json` | 5 | farming | 45 | 100 | 1 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th5_funnel.json` | 5 | funnel | 45 | 100 | 8 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th5_spread.json` | 5 | spread | 45 | 100 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th5_corner.json` | 5 | corner | 45 | 100 | 1 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th6_turtle.json` | 6 | turtle | 54 | 125 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th6_compartment.json` | 6 | compartment | 54 | 125 | 4 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th6_farming.json` | 6 | farming | 54 | 125 | 2 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th6_funnel.json` | 6 | funnel | 54 | 125 | 8 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th6_spread.json` | 6 | spread | 54 | 125 | 2 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th6_corner.json` | 6 | corner | 54 | 125 | 8 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th7_turtle.json` | 7 | turtle | 69 | 175 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th7_compartment.json` | 7 | compartment | 69 | 175 | 8 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th7_farming.json` | 7 | farming | 69 | 175 | 4 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th7_funnel.json` | 7 | funnel | 69 | 175 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th7_spread.json` | 7 | spread | 69 | 175 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th7_corner.json` | 7 | corner | 69 | 175 | 1 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th8_turtle.json` | 8 | turtle | 88 | 225 | 2 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th8_compartment.json` | 8 | compartment | 88 | 225 | 2 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th8_farming.json` | 8 | farming | 88 | 225 | 2 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th8_funnel.json` | 8 | funnel | 88 | 225 | 2 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th8_spread.json` | 8 | spread | 88 | 225 | 2 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th8_corner.json` | 8 | corner | 88 | 225 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th9_turtle.json` | 9 | turtle | 104 | 250 | 2 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th9_compartment.json` | 9 | compartment | 104 | 250 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th9_farming.json` | 9 | farming | 104 | 250 | 1 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th9_funnel.json` | 9 | funnel | 104 | 250 | 2 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th9_spread.json` | 9 | spread | 104 | 250 | 2 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th9_corner.json` | 9 | corner | 104 | 250 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th10_turtle.json` | 10 | turtle | 114 | 275 | 1 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th10_compartment.json` | 10 | compartment | 114 | 275 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th10_farming.json` | 10 | farming | 114 | 275 | 8 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th10_funnel.json` | 10 | funnel | 114 | 275 | 8 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th10_spread.json` | 10 | spread | 114 | 275 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th10_corner.json` | 10 | corner | 114 | 275 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th11_turtle.json` | 11 | turtle | 124 | 300 | 8 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th11_compartment.json` | 11 | compartment | 124 | 300 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th11_farming.json` | 11 | farming | 124 | 300 | 1 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th11_funnel.json` | 11 | funnel | 124 | 300 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th11_spread.json` | 11 | spread | 124 | 300 | 8 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th11_corner.json` | 11 | corner | 124 | 300 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th12_turtle.json` | 12 | turtle | 132 | 300 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th12_compartment.json` | 12 | compartment | 132 | 300 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th12_farming.json` | 12 | farming | 132 | 300 | 8 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th12_funnel.json` | 12 | funnel | 132 | 300 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th12_spread.json` | 12 | spread | 132 | 300 | 8 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th12_corner.json` | 12 | corner | 132 | 300 | 1 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th13_turtle.json` | 13 | turtle | 138 | 300 | 8 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th13_compartment.json` | 13 | compartment | 138 | 300 | 4 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th13_farming.json` | 13 | farming | 138 | 300 | 4 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th13_funnel.json` | 13 | funnel | 138 | 300 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th13_spread.json` | 13 | spread | 138 | 300 | 8 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th13_corner.json` | 13 | corner | 138 | 300 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th14_turtle.json` | 14 | turtle | 144 | 325 | 4 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th14_compartment.json` | 14 | compartment | 144 | 325 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th14_farming.json` | 14 | farming | 144 | 325 | 2 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th14_funnel.json` | 14 | funnel | 144 | 325 | 1 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th14_spread.json` | 14 | spread | 144 | 325 | 8 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th14_corner.json` | 14 | corner | 144 | 325 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th15_turtle.json` | 15 | turtle | 147 | 325 | 1 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th15_compartment.json` | 15 | compartment | 147 | 325 | 8 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th15_farming.json` | 15 | farming | 147 | 325 | 1 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th15_funnel.json` | 15 | funnel | 147 | 325 | 1 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th15_spread.json` | 15 | spread | 147 | 325 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th15_corner.json` | 15 | corner | 147 | 325 | 2 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th16_turtle.json` | 16 | turtle | 143 | 325 | 1 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th16_compartment.json` | 16 | compartment | 143 | 325 | 8 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th16_farming.json` | 16 | farming | 143 | 325 | 1 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th16_funnel.json` | 16 | funnel | 143 | 325 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th16_spread.json` | 16 | spread | 143 | 325 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th16_corner.json` | 16 | corner | 143 | 325 | 8 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th17_turtle.json` | 17 | turtle | 145 | 325 | 2 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th17_compartment.json` | 17 | compartment | 145 | 325 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th17_farming.json` | 17 | farming | 145 | 325 | 8 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th17_funnel.json` | 17 | funnel | 145 | 325 | 1 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th17_spread.json` | 17 | spread | 145 | 325 | 4 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th17_corner.json` | 17 | corner | 145 | 325 | 2 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th18_turtle.json` | 18 | turtle | 146 | 325 | 2 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th18_compartment.json` | 18 | compartment | 146 | 325 | 2 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th18_farming.json` | 18 | farming | 146 | 325 | 2 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th18_funnel.json` | 18 | funnel | 146 | 325 | 1 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th18_spread.json` | 18 | spread | 146 | 325 | 1 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th18_corner.json` | 18 | corner | 146 | 325 | 1 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th19_turtle.json` | 19 | turtle | 149 | 350 | 8 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th19_compartment.json` | 19 | compartment | 149 | 350 | 1 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th19_farming.json` | 19 | farming | 149 | 350 | 4 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th19_funnel.json` | 19 | funnel | 149 | 350 | 4 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th19_spread.json` | 19 | spread | 149 | 350 | 1 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th19_corner.json` | 19 | corner | 149 | 350 | 4 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |

Town hall 1 has no walls, so the two styles that are only about walls
(compartment, funnel) start at town hall 2.

Buildings are at the highest level their town hall allows (capped at the levels
the simulator has data for). Builder huts follow what a village of that level
usually owns (2, 2, 3, 4, then 5), not the cap of 5; the clan castle appears from town
hall 3, where it can be rebuilt.

How hard they are for the two baseline attackers, next to bases from the random
generator:

    uv run python -m clashrl.layouts bench                   # default (under-strength) army
    uv run python -m clashrl.layouts bench --full-army
    uv run python -m clashrl.layouts bench --basegen-levels  # same levels as generate_base
