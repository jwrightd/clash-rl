# Bases

Hand-style bases to benchmark the solver on, one file per town hall level and
design style. They are generated (deterministically) by `clashrl.layouts`, with
the real building counts for each town hall level and every wall piece used:

    uv run python -m clashrl.layouts export            # rewrite these files
    uv run python -m clashrl.layouts check bases/*.json
    uv run python -m clashrl.layouts render bases/*.json   # PNGs in renders/

Format: a JSON list of `{"name", "x", "y", "level"}`; `x, y` is the top-left tile
of the footprint on the 44x44 map (see PLAN.md). Load one with
`clashrl.basegen.load_layout`.

| File | TH | Style | Buildings | Walls | Design idea |
|---|---|---|---|---|---|
| `th1_turtle.json` | 1 | turtle | 11 | 0 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th1_farming.json` | 1 | farming | 11 | 0 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th1_spread.json` | 1 | spread | 11 | 0 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th1_corner.json` | 1 | corner | 11 | 0 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th2_turtle.json` | 2 | turtle | 14 | 25 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th2_compartment.json` | 2 | compartment | 14 | 25 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th2_farming.json` | 2 | farming | 14 | 25 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th2_funnel.json` | 2 | funnel | 14 | 25 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th2_spread.json` | 2 | spread | 14 | 25 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th2_corner.json` | 2 | corner | 14 | 25 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th3_turtle.json` | 3 | turtle | 23 | 50 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th3_compartment.json` | 3 | compartment | 23 | 50 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th3_farming.json` | 3 | farming | 23 | 50 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th3_funnel.json` | 3 | funnel | 23 | 50 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th3_spread.json` | 3 | spread | 23 | 50 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th3_corner.json` | 3 | corner | 23 | 50 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |
| `th4_turtle.json` | 4 | turtle | 27 | 75 | Town hall in the walled core next to the splash defense, other defenses in rooms around it, storages and the rest packed outside as a shield. |
| `th4_compartment.json` | 4 | compartment | 27 | 75 | Every defense in its own small room, rooms sharing walls, so one breach opens only one building. |
| `th4_farming.json` | 4 | farming | 27 | 75 | Storages and the splash defense in the core, town hall left outside far from the base: gives up a star to keep the loot. |
| `th4_funnel.json` | 4 | funnel | 27 | 75 | One ring with deliberate doors that lead troops into lanes between the defenses; the town hall sits in the middle (in its own keep when walls allow). |
| `th4_spread.json` | 4 | spread | 27 | 75 | Anti-3-star: every defense on its own walled island, the rest two tiles apart so the base is as wide as it can be, builder huts in the map corners to run out the clock. |
| `th4_corner.json` | 4 | corner | 27 | 75 | The whole base pushed into one corner of the map with the town hall deepest, so it can only be approached from two sides. |

Town hall 1 has no walls, so the two styles that are only about walls
(compartment, funnel) start at town hall 2.
