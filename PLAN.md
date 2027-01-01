# Plan: screenshot in, 3-star attack out

**Goal.** Give the tool a screenshot of any Clash of Clans base. It rebuilds
that base in the simulator, finds an attack that 3-stars it there, and shows the
attack as a step-by-step plan and a replay.

The target is every town hall level in the live game. Work goes level by level
from the bottom, because each level adds rules on top of the ones below it.

The tool only simulates. It never touches the game client or plays for you.

## Pipeline

```
screenshot ──► base parser ──► layout.json ──► simulator ◄──► solver ──► plan.json + replay
               (vision)        (data)          (1:1 rules)   (search/RL)
```

| Stage | What it has to do | State today |
|---|---|---|
| Base parser | Find every building, its level and its tile position in a screenshot | works with no clicks on real TH3-19 screenshots; 89 labelled screenshots (labels checked twice), each held out in turn: 99.7-100% of what is found right at TH3-8, 96-99.4% at TH9-19, recall 94.8-100%; eight unseen TH13 pictures all parse, four scored against hand-drawn keys at 96% precision and recall; four unseen TH12 pictures parse; eight unseen TH14 pictures: seven parse at once (three keyed: 93% of pieces right), the eighth is rescued by trying the other grid readings when a parse does not fit; eight unseen TH15 pictures all parse (four keyed: 94% of pieces right, 187 of 193 defenses); twenty TH16-18 pictures kept away from the parser all parse (twelve keyed: 95% of pieces right at TH16, 96% at TH17, 93% at TH18, 542 of 548 defenses, trap levels right on 412 of 467; three came out one to four tiles off on the first run and the field-placement fix for that used two of them); a parse that does not fit is reported as such; eight unseen TH19 pictures all parse (four keyed: 96% of pieces right, 168 of 170 defenses, none made up); with the multi gear tower's two looks told apart and missing defenses looked for once more, the sixteen keyed TH16-19 pictures have 96% of pieces and 712 of 718 defenses right; next: walls missed or made up (what costs plans the most now), the revenge tower, the multi gear tower in its low mode (14 of 18 on the labels), TH19 wall levels 19 and 20 taken for each other, TH15-17 spring trap levels (one level in the labels, three looks), crowded traps, the TH18 workshop a tile off, small buildings on the map's edge (collectors, army camps, squad barracks, crafting station) |
| Layout | One plain-data format every stage agrees on | exists (`Placement` list), checked by `clashrl.layouts` |
| Simulator | Behave like the real game: stats, targeting, pathing, air, traps, spells, heroes | TH1-19 (the newest) with heroes (including the Grand Warden and Dragon Duke) and their pets, hero slots, hero banners and clan castle defenders; every compared stat matches the reference or is a documented difference; 281 sourced behavior facts played through the sim; not yet checked against recorded real attacks |
| Solver | Find a 3-star attack on *this* base, with *this* army | picks the army (siege machines from TH12, two from TH16, its own castle troops from TH10, pets from TH14) and plans without seeing traps, hidden teslas or castle troops; budgets count awake time and are kept (about 3 minutes a solve, 5-6 from TH13, where refining runs 240 s: on ten real TH13-14 bases that lifts the plans from 79% to 89.5% of unseen replays with everything varied, the worse of two solves from 75% to 86%; from TH13 a solve is two solves side by side and a last stage on their plans with cleanup drops, about 9 minutes: 76% to 88% on four TH14 bases planned from screenshots, 73% to 90% on three true layouts, the worst solve 81 instead of 39); all six TH19 fixtures have a plan that holds in 190+ of 200 unseen replays (best of several solves); TH9-14 turtle and corner fixtures tried hold with one default solve; TH15 spread does not and TH16 turtle does not reliably, mostly on the fixture's own hidden teslas; the four TH13 labelled bases 3-star 31-40 of 40; from a screenshot it also plans against buildings the parse may have missed, which lifts plans made on a parse and replayed on the real base from 84.5% to 90.5%; from TH13 an exam in new scenarios decides whether the last stage is needed, whether its plan stays, and whether the solve goes on (until 95% or 27 minutes): 93.4% to 95.3% over ten solves of three weak TH16-19 bases, no change on seven steadier ones; end to end on four unseen TH13 screenshots the plan 3-stars the true base 89% of the time on average (79-99%), on four unseen TH14 screenshots 70% (38-86; 80.5% with the bases' own traps), up from 64% with the shorter tuning, on four unseen TH15 screenshots 74% (61-91; 79% with own traps) and with the two-solve default 84% (70-99; 92% with own traps); on twelve keyed TH16-18 screenshots 77% at TH16 (51-93; 80% with own traps), 93% at TH17 (89-97; 98%) and 90% at TH18 (82-95; 88%), and on four unseen TH19 screenshots 91% (77-98; 91% with own traps), one solve each; the same sixteen TH16-19 screenshots with the compiled simulator, the exams and the newer parser: 93.9% (80-100; 95.1% with own traps) against 88.3% (52-97.5) for the earlier plans on the same keys, 13 of 16 at 90% or more, 98.3% on their own parses; the hardest TH14 war base loses to two parse mistakes in the corner the plan opens in, and tuning against corner mistakes did not help; next: the TH14 war base whose parse is wrong in its opening corner (still 56-96 between solves), more than one solve a base at TH16-19 to tell the parser's part from the noise between solves (about 5 points, 12-19 at worst), then the bases still under 85% (when both solves end on the same unreliable army, the best dropped one now gets a second chance in the last stage: 71% to 80% on three TH16 bases, but it rarely comes up; an army per solve on a near tie did not help) (`scripts/solve.py`, `scripts/attack.py`, `scripts/check_transfer.py`) |
| Output | Deploy plan a human can follow, plus the replay viewer | `scripts/attack.py IMAGE` runs the whole chain and writes the overlay, layout, plan and replay |

Two facts shape the design:

1. **Solve per base, don't rely on generalizing.** An agent trained on one base
   3-stars it every time; an agent trained on many is barely better than random
   on a new one. So the solver optimizes against the given base directly. A
   general agent is still worth having, but as a warm start that makes the
   per-base search fast (the AlphaZero idea: prior + search).
2. **A sim 3-star only means something if the sim is right.** Fidelity is the
   long pole. It is done town hall by town hall, each level checked against
   reference data before moving on.

## Shared formats (the contracts between stages)

**Layout** (`save_layout` / `load_layout`): a JSON list of buildings.
`x, y` is the footprint's top-left tile on the 44x44 map.

```json
[{"name": "town_hall", "x": 20, "y": 20, "level": 3}, ...]
```

**Screenshot label** (written by the editor, read by the vision code): the
screenshot, where the map's four corners are in the image, and the layout.
Corners are the pixel positions of tile corners (0,0), (44,0), (44,44), (0,44).

```json
{"image": "th3_001.png",
 "corners": {"top": [960, 80], "right": [1790, 540], "bottom": [960, 1000], "left": [130, 540]},
 "layout": [ ... ]}
```

**Attack plan** (written by the solver): everything needed to replay the attack
exactly. `x, y` is where the unit is dropped: a whole number names a tile (its
center), a decimal is the exact point. `t` is seconds from start. A spell is a
deploy whose `troop` is the spell's name. `troop_level` is one level for all
units or a `{name: level}` table. `sim_seed` is the simulator's seed.
Hero abilities are a second list, left out when empty:
`"abilities": [{"t": 31.5, "hero": "barbarian_king", "hp_below": 0.5}]` means
use the ability at 31.5 s or as soon as his health falls below half, whichever
comes first. The solver adds a `solver` entry: the army it chose and the ones it
tried, what it was not allowed to see (traps, hidden teslas, castle troops) and
whether it planned for tap error, and how often the plan still 3-stars under
other seeds with each unknown varied (`robustness_*`).

```json
{"army": {"giant": 4, "archer": 20}, "troop_level": 3, "sim_seed": 0,
 "deploys": [{"t": 0.0, "troop": "giant", "x": 5, "y": 21}, ...],
 "result": {"destruction": 1.0, "stars": 3, "time_used": 141.2}}
```

## Milestones

| # | Milestone | Done when |
|---|---|---|
| M1 | **Solve a base you type in** | editor -> layout.json -> `solve` -> 3-star plan + replay, for TH1-4 |
| M2 | **TH1-5 rules are right** | air units, air defense, wizard tower, traps, goblins, balloons, wizards, lightning; every stat matches the reference tables |
| M3 | **Screenshot to layout** | parser recovers a labeled TH<=5 screenshot with >=95% of buildings on the right tile |
| M4 | **Fast solve** | a new TH5 base is solved in under 5 minutes on a laptop (general prior + per-base search) |
| M5 | **TH6-TH10** | heroes, more spells, teslas, x-bows, inferno towers, clan castle troops |
| M6 | **TH11 to the newest town hall** | eagle artillery, scattershot, siege machines, hero equipment, pets, and whatever each later level adds. The target is every town hall level in the live game, one level at a time, each checked against the reference tables. |

## Round 1 workstreams (run in parallel)

Each workstream owns its files and touches nothing else. No workstream edits
`pyproject.toml`, `uv.lock`, `README.md` or `PLAN.md`; those are integrated
afterwards.

| Workstream | Owns | Delivers |
|---|---|---|
| **solve** | `src/clashrl/solve.py`, `scripts/solve.py`, `tests/test_solve.py` | `solve` command: layout + army -> 3-star plan JSON + replay. Compares per-base PPO against a direct plan search. Replays a plan deterministically. |
| **editor** | `src/clashrl/replay_viewer.html`, `src/clashrl/editor.html`, `src/clashrl/web/`, `src/clashrl/replay.py`, `scripts/editor.py`, `scripts/replay.py`, `tests/test_replay.py` | Base editor in the browser with a screenshot underlay and corner calibration; exports layouts and screenshot labels. Shared drawing code for editor and viewer. Unknown buildings and troops still render. |
| **vision** | `src/clashrl/vision/`, `scripts/parse_screenshot.py`, `scripts/train_parser.py`, `tests/test_vision.py` | Screenshot + corners -> layout: map geometry, dataset builder from labels, a small detector and its training script, accuracy report. Proven end to end on synthetic images until real labels exist. |
| **sim** | `src/clashrl/world.py`, `pathing.py`, `stats.py`, `basegen.py`, `env.py`, `baselines.py`, `render.py`, `src/clashrl/data/`, `tests/test_sim.py` | M2: the TH1-5 rule set with sourced stats. Troop and channel lists in the env become data-driven. |
| **bases** | `src/clashrl/layouts.py`, `bases/`, `tests/test_layouts.py` | Layout validation (bounds, overlaps, per-TH building caps) and a set of realistic hand-style bases per TH to benchmark the solver on. |
| **ref-stats** | `reference/stats/`, `reference/SOURCES.md`, `scripts/check_reference.py` | Machine-readable stat tables for every building, troop, spell, trap and hero up to TH10, with sources. |
| **ref-mechanics** | `reference/mechanics.md` | A sourced spec of how the real game behaves: targeting, pathing, walls, traps, spells, deploy rules, stars, timing. Each rule tagged with how sure we are. |

## Round 2 (after round 1 is merged)

- Wire `reference/stats` into the sim data and add a test that fails on any mismatch.
- Adapt the policy and solver to the new troops and spells; add army choice to the solver.
- Speed: profile training and the sim, vectorize the hot paths. (Done for the sim: its inner loops
  are in C, compiled on first use, about 3.3 times less work an attack with identical outcomes.)
- Train a general prior on the realistic bases and use it to warm-start `solve`.
- Parser on real screenshots with no hand labeling by the user: detect the map
  grid automatically, seed a few labels by reviewing overlay images, cut building
  exemplars from those, auto-label the rest, then measure M3.

## Known limits

- **Traps and clan castle troops are invisible in a screenshot.** The solver
  will have to plan against likely trap spots (sample several placements and
  prefer plans that survive most of them).
- **The attacker's army is not in the screenshot.** You give `solve` your army
  and troop levels, or let it pick one that fits your camps.
- **Real stats change with game updates.** The reference tables carry a date
  and source so they can be refreshed.
- **The parser needs real screenshots** to be built against. The user only
  drops raw screenshots into `data/screenshots/`; corners are detected
  automatically and the few seed labels are made by reviewing overlays, not by
  hand in the editor. Screenshots contain the game's art, so they stay out of
  the repo.
