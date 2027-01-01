# clash-rl

Give it a screenshot of a Clash of Clans base, and it rebuilds the base in a
simulator that follows the real attack rules, then searches for an attack that
3-stars it. That is the goal; [PLAN.md](PLAN.md) has the milestones and where
each one stands. The other goal is learning reinforcement learning by building it.

```
screenshot -> parser -> layout.json -> simulator <-> solver -> plan.json + replay
```

The simulator covers Town Hall 1 to 19; the screenshot parser covers Town Hall 3 to 19. All art in
the viewer and editor is original and drawn in code. No game assets are in
this repository, and screenshots stay out of it (`data/screenshots/` is ignored).

## Quickstart

```bash
uv sync                                                  # install (Python 3.12)
uv run pytest                                            # all tests

# screenshot to attack, one command (build the parser's examples once first, see below)
uv run python scripts/attack.py data/screenshots/base.jpg

# attack a base from a layout file
uv run python scripts/solve.py --layout bases/th3_spread.json
uv run python scripts/replay.py --agent random --layout bases/th5_compartment.json --army full

# build or fix a base by hand in the browser
uv run python scripts/editor.py --layout bases/th4_compartment.json

# read a base from a screenshot (put screenshots in data/screenshots/ first)
uv run python scripts/train_parser.py --labels data/labels --exemplars models/exemplars.pt
uv run python scripts/parse_screenshot.py data/screenshots/base.jpg --out layout.json --overlay check.png

# reinforcement learning
uv run python scripts/train.py --steps 1_000_000         # train a general attacker
uv run python scripts/evaluate.py                        # baseline scores
uv run tensorboard --logdir runs                         # training curves

# data checks
uv run python scripts/check_reference.py                 # sim data vs reference tables
uv run python -m clashrl.layouts check bases/*.json      # are these legal bases?
```

- **`scripts/attack.py`** reads a screenshot, rebuilds the base, picks an army
  for its town hall, plans against traps, hidden teslas and castle troops it
  cannot see, and writes the
  overlay to check, the layout, the plan and a replay into `renders/attack_NAME/`.
  Pass `--th N` if it misreads the town hall level.
- **`scripts/solve.py`** picks an army and searches for a 3-star attack on one
  base (`--army full` or `--army "giant=4,archer=20"` pins it, `--hidden` plans
  as if traps, teslas and castle troops were unseen) and writes
  `plan.json` (every drop, replayable exactly), the layout and a replay into
  `renders/solve_NAME/`.
- **`scripts/replay.py`** records attacks into a self-contained HTML viewer with
  an isometric look: play, scrub, zoom, a destruction timeline, a deploy log, and
  overlays for the red zone, defense ranges, shots, targets and hidden traps.
- **`scripts/editor.py`** opens a browser editor that places buildings and traps
  on the 44x44 map and checks them against the town hall's limits.
- **`scripts/parse_screenshot.py`** finds the map grid in a screenshot on its
  own, matches buildings against labelled examples in `data/labels/`, and writes
  a layout plus an overlay picture to check it by eye.

## Where it stands

| Part | State |
|---|---|
| Simulator | Town Hall 1-19, the newest: every troop, spell and defense those levels have (at 10: inferno towers in single and multi mode, miners that burrow under walls, bowlers, clone and bat spells; at 11: eagle artillery, tornado trap, electro dragon, ice golem, three super troops, invisibility spell; at 12: the giga tesla, siege machines that carry the attacker's castle troops, yeti, headhunter, overgrowth spell; at 13: giga inferno, scattershot, Royal Champion, dragon rider, apprentice warden, siege barracks, log launcher, recall spell; at 14: the pet house with four pets (Mighty Yak, Unicorn, Electro Owl, L.A.S.S.I), armed builder's huts whose builders repair, electro titan, druid who turns into a bear, flame flinger, ice block spell, and the Giga Inferno's poison when it falls; at 15: the monolith, spell towers that cast rage, poison or invisibility, root rider, furnace and firemites, battle drill, revive and angry spells, the Dragon Duke, and the other pets; at 16: ricochet cannon, multi-archer tower, thrower, ruin witch and her knights, troop launcher, totem spell, spirit fox and angry jelly; at 17: the town hall's inferno artillery, multi-gear tower, firespitter, giga bomb, meteor golem that splits and rejoins, sky wagon, Sneezy, heroic spell; at 18: the town hall's guardians (longshot, smasher, logger), revenge tower, super wizard tower, greedy raven; at 19: the town hall's own troops, guardian shrine, spiky tower, firecracker tower), the Barbarian King, Archer Queen and Grand Warden with their abilities, the Minion Prince, hero slots, clan castle defenders. Of 11731 compared stats, all match the reference tables except 9 documented differences and 90 with no reference value (`scripts/check_reference.py`, enforced by a test). 281 sourced facts about how attacks play out (kill times, spell counts, ranges, trap triggers, targeting, and a check of the air attack: dragons against air defenses, lightning, air traps) are played through the sim in `tests/test_behavior.py`; most must pass, a few weakly sourced ones are informational. `src/clashrl/data/SOURCES.md` lists each rule, how sure it is, and every assumption made where the sources are silent. Not yet checked against recorded real attacks. The inner loops (the path search, and the ticks on which nothing happens) are also written in C (`src/clashrl/_core.c`) and compile themselves with the system's C compiler the first time the simulator is imported; without a compiler, or with `CLASHRL_PURE=1`, the Python versions run instead and give the same results. Over 402 attacks at Town Hall 3-19 every outcome is identical with and without them, and an attack costs 0.033 s of processor time instead of 0.109 s (3.5 times less at Town Hall 19). |
| Screenshot parser | Works end to end with no clicks on real Town Hall 3-19 screenshots. The map grid is found by the smooth buildable field, checked against a second reading from the lawn's colour where the two disagree, and moved onto the sprites to the pixel. Wall levels are decided once per picture. On 89 labelled screenshots, each parsed with its own examples held out, found / right on the right tile with the right type (precision/recall): TH3 100/100, TH4 99.9/99.7, TH5 100/99.1, TH6 99.7/98.2, TH7 99.7/99.5, TH8 99.8/98.5, TH9 97.7/97.2, TH10 97.9/94.8, TH11 98.5/98.3 (two pictures), TH12 99.4/98.2 (four), TH13 98.7/97.9 (four), TH14 96.3/98.2 (six), TH15 97.3/98.1 (six), TH16 98.6/95.9 (six), TH17 97.7/97.1 (six), TH18 96.0/95.5 (six), TH19 97.3/95.8 (six); 98.0/97.3 over all (96.9/96.2 with the level right too), with the town hall level right on every one. Town Hall 3-18 stood at 98.2/95.7 before Town Hall 19 was added and is 98.1/97.4 now: more walls are found, at the price of some false ones. Town Hall 19 needed six labelled pictures and four changes: the map's rim of three tiles round the field, where decorations stand, no longer counts as part of the base when the grid is placed (three of the six pictures had come out 3 to 17 tiles off, or on a wrong tile size); a base's second wall level counts from 7% of its walls and, when it is that rare, only if it is the level next to the first; wall art keeps the pixels that look like the ground on some pictures but not on others (the olive stone of level 20 on war sand); and a faint wall is believed where it carries on a run. Town Hall 18 had needed six labelled pictures and more code than any level before it: the darker shading toward a screenshot's edges is taken out before anything is matched (the example library is cut from pictures treated the same way), buildings the picture's edge cuts off are matched on the part that shows, every piece is looked at again in the picture after the layout is put together, and one matched on bare ground, a trap read off the sprite of the building in front of it, or a wall put in to fill a gap where nothing shows is left out (376 such walls on the labelled pictures, 44 of them real), a base may hold two wall levels, the town hall is looked for in place when the voted grid offset shows none, and the 44x44 field is placed by the ground along an axis the base does not pin. A picture takes about three minutes (183 s on average over the 89, 267 s at Town Hall 19). Before it had Town Hall 16 and 17 examples the parser read none of those twelve pictures' town halls right and scored 40.6/23.7 on them; they needed labels and one rule (a base that fills the whole field, with a wall ring one tile inside its edge, was read one tile too low: a grid whose last rows lie on the surroundings is moved one tile up), and Town Hall 3-15 moved from 96.3/94.7 to 96.4/94.9. Before it had Town Hall 15 examples the parser read all six Town Hall 15 pictures as 14 and scored 46.6/35.3 on them; Town Hall 15 needed labels and no new code, and the lower levels moved by a few walls a picture (96.4/95.1 to 96.6/95.0 over TH3-14). In the Town Hall 14 and 15 labels the same art always has the same level (bombs have two looks at 15). These labels were checked a second time against the pictures and corrected (walls, traps, pieces a tile off, and the hero hall and dark barracks, which every label had the wrong way round); the previous parser scores 90.8/87.0 on the corrected labels. On eight more Town Hall 13 screenshots no part of the parser had seen, run once, all eight read as TH13 with 72-83 of 87 buildings matched well; four were scored against answer keys drawn separately by hand: 409-419 of about 433 pieces right each (1656 of 1730 in all, 96% precision, 96% recall), 177 of 188 defenses, misses mostly buildings cut off by the picture's edge. Four unseen Town Hall 12 screenshots all read as TH12 with 73-79 of 85 matched well. An earlier unseen set of seven had three pictures whose tile size was read wrong (3/4 of a tile, or too small where the outer tiles are dark dirt); the tile size is now also read from a scan of all sizes, taken only when the buildings match better on it, and those three score 404-423 of about 436. A parse that does not fit the picture is reported as such, never as a higher town hall. On eight Town Hall 14 screenshots no part of the parser had seen, run once, seven read as TH14 with 75-84 of 88 buildings matched well; three of those had answer keys drawn separately by hand: 402-427 of about 440 pieces right (93%), 133 of 138 defenses. The eighth was read on a grid 5% too small and 9 tiles off and reported as not fitting; a parse that does not fit is now tried again on the other readings of the grid (sizes from a scan of all sizes, centred on the lawn's outline), and the one the buildings fit far better is kept: that picture then scores 423 of 460 (45 of 47 defenses), though it was no longer unseen. Map corners given with `--corners` are now only refined within a tile, never moved by whole tiles. On eight Town Hall 15 screenshots no part of the parser had seen, run once, all eight read as TH15 with none in doubt; four had answer keys drawn separately by hand: 411-426 of about 442 pieces right each (1663 of 1767 in all, 93% precision, 94% recall), 187 of 193 defenses with every level right; the extras are mostly walls and small bombs, and seeking air mines are read a level too high. On twenty Town Hall 16, 17 and 18 screenshots kept away from the parser's making (eight, six and six), all read the right town hall, none in doubt. On the first run three had the whole base one, three and four tiles off, each on a grid the grid stage had said it was not sure of; the field's place is now chosen by the ground where the base does not pin it, and an unsure grid is moved by whole tiles when one building lies beyond the field (a sure one still needs three). Two of those three pictures were used for that fix, so they are no longer unseen; the other seventeen layouts came out the same before and after it. Twelve have answer keys drawn separately by hand: at Town Hall 16 1737 of 1833 pieces right (99% precision, 95% recall), 183 of 184 defenses, 148 of 159 traps; at Town Hall 17 1750 of 1825 (96% and 96%), 181 of 184 defenses, 159 of 172 traps; at Town Hall 18 1695 of 1822 (97% precision, 93% recall), 178 of 180 defenses, 160 of 175 traps. Trap levels are right on 412 of the 467 traps found (192 of 285 before). The Town Hall 16 and 17 pictures had been run once before on the previous parser (1673 and 1741 right), and what it missed there, pieces in the darker top and bottom corners, is what the edge-shading work set out to fix, on labelled pictures only; the base whose clan castle and three corner buildings were missed now has them all. What is still missed is mostly walls (3580 of 3822 found), a few collectors and camps on the map's edge, and at Town Hall 18 the workshop a tile off on three of four pictures and the revenge tower or a multi gear tower now and then. On eight Town Hall 19 screenshots kept away from the parser's making, run once, all eight read as TH19, none in doubt, with 79-86 of 88 buildings matched well; four have answer keys drawn separately by hand: 1859 of 1931 pieces right (97.5% precision, 96.3% recall), 168 of 170 defenses with none made up, 165 of 175 traps, 1304 of 1358 walls, the level right on 1784 of the 1859. The two defenses missed are a multi gear tower and a hidden tesla the picture's edge cuts off. When no town hall is recognised the parser says so with a best guess of its level, and `attack.py` stops on that, on a parse that found far fewer buildings than the town hall has or is missing two or more kinds of defense, and on a town hall read above any the parser has examples of (unless `--th` is given). Since then the multi gear tower's two looks have templates of their own and its mode is read, and a defense the base is short of is looked for once more where something stands that nothing placed explains (on 64 Town Hall 14-19 pictures that rule was not set on it placed 18: 14 right, 3 wrong, 1 too hidden to tell). Read again with both, the sixteen keyed Town Hall 16-19 pictures have 7137 of 7411 pieces right (97.2% precision, 96.3% recall), 712 of 718 defenses, and the right mode on all twelve of their multi gear towers; the labelled pictures' figures above have not been run again. Weakest at the top levels: the multi gear tower in its low mode (14 of 18 found on the labelled pictures, 12 before), a revenge tower missed in plain view now and then, level 19 walls read as 20, and traps packed close together. Caveats: building levels in the TH12-13 labels, and some in the TH11 ones, are assumed to be the maximum; the labels were made and checked by the same process that tuned the parser, and the rule settings were tuned on the same 59 pictures; walls are filled up to the town hall's cap, so a missed wall becomes an extra one elsewhere (TH10 wall recall is the weakest, 93.3, up from 83.0: walls under the site's watermark); buildings cut off by the edge of the picture, and doubled cannons, are often misread. `uv run python scripts/train_parser.py --labels data/labels --leave-one-out` reruns the measurement. |
| Solver | Picks the army itself (several candidate armies built from what each unit does; from Town Hall 12 a siege machine, and from Town Hall 10 the attacker's own castle troops, released when the machine gets there; from Town Hall 14 each hero's pet), then searches for a 3-star plan and tunes it on versions of the base with traps, hidden teslas and castle troops it cannot see placed at random, and with taps a little off. Hidden traps are drawn half from a general guess and half the way the fixture generator places them. Tuning is a race in which every plan keeps all its runs, always in new scenarios, then the best few plans are tried again on 30 scenarios none was tuned on and the one that 3-stars most often is kept, so a lucky plan does not win. Checks replay 40 other sim seeds and give a 90% interval. Every time budget counts only time the machine is awake, and every stage keeps to it: a solve takes about 3 minutes on 4 workers, 5-6 from Town Hall 13 up, where tuning runs longer (240 s instead of 90: on ten real Town Hall 13 and 14 bases from labelled screenshots, two solves each, the plan 3-stars 89.5% of 100 unseen replays with traps, teslas, castle troops and taps varied instead of 79%, the worse of two solves 86% instead of 75%, and 88% instead of 83% with each base's real traps; the hardest, a TH14 farm base, stays near 75%). From Town Hall 13 a solve is now two solves run side by side, each with its own workers, and then a last stage of 150 seconds: one race in new scenarios between the plans both solves ended with, on all the workers, armies as they are, in which a plan may also hold troops back and drop them next to what still stands (a cleanup drop). That takes about 9 minutes and 8 cores (less when the last stage is not needed, up to 27 minutes when the plan stays short, see below). On four Town Hall 14 bases planned from their screenshot parses, four solves each, the plan 3-stars the true base in 87.6% of 100 replays with everything varied instead of 76.4% (per base 86, 98, 94.5 and 72 instead of 73, 80, 91 and 61.5; the worst solve 56 instead of 48), and on three true layouts, two solves each, 89.7% instead of 73.3% (worst 81 instead of 39); with each base's own traps 91% instead of 83%. Twenty of the 22 solves got better and none fell by more than 2. Most of the spread between solves had come from the plan, not the army (74% of it lay between plans grown from the same army), and choosing among finished plans alone recovered little of it. The war base whose parse is wrong in its opening corner is still unsteady (56 to 96): its plans hold on the parse 80-94 times in 100, so what is left there is the parse's. The figures were measured with 3 workers a solve and a 200-second last stage, on a machine kept to 6 cores. `--restarts N` sets how many solves (beyond what fits side by side they run one after the other), `--finish-seconds` the last stage, and `--cleanup` allows cleanup drops in the solves themselves (off by default: with the solver choosing the army it did not help). The standard for a base is a 3-star in at least 190 of 200 replays as given and 180 of 200 with traps placed at random, on sim seeds the solver never saw. All six Town Hall 19 fixtures have a plan that meets it (197-200 as given, 191-199 random traps; 174-200 with traps, hidden teslas, castle troops and taps all varied at once). Those plans are the best of several solves, most with 5-10 minutes of tuning; one default solve can fall short (corner: 184). One default solve each at lower levels met it on TH9, TH10 and TH14 turtle and TH12 and TH13 corner (198-200 as given, 180-198 all varied). TH16 turtle is a matter of luck between solves (172 and 189 as given with the longer tuning), and TH15 spread is not solved (34-183): plans that win most random placements can lose on the fixture's own hidden teslas, which the solver is not shown. The other TH13-18 fixtures have not been measured this way. Electro dragons win the army choice on most bases from Town Hall 11 up; at Town Hall 15-16 the totem is timed like a freeze, two siege machines go in at 16, and the full army is no longer tried from 13 (it simulates at half speed and its plans were the weakest). From a screenshot it also tunes against versions of the base with what the parse may have missed put back at random (each piece the town hall allows beyond what was found, with chance 0.7, on free ground; `--missing`). On the four labelled Town Hall 13 bases one default solve each 3-stars 31-40 of 40 with traps, teslas, castle troops and taps all varied. A plan made on a parse and replayed on the real base (`scripts/check_transfer.py`; leave-one-out parses of eleven TH11-13 pictures, 100 seeds each, everything varied) 3-stars 84.5% of the time without that option and 90.5% with it; on the three bases whose parses missed the most (a hero hall, an inferno, builder huts and a cannon at the edge) 75% and 86%. Missed buildings cost the most; a wrong level or a stray wall costs little. The option costs a few points when the parse is complete. End to end on four unseen Town Hall 13 screenshots (default `attack.py`, about 4-6 minutes each), the plan made from the screenshot and replayed on the true base, drawn separately by hand, 3-stars 95, 83, 79 and 99 of 100 times with traps, teslas, castle troops and taps varied (89% on average), and 93, 81, 53 and 100 with the true base's own traps; the 53 is a war base whose real traps catch the plan, and on the farm base the loss comes from several buildings missed together in the map's corners. The same on four unseen Town Hall 14 screenshots: with 90 seconds of tuning, 80, 47, 88 and 41 of 100 with everything varied (64% on average) and 72, 39, 100 and 67 with the true base's own traps; with the 240 seconds now used from Town Hall 13 (7-11 minutes each, two at a time), 77, 80, 86 and 38 (70%) and 79, 65, 100 and 78 (80.5%). The 38 is a war base whose plan holds on its own parse only 66 times in 100 and loses most often in one corner (a cannon, an archer tower and a drill); putting any one of the parse's mistakes right does not lift it, but two together do: a gold mine on the map's edge that the parse missed and a drill it made up out of a hidden tesla behind walls, both in the corner where every plan opens (the true base with either one as parsed scores as well as the parse). On its true layout the same base scores anywhere from 39 to 85 between solves. Tuning against parses with missed buildings put back mostly near the map's top and bottom corners (where 28 of 37 misses on unseen pictures were) or with corner buildings left out did not help: 76% fell to 70-73% over sixteen solves, so the scenarios are unchanged. On the farm base that went from 47 to 80, the parse's mistakes (a drill where there is none, an archer tower a tile off, four buildings missed) had cost 38 points with the shorter tuning. The same on four unseen Town Hall 15 screenshots (9-11 minutes each on a busy machine): 61, 67, 76 and 91 of 100 with everything varied (74%) and 60, 70, 92 and 94 with the true base's own traps (79%); the plans hold on their own parses 77, 93, 92 and 95 times, so the gap on the first two is what the parse got wrong (two army camps missed on one). With two solves side by side and the last stage, from the same four parses (one solve each, about 9 minutes): 99, 70, 76 and 89 with everything varied (84%) and 94, 83, 92 and 98 with the true base's own traps (92%); the plans hold on their own parses 96, 84, 96 and 91 times. On the twelve keyed Town Hall 16, 17 and 18 screenshots (parse, one solve of 8 to 9 minutes, the plan played 100 times on the true base): at Town Hall 16 88, 76, 51 and 93 with everything varied (77%) and 95, 85, 39 and 99 with the true base's own traps (80%); at Town Hall 17 97, 90, 94 and 89 (93%) and 99, 94, 100 and 97 (98%); at Town Hall 18 82, 95, 94 and 88 (90%) and 62, 100, 93 and 97 (88%). The plans hold on their own parses 97, 95, 66 and 99, then 93, 93, 98 and 91, then 96, 99, 99 and 94 times. With the parser before this one the same Town Hall 16 bases gave 38, 92, 81 and 91 (76%) and the Town Hall 17 ones 88, 91, 96 and 88 (91%), one solve each: the 38 was a base whose clan castle, three corner buildings and a mortar the parser missed, and with the castle and corner found it is 88; two others came out lower on this solve, so Town Hall 16 as a whole did not move. The 51 is a war base where the army choice went wrong, not the parse: the short trial that picks the army put a queen walk with miners and hog riders ahead of electro dragons by 10 of 19 against 8 of 18, both side-by-side solves took it, and its plan holds on its own parse only 66 times in 100; the same parse with the electro dragon army given by hand scores 99 on the parse, 90 on the true base and 100 with its own traps. The Town Hall 18 base at 62 with its own traps loses to where its real traps lie. On the four keyed Town Hall 19 screenshots, never seen by the parser (parse, one solve of about 9 minutes on a machine doing nothing else, the plan played 100 times on the true base): 98, 93, 77 and 95 with everything varied (91%) and 97, 89, 79 and 98 with the true base's own traps (91%); the plans hold on their own parses 97, 90, 80 and 95 times, so nearly all that is lost is the plan's, not the parse's. All four are meteor golem attacks. The 77 is a home base on which an inferno tower and two firecracker towers most often outlive the attack. When both solves end on the same army with plans that are not reliable yet (under 85%), the best other army that dropped out close behind now gets half of the last stage alone and then races them: from saved pairs of solves of three Town Hall 16 bases, run three times each way, 80.2% of 1800 replays on the true base instead of 70.6% (the rule was set on those same three). It is rare: it came up in none of the eleven whole solves made since. Giving the two solves an army each from the start, when the trial is a near tie, did not help (88.6% against 92.1% over eight pairs). One solve differs from the next by about 5 points on the same base, 12 to 19 at worst, and on a busy machine the army trial is cut short, so single figures here should be read with that in mind. Pets: a pet that walls stop (the yak) is no longer given to a flying hero, and tuning tries a few other pairings; neither moved the 3-star counts beyond the noise between solves. Since the simulator's inner loops are compiled the same nine minutes hold about three times the attacks. Ten default solves of seven labelled Town Hall 15-18 bases, each plan replayed 600 times on the true base with everything varied, 3-star 97.2% on average and 93.7% at worst; among them are the bases that used to be the least reliable (`th16_war_145` 97.5 and 93.7, `th18_war_213` 98.0 and 95.5, `th16_defence_87` 98.7 and 98.3, `th16_farm_34` 96.5). From Town Hall 13 a solve now also examines itself, in 200 to 400 new scenarios no plan was tuned or chosen on. When the best plan of the two solves 3-stars 97% of them there is no last stage; otherwise the last stage's plan has to do at least as well as the one it started from, and while the plan stays under 95% the solve goes on, refining it further and with new pairs of solves in turn, until it gets there or 27 minutes have gone by (`--max-minutes`; 0 stops after the last stage). Most solves take 6 to 9 minutes as before; 4 of 22 went on. On three bases that were weak (`th19_war_45`, `th19_defence_23`, `th16_war_145`; ten solves, 600 replays each on the true base) plans went from 93.4% to 95.3% (+1.9, standard error 0.6; the worst from 86.8 to 90.5), and on seven steadier ones they stayed at 97.5%. Of 20 plans the exam called reliable, 17 held 95% in those replays and the other three 94.3 to 94.8. The exam runs on the layout the solver was given, so it cannot see what a parse got wrong. All these solves were given the labelled layout, not a screenshot's parse. From screenshots, the sixteen keyed Town Hall 16-19 pictures kept away from the parser's making were run again with all of the above and the newer parser (default `attack.py` on the picture, one solve each, 5 to 11 minutes and two of 17 and 19; the plan played 200 times on the true base with everything varied): 89, 99.5, 94.5 and 80 at Town Hall 16, 99, 97.5, 94.5 and 91 at 17, 98.5, 100, 94.5 and 91 at 18, and 97.5, 92, 87.5 and 97 at 19, 93.9% on average and 95.1% with the true bases' own traps. The plans measured before, played on the same answer keys, average 88.3% with 52 at worst (+5.6, standard error 3.5); 13 of the 16 bases are now at 90% or more instead of 9. The plans hold on their own parses 98.3% of the time, so most of what is still lost is the parse's: on the base at 80 it is walls, 13 missed and 7 that are not there. These pictures have now been run more than once, though nothing was tuned on them. The army numbers have not been checked against real attacks. |
| General RL attacker | Trained on random bases it barely beats random play on bases it has not seen (see below). The plan is to use it as a starting point for the per-base solver, not as the solver. |

## Layout

```
src/clashrl/
  data/                 every troop, building, spell and rule number (TOML) + SOURCES.md
  stats.py              loads the data into typed stats
  world.py              the simulation engine: no RL in here
  pathing.py            walking cost and paths (walls, gaps, building cores)
  layouts.py            town hall limits, layout checks, realistic base styles
  basegen.py            random base layouts, JSON save/load
  env.py                Gymnasium wrapper: observations, actions, reward, masking
  policy.py             CNN feature extractor for PPO
  baselines.py          random + scripted agents to compare against
  solve.py              per-base attack search, plan files, plan replay
  vision/               screenshot parser: grid detection, matcher, labels, overlay
  replay.py             record attacks -> standalone HTML replay viewer
  replay_viewer.html, editor.html, web/    viewer and editor (canvas, no dependencies)
scripts/                train, evaluate, watch, replay, editor, solve,
                        parse_screenshot, train_parser, check_reference, generalization
bases/                  112 realistic bases, Town Hall 1-19, six styles each, each with its own trap style
data/labels/            labelled screenshots (labels only, no pictures)
reference/              sourced stat tables through Town Hall 10 and the rules spec
tests/
```

The split matters: **world.py is a game engine** you can drive by hand, and
**env.py is the only RL-specific layer**. Fidelity work happens in the engine
and data files. RL work happens in env/policy/training.

## How the sim works

- 44x44 tile map, fixed 0.1 s ticks, 3-minute attack.
- **Red zone:** you can't deploy on or within 1 tile of a live building.
  Destroyed buildings free their area.
- **Troop AI:** a troop looks at the 3 nearest buildings of the kind it prefers
  (giants and balloons: defenses, goblins: resources, wall breakers: walls) and
  takes the one that is cheapest to walk to. Walls can be walked through at a
  cost that falls as the wall loses health, so troops use a gap when one is near
  and break through when the detour is long. Attacks have a wind-up, and troops
  pause briefly after a kill.
- **Defenses:** they lock onto the nearest troop in range. Shots travel; mortar
  and wizard tower shells land where the target stood, so moving troops can
  dodge them. Splash punishes clumped troops.
- **Traps** are hidden until triggered. **Spells** are cast like a deploy.
- **Scoring:** destruction % counts buildings, not HP, and walls don't count.
  Stars come from 50%, the town hall, and 100%.

Every tunable rule constant is in `src/clashrl/data/mechanics.toml` with its
rule ID and confidence.

## The RL setup

| | |
|---|---|
| **Observation** | 82 map layers (walls, building health by type, where you can deploy, ground and air threat, troop density per type, defenders) + a vector of 78 numbers (units left, hero ability ready, time left, destruction, stars) |
| **Action** | `wait 1s`, or `deploy unit k into cell c`. The map is split into a 22x22 grid of deploy cells, with 69 kinds of unit and spell: 33397 discrete actions |
| **Masking** | invalid actions (red zone, units you've run out of) get probability 0 via `MaskablePPO` |
| **Reward** | change in destruction (sums to 0-1) + 0.25 per star |
| **Episode** | one attack. Once the army is fully deployed, the rest plays out instantly |
| **Algorithm** | PPO (sb3-contrib `MaskablePPO`) with a small CNN |

The env's default army is deliberately small (`CHALLENGE_ARMIES` in env.py) so
that how you deploy matters; `FULL_ARMIES` fills the camps.

## Results from the first version of the sim

These numbers are from the first, simpler rule set (Town Hall 3, four troops,
two defenses). They are kept for what they taught; the models no longer fit the
current environment. Evaluated on 100 bases never seen in training.

| agent | destruction | stars | 3★ rate |
|---|---|---|---|
| random | 65.2% | 1.03 | 0% |
| funnel (scripted: everything at one spot) | 10.6% | 0.40 | 2% |
| spatial PPO, 1M steps, sampled actions | 70.8% | 1.09 | 0% |
| spatial PPO, 1M steps, argmax actions | 49.2% | 0.68 | 2% |
| fixed-base PPO, 300k steps, on its own base | 100% | 3.00 | 100% |
| fixed-base PPO, 300k steps, on unseen bases (sampled) | 57.0% | 0.96 | 0% |

- **One base can be learned, a general attacker is hard.** Trained on one fixed
  base the agent 3-stars it every time; on unseen bases the same agent is worse
  than random. That is why the solver works per base.
- **Argmax is worse than sampling.** The greedy policy learned a sensible troop
  order but drops everything on one cell, which splash punishes.
- **More training bases close the gap, but toward random play.** A longer
  experiment (`scripts/generalization.py`, same first rule set, 1M steps per run,
  3 seeds each) trained on 1, 10, 100, 1000 or unlimited distinct bases and
  scored each agent on bases it never saw:

  | training bases | stars on its training bases | stars on unseen bases | destruction, unseen |
  |---|---|---|---|
  | 1 | 1.80 | 0.93 | 61.3% |
  | 10 | 1.54 | 1.05 | 68.1% |
  | 100 | 1.20 | 1.08 | 69.4% |
  | 1000 | 1.11 | 1.08 | 68.9% |
  | unlimited | — | 1.06 | 68.6% |
  | random agent | — | 1.01 | 65.6% |

  ![generalization](results/generalization.png)

  With one base the agent memorizes it and does worse than random elsewhere.
  By 100 bases the gap is nearly gone, but only because training performance
  falls to the unseen level, a little above random. At this budget a general
  attacker does not emerge; that backs the per-base solver.

## RL learning path

Suggested order, each step a self-contained project:

1. **Read and tune what's here.** Watch TensorBoard: `attack/stars`, `ep_rew_mean`,
   entropy, value loss. Change one hyperparameter at a time and see what happens.
2. **Reward shaping.** Try rewarding the town hall more, penalizing troop loss, or
   rewarding destroyed defenses. See how it changes the agent's behavior (and how
   it can be gamed).
3. **Write REINFORCE yourself** on this env (~100 lines of PyTorch). It's slow
   and noisy, which is exactly why baselines and PPO exist.
4. **Write PPO yourself** and match SB3's numbers. That's how you'll really
   understand advantages, GAE, clipping and entropy.
5. **Better architecture:** a fully-convolutional policy that outputs a logit
   *per map cell* (like AlphaStar/MuZero spatial heads) instead of a flat
   layer with thousands of outputs. It should learn much faster.
6. **Curriculum:** TH1 → TH4, growing army, harder bases. Generalization tests
   on unseen layouts.
7. **Self-play:** a second agent that *builds* bases to beat the attacker.
