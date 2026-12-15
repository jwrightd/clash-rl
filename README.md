# clash-rl

A Clash of Clans–style attack simulator, plus a reinforcement learning agent
that teaches itself to attack bases. The long-term goal is a 1:1 recreation of
the real attack mechanics. The other goal is learning RL by building it.

## Quickstart

```bash
uv sync                                                  # install deps (Python 3.12)
uv run pytest                                            # sim + env tests
uv run python scripts/watch.py --agent random            # watch a random attacker
uv run python scripts/evaluate.py                        # baseline scores
uv run python scripts/train.py --steps 1_000_000         # train (~35 min on M4 Pro)
uv run tensorboard --logdir runs                         # live training curves
uv run python scripts/evaluate.py models/ppo_th3/final.zip
uv run python scripts/watch.py --agent models/ppo_th3/final.zip
uv run python scripts/replay.py --agent random --agent models/spatial_th3/final.zip
```

`scripts/replay.py` records attacks tick by tick into `renders/replay.html`, a
self-contained viewer with an isometric, Clash-style look (original art drawn in
code, no game assets): play/pause/scrub, zoom/pan, step frame by frame, a destruction
timeline with deploy markers, a clickable deploy log, and overlays (red zone,
defense ranges, defense shots, troop targets). Add `:sampled` to a model path to
sample its actions instead of taking the argmax, and `--fixed-base SEED` to
replay one specific base.

## Layout

```
src/clashrl/
  data/troops.toml      every troop number (hp, dps, speed, range, ...) per level
  data/buildings.toml   every building number per level
  stats.py              loads the TOML into typed stats
  world.py              the simulation engine: no RL in here
  pathing.py            flow-field pathfinding (walls, gaps, obstacles)
  basegen.py            random base layouts per town hall level, JSON save/load
  env.py                Gymnasium wrapper: observations, actions, reward, masking
  policy.py             CNN feature extractor for PPO
  baselines.py          random + scripted agents to compare against
  render.py             pygame drawing
  replay.py             record attacks -> standalone HTML replay viewer
  replay_viewer.html    the viewer template (canvas, no dependencies)
scripts/
  train.py  evaluate.py  watch.py  replay.py
tests/
```

The split matters: **world.py is a game engine** you can drive by hand, and
**env.py is the only RL-specific layer**. Fidelity work happens in the engine
and data files. RL work happens in env/policy/training.

## How the sim works

- 44×44 tile map (same as the real village), fixed 0.1 s ticks, 3-minute attack.
- **Red zone:** you can't deploy on or within 1 tile of a live building.
  Destroyed buildings free their area.
- **Troop AI:** each troop picks the nearest building matching its preference
  (giants → defenses, wall breakers → walls, others → anything), then walks a
  flow field to it. Walls are passable at an extra cost, so troops use a nearby
  gap but break through if the detour is long. A troop that walks into a wall
  attacks it.
- **Defenses:** they lock onto the nearest troop in range (mortars have a minimum
  range and splash) and stay on it until it dies or leaves range.
- **Scoring:** destruction % counts buildings, not HP, and walls don't count.
  Stars come from 50%, the town hall, and 100%.

## The RL setup

| | |
|---|---|
| **Observation** | 12 map layers (walls, HP of each building type, where you can deploy, a defense "threat" heatmap, troop density per type) + a vector (troops left, time left, destruction, stars) |
| **Action** | `wait 1s`, or `deploy troop k into cell c`. The map is split into a 22×22 grid of deploy cells → 1937 discrete actions |
| **Masking** | invalid actions (red zone, troops you've run out of) get probability 0 via `MaskablePPO` |
| **Reward** | Δdestruction (sums to 0–1) + 0.25 per star |
| **Episode** | one attack on a freshly generated base. Once the army is fully deployed, the rest plays out instantly |
| **Algorithm** | PPO (sb3-contrib `MaskablePPO`) with a small CNN |

**Balance note:** with a full TH3 army, even random deployment 3-stars, so the
default army is deliberately small (`CHALLENGE_ARMIES` in env.py). How you deploy
has to matter, or there's nothing to learn.

## Results

Evaluated on 100 bases never seen in training (`scripts/evaluate.py`, seeds 10000+).

| agent | destruction | stars | 3★ rate | town hall taken |
|---|---|---|---|---|
| random | 65.2% | 1.03 | 0% | 8% |
| funnel (scripted: everything at one spot) | 10.6% | 0.40 | 2% | 33% |
| flat PPO, 215k steps (stopped) | ~67% | 1.04 | 0% | — |
| spatial PPO, 1M steps, sampled actions | 70.8% | 1.09 | 0% | 9% |
| spatial PPO, 1M steps, argmax actions | 49.2% | 0.68 | 2% | 15% |
| fixed-base PPO, 300k steps, on its own base | 100% | 3.00 | 100% | 100% |
| fixed-base PPO, 300k steps, on unseen bases (sampled) | 57.0% | 0.96 | 0% | 21% |

What we learned so far:
- **Flat policy: no learning.** Explained variance stayed around 0. The critic
  couldn't predict returns, and the 256-wide bottleneck couldn't express spatial
  choices. Logs are in `runs/flat_attempt/`.
- **Spatial policy: slow, real learning.** It beats random, but only a little after 1M steps.
- **Argmax is worse than sampling.** The greedy policy has learned a sensible troop
  *order* (giants → wall breakers → archers → barbarians) but drops everything on
  one cell, which the mortar's splash punishes. Spreading out only happens through
  the policy's randomness. It hasn't learned to spread troops on purpose yet.
- **Sanity check passed, generalization failed.** Trained on one fixed base
  (`--fixed-base 7`), the agent 3-stars it every time, so the pipeline can learn.
  On unseen bases the same agent is *worse* than random: it memorized one layout.
- Open next steps: train longer (5–10M), reward shaping, curriculum from fixed
  bases to random ones, more base diversity per batch.

## Roadmap to a 1:1 attack sim

The engine is written so that most of this is data entry plus small, isolated
mechanics. Search the code for `ASSUMPTION` and `TODO(fidelity)` to find
every known simplification.

- [ ] Calibrate every stat in `data/*.toml` against the wiki, all levels
- [ ] Movement speed conversion (`stats.SPEED_TO_TILES`) from real footage
- [ ] Real tick rate, plus first-attack delays and projectile travel time
- [ ] Exact targeting rules (the real game's "nearest", retarget timing, the giant/defense preference)
- [ ] Wall pathing cost (`pathing.WALL_PENALTY`) matched to real behavior around gaps
- [ ] Whether walls create a red zone, per-TH wall caps
- [ ] Traps (bombs, spring traps), clan castle defending troops
- [ ] Air troops/defenses (balloons, minions, air defense), then spells
- [ ] Heroes and abilities
- [ ] Import real base layouts (layouts are already plain JSON: `basegen.save_layout` / `load_layout`)
- [ ] Golden tests: record real attacks (troop drop times/places → result) and assert the sim matches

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
   1937-way layer. It should learn much faster.
6. **Curriculum:** TH1 → TH4, growing army, harder bases. Generalization tests
   on unseen layouts.
7. **Self-play:** a second agent that *builds* bases to beat the attacker.
