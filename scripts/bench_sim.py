"""Time the simulator on full-army attacks against the fixture bases.

    uv run python scripts/bench_sim.py                 # TH3 and TH5 fixtures
    uv run python scripts/bench_sim.py --th 5 6 --repeat 5
    uv run python scripts/bench_sim.py --digest out.json   # also save result digests

Every case is a scripted attack (clashrl.baselines.scripted_attack): layout,
full army, drop pattern and seed fix the attack completely, so the same cases
can be timed before and after a change and their results compared exactly.
Also times the environment step (observation and action mask included) with
the random agent.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from clashrl.basegen import load_layout
from clashrl.baselines import (SCRIPT_PATTERNS, RandomAgent, run_episode, scripted_attack,
                               world_digest)
from clashrl.env import FULL_ARMIES, ClashAttackEnv

BASES = Path(__file__).resolve().parent.parent / "bases"


def cases(ths):
    for th in ths:
        for path in sorted(BASES.glob(f"th{th}_*.json")):
            for k, pattern in enumerate(SCRIPT_PATTERNS):
                yield th, path, pattern, k


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--th", type=int, nargs="*", default=[3, 5])
    p.add_argument("--repeat", type=int, default=3, help="runs per case; the fastest counts")
    p.add_argument("--digest", default=None, help="write the result digests to this JSON file")
    p.add_argument("--env-episodes", type=int, default=5)
    args = p.parse_args()

    digests = {}
    per_th: dict[int, list[tuple[float, int]]] = {}
    for th, path, pattern, seed in cases(args.th):
        layout = load_layout(path)
        best, ticks, w = float("inf"), 0, None
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            w = scripted_attack(layout, FULL_ARMIES[th], th, pattern, seed)
            best = min(best, time.perf_counter() - t0)
        ticks = int(round(w.time * 10))
        per_th.setdefault(th, []).append((best, ticks))
        digests[f"{path.stem}/{pattern}/{seed}"] = list(world_digest(w))

    print(f"{'TH':>2} {'attacks':>8} {'ticks':>7} {'ms/attack':>10} {'us/tick':>8}")
    total_s = total_ticks = total_n = 0
    for th, rows in per_th.items():
        s, ticks = sum(r[0] for r in rows), sum(r[1] for r in rows)
        print(f"{th:>2} {len(rows):>8} {ticks / len(rows):>7.0f} {1e3 * s / len(rows):>10.2f} {1e6 * s / ticks:>8.1f}")
        total_s, total_ticks, total_n = total_s + s, total_ticks + ticks, total_n + len(rows)
    if total_n:
        print(f"{'all':>3}{total_n:>8} {total_ticks / total_n:>7.0f} {1e3 * total_s / total_n:>10.2f} "
              f"{1e6 * total_s / total_ticks:>8.1f}")

    if args.digest:
        Path(args.digest).write_text(json.dumps(digests, indent=1))
        print(f"\nwrote {len(digests)} digests to {args.digest}")
    if args.env_episodes <= 0:
        return

    print()
    print("environment, random agent (us per call, inside real episodes):")
    print(f"{'TH':>2} {'env steps':>10} {'observation':>12} {'action mask':>12} {'whole step':>11} {'ms/episode':>11}")
    for th in args.th:
        path = sorted(BASES.glob(f"th{th}_*.json"))[0]
        env = ClashAttackEnv(th_level=th, fixed_layout=load_layout(path), army=FULL_ARMIES[th])
        agent = RandomAgent(seed=0)
        spent = {"_obs": 0.0, "action_masks": 0.0, "step": 0.0}
        calls = dict.fromkeys(spent, 0)

        def timed(name, fn):
            def wrapper(*a):
                t0 = time.perf_counter()
                try:
                    return fn(*a)
                finally:
                    spent[name] += time.perf_counter() - t0
                    calls[name] += 1
            return wrapper
        for name in spent:
            setattr(env, name, timed(name, getattr(env, name)))
        t0 = time.perf_counter()
        for ep in range(args.env_episodes):
            run_episode(env, agent, seed=ep)
        dt = time.perf_counter() - t0
        us = {k: 1e6 * spent[k] / max(calls[k], 1) for k in spent}
        print(f"{th:>2} {calls['step']:>10} {us['_obs']:>12.1f} {us['action_masks']:>12.1f} {us['step']:>11.1f} "
              f"{1e3 * dt / args.env_episodes:>11.1f}")
    print("(the whole step includes the simulator ticks it plays; the last step of an episode plays the attack out)")

    print()
    print("a new World on a layout (ms): placing every building, and copying the layout's blueprint")
    print(f"{'TH':>2} {'placements':>11} {'slow':>7} {'blueprint':>10}")
    from clashrl import stats, world
    for th in args.th:
        layout = load_layout(sorted(BASES.glob(f"th{th}_*.json"))[0])
        army = FULL_ARMIES[th]
        levels = {n: max(1, stats.max_level_at_th("spell" if stats.is_spell(n) else "troop", n, th)) for n in army}
        took = []
        keep = world.BLUEPRINTS
        for size in (0, keep):
            world.BLUEPRINTS = size
            world._BLUEPRINT_CACHE.clear()
            for seed in range(3):
                world.World(layout, army, levels, seed=seed)
            best = float("inf")
            for _ in range(max(args.repeat, 3)):
                t0 = time.perf_counter()
                for seed in range(100):
                    world.World(layout, army, levels, seed=seed)
                best = min(best, (time.perf_counter() - t0) / 100)
            took.append(1e3 * best)
        world.BLUEPRINTS = keep
        print(f"{th:>2} {len(layout):>11} {took[0]:>7.3f} {took[1]:>10.3f}")



if __name__ == "__main__":
    main()
