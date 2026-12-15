"""Find an attack that 3-stars one base, and write it down as a plan.

    uv run python scripts/solve.py --layout bases/th3_turtle.json
    uv run python scripts/solve.py --layout base.json --army "giant=4,archer=20" --troop-level 3
    uv run python scripts/solve.py --layout base.json --army full   # the env's full army
    uv run python scripts/solve.py --base-seed 7 --th 3             # a generated base
    uv run python scripts/solve.py --layout base.json --method ppo --init model.zip

The town hall level is read from the layout; the army and the troop levels
default to the env's defaults for that town hall.

Writes, into --out (default renders/solve_NAME):
    plan.json     the attack: which troop or spell on which tile at what time
    layout.json   the base it was solved on
    replay.html   the attack in the replay viewer

Other modes:
    --replay-plan plan.json   re-run an existing plan on --layout, no solving
    --benchmark               compare the methods on a set of bases
"""

from __future__ import annotations

import argparse
import glob
import json
import time
import webbrowser
from pathlib import Path

import numpy as np

from clashrl import env as env_mod
from clashrl import solve as S
from clashrl.basegen import generate_base, load_layout, save_layout
from clashrl.replay import write_viewer


def parse_army(spec: str | None, th: int | None) -> dict[str, int] | None:
    """None -> the env's default army; "full" -> the env's full army for this
    town hall; otherwise "name=count,name=count"."""
    if spec is None:
        return None
    if spec == "full":
        full = getattr(env_mod, "FULL_ARMIES", {})
        if th not in full:
            raise SystemExit(f"the env has no full army for TH{th}")
        return dict(full[th])
    army = {}
    for part in spec.split(","):
        name, _, count = part.strip().partition("=")
        if not name or not count.strip().isdigit():
            raise SystemExit(f'bad --army entry {part!r}; expected e.g. "giant=4,archer=20"')
        army[name.strip()] = army.get(name.strip(), 0) + int(count)
    return army


def army_text(army: dict[str, int]) -> str:
    return ", ".join(f"{n} {name}" for name, n in army.items())


def levels_text(levels) -> str:
    if isinstance(levels, dict):
        return "levels " + ", ".join(f"{name} {lv}" for name, lv in levels.items())
    return f"level {levels}"


def setup(args, layout, th: int | None) -> tuple[dict[str, int], object]:
    """The army and unit levels to attack with, from the flags or the env's defaults."""
    if th is None and (args.army in (None, "full") or args.troop_level is None):
        raise SystemExit("the layout has no town hall; give --army, --troop-level or --th")
    army = parse_army(args.army, th) or S.default_army(th)
    levels = args.troop_level if args.troop_level is not None else S.default_levels(th, army)
    return army, levels


def write_outputs(out: Path, layout, plan: dict, label: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    S.save_plan(plan, out / "plan.json")
    save_layout(layout, out / "layout.json")
    replay = S.record_plan(layout, plan, label)
    shown, kept = replay["result"], plan["result"]
    if (shown["stars"], shown["destruction"]) != (kept["stars"], kept["destruction"]):
        print(f"WARNING: the viewer replay ended with {shown['stars']} stars, "
              f"the plan says {kept['stars']}")
    return write_viewer([replay], out / "replay.html")


def print_plan(plan: dict) -> None:
    res = plan["result"]
    print(f"result: {res['stars']} stars, {res['destruction'] * 100:.0f}% destruction, "
          f"{res['time_used']:.1f}s of attack time (sim seed {plan['sim_seed']})")
    print("deploys:")
    for line in S.describe_plan(plan):
        print("  " + line)


def run_solve(args, layout, name: str) -> None:
    th = args.th if args.th is not None else S.th_level_of(layout)
    army, level = setup(args, layout, th)
    print(f"base: {name} ({len(layout)} buildings and traps, TH{th})")
    print(f"army: {army_text(army)} ({levels_text(level)})")
    print(f"method: {args.method}, budget {args.budget_minutes:g} min, {args.workers} workers")

    plan = S.solve(
        layout, army, level, method=args.method,
        budget_s=args.budget_minutes * 60, sim_seed=args.sim_seed, workers=args.workers,
        seed=args.seed, init=args.init, device=args.device, refine_s=args.refine_seconds,
        check_seeds=args.check_seeds, log=print if args.verbose else None)

    info = plan["solver"]
    print()
    print_plan(plan)
    for a in info["attempts"]:
        work = (f"{a['attacks_simulated']} attacks simulated" if a["method"] == "search"
                else f"{a['timesteps']} env steps, {a['episodes']} episodes")
        if a["solved"]:
            print(f"{a['method']}: first 3-star after {a['seconds_to_3_star']:.1f}s ({work})")
        else:
            b = a["best"]
            best = f"{b['stars']} stars, {b['destruction'] * 100:.0f}%" if b else "nothing"
            print(f"{a['method']}: no 3-star in {a['seconds']:.1f}s ({work}); best {best}")
    if info["refine"]:
        r = info["refine"]
        print(f"refined for {r['seconds']:.1f}s: 3 stars under "
              f"{r['three_star_on']}/{len(r['sim_seeds'])} of the sim seeds it was tuned on")
    if info["robustness"]:
        r = info["robustness"]
        print(f"robustness: 3 stars under {r['three_star_rate'] * r['seeds']:.0f}/{r['seeds']} "
              f"other sim seeds (mean destruction {r['mean_destruction'] * 100:.0f}%)")
    print(f"total time: {info['seconds']:.1f}s")
    if not info["solved"]:
        print("NOT SOLVED: this is the best attack found, not a 3-star. The army may be "
              "too weak for this base (try a bigger one, e.g. --army full).")

    out = Path(args.out or f"renders/solve_{name}")
    res = plan["result"]
    viewer = write_outputs(out, layout, plan, f"solve · {name} · {res['stars']} stars")
    print(f"wrote {out / 'plan.json'}, {out / 'layout.json'}, {viewer}")
    if not args.no_open:
        webbrowser.open(viewer.resolve().as_uri())


def run_replay(args, layout, name: str) -> None:
    plan = S.load_plan(args.replay_plan)
    recorded = plan.get("result")
    plan["result"] = S.result_dict(S.replay_plan(layout, plan))
    print_plan(plan)
    if recorded is not None:
        same = all(recorded.get(k) == v for k, v in plan["result"].items())
        print("matches the result stored in the plan" if same
              else f"DIFFERS from the result stored in the plan: {recorded}")
    if args.check_seeds:
        r = S.robustness(layout, plan, args.check_seeds, workers=args.workers,
                         first_seed=plan["sim_seed"] + 1000)
        print(f"robustness: 3 stars under {r['three_star_rate'] * r['seeds']:.0f}/{r['seeds']} "
              f"other sim seeds")
    out = Path(args.out or f"renders/solve_{name}")
    viewer = write_outputs(out, layout, plan, f"plan · {name} · {plan['result']['stars']} stars")
    print(f"wrote {viewer}")
    if not args.no_open:
        webbrowser.open(viewer.resolve().as_uri())


def run_benchmark(args) -> None:
    """Each method on each base, stopping at the first 3-star (no refining)."""
    cap = args.cap_seconds
    methods = args.bench_methods.split(",")
    bases = []
    for pattern in args.bench_layouts or []:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            bases.append((Path(path).stem, load_layout(path)))
    for seed in (args.bench_seeds.split(",") if args.bench_seeds else []):
        th = args.th if args.th is not None else 3
        bases.append((f"th{th}_seed{seed}", generate_base(th, np.random.default_rng(int(seed)))))
    if not bases:
        raise SystemExit("give --bench-layouts and/or --bench-seeds")
    print(f"cap {cap:g}s per attempt, {args.workers} workers, army: "
          f"{args.army or 'env default'}")
    rows = []
    for name, layout in bases:
        th = args.th if args.th is not None else S.th_level_of(layout)
        army, level = setup(args, layout, th)
        for m in methods:
            t0 = time.time()
            if m == "search":
                r = S.search(layout, army, level, budget_s=cap, workers=args.workers,
                             seed=args.seed, sim_seeds=(args.sim_seed,))
                o = r.outcome
                row = {"solved": r.solved, "seconds_to_3_star": r.seconds_to_solved,
                       "best": {"stars": o.stars, "destruction": o.destruction,
                                "time_used": o.time_used},
                       "work": f"{r.evaluations} attacks"}
                plan = S.make_plan(army, level, args.sim_seed, S._events_to_deploys(r.events))
            else:
                if m == "ppo-init" and not args.init:
                    raise SystemExit("ppo-init needs --init model.zip")
                r = S.ppo_search(layout, army, level, budget_s=cap, n_envs=args.workers,
                                 init=args.init if m == "ppo-init" else None,
                                 device=args.device, seed=args.seed)
                row = {"solved": r.seconds_to_3_star is not None,
                       "seconds_to_3_star": r.seconds_to_3_star,
                       "best": r.plan["result"] if r.plan else None,
                       "work": f"{r.timesteps} steps, {r.episodes} episodes"}
                plan = r.plan
            row.update(base=name, th=th, army=army, method=m, seconds=time.time() - t0)
            if plan and args.check_seeds:
                row["three_star_rate_other_seeds"] = S.robustness(
                    layout, plan, args.check_seeds, workers=args.workers,
                    first_seed=plan["sim_seed"] + 1000)["three_star_rate"]
            rows.append(row)
            b = row["best"]
            first = f"{row['seconds_to_3_star']:7.1f}s" if row["solved"] else "    none"
            rate = row.get("three_star_rate_other_seeds")
            print(f"{name:18s} {m:9s} first 3-star {first}   best {b['stars']} stars "
                  f"{b['destruction'] * 100:3.0f}% in {b['time_used']:5.1f}s   "
                  f"ran {row['seconds']:6.1f}s  ({row['work']})"
                  + (f"   other seeds: {rate * 100:.0f}% 3-star" if rate is not None else ""),
                  flush=True)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "benchmark.json").write_text(json.dumps(
            {"cap_seconds": cap, "workers": args.workers, "rows": rows}, indent=1))
        print(f"wrote {out / 'benchmark.json'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", help="layout JSON (a list of buildings)")
    p.add_argument("--base-seed", type=int, default=None, metavar="SEED",
                   help="solve the base generated from SEED instead of a file")
    p.add_argument("--th", type=int, default=None,
                   help="town hall level (for --base-seed; default 3. With --layout it is "
                        "read from the layout)")
    p.add_argument("--army", default=None,
                   help='"giant=4,archer=20,lightning_spell=1", or "full" for the env\'s full '
                        "army (default: the env's default army for this town hall)")
    p.add_argument("--troop-level", type=int, default=None,
                   help="one level for every troop and spell (default: the env's levels "
                        "for this town hall)")
    p.add_argument("--method", default="auto", choices=["auto", "ppo", "search"])
    p.add_argument("--budget-minutes", type=float, default=5.0,
                   help="time limit for finding a 3-star plan")
    p.add_argument("--refine-seconds", type=float, default=15.0,
                   help="after a 3-star is found, spend up to this long making the plan "
                        "more reliable and faster (0 = keep the first 3-star)")
    p.add_argument("--check-seeds", type=int, default=20,
                   help="replay the plan under this many other sim seeds and report the rate")
    p.add_argument("--init", default=None, metavar="MODEL.zip",
                   help="warm-start PPO from a saved model")
    p.add_argument("--device", default="auto", help="for PPO: auto, mps or cpu")
    p.add_argument("--workers", type=int, default=5, help="parallel simulator processes")
    p.add_argument("--seed", type=int, default=0, help="random seed of the solver")
    p.add_argument("--sim-seed", type=int, default=0, help="sim seed the plan is found under")
    p.add_argument("--out", default=None, help="output folder (default renders/solve_NAME)")
    p.add_argument("--no-open", action="store_true", help="do not open the replay in a browser")
    p.add_argument("--verbose", action="store_true", help="print progress while solving")
    p.add_argument("--replay-plan", default=None, metavar="PLAN.json",
                   help="replay this plan on the base instead of solving")
    p.add_argument("--benchmark", action="store_true",
                   help="compare methods on a set of bases (see --bench-*)")
    p.add_argument("--bench-layouts", nargs="*", metavar="LAYOUT.json",
                   help='layout files or globs, e.g. "bases/th3_*.json"')
    p.add_argument("--bench-seeds", default=None,
                   help="comma list of seeds of generated bases (with --th, default 3)")
    p.add_argument("--bench-methods", default="search,ppo",
                   help="comma list of: search, ppo, ppo-init (needs --init)")
    p.add_argument("--cap-seconds", type=float, default=180.0, help="per attempt, for --benchmark")
    args = p.parse_args(argv)

    if args.benchmark:
        run_benchmark(args)
        return
    if (args.layout is None) == (args.base_seed is None):
        p.error("give exactly one of --layout or --base-seed")
    if args.layout is not None:
        layout = load_layout(args.layout)
        name = Path(args.layout).stem
    else:
        th = args.th if args.th is not None else 3
        layout = generate_base(th, np.random.default_rng(args.base_seed))
        name = f"th{th}_seed{args.base_seed}"
    if args.replay_plan:
        run_replay(args, layout, name)
    else:
        run_solve(args, layout, name)


if __name__ == "__main__":
    main()
