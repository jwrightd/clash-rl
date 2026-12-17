"""Find an attack that 3-stars one base, and write it down as a plan.

    uv run python scripts/solve.py --layout bases/th3_turtle.json
    uv run python scripts/solve.py --layout base.json --army "giant=4,archer=20" --troop-level 3
    uv run python scripts/solve.py --layout base.json --army challenge  # the env's small army
    uv run python scripts/solve.py --layout base.json --hidden-traps    # do not peek at the traps
    uv run python scripts/solve.py --base-seed 7 --th 3                 # a generated base
    uv run python scripts/solve.py --layout base.json --method ppo --init model.zip

The town hall level is read from the layout. The army defaults to the full
army for that town hall (camps and spell factory filled, as a real attacker
would bring) and the troop levels to the env's defaults for it.

From a screenshot instead of a layout file: scripts/attack.py.

Writes, into --out (default renders/solve_NAME):
    plan.json     the attack: which troop or spell on which tile at what time
    layout.json   the base it was solved on
    replay.html   the attack in the replay viewer

Other modes:
    --replay-plan plan.json   re-run an existing plan on --layout, no solving
    --benchmark               solve a set of bases and print a table
"""

from __future__ import annotations

import argparse
import glob
import json
import webbrowser
from pathlib import Path

import numpy as np

from clashrl import solve as S
from clashrl.basegen import generate_base, load_layout, save_layout
from clashrl.replay import write_viewer


def parse_army(spec: str | None, th: int | None) -> dict[str, int]:
    """None or "full" -> the full army for this town hall; "challenge" -> the
    env's default, under-strength army; otherwise "name=count,name=count"."""
    if spec in (None, "full", "challenge"):
        try:
            return S.default_army(th) if spec == "challenge" else S.full_army(th)
        except ValueError as e:
            raise SystemExit(str(e)) from None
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
    """The army and unit levels to attack with, from the flags or the defaults."""
    if th is None and (args.army in (None, "full", "challenge") or args.troop_level is None):
        raise SystemExit("the layout has no town hall; give --army, --troop-level or --th")
    army = parse_army(args.army, th)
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


def rate_text(r: dict) -> str:
    return (f"3 stars under {r['three_star_rate'] * r['seeds']:.0f}/{r['seeds']} other sim seeds "
            f"(mean {r['mean_stars']:.2f} stars, {r['mean_destruction'] * 100:.0f}% destruction)")


def print_solver(info: dict) -> None:
    """How the plan was found and how well it holds up."""
    for a in info["attempts"]:
        work = (f"{a['attacks_simulated']} attacks simulated, "
                f"{a['attacks_simulated'] / max(a['seconds'], 1e-9):.0f} per second"
                if a["method"] == "search"
                else f"{a['timesteps']} env steps, {a['episodes']} episodes")
        if a["solved"]:
            print(f"{a['method']}: first 3-star after {a['seconds_to_3_star']:.1f}s ({work})")
        else:
            b = a["best"]
            best = f"{b['stars']} stars, {b['destruction'] * 100:.0f}%" if b else "nothing"
            print(f"{a['method']}: no 3-star in {a['seconds']:.1f}s ({work}); best {best}")
    if info["refine"]:
        r = info["refine"]
        what = "random trap placements and sim seeds" if r.get("trap_seeds") else "sim seeds"
        print(f"refined for {r['seconds']:.1f}s: 3 stars in "
              f"{r['three_star_on']}/{len(r['sim_seeds'])} of the {what} it was tuned on")
    if info["robustness"]:
        print(f"robustness, traps as in the layout: {rate_text(info['robustness'])}")
    if info.get("robustness_random_traps"):
        print(f"robustness, traps placed at random: {rate_text(info['robustness_random_traps'])}")
    print(f"total time: {info['seconds']:.1f}s")


def run_solve(args, layout, name: str) -> None:
    th = args.th if args.th is not None else S.th_level_of(layout)
    army, level = setup(args, layout, th)
    print(f"base: {name} ({len(layout)} buildings and traps, TH{th})")
    print(f"army: {army_text(army)} ({levels_text(level)})")
    print(f"method: {args.method}, budget {args.budget_minutes:g} min, {args.workers} workers"
          + (", traps hidden from the solver" if args.hidden_traps else ""))

    plan = S.solve(
        layout, army, level, method=args.method,
        budget_s=args.budget_minutes * 60, sim_seed=args.sim_seed, workers=args.workers,
        seed=args.seed, init=args.init, device=args.device, refine_s=args.refine_seconds,
        check_seeds=args.check_seeds, hidden_traps=args.hidden_traps,
        log=print if args.verbose else None)

    info = plan["solver"]
    print()
    print_plan(plan)
    print_solver(info)
    if not info["solved"]:
        print("NOT SOLVED: this is the best attack found, not a 3-star."
              + (" The army may be too weak for this base (the default is the full army)."
                 if args.army not in (None, "full") else ""))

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
        print(f"robustness, traps as in the layout: {rate_text(r)}")
        if S.trap_caps(S.th_level_of(layout) or 0):
            r = S.robustness(layout, plan, args.check_seeds, workers=args.workers,
                             first_seed=plan["sim_seed"] + 1000, random_traps=True)
            print(f"robustness, traps placed at random: {rate_text(r)}")
    out = Path(args.out or f"renders/solve_{name}")
    viewer = write_outputs(out, layout, plan, f"plan · {name} · {plan['result']['stars']} stars")
    print(f"wrote {viewer}")
    if not args.no_open:
        webbrowser.open(viewer.resolve().as_uri())


def run_benchmark(args) -> None:
    """Solve each base with each method and print one line per run."""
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
    print(f"cap {cap:g}s to find a 3-star, up to {args.refine_seconds:g}s to refine, "
          f"{args.workers} workers, army: {args.army or 'full'}"
          + (", traps hidden from the solver" if args.hidden_traps else ""))
    print(f"{'base':18s} {'method':9s} {'first 3-star':>12s}  {'result':>10s}  "
          f"{'seeds':>6s} {'traps':>6s}  {'total':>6s}  work")
    rows = []
    for name, layout in bases:
        th = args.th if args.th is not None else S.th_level_of(layout)
        army, level = setup(args, layout, th)
        for m in methods:
            if m not in ("search", "ppo", "ppo-init", "auto"):
                raise SystemExit(f"unknown method {m!r}")
            if m == "ppo-init" and not args.init:
                raise SystemExit("ppo-init needs --init model.zip")
            plan = S.solve(
                layout, army, level, method="ppo" if m == "ppo-init" else m, budget_s=cap,
                sim_seed=args.sim_seed, workers=args.workers, seed=args.seed,
                init=args.init if m in ("ppo-init", "auto") else None, device=args.device,
                refine_s=args.refine_seconds, check_seeds=args.check_seeds,
                hidden_traps=args.hidden_traps)
            info, res = plan["solver"], plan["result"]
            attacks = sum(a.get("attacks_simulated", 0) for a in info["attempts"])
            spent = sum(a["seconds"] for a in info["attempts"] if "attacks_simulated" in a)
            if info["refine"]:
                attacks += info["refine"]["attacks_simulated"]
                spent += info["refine"]["seconds"]
            row = {"base": name, "th": th, "army": army, "method": m, "solved": info["solved"],
                   "seconds_to_3_star": info["seconds_to_3_star"], "result": res,
                   "seconds": info["seconds"], "attacks_simulated": attacks,
                   "attacks_per_second": attacks / spent if spent else None,
                   "robustness": info["robustness"],
                   "robustness_random_traps": info.get("robustness_random_traps")}
            rows.append(row)
            first = (f"{info['seconds_to_3_star']:11.1f}s" if info["seconds_to_3_star"] is not None
                     else "        none")
            rates = [f"{r['three_star_rate'] * r['seeds']:3.0f}/{r['seeds']}" if r else "     -"
                     for r in (row["robustness"], row["robustness_random_traps"])]
            speed = f", {row['attacks_per_second']:.0f}/s" if spent else ""
            print(f"{name:18s} {m:9s} {first}  {res['stars']}* {res['destruction'] * 100:3.0f}% "
                  f"{res['time_used']:4.0f}s  {rates[0]} {rates[1]}  {info['seconds']:5.1f}s  "
                  f"{attacks} attacks{speed}", flush=True)
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        line = f"{m}: {sum(r['solved'] for r in mine)}/{len(mine)} solved"
        for key, label in (("robustness", "other seeds"), ("robustness_random_traps", "random traps")):
            rates = [r[key]["three_star_rate"] for r in mine if r[key]]
            if rates:
                line += (f"; {label}: mean 3-star rate {100 * sum(rates) / len(rates):.0f}%, "
                         f"{sum(x >= 0.9 for x in rates)}/{len(rates)} bases at 90% or more")
        print(line)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "benchmark.json").write_text(json.dumps(
            {"cap_seconds": cap, "refine_seconds": args.refine_seconds, "workers": args.workers,
             "hidden_traps": args.hidden_traps, "rows": rows}, indent=1))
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
                   help='"giant=4,archer=20,lightning_spell=1", "full" for the army that fills '
                        'the camps of this town hall (the default), or "challenge" for the '
                        "env's small default army")
    p.add_argument("--troop-level", type=int, default=None,
                   help="one level for every troop and spell (default: the env's levels "
                        "for this town hall)")
    p.add_argument("--method", default="auto", choices=["auto", "ppo", "search"],
                   help="search, per-base ppo, or auto (default): search, and ppo with the "
                        "second half of the budget if the search has found no 3-star by then")
    p.add_argument("--budget-minutes", type=float, default=2.0,
                   help="time limit for finding a 3-star plan")
    p.add_argument("--refine-seconds", type=float, default=30.0,
                   help="after a 3-star is found, spend up to this long making the plan "
                        "more reliable and faster (0 = keep the first 3-star)")
    p.add_argument("--check-seeds", type=int, default=20,
                   help="replay the plan under this many other sim seeds and report the rate, "
                        "with the layout's traps and with traps placed at random")
    p.add_argument("--hidden-traps", action="store_true",
                   help="an attacker cannot see traps: search on random trap placements "
                        "instead of the traps in the layout")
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
                   help="solve a set of bases and print a table (see --bench-*)")
    p.add_argument("--bench-layouts", nargs="*", metavar="LAYOUT.json",
                   help='layout files or globs, e.g. "bases/th3_*.json"')
    p.add_argument("--bench-seeds", default=None,
                   help="comma list of seeds of generated bases (with --th, default 3)")
    p.add_argument("--bench-methods", default="search",
                   help="comma list of: search, ppo, ppo-init (needs --init), auto")
    p.add_argument("--cap-seconds", type=float, default=120.0,
                   help="for --benchmark: time limit for finding a 3-star on one base")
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
