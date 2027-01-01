"""Find an attack that 3-stars one base, and write it down as a plan.

    uv run python scripts/solve.py --layout bases/th3_turtle.json
    uv run python scripts/solve.py --layout base.json --army "giant=4,archer=20" --troop-level 3
    uv run python scripts/solve.py --layout base.json --army full       # the env's full army
    uv run python scripts/solve.py --layout base.json --army challenge  # the env's small army
    uv run python scripts/solve.py --layout base.json --hidden          # do not peek at what a
                                                                        # screenshot cannot show
    uv run python scripts/solve.py --base-seed 7 --th 3                 # a generated base
    uv run python scripts/solve.py --layout base.json --method ppo --init model.zip

The town hall level is read from the layout. Without --army the solver tries
several armies that fill the camps and the spell factory of that town hall
(the env's full army, and ones built around ground troops, fliers, hog
riders, miners and so on; from town hall 10 also lava-loon, queen charge and
bowler-witch, from town hall 11 electro dragons, at town hall 12 yeti smash
and a siege machine with every army: a battle blimp, stone slammer or wall
wrecker; from town hall 13 dragon riders, at town hall 14 electro titans with
druids and the flame flinger, and the ice block spell with the big armies;
from town hall 15 root riders with druids and hog riders, the revive spell
with the queen charge; at town hall 16 a second siege machine and the totem
spell) and keeps the one whose plan holds up best; --army pins one. From town
hall 14 the heroes bring their pets (the plan names them). Troop
levels default to the env's for the town hall. The Grand Warden flies with an
army of fliers. From town hall 10 on the army brings clan castle troops that
suit it (--castle-troops), carried by the siege machine where there is one.

By default the solver sees everything the layout file says. --hidden-traps,
--hidden-teslas and --unknown-castle (or --hidden for all three) make it plan
against random plausible versions instead, as an attacker has to who only
has a screenshot; --tap-error also tunes the plan against taps that are a
little off. The report at the end checks all of these either way.

From a screenshot instead of a layout file: scripts/attack.py. Both take
their defaults from the solver (clashrl.solve: BUDGET_S, ARMY_S, REFINE_S,
CHECK_SEEDS, WORKERS). A solve takes about 3 minutes, from town hall 13 on
about 9 (REFINE_LONG_S: harder bases, slower to simulate; RESTARTS_LONG
solves side by side where the machine has the cores, then FINISH_S of a
last stage on their plans), and up to 27 when the plan is still not reliable
(CAP_S, --max-minutes). Every budget counts time the machine is awake: if a
laptop sleeps in the middle, the report says how long, apart.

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


def parse_army(spec: str | None, th: int | None) -> dict[str, int] | None:
    """None or "auto" -> None (the solver picks among several armies); "full"
    -> the full army for this town hall; "challenge" -> the env's default,
    under-strength army; otherwise "name=count,name=count"."""
    if spec in (None, "auto"):
        return None
    if spec in ("full", "challenge"):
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


def parse_castle(spec: str | None):
    """The attacker's clan castle troops: None or "auto" -> "auto" (the
    solver asks for troops that suit its army, from town hall 10 on);
    "none" -> none; otherwise "name=count,name=count" (at the best level
    the town hall allows)."""
    if spec in (None, "auto"):
        return "auto"
    if spec == "none":
        return []
    out = []
    for part in spec.split(","):
        name, _, count = part.strip().partition("=")
        if not name or not count.strip().isdigit():
            raise SystemExit(f'bad --castle-troops entry {part!r}; expected e.g. "yeti=2,wizard=1"')
        out += [name.strip()] * int(count)
    return out


def army_text(army: dict[str, int] | None) -> str:
    if army is None:
        return "chosen by the solver"
    return ", ".join(f"{n} {name}" for name, n in army.items())


def levels_text(levels) -> str:
    if isinstance(levels, dict):
        return "levels " + ", ".join(f"{name} {lv}" for name, lv in levels.items())
    return f"level {levels}"


def setup(args, layout, th: int | None) -> tuple[dict[str, int] | None, object]:
    """The army (None: the solver chooses) and unit levels (None: the env's
    for the town hall) to attack with, from the flags."""
    if th is None and (args.army in (None, "auto", "full", "challenge") or args.troop_level is None):
        raise SystemExit("the layout has no town hall; give --army, --troop-level or --th")
    army = parse_army(args.army, th)
    levels = args.troop_level
    if levels is None and army is not None:
        levels = S.default_levels(th, army)
    return army, levels


def unknowns(args) -> dict:
    """The solver's flags for what it may not look at."""
    every = getattr(args, "hidden", False)
    return {"hidden_traps": every or args.hidden_traps,
            "hidden_teslas": every or args.hidden_teslas,
            "unknown_castle": every or args.unknown_castle,
            "tap_error": args.tap_error,
            "missing_pieces": getattr(args, "missing_pieces", False)}


def unknowns_text(flags: dict) -> str:
    names = [text for key, text in (("hidden_traps", "traps"), ("hidden_teslas", "hidden teslas"),
                                    ("unknown_castle", "castle defenders")) if flags.get(key)]
    out = (", " + " and ".join(names) + " hidden from the solver") if names else ""
    out += ", tuned against tap error" if flags.get("tap_error") else ""
    return out + (", and against buildings a parse may have missed" if flags.get("missing_pieces") else "")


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
    text = f"3 stars under {r['three_star_rate'] * r['seeds']:.0f}/{r['seeds']} other sim seeds"
    if r.get("three_star_interval"):
        lo, hi = r["three_star_interval"]
        text += f" (true rate likely {lo * 100:.0f}-{hi * 100:.0f}%)"
    text += f", mean {r['mean_stars']:.2f} stars, {r['mean_destruction'] * 100:.0f}% destruction"
    if r.get("slowest_3_star") is not None:
        text += f", slowest 3-star {r['slowest_3_star']:.0f}s"
    if r.get("by_castle"):
        text += "; by castle: " + ", ".join(f"{name} {a}/{b}" for name, (a, b) in r["by_castle"].items())
    return text


# The checks `solve` runs on its final plan: key in the plan's "solver" entry,
# what is varied (every one also runs under other sim seeds), column title.
CHECKS = [
    ("robustness", "traps as in the layout", "seeds"),
    ("robustness_random_traps", "traps placed at random", "traps"),
    ("robustness_random_hidden", "hidden teslas placed at random", "teslas"),
    ("robustness_castle", "castle empty and with likely defenders, in turn", "castle"),
    ("robustness_taps", f"every tap up to {S.TAP_TILES:g} tile and {S.TAP_SECONDS:g}s off", "taps"),
    ("robustness_missing", "buildings the parse may have missed put back at random", "missed"),
    ("robustness_everything", "all of these at once", "all"),
    ("robustness_generated", "traps and hidden teslas placed again the way the base generators place them",
     "gen"),
]


def print_robustness(info: dict) -> None:
    for key, what, _ in CHECKS:
        if info.get(key):
            print(f"robustness, {what}: {rate_text(info[key])}")


def unsolved_text(info: dict) -> str:
    """What to say when the final plan does not 3-star the layout as given."""
    if info.get("found_3_star"):
        return ("NOT 3 STARS on the layout as given under the plan's own sim seed. The plan was "
                "tuned on random versions of what cannot be seen; the robustness lines above say "
                "how often it 3-stars.")
    return "NOT SOLVED: this is the best attack found, not a 3-star."


def print_solver(info: dict) -> None:
    """How the plan was found and how well it holds up."""
    many = bool(info.get("armies"))
    for a in info["attempts"]:
        who = f" [{a['army']}]" if many and a.get("army") else ""
        if a["method"] == "screen":
            print(f"trial{who}: its best plan 3 stars in {a['three_star_on']}/{a['scenarios']} new scenarios")
            continue
        work = (f"{a['attacks_simulated']} attacks simulated, "
                f"{a['attacks_simulated'] / max(a['seconds'], 1e-9):.0f} per second"
                if a["method"] == "search"
                else f"{a['timesteps']} env steps, {a['episodes']} episodes")
        if a["solved"]:
            print(f"{a['method']}{who}: first 3-star after {a['seconds_to_3_star']:.1f}s ({work})")
        else:
            b = a["best"]
            best = f"{b['stars']} stars, {b['destruction'] * 100:.0f}%" if b else "nothing"
            print(f"{a['method']}{who}: no 3-star in {a['seconds']:.1f}s ({work}); best {best}")
    if many:
        print(f"army chosen: {info['army']} (of {len(info['armies'])} tried)")
    if info["refine"]:
        r = info["refine"]
        what = [text for key, text in (("trap_seeds", "trap placements"),
                                       ("hidden_seeds", "hidden tesla placements"),
                                       ("castles", "castle defenders"), ("tap_seeds", "tap errors"),
                                       ("missing_seeds", "missed buildings"))
                if r.get(key)]
        what = ("random " + ", ".join(what) + " and sim seeds") if what else "sim seeds"
        print(f"refined for {r['seconds']:.1f}s: 3 stars in "
              f"{r['three_star_on']}/{len(r['sim_seeds'])} of the {what} the plan was tried on")
    if info.get("pick"):
        p = info["pick"]
        print(f"picked plan {p['chosen'] + 1} of the best {p['plans']}: 3 stars in "
              f"{', '.join(str(n) for n in p['three_star_on'])} of {p['scenarios']} scenarios "
              f"none was tuned on ({p['seconds']:.1f}s)")
    if info.get("restarts"):
        r = info["restarts"]
        how = f", {r['side_by_side']} side by side" if r.get("side_by_side", 1) > 1 else ""
        print(f"{r['plans']} restarts{how} (armies {', '.join(r['armies'])}): "
              + (f"3 stars in {', '.join(str(n) for n in r['three_star_on'])} of up to {r['scenarios']} "
                 "new scenarios, " if r.get("three_star_on") else "")
              + f"restart {r['chosen'] + 1} kept" + ("" if r.get("three_star_on") else " by the last stage"))
    if info.get("finish"):
        f = info["finish"]
        print(f"last stage, {f['seconds']:.1f}s ({f['attacks_simulated']} attacks simulated): the plan "
              + (f"changed, 3 stars in {f['three_star_on']}/{f['scenarios']} of the scenarios it was tried on"
                 if f["changed"] else "stayed as it was"))
        if f.get("other_army"):
            print(f"  every restart had ended on the same army, not reliable yet, so {f['other_army']}, which was "
                  "close, got half of the last stage alone and then raced their plans"
                  + (": it won" if f.get("other_kept") else ": they won"))
        if f.get("exam") and not f["changed"]:
            a, b = f["exam"]["three_star_on"]
            print(f"  in {f['exam']['scenarios']} new scenarios its plan 3-starred {a} times and the one it started from {b}")
    if info.get("going_on"):
        g = info["going_on"]
        for r in g["rounds"]:
            print("went on with " + ("new restarts" if r["fresh"] else "more refining")
                  + f" ({r['army']}): 3 stars in {r['three_star_on'][1]} of {r['scenarios']} new scenarios, the plan "
                  f"so far in {r['three_star_on'][0]}: " + ("it took over" if r["kept"] else "that one stayed"))
        print(f"in {g['scenarios']} scenarios it was neither tuned nor chosen on the plan 3-stars {g['three_star_on']}: "
              + ("reliable" if g["reliable"] else f"not reliable (under {S.RELIABLE:.0%}) when the time was up")
              + f" ({g['seconds']:.1f}s, {g['attacks_simulated']} attacks simulated)")
    print_robustness(info)
    print(f"total time: {info['seconds']:.1f}s" + stages_text(info))


def stages_text(info: dict) -> str:
    """Where the solve's time went, and how long the machine slept."""
    out = ""
    if info.get("stages"):
        out += " (" + ", ".join(f"{name} {s:.1f}s" for name, s in info["stages"].items()) + ")"
    if info.get("slept_s", 0) >= 1:
        out += (f"; the machine also slept for {info['slept_s']:.0f}s in the middle, "
                "which no budget counts")
    return out


def run_solve(args, layout, name: str) -> None:
    th = args.th if args.th is not None else S.th_level_of(layout)
    army, level = setup(args, layout, th)
    print(f"base: {name} ({len(layout)} buildings and traps, TH{th})")
    flags = unknowns(args)
    print(f"army: {army_text(army)}" + (f" ({levels_text(level)})" if level is not None else ""))
    print(f"method: {args.method}, budget {args.budget_minutes:g} min, {args.workers} workers"
          + unknowns_text(flags))

    plan = S.solve(
        layout, army, level, method=args.method,
        budget_s=args.budget_minutes * 60, sim_seed=args.sim_seed, workers=args.workers,
        seed=args.seed, init=args.init, device=args.device, refine_s=args.refine_seconds,
        check_seeds=args.check_seeds, choose_army=army is None, army_s=args.army_seconds,
        castle_troops=parse_castle(args.castle_troops), restarts=args.restarts,
        finish_s=args.finish_seconds, cap_s=args.max_minutes * 60 if args.max_minutes is not None else None,
        cleanup=args.cleanup,
        log=print if args.verbose else None, **flags)

    info = plan["solver"]
    print()
    if army is None:
        print(f"army: {army_text(plan['army'])} ({levels_text(plan['troop_level'])})")
    if plan.get("castle_troops"):
        print(f"clan castle troops: {S.castle_text(plan['castle_troops'])}")
    print_plan(plan)
    print_solver(info)
    if not info["solved"]:
        print(unsolved_text(info)
              + (" The army may be too weak for this base (without --army the solver "
                 "picks one that fills the camps)."
                 if args.army not in (None, "auto", "full") and not info.get("found_3_star") else ""))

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
        th = S.th_level_of(layout) or 0
        traps, teslas = bool(S.trap_caps(th)), bool(S.hidden_caps(th))
        castle = len(S.layout_castle_fills(layout, th)) > 1
        kinds = {"robustness": {},
                 "robustness_random_traps": {"random_traps": True} if traps else None,
                 "robustness_random_hidden": {"random_hidden": True} if teslas else None,
                 "robustness_castle": {"castles": True} if castle else None,
                 "robustness_taps": {"tap_error": True},
                 "robustness_everything": {"random_traps": traps, "random_hidden": teslas,
                                           "castles": castle, "tap_error": True},
                 "robustness_generated": {"random_traps": traps, "random_hidden": teslas, "generated": True}
                 if traps or teslas else None}
        print_robustness({key: S.robustness(layout, plan, args.check_seeds, workers=args.workers,
                                            first_seed=plan["sim_seed"] + 1000, **what)
                          for key, what in kinds.items() if what is not None})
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
    flags = unknowns(args)
    print(f"cap {cap:g}s to find a 3-star, up to {args.army_seconds:g}s to choose an army, up to "
          f"{'its default' if args.refine_seconds is None else f'{args.refine_seconds:g}s'} to refine, {args.workers} workers, army: {args.army or 'auto'}"
          + unknowns_text(flags))
    titles = " ".join(f"{title:>6s}" for _, _, title in CHECKS)
    print(f"{'base':16s} {'method':7s} {'army':10s} {'first 3-star':>12s}  {'result':>10s}  "
          f"{titles}  {'total':>6s}  work")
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
                choose_army=army is None, army_s=args.army_seconds,
                castle_troops=parse_castle(args.castle_troops), **flags)
            info, res = plan["solver"], plan["result"]
            searches = [a for a in info["attempts"] if "attacks_simulated" in a]
            attacks = sum(a["attacks_simulated"] for a in searches)
            spent = sum(a["seconds"] for a in searches)
            if info["refine"]:
                attacks += info["refine"]["attacks_simulated"]
                spent += info["refine"]["seconds"]
            row = {"base": name, "th": th, "army": plan["army"], "army_label": info["army"],
                   "armies": info.get("armies"), "method": m, "solved": info["solved"],
                   "seconds_to_3_star": info["seconds_to_3_star"], "result": res,
                   "seconds": info["seconds"], "attacks_simulated": attacks,
                   "attacks_per_second": attacks / spent if spent else None,
                   "abilities": plan.get("abilities", []),
                   # The whole plan, so that it can be checked again later
                   # (against other trap placements, say) without solving.
                   "plan": {k: v for k, v in plan.items() if k != "solver"},
                   "stages": info.get("stages"), "slept_s": info.get("slept_s"),
                   "refine": info["refine"] and {k: info["refine"][k] for k in
                                                 ("seconds", "three_star_on", "attacks_simulated")},
                   **{key: info.get(key) for key, _, _ in CHECKS}}
            if info["refine"]:
                row["refine"]["scenarios"] = len(info["refine"]["sim_seeds"])
            rows.append(row)
            first = (f"{info['seconds_to_3_star']:11.1f}s" if info["seconds_to_3_star"] is not None
                     else "        none")
            rates = " ".join(f"{r['three_star_rate'] * r['seeds']:3.0f}/{r['seeds']:<2d}" if r
                             else "     -" for r in (row[key] for key, _, _ in CHECKS))
            speed = f", {row['attacks_per_second']:.0f}/s" if spent else ""
            print(f"{name:16s} {m:7s} {info['army']:10s} {first}  {res['stars']}* "
                  f"{res['destruction'] * 100:3.0f}% {res['time_used']:4.0f}s  {rates}  "
                  f"{info['seconds']:5.1f}s  {attacks} attacks{speed}", flush=True)
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        print(f"{m}: {sum(r['solved'] for r in mine)}/{len(mine)} solved")
        for key, what, _ in CHECKS:
            rates = [r[key]["three_star_rate"] for r in mine if r[key]]
            if rates:
                print(f"  {what}: mean 3-star rate {100 * sum(rates) / len(rates):.0f}%, "
                      f"{sum(x >= 0.9 for x in rates)}/{len(rates)} bases at 90% or more")
        chosen: dict[str, int] = {}
        for r in mine:
            chosen[r["army_label"]] = chosen.get(r["army_label"], 0) + 1
        print("  armies: " + ", ".join(f"{label} x{n}" for label, n in chosen.items()))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "benchmark.json").write_text(json.dumps(
            {"cap_seconds": cap, "refine_seconds": args.refine_seconds,
             "army_seconds": args.army_seconds, "workers": args.workers, **flags, "rows": rows},
            indent=1))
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
                   help='"giant=4,archer=20,lightning_spell=1", "full" for the env\'s army that '
                        'fills the camps of this town hall, "challenge" for the env\'s small '
                        'default army, or "auto" (the default): the solver tries several armies '
                        "that fill the camps and keeps the best")
    p.add_argument("--castle-troops", default="auto",
                   help='the attacker\'s own clan castle troops: "yeti=2,wizard=1", "none", or '
                        '"auto" (the default): from town hall 10 on, troops that suit the army '
                        "(carried by its siege machine from town hall 12)")
    p.add_argument("--army-seconds", type=float, default=S.ARMY_S,
                   help="when the solver chooses the army: about how long it tries armies for")
    p.add_argument("--troop-level", type=int, default=None,
                   help="one level for every troop and spell (default: the env's levels "
                        "for this town hall)")
    p.add_argument("--method", default="search", choices=["auto", "ppo", "search"],
                   help="search (the default), per-base ppo, or auto: search, and ppo with the "
                        "second half of the budget if the search has found no 3-star by then "
                        "(with one army only)")
    p.add_argument("--budget-minutes", type=float, default=S.BUDGET_S / 60,
                   help="time limit for finding a 3-star plan")
    p.add_argument("--refine-seconds", type=float, default=None,
                   help=f"after a 3-star is found, spend up to this long (default {S.REFINE_S:g}, "
                        f"from town hall {S.REFINE_LONG_FROM} on {S.REFINE_LONG_S:g}: with the last stage a solve then takes about 9 "
                        "minutes instead of about 3) making the plan "
                        "more reliable and faster (0 = keep the first 3-star); it stops "
                        "early when the plan holds up in every scenario it is tried in")
    p.add_argument("--cleanup", action="store_true",
                   help="let the plan hold some troops back and drop them later next to whatever "
                        "still stands, at the edge nearest it")
    p.add_argument("--restarts", type=int, default=None,
                   help="run the whole solve this many times on its own and keep the plan that "
                        "3-stars most often in new scenarios none of them saw. Default: "
                        f"{S.RESTARTS}; from town hall {S.REFINE_LONG_FROM} on up to {S.RESTARTS_LONG}, as many as "
                        "the machine can run side by side with --workers processes each (cores / "
                        "workers), which costs no time. More than that run one after the other")
    p.add_argument("--finish-seconds", type=float, default=None,
                   help="the last stage: refine the plans the restarts ended with (or the one plan) for "
                        "this long in one race with all their workers, armies as they are and cleanup "
                        f"drops allowed, down to one plan (default: {S.FINISH_S:g} from town hall "
                        f"{S.REFINE_LONG_FROM} on, none below; 0 to skip). Left out when a plan already "
                        f"3-stars {S.SURE:.0%}% of new scenarios")
    p.add_argument("--max-minutes", type=float, default=None,
                   help="when the plan after the last stage 3-stars under "
                        f"{S.RELIABLE:.0%}% of new scenarios, go on, refining it further and with new restarts, "
                        "until it does or the solve has taken this long in all (default: "
                        f"{S.CAP_S / 60:g} from town hall {S.REFINE_LONG_FROM} on; 0 to stop after the last stage; "
                        "--verbose says what it is doing and why)")
    p.add_argument("--check-seeds", type=int, default=S.CHECK_SEEDS,
                   help="replay the plan under this many other sim seeds and report the rate: "
                        "as the layout is, and with traps, hidden teslas, castle defenders "
                        "and tap error varied (with 20 a rate is only good to about +-10 "
                        "points; the report gives a 90%% interval)")
    p.add_argument("--hidden-traps", action="store_true",
                   help="an attacker cannot see traps: search on random trap placements "
                        "instead of the traps in the layout")
    p.add_argument("--hidden-teslas", action="store_true",
                   help="nor hidden teslas: search on random placements of them")
    p.add_argument("--unknown-castle", action="store_true",
                   help="nor what is in the clan castle: search against an empty castle "
                        "and a few likely sets of defenders")
    p.add_argument("--missing-pieces", action="store_true",
                   help="the layout is a parse of a screenshot, which may have missed buildings: "
                        "tune against versions with what it lacks (beyond the town hall's "
                        "limits) put back at random")
    p.add_argument("--hidden", action="store_true",
                   help="all three: plan with only what a screenshot shows")
    p.add_argument("--tap-error", action="store_true",
                   help="tune the plan against taps that are a little off in place and time")
    p.add_argument("--init", default=None, metavar="MODEL.zip",
                   help="warm-start PPO from a saved model")
    p.add_argument("--device", default="auto", help="for PPO: auto, mps or cpu")
    p.add_argument("--workers", type=int, default=S.WORKERS, help="parallel simulator processes")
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
    p.add_argument("--cap-seconds", type=float, default=S.BUDGET_S,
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
