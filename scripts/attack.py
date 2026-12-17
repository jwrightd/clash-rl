"""One command from a screenshot of a base to an attack on it.

    uv run python scripts/attack.py base.jpg
    uv run python scripts/attack.py base.jpg --th 4                  # the town hall was misread
    uv run python scripts/attack.py --layout bases/th4_turtle.json   # skip the parsing

What it does:
  1. reads the screenshot into a layout (the map grid is found automatically),
     says what it found and what looks wrong, and drops or caps what the
     simulator cannot load
  2. picks the full army for the town hall it sees (the town hall's level
     decides the army: if the parser read it wrong, say so with --th)
  3. searches for a 3-star attack in the simulator. The defender's traps are
     invisible in a real screenshot, so by default the search runs on random
     plausible trap placements, never on traps written in the layout
  4. replays the plan under other sim seeds, with the layout's traps and with
     random ones, and reports how often it still 3-stars

Writes, into --out (default renders/attack_NAME):
    overlay.png   the screenshot with everything that was recognised drawn on it
    layout.json   the base as the simulator loads it
    plan.json     the attack: which troop or spell at which point at what time
    replay.html   the attack in the replay viewer

The parser is models/exemplars.pt (build it with scripts/train_parser.py), or
--model. Check overlay.png: an attack is only as good as the parse. To fix a
parse, edit layout.json and run again with --layout.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import webbrowser
from pathlib import Path

import numpy as np

from clashrl import solve as S
from clashrl import stats
from clashrl.layouts import infer_th, max_building_level, sim_buildings, validate_layout
from clashrl.world import MAP_SIZE, Placement


def _solve_cli():
    """scripts/solve.py as a module (it prints plans and writes the output files)."""
    spec = importlib.util.spec_from_file_location("solve_cli", Path(__file__).with_name("solve.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sanitize(layout: list[Placement], scores: list[float] | None = None,
             ) -> tuple[list[Placement], list[str]]:
    """Make a parsed layout loadable: (layout, what was changed and why).

    Dropped: buildings the simulator does not model, footprints off the map,
    extra town halls, and anything overlapping a detection the parser was
    surer of. Capped: levels beyond the simulator's data. The order of the
    buildings is kept.
    """
    known = set(sim_buildings())
    scores = list(scores) if scores is not None else [0.0] * len(layout)
    notes: dict[str, list[str]] = {}

    def note(kind: str, p: Placement) -> None:
        notes.setdefault(kind, []).append(f"{p.name} at ({p.x}, {p.y})")

    # Surest first, so that of two overlapping detections the surer one stays.
    order = sorted(range(len(layout)), key=lambda i: (-scores[i], i))
    taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    traps: set[tuple[int, int]] = set()
    town_hall = False
    kept: dict[int, Placement] = {}
    for i in order:
        p = layout[i]
        if p.name not in known:
            note("the simulator does not model this building", p)
            continue
        top = stats.max_level("building", p.name)
        level = int(p.level)
        if level > top:
            note("level capped to the highest the simulator has data for", p)
            level = top
        elif level < 1:
            note("level raised to 1", p)
            level = 1
        st = stats.building(p.name, level)
        x, y, size = int(p.x), int(p.y), st.size
        if x < 0 or y < 0 or x + size > MAP_SIZE or y + size > MAP_SIZE:
            note("off the map", p)
            continue
        if st.is_trap:
            if taken[x, y] or (x, y) in traps:
                note("overlaps something the parser was surer of", p)
                continue
            traps.add((x, y))
        else:
            if p.name == "town_hall":
                if town_hall:
                    note("a base has one town hall; kept the one the parser was surest of", p)
                    continue
                town_hall = True
            if taken[x:x + size, y:y + size].any() or any(
                    x <= tx < x + size and y <= ty < y + size for tx, ty in traps):
                note("overlaps something the parser was surer of", p)
                continue
            taken[x:x + size, y:y + size] = True
        kept[i] = Placement(p.name, x, y, level)
    messages = []
    for kind, items in notes.items():
        capped = kind.startswith("level")
        shown = ", ".join(items[:6]) + (f" and {len(items) - 6} more" if len(items) > 6 else "")
        messages.append(f"{'changed' if capped else 'dropped'} {len(items)} ({kind}): {shown}")
    return [kept[i] for i in sorted(kept)], messages


def lowest_th(layout: list[Placement], share: float = 0.9) -> int | None:
    """The lowest town hall level at which nearly every building other than
    the town hall (at least `share` of them) could have the level it was read
    at. None if there is no such level."""
    others = [p for p in layout if p.name != "town_hall"]
    if not others:
        return None
    for th in range(1, 11):
        tops = [max_building_level(p.name, th) for p in others]
        fit = sum(top is None or top >= p.level for top, p in zip(tops, others))
        if fit >= share * len(others):
            return th
    return None


def summarize(layout: list[Placement]) -> str:
    counts: dict[tuple[str, int], int] = {}
    for p in layout:
        counts[(p.name, p.level)] = counts.get((p.name, p.level), 0) + 1
    return ", ".join(f"{n} {name} (level {level})" if n > 1 else f"{name} (level {level})"
                     for (name, level), n in sorted(counts.items()))


def parse_screenshot(args, out: Path) -> tuple[list[Placement], list[float]]:
    """Screenshot -> (layout, score per building); writes overlay.png."""
    # Imported here: the solver's worker processes import this file too, and
    # they have no use for the vision code.
    from PIL import Image

    from clashrl.vision.geometry import parse_corners
    from clashrl.vision.overlay import draw_overlay
    from clashrl.vision.pipeline import default_parser, load_parser, parse_image

    image = Image.open(args.image).convert("RGB")
    try:
        parser = load_parser(args.model) if args.model else default_parser(args.labels, [args.images])
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from None
    name = Path(args.image).name
    sources = getattr(parser, "sources", None)
    if isinstance(sources, dict) and any(name in s for s in sources.values()):
        print(f"note: {name} is one of the pictures the parser was built from, so this parse "
              "is better than it would be on a new picture")
    result = parse_image(image, parser, parse_corners(args.corners) if args.corners else None)
    if result.grid is not None:
        g = result.grid
        print(f"grid: tile {g.tile_w:.1f} x {g.tile_h:.1f} px, "
              f"{'confident' if g.confident else 'NOT confident'}")
    for w in result.warnings():
        print("warning:", w)
    out.mkdir(parents=True, exist_ok=True)
    draw_overlay(image, result.corners, result.layout, title=name,
                 scores=result.scores).save(out / "overlay.png")
    print(f"wrote {out / 'overlay.png'} (check it: the attack is planned on what is drawn there)")
    return result.layout, result.scores


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", nargs="?", help="screenshot of the base")
    p.add_argument("--layout", help="layout JSON to attack instead of a screenshot")
    p.add_argument("--model", help="parser to use: an exemplar library or a detector checkpoint "
                                   "(default: models/exemplars.pt, else one built from --labels)")
    p.add_argument("--labels", default="data/labels", help="seed labels, when there is no --model")
    p.add_argument("--images", default="data/screenshots", help="where the labelled screenshots are")
    p.add_argument("--corners", help='"x,y x,y x,y x,y": top, right, bottom, left map corners '
                                     "in pixels, instead of automatic grid detection")
    p.add_argument("--th", type=int, default=None,
                   help="the base's town hall level, when the parser misreads it "
                        "(decides the army and the traps)")
    p.add_argument("--army", default=None,
                   help='"giant=4,archer=20", or "challenge" for the env\'s small army '
                        "(default: the full army for the town hall)")
    p.add_argument("--troop-level", type=int, default=None,
                   help="one level for every troop and spell (default: the best the town "
                        "hall's laboratory allows)")
    p.add_argument("--traps-known", action="store_true",
                   help="plan against the traps written in the layout instead of treating "
                        "traps as hidden")
    p.add_argument("--method", default="search", choices=["search", "ppo", "auto"],
                   help="how to look for the attack (see scripts/solve.py)")
    p.add_argument("--budget-minutes", type=float, default=2.0,
                   help="time limit for finding a 3-star plan")
    p.add_argument("--refine-seconds", type=float, default=30.0,
                   help="then spend up to this long making the plan more reliable")
    p.add_argument("--check-seeds", type=int, default=20,
                   help="replay the plan under this many other sim seeds and report the rate")
    p.add_argument("--workers", type=int, default=5, help="parallel simulator processes")
    p.add_argument("--seed", type=int, default=0, help="random seed of the solver")
    p.add_argument("--sim-seed", type=int, default=0, help="sim seed the plan is found under")
    p.add_argument("--out", default=None, help="output folder (default renders/attack_NAME)")
    p.add_argument("--open", action="store_true", help="open the replay in a browser when done")
    p.add_argument("--verbose", action="store_true", help="print progress while solving")
    args = p.parse_args(argv)
    if (args.image is None) == (args.layout is None):
        p.error("give a screenshot, or --layout file.json")
    cli = _solve_cli()

    source = Path(args.image or args.layout)
    name = source.stem
    out = Path(args.out or f"renders/attack_{name}")
    out.mkdir(parents=True, exist_ok=True)

    # 1. The base.
    if args.image:
        print(f"screenshot: {source}")
        found, scores = parse_screenshot(args, out)
    else:
        print(f"layout: {source}")
        found, scores = cli.load_layout(source), None
    print(f"found {len(found)} buildings and traps: {summarize(found) or 'nothing'}")
    layout, changes = sanitize(found, scores)
    for line in changes:
        print("  " + line)
    if args.th is not None:
        top = stats.max_level("building", "town_hall")
        if not 1 <= args.th <= top:
            p.error(f"--th must be 1..{top}")
        for i, b in enumerate(layout):
            if b.name == "town_hall" and b.level != args.th:
                print(f"  town hall read as level {b.level}, set to level {args.th} (--th)")
                layout[i] = Placement(b.name, b.x, b.y, args.th)
    cli.save_layout(layout, out / "layout.json")
    print(f"wrote {out / 'layout.json'} ({len(layout)} buildings and traps)")
    try:
        th = int(infer_th(layout))
    except ValueError:
        print("STOPPED: no town hall was found, so the base cannot be 3-starred in the "
              f"simulator. Add it to {out / 'layout.json'} and run again with --layout.")
        return 2
    fits = lowest_th(layout)
    if fits is not None and fits < th and args.th is None:
        print(f"WARNING: the town hall was read as level {th}, but nearly every other "
              f"building fits town hall {fits}. If the town hall was misread, the army below "
              f"is too strong for this base: run again with --th {fits}.")
    problems = validate_layout(layout, th)
    if problems:
        print(f"this does not look like a legal TH{th} base (attacking it as it is):")
        for line in problems:
            print("  " + line)

    # 2. The army.
    try:
        army = cli.parse_army(args.army, th)
    except SystemExit as e:
        print(f"STOPPED: {e}")
        return 2
    levels = args.troop_level if args.troop_level is not None else S.default_levels(th, army)
    print(f"town hall {th}; army: {cli.army_text(army)} ({cli.levels_text(levels)})")

    # 3. The attack.
    hidden = not args.traps_known
    n_traps = sum(n for n, _ in S.trap_caps(th).values())
    if hidden and n_traps:
        print(f"traps are hidden: planning against {n_traps} traps placed at random "
              "(a different placement in every scenario)")
    plan = S.solve(layout, army, levels, method=args.method, budget_s=args.budget_minutes * 60,
                   sim_seed=args.sim_seed, workers=args.workers, seed=args.seed,
                   refine_s=args.refine_seconds, check_seeds=args.check_seeds,
                   hidden_traps=hidden, log=print if args.verbose else None)

    # 4. The report.
    print()
    cli.print_plan(plan)
    cli.print_solver(plan["solver"])
    if not plan["solver"]["solved"]:
        print("NOT SOLVED: this is the best attack found, not a 3-star.")
    res = plan["result"]
    viewer = cli.write_outputs(out, layout, plan, f"attack · {name} · {res['stars']} stars")
    print(f"wrote {out / 'plan.json'}, {viewer}")
    if args.open:
        webbrowser.open(viewer.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
