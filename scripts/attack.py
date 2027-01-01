"""One command from a screenshot of a base to an attack on it.

    uv run python scripts/attack.py base.jpg
    uv run python scripts/attack.py base.jpg --th 4                  # the town hall was misread
    uv run python scripts/attack.py --layout bases/th4_turtle.json   # skip the parsing

What it does:
  1. reads the screenshot into a layout (the map grid is found automatically),
     says what it found and what looks wrong, and drops or caps what the
     simulator cannot load
  2. tries several armies that fill the camps of the town hall it sees and
     keeps the one whose plan holds up best (the town hall's level decides
     the armies: if the parser read it wrong, say so with --th; --army pins
     one army)
  3. searches for a 3-star attack in the simulator. A screenshot does not
     show the defender's traps or hidden teslas, nor what is in the clan
     castle, and a person's taps are never exact. So the search runs on
     random plausible trap and tesla placements, against an empty castle and
     a few likely sets of defenders, with taps that are a little off; never
     on traps, teslas or castle troops written in the layout. The parser
     misses a few buildings in most pictures, so from a screenshot it also
     runs on versions of the base with what the town hall allows beyond what
     was found put back at random (--missing)
  4. replays the plan under other sim seeds, with the layout as it is and
     with each of those things varied, and reports how often it still 3-stars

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
from dataclasses import replace
from pathlib import Path

import numpy as np

from clashrl import solve as S
from clashrl import stats
from clashrl.layouts import (_BANNERS, _is_trap, building_caps, infer_th, max_building_level, sim_buildings,
                             validate_layout)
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
        # Options the layout gives (an inferno tower's or X-Bow's mode, a
        # sweeper's facing, castle troops) are kept: a player sees the modes.
        kept[i] = replace(p, x=x, y=y, level=level)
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


def completeness(layout: list[Placement], th: int) -> tuple[int, int]:
    """(buildings found, most the town hall allows), walls and traps left out.

    Every labelled screenshot, fully built or not, has at least 84% of the
    town hall's buildings, so a parse far below that missed much of the base
    (usually a wrong grid) and an attack planned on it says little
    (`FOUND_SHARE`)."""
    caps = building_caps(th)
    most = sum(n for name, n in caps.items() if name != "wall" and not _is_trap(name))
    found = sum(1 for b in layout if b.name != "wall" and not _is_trap(b.name))
    return found, most


# attack.py stops on a parse with fewer of the town hall's buildings than
# this share. The lowest of 53 labelled screenshots is 84%, the lowest of 12
# leave-one-out parses of real town hall 10-13 pictures 88% (round 9). A
# parse of a town hall 13 war base on a grid 9 tiles off that called itself
# confident had 72% (and 1% of its buildings right); at 60% it went through.
FOUND_SHARE = 0.75


# A parse that leaves this many kinds of defense (the clan castle counts as
# one) out entirely or at under half of what the town hall has missed part of
# the base, whatever its share of the buildings (a town hall just upgraded
# lacks at most the one new kind).
MISSING_KINDS = 2


def shortfalls(layout: list[Placement], th: int) -> list[tuple[str, int, int, bool]]:
    """The kinds of building a TH`th` base has that a parse found none of or
    under half of, as (name, found, most the town hall allows, whether it is
    a defense or the clan castle). Walls, traps and hidden buildings (never
    in a screenshot) are left out."""
    caps = building_caps(th)
    known = set(sim_buildings())
    out = []
    for name, most in sorted(caps.items()):
        if (most <= 0 or name in ("wall", "town_hall") or name in _BANNERS or name not in known
                or _is_trap(name)):
            continue
        st = stats.building(name)
        if st.hidden:
            continue
        found = sum(1 for b in layout if b.name == name)
        if found == 0 or found < 0.5 * most:
            out.append((name, found, int(most), bool(st.is_defense or name == "clan_castle")))
    return out


# When no town hall is recognised, the parser's guess of its level is passed
# on as "run again with --th N" only when at least this share of the
# buildings a base of that level shows were matched well. The labelled
# pictures have 76% and more; five town hall 14 pictures the round 9 parser
# read as TH10 (four) or TH4 (one), with no town hall recognised, had 2 or 3
# of 76 and 1 of 24: that hint would have sent a TH14 base in as a TH10.
GUESS_BACKED = 0.4


def guess_backed(well: tuple[int, int] | None) -> bool:
    """Whether a town hall guess stands on enough well-matched buildings
    (`GUESS_BACKED`); False when that is not known."""
    if well is None:
        return False
    good, want = well
    return want > 0 and good >= GUESS_BACKED * want


def library_top(parser) -> int | None:
    """The highest town hall level the parser has labelled examples of
    (None when it cannot say)."""
    levels = [k.level for keys in (getattr(parser, "keys", None) or {}).values()
              for k in keys if getattr(k, "name", None) == "town_hall"]
    return max(levels) if levels else None


def parse_screenshot(args, out: Path):
    """Screenshot -> (layout, score per building, town hall guess or None,
    highest town hall level the parser has examples of or None, (buildings
    that match well, buildings a complete base of the town hall read
    shows) or None, whether the parse does not fit the picture); writes overlay.png."""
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
    result = parse_image(image, parser, parse_corners(args.corners) if args.corners else None, th=args.th)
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
    top = getattr(result.th_guess, "library_top", None) or library_top(parser)
    return (result.layout, result.scores, result.th_guess, top, getattr(result, "well_matched", None),
            bool(getattr(result, "in_doubt", False)))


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
                   help='"giant=4,archer=20", "full" for the env\'s full army for the town '
                        'hall, or "challenge" for its small one (default: the solver tries '
                        "several armies that fill the camps and keeps the best)")
    p.add_argument("--allow-partial", action="store_true",
                   help="attack the parse even when far fewer buildings were found than "
                        "the town hall has (normally a sign the grid was read wrong), or "
                        "when several kinds of defense are missing from it")
    p.add_argument("--castle-troops", default="auto",
                   help='your own clan castle troops: "yeti=2,wizard=1", "none", or "auto" (the '
                        "default): from town hall 10 on, troops that suit the army")
    p.add_argument("--army-seconds", type=float, default=S.ARMY_S,
                   help="when the solver chooses the army: about how long it tries armies for")
    p.add_argument("--troop-level", type=int, default=None,
                   help="one level for every troop and spell (default: the best the town "
                        "hall's laboratory allows)")
    p.add_argument("--traps-known", action="store_true",
                   help="plan against the traps written in the layout instead of treating "
                        "traps as hidden")
    p.add_argument("--teslas-known", action="store_true",
                   help="the same for hidden teslas")
    p.add_argument("--castle-known", action="store_true",
                   help="plan against the clan castle as the layout has it (empty unless it "
                        "lists troops) instead of several possible sets of defenders")
    p.add_argument("--missing", default="auto", choices=["auto", "on", "off"],
                   help="tune against versions of the base with what the parse may have missed "
                        "(the town hall allows more of a kind than were found) put back at "
                        "random; auto (the default): on for a screenshot, off for --layout")
    p.add_argument("--exact-taps", action="store_true",
                   help="do not tune the plan against taps that are a little off")
    p.add_argument("--method", default="search", choices=["search", "ppo", "auto"],
                   help="how to look for the attack (see scripts/solve.py)")
    p.add_argument("--budget-minutes", type=float, default=S.BUDGET_S / 60,
                   help="time limit for finding a 3-star plan")
    p.add_argument("--refine-seconds", type=float, default=None,
                   help=f"then spend up to this long making the plan more reliable (default {S.REFINE_S:g}, "
                        f"from town hall {S.REFINE_LONG_FROM} on {S.REFINE_LONG_S:g}: with the last stage a solve then takes about 9 "
                        "minutes instead of about 3)")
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
                   help="replay the plan under this many other sim seeds and report the rate "
                        "(and a 90%% interval for it)")
    p.add_argument("--workers", type=int, default=S.WORKERS, help="parallel simulator processes")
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
        parsed = parse_screenshot(args, out)
        found, scores, guess = parsed[:3]
        top = parsed[3] if len(parsed) > 3 else getattr(guess, "library_top", None)
        well = parsed[4] if len(parsed) > 4 else None
        doubt = parsed[5] if len(parsed) > 5 else False
    else:
        print(f"layout: {source}")
        found, scores, guess, top, well, doubt = cli.load_layout(source), None, None, None, None, False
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
        if guess is not None:
            print(f"  best guess of its level: {guess.text()}")
            # A parse that does not fit the picture (`ParseResult.in_doubt`, usually a
            # wrong grid) says nothing about the level, however high its counts look.
            if guess.above is not None and not doubt:
                print(f"  The base may be above town hall {guess.library_top}, the highest the parser has "
                      "examples of, so what it read here cannot be trusted.")
            elif guess.level is not None and guess_backed(well):
                print(f"  (or run again with --th {guess.level} if that guess looks right)")
            elif guess.level is not None:
                good, want = well if well is not None else (None, None)
                print("  The parse does not fit the picture: "
                      + (f"only {good} of the {want} buildings a TH{guess.level} base shows match well, "
                         if well is not None else "it cannot say how many buildings match well, ")
                      + "so the guess has nothing behind it and the town hall level is unknown. "
                      "Check overlay.png; if you know the level, run again with --th N.")
        return 2
    if args.image:
        got, most = completeness(found, th)
        if most and got < FOUND_SHARE * most:
            msg = (f"only {got} of the up to {most} buildings a TH{th} base has were found "
                   f"(walls and traps not counted); the grid was probably read wrong, so "
                   f"check {out / 'overlay.png'}")
            if not args.allow_partial:
                print(f"STOPPED: {msg}. Give the map corners with --corners, or run again "
                      "with --allow-partial to attack what was found.")
                return 2
            print(f"WARNING: {msg} (attacking it anyway: --allow-partial)")
        short = shortfalls(found, th)
        if short:
            missing = [item for item in short if item[3]]
            text = ", ".join(f"{name} {got_}/{most_}" for name, got_, most_, _ in short)
            msg = (f"the parse has none or under half of these, which a TH{th} base has: {text}"
                   f" (found/most); check {out / 'overlay.png'}")
            if len(missing) >= MISSING_KINDS and not args.allow_partial:
                print(f"STOPPED: {msg}. {len(missing)} kinds of defense (or the clan castle) "
                      "are missing, so the attack would be planned on part of the base. Fix "
                      f"{out / 'layout.json'} and run again with --layout, or run again with "
                      "--allow-partial to attack what was found.")
                return 2
            print(f"WARNING: {msg}" + (" (attacking it anyway: --allow-partial)"
                                       if len(missing) >= MISSING_KINDS else ""))
        if args.th is None and top is not None and th >= top:
            if th > top:
                print(f"STOPPED: the town hall was read as level {th}, but the parser has "
                      f"examples of town halls up to level {top} only, so the reading cannot "
                      "be trusted and the army would be wrong. Run again with --th N (the "
                      "base's real town hall level).")
                return 2
            print(f"WARNING: the town hall was read as level {th}, the highest the parser has "
                  f"examples of: a higher town hall is often read as this one. If the base is "
                  "higher, run again with --th N, or the army below is too weak for it.")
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
    levels = args.troop_level
    if levels is None and army is not None:
        levels = S.default_levels(th, army)
    print(f"town hall {th}; army: {cli.army_text(army)}"
          + (f" ({cli.levels_text(levels)})" if levels is not None else ""))

    # 3. The attack.
    n_traps = sum(n for n, _ in S.trap_caps(th).values())
    n_teslas = sum(n for n, _ in S.hidden_caps(th).values())
    fills = S.layout_castle_fills(layout, th)
    hide_traps = not args.traps_known and n_traps > 0
    hide_teslas = not args.teslas_known and n_teslas > 0
    guess_castle = not args.castle_known and len(fills) > 1
    if hide_traps:
        print(f"traps are hidden: planning against {n_traps} traps placed at random "
              "(a different placement in every scenario)")
    if hide_teslas:
        holes = int(S.red_zone_holes(S.strip_hidden(layout)).sum())
        print(f"hidden teslas cannot be seen: planning against {n_teslas} placed at random"
              + (f" (likeliest in the {holes} tiles of open ground the base walls in for "
                 "no visible reason)" if holes else ""))
    if guess_castle:
        print("the clan castle may hold defenders: planning against "
              + "; ".join(S.castle_text(fill) for fill in fills))
    missing = args.missing == "on" or (args.missing == "auto" and args.image is not None)
    lacks = S.missing_caps(layout, th) if missing else {}
    if lacks:
        print(f"the parse may have missed buildings: planning against versions with some of these "
              f"put back at random ({S.MISSING_SHARE:.0%} each): "
              + ", ".join(f"{n} {name}" for name, (n, _) in lacks.items()))
    if not args.exact_taps:
        print(f"taps are not exact: tuning against drops up to {S.TAP_TILES:g} tile and "
              f"{S.TAP_SECONDS:g}s off")
    plan = S.solve(layout, army, levels, method=args.method, budget_s=args.budget_minutes * 60,
                   sim_seed=args.sim_seed, workers=args.workers, seed=args.seed,
                   refine_s=args.refine_seconds, check_seeds=args.check_seeds,
                   hidden_traps=hide_traps, hidden_teslas=hide_teslas,
                   unknown_castle=guess_castle, tap_error=not args.exact_taps,
                   choose_army=army is None, army_s=args.army_seconds,
                   castle_troops=cli.parse_castle(args.castle_troops), missing_pieces=bool(lacks),
                   restarts=args.restarts, finish_s=args.finish_seconds,
                   cap_s=args.max_minutes * 60 if args.max_minutes is not None else None, cleanup=args.cleanup,
                   log=print if args.verbose else None)

    # 4. The report.
    print()
    if army is None:
        print(f"army: {cli.army_text(plan['army'])} ({cli.levels_text(plan['troop_level'])})")
    if plan.get("castle_troops"):
        print(f"clan castle troops: {S.castle_text(plan['castle_troops'])}")
    cli.print_plan(plan)
    cli.print_solver(plan["solver"])
    if not plan["solver"]["solved"]:
        print(cli.unsolved_text(plan["solver"]))
    res = plan["result"]
    viewer = cli.write_outputs(out, layout, plan, f"attack · {name} · {res['stars']} stars")
    print(f"wrote {out / 'plan.json'}, {viewer}")
    if args.open:
        webbrowser.open(viewer.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
