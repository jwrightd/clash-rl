"""Does an attack planned on one reading of a base work on the base itself?

    # the plan was made on a parse, the label is the truth
    uv run python scripts/check_transfer.py renders/attack_x/plan.json --true data/labels/x.json
    uv run python scripts/check_transfer.py plan.json --planned parsed.json --true true.json --blame

`scripts/attack.py` replays its plan on the base as the parser read it, so a
building the parser missed or put on the wrong tile does not show in its win
rate. This script replays the same plan, drop for drop, on both bases:

    parsed   the base the plan was made on (--planned; default the
             layout.json next to the plan), everything unknown varied:
             traps and hidden teslas placed at random, castle defenders in
             turn, taps a little off. The same check, on the same seeds, as
             attack.py's "all of these at once".
    true     the same check on the true base.
    own      the true base with its own traps and hidden teslas where they
             really are (when it lists any); castle defenders and taps varied.

A drop the true base refuses goes to the nearest point it allows, as in every
replay. The plan is never changed to fit the true base.

It then lists what differs between the two bases (not the traps and hidden
teslas: the plan never saw those), and which buildings were left standing in
the runs that fell short. --blame says what each difference costs: the win
rate on the true base with only that difference left as the parser had it,
and on the parse with only that one put right. Differences whose footprints
touch the same tiles are taken together, stray walls all as one.

Exit code 0 whatever the rates are; --json keeps everything in a file.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from clashrl import solve as S
from clashrl import stats
from clashrl.vision.labels import placement_from_dict
from clashrl.world import Placement

# A building of the right kind this close to where it really is counts as
# moved, not as one missed and one invented.
MOVED_TILES = 3


def read_base(path: str | Path) -> list[Placement]:
    """The buildings of a layout file or of a screenshot label, loadable."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        layout = [placement_from_dict(b) for b in data["layout"]]
    else:
        from clashrl.basegen import load_layout
        layout = load_layout(path)
    spec = importlib.util.spec_from_file_location("attack_cli", Path(__file__).with_name("attack.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    layout, changes = module.sanitize(layout)
    for line in changes:
        print(f"{path}: {line}")
    return layout


def visible(layout: list[Placement]) -> list[Placement]:
    """What a plan may be based on: no traps, no hidden buildings."""
    return S.strip_hidden(S.strip_traps(layout))


def tiles_of(p: Placement) -> set[tuple[int, int]]:
    size = stats.building(p.name, p.level).size
    return {(p.x + i, p.y + j) for i in range(size) for j in range(size)}


class Difference:
    """One thing the parser got wrong: what it says stands there (`parsed`)
    and what really does (`true`); either may be empty."""

    def __init__(self, parsed: list[Placement] = (), true: list[Placement] = ()):
        self.parsed, self.true = list(parsed), list(true)

    @property
    def tiles(self) -> set[tuple[int, int]]:
        return set().union(*(tiles_of(p) for p in self.parsed + self.true))

    def text(self) -> str:
        def at(p: Placement) -> str:
            return f"{p.name} {p.level} at ({p.x}, {p.y})"
        walls = [sum(p.name == "wall" for p in side) for side in (self.parsed, self.true)]
        a = [p for p in self.parsed if p.name != "wall"]
        b = [p for p in self.true if p.name != "wall"]
        parts = []
        for p in list(a):
            q = next((q for q in b if q.name == p.name), None)
            if q is None:
                continue
            a.remove(p)
            b.remove(q)
            if (p.x, p.y) != (q.x, q.y):
                parts.append(f"{at(p)}, really at ({q.x}, {q.y})"
                             + (f" and level {q.level}" if q.level != p.level else ""))
            elif p.level != q.level:
                parts.append(f"{at(p)}, really level {q.level}")
            else:
                parts.append(f"{at(p)} in mode {p.mode}, really {q.mode}")
        if a and b:
            parts.append(", ".join(map(at, a)) + ", really " + ", ".join(map(at, b)))
        elif a:
            parts.append(", ".join(map(at, a)) + ", nothing there")
        elif b:
            parts.append(", ".join(map(at, b)) + " missed")
        if walls[0]:
            parts.append(f"{walls[0]} wall{'s' * (walls[0] > 1)} that {'are' if walls[0] > 1 else 'is'} not there")
        if walls[1]:
            parts.append(f"{walls[1]} wall{'s' * (walls[1] > 1)} missed")
        return "; ".join(parts)


def differences(parsed: list[Placement], true: list[Placement]) -> list[Difference]:
    """What an attacker would see differently on the two bases."""
    def same(p: Placement, q: Placement) -> bool:
        return (p.name, p.x, p.y, p.level, p.mode) == (q.name, q.x, q.y, q.level, q.mode)

    mine, real = visible(parsed), visible(true)
    out: list[Difference] = []
    by_spot = {(q.name, q.x, q.y): q for q in real}
    left_p, left_q = [], {(q.name, q.x, q.y): q for q in real}
    for p in mine:
        q = by_spot.get((p.name, p.x, p.y))
        if q is None or (p.name, p.x, p.y) not in left_q:
            left_p.append(p)
            continue
        del left_q[(p.name, p.x, p.y)]
        if not same(p, q):
            out.append(Difference([p], [q]))
    # Moved: nearest pairs of the same kind first. Walls are not paired.
    pairs = sorted((max(abs(p.x - q.x), abs(p.y - q.y)), i, key) for i, p in enumerate(left_p)
                   for key, q in left_q.items() if p.name == q.name != "wall"
                   and max(abs(p.x - q.x), abs(p.y - q.y)) <= MOVED_TILES)
    used: set[int] = set()
    for _, i, key in pairs:
        if i not in used and key in left_q:
            used.add(i)
            out.append(Difference([left_p[i]], [left_q.pop(key)]))
    out += [Difference([p], []) for i, p in enumerate(left_p) if i not in used and p.name != "wall"]
    out += [Difference([], [q]) for q in left_q.values() if q.name != "wall"]
    walls = [Difference([p], []) for p in left_p if p.name == "wall"]
    walls += [Difference([], [q]) for q in left_q.values() if q.name == "wall"]
    # Whatever stands on the same tiles goes together: one cannot be put
    # right without the other.
    merged: list[Difference] = []
    for d in out:
        for other in [m for m in merged if m.tiles & d.tiles]:
            merged.remove(other)
            d = Difference(other.parsed + d.parsed, other.true + d.true)
        merged.append(d)
    stray = Difference()
    for w in walls:
        home = next((m for m in merged if m.tiles & w.tiles), stray)
        home.parsed += w.parsed
        home.true += w.true
    return merged + ([stray] if stray.parsed or stray.true else [])


def apply(layout: list[Placement], remove: list[Placement], add: list[Placement]) -> list[Placement]:
    """The layout with some pieces swapped for others; a trap or hidden
    building of the layout in the way of a new piece goes."""
    gone = {(p.name, p.x, p.y) for p in remove}
    taken = set().union(*(tiles_of(p) for p in add)) if add else set()
    out = []
    for p in layout:
        st = stats.building(p.name, p.level)
        if (p.name, p.x, p.y) in gone or ((st.is_trap or st.hidden) and tiles_of(p) & taken):
            continue
        out.append(p)
    return add + out if add and add[0].name == "town_hall" else out + add


def kinds_for(layout: list[Placement]) -> dict[str, dict]:
    """The checks a layout gets (`solve.robustness` keywords)."""
    th = S.th_level_of(layout)
    traps, hidden = bool(th and S.trap_caps(th)), bool(th and S.hidden_caps(th))
    castles = len(S.layout_castle_fills(layout, th)) > 1
    out = {"varied": {"random_traps": traps, "random_hidden": hidden, "castles": castles, "tap_error": True}}
    if len(visible(layout)) < len(layout):
        out["own"] = {"castles": castles, "tap_error": True}
    return out


def left_standing(layout: list[Placement], runs: list) -> list[tuple[str, int]]:
    """The buildings of `layout` that stood at the end of the runs that fell
    short, with how many of those runs each stood in (most often first)."""
    names = {}
    for p in layout:
        st = stats.building(p.name, p.level)
        if not st.is_wall and not st.is_trap:
            names[(round(p.x + st.size / 2, 1), round(p.y + st.size / 2, 1))] = f"{p.name} ({p.x}, {p.y})"
    count = Counter(names.get(tuple(spot), "a hidden building") for o in runs if o.stars < 3
                    for spot in set(o.standing))
    return count.most_common()


def check(layout: list[Placement], plan: dict, kinds: dict[str, dict], seeds: int, workers: int) -> dict:
    """`solve.robustness_many` on `layout`, with what was left standing."""
    runs: dict[str, list] = {}
    first = int(plan.get("sim_seed", 0)) + 1000      # where attack.py's checks start
    out = S.robustness_many(layout, plan, kinds, seeds, workers, first, runs=runs)
    for name, r in out.items():
        r["left_standing"] = left_standing(layout, runs[name])[:8]
    return out


def rate(r: dict) -> str:
    return f"{round(r['three_star_rate'] * r['seeds'])}/{r['seeds']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", help="plan.json written by scripts/attack.py or scripts/solve.py")
    ap.add_argument("--true", required=True, help="the real base: a layout file or a screenshot label")
    ap.add_argument("--planned", help="the base the plan was made on (default: layout.json next to the plan)")
    ap.add_argument("--blame", action="store_true", help="also measure what each difference costs")
    ap.add_argument("--seeds", type=int, default=S.CHECK_SEEDS, help="replays per check")
    ap.add_argument("--workers", type=int, default=S.WORKERS, help="parallel simulator processes")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)

    plan = S.load_plan(args.plan)
    planned = read_base(args.planned or Path(args.plan).with_name("layout.json"))
    true = read_base(args.true)
    result = {"plan": str(args.plan), "true": str(args.true), "checks": {}, "differences": []}

    print(f"{'base':8s} {'check':8s} {'3 stars':>8s}  {'90% interval':>12s}  stars  destruction")
    for name, layout in (("parsed", planned), ("true", true)):
        kinds = kinds_for(layout)
        if name == "parsed":
            kinds.pop("own", None)        # traps the parser made out are not what the plan is for
        done = check(layout, plan, kinds, args.seeds, args.workers)
        for kind, r in done.items():
            lo, hi = r["three_star_interval"]
            print(f"{name:8s} {kind:8s} {rate(r):>8s}  {lo * 100:4.0f}-{hi * 100:3.0f}%     "
                  f"{r['mean_stars']:.2f}  {r['mean_destruction'] * 100:.1f}%")
            if r["left_standing"]:
                print("           left standing when it fell short: "
                      + ", ".join(f"{what} x{n}" for what, n in r["left_standing"][:5]))
            result["checks"][f"{name} {kind}"] = r

    diffs = differences(planned, true)
    print(f"{len(diffs)} differences an attacker would see" + (":" if diffs else ""))
    for d in diffs:
        line = {"what": d.text()}
        print("  " + d.text())
        if args.blame:
            # The reverse of each other: a mistake that costs wins raises the
            # first (the plan was made for it) or lowers the second.
            kept = apply(true, d.true, d.parsed)
            fixed = apply(planned, d.parsed, d.true)
            for key, layout in (("true_but_this", kept), ("parsed_with_this_right", fixed)):
                line[key] = check(layout, plan, {"varied": kinds_for(layout)["varied"]}, args.seeds,
                                  args.workers)["varied"]
            print(f"      true base with this as parsed {rate(line['true_but_this'])}, "
                  f"parse with this put right {rate(line['parsed_with_this_right'])}")
        result["differences"].append(line)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
