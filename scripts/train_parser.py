"""Build the screenshot parsers.

    # exemplar matcher (the one to use on real screenshots): cut exemplars
    # from the labelled screenshots and measure it by leave-one-out: per
    # picture and overall, right tile and type, walls and the rest apart,
    # levels, perfect layouts, and whether validate_layout accepts each parse
    uv run python scripts/train_parser.py --labels data/labels --exemplars models/exemplars.pt --leave-one-out

    # learned detector on synthetic pictures (plus labelled real ones, if given)
    uv run python scripts/train_parser.py --synthetic 2000 --out models/parser.pt
    uv run python scripts/train_parser.py --synthetic 2000 --labels data/labels --out models/parser.pt

Label files are JSON (see PLAN.md); their screenshots are looked up next to
them and in --images (default data/screenshots). Both outputs go under
models/, which is not committed: an exemplar library contains crops of the
game's art.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from clashrl.vision.catalog import building_catalog
from clashrl.vision.dataset import (Augment, InputSpec, LabelExamples, SynthExamples, collate, decode_targets,
                                    from_uint8, to_uint8)
from clashrl.vision.exemplar import ExemplarLibrary
from clashrl.vision.grid import detect_grid
from clashrl.vision.labels import load_labels
from clashrl.vision.metrics import LayoutScore, score_layout
from clashrl.vision.model import Detector, DetectorConfig, train
from clashrl.vision.pipeline import _rescue, corner_error_tiles, grid_checkpoint_errors
from clashrl.world import Placement
from clashrl.vision.rules import LEVEL_MARGIN, check_layout, level_scores, parse_with_rules, settle_grid


_LOO: dict = {}


def _loo_init(library_path: str, labels_dir: str, images: str) -> None:
    torch.set_num_threads(2)
    _LOO["library"] = ExemplarLibrary.load(library_path)
    _LOO["labels"] = {label.image_name: label for label in load_labels(labels_dir, [images])}


def _loo_one(name: str) -> dict:
    """Parse one labelled screenshot without its own exemplars (grid found
    automatically, town hall level read from the picture) and score it. The
    steps are `pipeline.parse_image`'s, the second try of a parse that does
    not fit on other readings of the grid included."""
    label, library = _LOO["labels"][name], _LOO["library"].without(name)
    start = time.time()
    image = label.load_image()
    grid = detect_grid(image)
    corners, settled = settle_grid(library, image, grid.corners)
    dec = _rescue(library, image, corners, None, parse_with_rules(library, image, corners))
    if settled:
        dec.notes.append(settled)
    score = score_layout(dec.layout, label.layout)
    truth = {(p.name, p.x, p.y): p.level for p in label.layout}
    levels = []                      # (name, true level, level the sprite alone says, its margin over the next)
    for p in label.layout:
        seen = level_scores(dec.maps, p.name, p.x, p.y, library.sizes.get(p.name, 1))
        if len(seen) >= 2 and p.level in seen:
            ranked = sorted(seen, key=seen.get, reverse=True)
            levels.append((p.name, p.level, ranked[0], seen[ranked[0]] - seen[ranked[1]]))
    flagged = [(n, x, y) for (n, x, y) in dec.level_flags if (n, x, y) in truth]
    placed = {(p.name, p.x, p.y): p.level for p in dec.layout}
    return {
        "name": name, "th": dec.rules.th, "th_true": next((p.level for p in label.layout if p.name == "town_hall"), None),
        "grid_error": corner_error_tiles(dec.corners, label.corners), "score": score,
        "problems": check_layout(dec.layout), "shortfalls": dec.shortfalls,
        "assumed": len(dec.assumed), "assumed_right": sum(("wall", p.x, p.y) in truth for p in dec.assumed),
        "levels": levels, "flagged": len(flagged), "flagged_right": sum(placed[k] == truth[k] for k in flagged),
        "notes": dec.notes, "seconds": time.time() - start,
        "layout": [[p.name, p.x, p.y, p.level] for p in dec.layout],      # the parse itself, for a look at its levels
        "left_out": [[n, x, y, why] for (n, x, y), why in sorted(dec.left_out.items())],   # what the evidence check took out
    }


def _by_town_hall(results: list[dict]) -> None:
    """The totals again, split by the labelled town hall level."""
    groups: dict = {}
    for r in results:
        groups.setdefault(r["th_true"], []).append(r)
    print("by town hall (labelled level):")
    print(f"  {'TH':>3s} {'pics':>4s} | tile+type P / R  | walls P / R    | others P / R   | +level P / R   "
          f"| perfect | TH read | valid")
    for th in sorted(groups, key=lambda t: (t is None, t)):
        rows = groups[th]
        s = LayoutScore()
        for r in rows:
            s = s + r["score"]
        print(f"  {str(th):>3s} {len(rows):4d} | {s.building.precision:6.1%} {s.building.recall:6.1%}  | "
              f"{s.walls.precision:6.1%} {s.walls.recall:6.1%} | {s.others.precision:6.1%} {s.others.recall:6.1%} | "
              f"{s.exact.precision:6.1%} {s.exact.recall:6.1%} | {s.perfect:3d}/{len(rows):<3d} | "
              f"{sum(r['th'] == r['th_true'] for r in rows):3d}/{len(rows):<3d} | "
              f"{sum(not r['problems'] for r in rows):3d}/{len(rows):<3d}")


def _pr_json(pr) -> list[int]:
    return [pr.hits, pr.predicted, pr.actual]


def _result_json(r: dict) -> dict:
    s = r["score"]
    out = {k: v for k, v in r.items() if k not in ("score", "shortfalls")}
    out["shortfalls"] = {k: list(v) for k, v in r["shortfalls"].items()}
    out["score"] = {k: _pr_json(getattr(s, k)) for k in ("tile", "building", "exact", "walls", "others")}
    out["score"]["perfect"], out["score"]["perfect_exact"] = s.perfect, s.perfect_exact
    out["score"]["missed"] = [[p.name, p.x, p.y, p.level] for p in s.missed]
    out["score"]["extra"] = [[p.name, p.x, p.y, p.level] for p in s.extra]
    return out


def _result_from_json(d: dict) -> dict:
    from clashrl.vision.metrics import PR
    sc = d["score"]
    score = LayoutScore(*(PR(*sc[k]) for k in ("tile", "building", "exact", "walls", "others")),
                        layouts=1, perfect=sc["perfect"], perfect_exact=sc["perfect_exact"],
                        missed=[Placement(n, x, y, lv) for n, x, y, lv in sc["missed"]],
                        extra=[Placement(n, x, y, lv) for n, x, y, lv in sc["extra"]])
    return {**d, "score": score, "shortfalls": {k: tuple(v) for k, v in d["shortfalls"].items()},
            "levels": [tuple(x) for x in d["levels"]]}


def leave_one_out(labels, library: ExemplarLibrary, labels_dir: str, images: str, jobs: int = 3,
                  verbose: bool = False, json_out: str | None = None, merge: list[str] = ()) -> LayoutScore:
    """Leave-one-out over the labelled screenshots: per picture, overall and
    by town hall. `json_out` keeps the per-picture results; `merge` adds
    results kept by earlier runs (so a long evaluation can run in chunks)."""
    import concurrent.futures
    import tempfile

    Path("models").mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir="models", suffix=".loo.pt", delete=False) as handle:
        path = handle.name
    try:
        library.save(path)
        names = [label.image_name for label in labels]
        if not names:
            results = []
        elif jobs > 1:
            with concurrent.futures.ProcessPoolExecutor(min(jobs, 5), initializer=_loo_init,
                                                        initargs=(path, labels_dir, images)) as pool:
                results = list(pool.map(_loo_one, names))
        else:
            _loo_init(path, labels_dir, images)
            results = [_loo_one(name) for name in names]
    finally:
        Path(path).unlink(missing_ok=True)
    if json_out:
        Path(json_out).write_text(json.dumps([_result_json(r) for r in results]) + "\n")
    for kept in merge:
        results += [_result_from_json(d) for d in json.loads(Path(kept).read_text())]
    results.sort(key=lambda r: r["name"])

    total = LayoutScore()
    print(f"  {'picture':22s} TH   grid  | tile+type P / R  | walls P / R    | others P / R   | +level P / R   | valid | perfect")
    for r in results:
        s = r["score"]
        total = total + s
        th = f"{r['th']}" + (" " if r["th"] == r["th_true"] else "!")
        print(f"  {r['name']:22s} {th:3s}  {r['grid_error']:.2f}  | {s.building.precision:6.1%} {s.building.recall:6.1%}  | "
              f"{s.walls.precision:6.1%} {s.walls.recall:6.1%} | {s.others.precision:6.1%} {s.others.recall:6.1%} | "
              f"{s.exact.precision:6.1%} {s.exact.recall:6.1%} | {'yes' if not r['problems'] else 'NO ':5s} | "
              f"{'yes' if s.perfect else 'no'}" + (f"  ({r['seconds']:.1f} s)" if "seconds" in r else ""))
        if verbose:
            for note in r["notes"]:
                print("       note:", note)
            for problem in r["problems"]:
                print("       INVALID:", problem)
            for kind, items in (("missed", s.missed), ("extra ", s.extra)):
                if items:
                    print(f"       {kind}: " + " ".join(f"{p.name}{p.level}@{p.x},{p.y}" for p in items if p.name != "wall")
                          + " | walls " + " ".join(f"{p.x},{p.y}" for p in items if p.name == "wall"))
    n = len(results)
    _by_town_hall(results)
    print(f"town hall level read right: {sum(r['th'] == r['th_true'] for r in results)}/{n}")
    print(f"parsed layouts that pass validate_layout: {sum(not r['problems'] for r in results)}/{n}")
    assumed, right = sum(r["assumed"] for r in results), sum(r["assumed_right"] for r in results)
    print(f"walls assumed behind taller sprites: {assumed}, of which really walls: {right}")
    flagged, fright = sum(r["flagged"] for r in results), sum(r["flagged_right"] for r in results)
    print(f"levels assumed (town hall maximum) rather than read: {flagged} pieces on a labelled site, "
          f"{fright} of them right")
    by_name: dict[str, list] = {}
    for r in results:
        for name, true, read, margin in r["levels"]:
            by_name.setdefault(name, []).append((true == read, margin))
    print("levels by the sprite alone (no town hall prior; only where the library knows 2+ levels):")
    for name, rows in sorted(by_name.items()):
        ok = sum(hit for hit, _ in rows)
        clear = [hit for hit, m in rows if m >= LEVEL_MARGIN]
        print(f"  {name:18s} {ok:4d}/{len(rows):4d} right ({ok / len(rows):4.0%}) | clear readings "
              f"(margin >= {LEVEL_MARGIN}): {len(clear):4d}, right {sum(clear):4d}")
    return total


def _compact(batch: list[dict]) -> list[dict]:
    return [to_uint8(e) for e in batch]


def render_all(dataset, workers: int, what: str) -> list[dict]:
    """Every example of a dataset, as compact tensors kept in memory."""
    t = time.time()
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=workers,
                                         collate_fn=_compact)
    out = [e for batch in loader for e in batch]
    print(f"{what}: {len(out)} examples in {time.time() - t:.0f} s")
    return out


def evaluate(model: Detector, examples: list[dict], device: str, batch: int = 16) -> LayoutScore:
    total = LayoutScore()
    for i in range(0, len(examples), batch):
        chunk = from_uint8(collate(examples[i:i + batch]))
        for (layout, _), cls, level in zip(model.predict(chunk["image"].to(device)), chunk["cls"], chunk["level"]):
            total = total + score_layout(layout, decode_targets(cls, level, model.catalog), model.catalog)
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", help="directory of label JSON files")
    ap.add_argument("--images", default="data/screenshots", help="where the labelled screenshots are")
    ap.add_argument("--exemplars", help="write an exemplar library here")
    ap.add_argument("--leave-one-out", action="store_true", help="score the exemplar matcher on the labels")
    ap.add_argument("--jobs", type=int, default=3, help="processes for --leave-one-out (at most 5)")
    ap.add_argument("--verbose", action="store_true", help="--leave-one-out: list notes, misses and extras per picture")
    ap.add_argument("--only", help="--leave-one-out: parse only the labelled pictures whose name contains one of "
                    "these comma-separated strings (the library still holds every label)")
    ap.add_argument("--library", help="use this exemplar library (built from the same labels) instead of building one")
    ap.add_argument("--json", help="--leave-one-out: keep the per-picture results in this file")
    ap.add_argument("--merge", nargs="*", default=[], help="--leave-one-out: add results kept by earlier --json runs")
    ap.add_argument("--synthetic", type=int, default=0, help="number of synthetic training pictures")
    ap.add_argument("--out", help="write the trained detector here")
    ap.add_argument("--holdout", type=int, default=200, help="synthetic pictures held out for the final score")
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--px-per-tile", type=int, default=8)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--label-repeat", type=int, default=20, help="augmented copies of each labelled screenshot")
    ap.add_argument("--workers", type=int, default=5, help="processes rendering pictures (at most 5)")
    ap.add_argument("--max-minutes", type=float, default=3.0, help="stop training after this long")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    workers = max(0, min(args.workers, 5))
    torch.manual_seed(args.seed)

    labels = load_labels(args.labels, [args.images]) if args.labels else []
    if args.labels:
        print(f"{len(labels)} labelled screenshots with their pictures in {args.labels}")

    if args.exemplars or args.leave_one_out:
        if not labels:
            ap.error("--exemplars / --leave-one-out need --labels with screenshots on disk")
        t = time.time()
        library = ExemplarLibrary.load(args.library) if args.library else ExemplarLibrary.from_labels(labels)
        print(f"exemplar library: {len(library)} crops ({time.time() - t:.0f} s): {library.describe()}")
        if args.leave_one_out:
            print("leave-one-out (each picture parsed without its own exemplars; grid found automatically, "
                  "town hall level read from the picture; '!' = level read wrong):")
            chosen = labels
            if args.only is not None:
                keys = [k for k in args.only.split(",") if k]
                chosen = [lb for lb in labels if any(k in lb.image_name for k in keys)]
            print(leave_one_out(chosen, library, args.labels, args.images, args.jobs, args.verbose,
                                args.json, args.merge).summary())
        checkpoints = Path(args.labels) / "grid_checkpoints.json"
        if args.leave_one_out and checkpoints.is_file():
            rows = grid_checkpoint_errors(checkpoints, [args.images])
            if rows:
                print(f"grid detector against {len(rows)} hand-measured points in "
                      f"{len({r['image'] for r in rows})} pictures ({checkpoints}):")
                for r in rows:
                    print(f"  {r['image']:22s} {r['what']:38s} error {r['error']:.2f} tiles"
                          + ("" if r["error"] <= r["tolerance"] else f"   OVER {r['tolerance']}"))
                for kind in ("corner", "border"):
                    errs = [r["error"] for r in rows if r["kind"] == kind]
                    if errs:
                        print(f"  {kind} points: mean {sum(errs) / len(errs):.2f}, worst {max(errs):.2f} tiles")
        if args.exemplars:
            library.save(args.exemplars)
            print(f"exemplar library written to {args.exemplars} (contains game art: do not commit)")

    if not args.out:
        if not (args.exemplars or args.leave_one_out):
            ap.error("nothing to do: give --exemplars, --leave-one-out and/or --out")
        return 0
    if args.synthetic <= 0 and not labels:
        ap.error("--out needs training data: --synthetic N and/or --labels")

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    catalog = building_catalog()
    config = DetectorConfig(px_per_tile=args.px_per_tile, width=args.width)
    spec: InputSpec = config.spec
    examples: list[dict] = []
    if args.synthetic > 0:
        examples += render_all(SynthExamples(args.synthetic, args.seed, catalog, spec), workers, "synthetic training set")
    if labels:
        examples += render_all(LabelExamples(labels, catalog, spec, repeat=args.label_repeat, seed=args.seed),
                               workers, "labelled screenshots (augmented)")
    held = render_all(SynthExamples(args.holdout, args.seed + 7919, catalog, spec), workers, "held-out synthetic set") \
        if args.holdout > 0 else []

    def batches():
        order = torch.randperm(len(examples))
        for i in range(0, len(order) - args.batch + 1, args.batch):
            yield from_uint8(collate([examples[j] for j in order[i:i + args.batch]]))

    class Epochs:                      # a fresh shuffle every time it is iterated
        def __iter__(self):
            return batches()

    steps = max(int(args.epochs * len(examples) / args.batch), 1)
    model = Detector(catalog, config)
    print(f"training on {device}: {steps} steps of {args.batch}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M weights")
    t = time.time()
    losses = train(model, Epochs(), steps, lr=args.lr, device=device, log_every=max(steps // 12, 1),
                   max_seconds=args.max_minutes * 60)
    print(f"trained {len(losses)} steps in {time.time() - t:.0f} s")
    if held:
        score = evaluate(model, held, device)
        print(f"held-out SYNTHETIC pictures ({len(held)}; not the real game's look):")
        print(score.summary())
    model.cpu().save(args.out, steps=len(losses), synthetic=args.synthetic, labels=len(labels))
    print(f"detector written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
