"""Build the screenshot parsers.

    # exemplar matcher (the one to use on real screenshots): cut exemplars
    # from the labelled screenshots and measure it by leave-one-out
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
import sys
import time

import torch

from clashrl.vision.catalog import building_catalog
from clashrl.vision.dataset import (Augment, InputSpec, LabelExamples, SynthExamples, collate, decode_targets,
                                    from_uint8, to_uint8)
from clashrl.vision.exemplar import ExemplarLibrary
from clashrl.vision.grid import detect_grid
from clashrl.vision.labels import load_labels
from clashrl.vision.metrics import LayoutScore, score_layout
from clashrl.vision.model import Detector, DetectorConfig, train
from clashrl.vision.pipeline import corner_error_tiles


def leave_one_out(labels, library: ExemplarLibrary) -> LayoutScore:
    """Parse every labelled screenshot with the exemplars of all the others,
    finding the grid automatically, and score it against its label."""
    total = LayoutScore()
    for label in labels:
        image = label.load_image()
        grid = detect_grid(image)
        layout, _ = library.without(label.image_name).parse(image, grid.corners)
        s = score_layout(layout, label.layout)
        total = total + s
        print(f"  {label.image_name:24s} grid error {corner_error_tiles(grid.corners, label.corners):.2f} tiles | "
              f"all P {s.building.precision:.2f} R {s.building.recall:.2f} | "
              f"walls P {s.walls.precision:.2f} R {s.walls.recall:.2f} | "
              f"other P {s.others.precision:.2f} R {s.others.recall:.2f} | level acc {s.level_accuracy:.2f}")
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
        library = ExemplarLibrary.from_labels(labels)
        print(f"exemplar library: {len(library)} crops: {library.describe()}")
        if args.leave_one_out:
            print("leave-one-out (each picture parsed without its own exemplars, grid found automatically):")
            print(leave_one_out(labels, library).summary())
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
