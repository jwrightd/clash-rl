"""Turn a screenshot of a base into a layout the simulator can load.

    # everything automatic: find the map grid, recognise the buildings
    uv run python scripts/parse_screenshot.py base.jpg --out layout.json --overlay check.png

    # check the result by eye: check.png shows the grid, every footprint and a
    # name+level tag per building; fix mistakes in the JSON and re-render with
    uv run python scripts/parse_screenshot.py --label base.label.json --overlay check.png

    # measure against a label (the grid is still detected automatically)
    uv run python scripts/parse_screenshot.py base.jpg --label base.label.json

Options:
    --model FILE     parser to use: an exemplar library or a detector checkpoint
                     (default: models/exemplars.pt, else one built on the spot
                     from data/labels + data/screenshots)
    --corners "x,y x,y x,y x,y"   map corners top,right,bottom,left in pixels,
                     instead of automatic grid detection
    --use-label-corners           take the corners from --label instead
    --save-label FILE             write the parse as a label file (image,
                     corners, layout) ready to be corrected and used as a seed
    --th N           town hall level, instead of reading it from the picture
    --report FILE    write what the parser was unsure about as JSON: town hall
                     level, validation problems, missing buildings, walls
                     assumed behind taller sprites, levels that were assumed,
                     and the tiles the picture does not show ("out_of_view":
                     a wide screenshot cuts off the map's top and bottom
                     corners; what stands there is not in the layout)

The layout respects the game's limits for its town hall level (counts and
levels), and the script says whether `clashrl.layouts.validate_layout`
accepts it; the exit code is 0 either way.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from clashrl.vision.exemplar import ExemplarLibrary
from clashrl.vision.geometry import parse_corners
from clashrl.vision.labels import Label, load_label
from clashrl.vision.metrics import score_layout
from clashrl.vision.overlay import draw_overlay
from clashrl.vision.pipeline import (corner_error_tiles, default_parser, load_parser, parse_image,
                                     save_layout, summarize)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="screenshot to parse (omit to only draw --label)")
    ap.add_argument("--model", help="exemplar library or detector checkpoint")
    ap.add_argument("--corners", help='"x,y x,y x,y x,y": top, right, bottom, left map corners in pixels')
    ap.add_argument("--label", help="label JSON: with an image, score the parse; alone, draw it")
    ap.add_argument("--use-label-corners", action="store_true")
    ap.add_argument("--images", default="data/screenshots", help="where labelled screenshots are kept")
    ap.add_argument("--labels", default="data/labels", help="seed labels (used when no --model is given)")
    ap.add_argument("--out", help="write the layout JSON here")
    ap.add_argument("--overlay", help="write the review picture here")
    ap.add_argument("--save-label", help="write image + corners + layout as a label file")
    ap.add_argument("--th", type=int, help="town hall level (default: read from the picture)")
    ap.add_argument("--report", help="write the parser's doubts (JSON) here")
    ap.add_argument("--notes", action="store_true", help="print how every unusual placement was decided")
    args = ap.parse_args(argv)

    label = load_label(args.label, [args.images]) if args.label else None

    if args.image is None:                       # draw an existing label
        if label is None or not args.overlay:
            ap.error("give a screenshot, or --label with --overlay to draw a label")
        picture = draw_overlay(label.load_image(), label.corners, label.layout,
                               title=f"label: {Path(args.label).name}")
        picture.save(args.overlay)
        print(f"{Path(args.label).name}: {len(label.layout)} buildings drawn to {args.overlay}")
        return 0

    image = Image.open(args.image).convert("RGB")
    parser = load_parser(args.model) if args.model else default_parser(args.labels, [args.images])
    name = Path(args.image).name
    if label is not None and isinstance(parser, ExemplarLibrary) and \
            any(name in sources for sources in parser.sources.values()):
        parser = parser.without(name)
        print(f"note: {name} is one of the library's own seed pictures; its exemplars are left out for this run")

    corners = None
    if args.corners:
        corners = parse_corners(args.corners)
    elif args.use_label_corners:
        if label is None:
            ap.error("--use-label-corners needs --label")
        corners = label.corners
    result = parse_image(image, parser, corners, th=args.th)

    if result.grid is not None:
        g = result.grid
        print(f"grid: tile {g.tile_w:.1f} x {g.tile_h:.1f} px, field edges seen {g.info.get('edges_seen')}, "
              f"{'confident' if g.confident else 'NOT confident'}")
    print(summarize(result.layout))
    if result.above_library is not None:
        print(f"town hall: ABOVE WHAT THE PARSER KNOWS (looks like TH{result.above_library}; the parser has "
              f"sprites up to TH{result.library_top})")
    if result.in_doubt:
        good, want = result.well_matched
        print(f"THE PARSE DOES NOT FIT THE PICTURE: {good} of {want} buildings match well (see the warnings)")
    if result.th_guess is not None and result.in_doubt:
        print("town hall: NOT RECOGNISED, level unknown (the parse does not fit the picture)")
    elif result.th_guess is not None:
        g = result.th_guess
        print("town hall: NOT RECOGNISED" + (f"; best guess TH{g.level} (confidence {g.confidence:.2f}, "
                                             f"from the rest of the base; see the warning below)"
                                             if g.level is not None else "; no guess"))
    elif result.th is not None:
        print(f"town hall level: {result.th}" + (" (given)" if args.th else " (read from the picture)"))
    if result.assumed:
        print(f"{len(result.assumed)} wall pieces assumed behind taller sprites: "
              + " ".join(f"{p.x},{p.y}" for p in result.assumed))
    if result.level_flags:
        names = sorted({n for n, _, _ in result.level_flags})
        print(f"levels assumed, not read, for {len(result.level_flags)} pieces ({', '.join(names)}); see --report")
    for w in result.warnings():
        print("warning:", w)
    print("validate_layout: " + ("ok" if result.valid else f"{len(result.problems)} problems"))
    if args.notes:
        for note in result.notes:
            print("note:", note)

    if label is not None:
        print()
        print(f"against {Path(args.label).name}:")
        if result.grid is not None:
            print(f"grid error: {corner_error_tiles(result.corners, label.corners):.2f} tiles at worst")
        score = score_layout(result.layout, label.layout)
        print(score.summary())
        for kind, items in (("missed", score.missed), ("wrong or extra", score.extra)):
            if items:
                print(f"{kind}: " + ", ".join(f"{p.name}{p.level}@{p.x},{p.y}" for p in items[:40])
                      + (" ..." if len(items) > 40 else ""))

    if args.out:
        save_layout(result.simulated_layout, args.out)
        if result.unsimulated:
            print("left out of --out (the simulator has no such building yet): "
                  + ", ".join(sorted({p.name for p in result.unsimulated})))
        print(f"layout written to {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result.report(), indent=1) + "\n")
        print(f"report written to {args.report}")
    if args.save_label:
        Label(name, result.corners, result.layout).save(args.save_label)
        print(f"label written to {args.save_label}")
    if args.overlay:
        draw_overlay(image, result.corners, result.layout, title=name, scores=result.scores).save(args.overlay)
        print(f"overlay written to {args.overlay}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
