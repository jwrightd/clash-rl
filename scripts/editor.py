"""Build the browser base editor and open it.

    uv run python scripts/editor.py                          # empty editor (or your autosave)
    uv run python scripts/editor.py --layout bases/th3.json  # start from a layout file
    uv run python scripts/editor.py --out renders/editor.html --no-open

Writes one self-contained HTML file (works offline, straight from disk). In it
you place buildings and traps on the 44x44 map, or load a screenshot, mark the
four map corners and trace the base over it. The town hall selector sets how
many of each building are allowed and how far they can be upgraded; the checks
are the ones clashrl.layouts.validate_layout makes. Select an air sweeper to
set where it points ("facing"), a clan castle or hero hall to set who defends
it ("troops"), an X-Bow, an inferno tower, a spell tower or a skeleton trap
to set its mode ("mode"; a spell tower's spell comes with its level: rage
from 1, poison from 2, invisibility from 3), a town hall 18 or a guardian
shrine to pick its guardian and a town hall 19 the troops it holds (also
"mode"); these keys are kept when a layout that has them is opened. It
exports layout JSON for the simulator and screenshot labels for the base
parser (formats: see PLAN.md).
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from clashrl.web import build_editor, building_catalog, caps_by_town_hall


def read_layout(path: str | Path) -> list[dict]:
    """A layout file: a list of buildings, or a screenshot label holding one."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("layout")
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a JSON list of buildings (or a label with a \"layout\" list)")
    for i, d in enumerate(data):
        if not isinstance(d, dict) or not {"name", "x", "y"} <= d.keys():
            raise SystemExit(f"{path}: entry {i} needs \"name\", \"x\" and \"y\"")
        # The optional keys: an air sweeper's facing, a clan castle's or hero hall's troops.
        facing, troops = d.get("facing"), d.get("troops")
        if facing is not None and (isinstance(facing, bool) or not isinstance(facing, (int, float)) or facing != int(facing)):
            raise SystemExit(f"{path}: entry {i} ({d['name']}): \"facing\" must be a whole number 0..7")
        if troops is not None and not isinstance(troops, list):
            raise SystemExit(f"{path}: entry {i} ({d['name']}): \"troops\" must be a list")
    return data


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", help="layout JSON (or screenshot label) to start from")
    p.add_argument("--out", default="renders/editor.html")
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args(argv)

    layout = read_layout(args.layout) if args.layout else None
    out = build_editor(args.out, layout, Path(args.layout).name if args.layout else None)
    caps = caps_by_town_hall()
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB): {len(building_catalog())} buildings in the catalog, "
          + (f"caps for TH {', '.join(caps)}" if caps else "no per-town-hall caps available")
          + (f", {len(layout)} buildings from {args.layout}" if layout is not None else ""))
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return out


if __name__ == "__main__":
    main()
