"""Screenshot in, layout out: the steps the command-line tools share.

    parser = load_parser("models/exemplars.pt")      # or a detector checkpoint
    result = parse_image(Image.open("base.jpg"), parser)
    result.layout                                     # list of Placement

    result.th, result.valid, result.problems          # town hall level; does validate_layout accept it
    result.report()                                   # shortfalls, assumed walls and levels, notes
    result.out_of_view                                # tiles the picture does not show (its edge cuts the map)

The map corners are found automatically (`grid.detect_grid`) unless given.
Two kinds of parser share the interface `parse(image, corners) -> (layout,
scores)`: the exemplar matcher (`exemplar.ExemplarLibrary`) and the learned
detector (`model.Detector`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..world import MAP_SIZE, Placement
from .exemplar import ExemplarLibrary
from .geometry import MapGeometry, shift_corners, tiles_in_view
from .grid import GridEstimate, detect_grid, lattice_support
from .labels import load_labels
from .rules import (GRID_DOUBT, GRID_SUPPORT, RESCUE_BETTER, RESCUE_MORE, RESCUE_SHARE, TownHallGuess, check_layout,
                    parse_with_rules, rescue_grid, settle_grid, simulated)

DEFAULT_LABELS = "data/labels"
DEFAULT_EXEMPLARS = "models/exemplars.pt"


@dataclass
class ParseResult:
    layout: list[Placement]
    scores: list[float]
    corners: np.ndarray              # the grid the layout is given in (refined by the matcher when it could)
    grid: GridEstimate | None        # what the grid detector found; None when the corners were given
    th: int | None = None            # town hall level the layout was decoded for
    notes: list[str] = field(default_factory=list)                 # how unusual placements were decided
    shortfalls: dict[str, tuple[int, int]] = field(default_factory=dict)   # name -> (found, a complete base has)
    assumed: list[Placement] = field(default_factory=list)         # walls placed unseen, behind a taller sprite
    level_flags: dict[tuple[str, int, int], str] = field(default_factory=dict)   # (name, x, y) -> why the level is assumed
    problems: list[str] = field(default_factory=list)              # what `validate_layout` objects to ([] = loads as is)
    th_guess: TownHallGuess | None = None  # set when the town hall was looked for and not recognised (`th` is then this guess)
    well_matched: tuple[int, int] | None = None   # buildings seen well, of those a complete base has (`Decoded.well_matched`)
    grid_support: float | None = None   # `grid.lattice_support` of the parse's grid; looked at only for a base that
                                        # looks above the library and matches few buildings well
    in_view: np.ndarray | None = None   # (44, 44) share of each tile's ground inside the picture (`geometry.tiles_in_view`)

    @property
    def town_hall_recognised(self) -> bool:
        return self.th_guess is None

    @property
    def above_library(self) -> int | None:
        """Set (to the level the counts fit best) when the picture looks higher
        than every town hall level the parser has sprites of: its layout is
        then read with look-alikes of lower levels and should not be trusted
        (scripts/attack.py stops on it). Not set when the parse is `in_doubt`:
        counts read off a wrong grid say nothing about the level (on the three
        Town Hall 13 pictures whose grid was read wrong in round 9 they all
        looked like TH14 or above)."""
        if self.th_guess is None or self.in_doubt:
            return None
        return self.th_guess.above

    @property
    def in_doubt(self) -> bool:
        """So few of the town hall's buildings match well that the layout is
        no reading of the picture: normally a wrong grid, which can look sure
        of itself (four plain edges) and still fill the map with weak matches.

        A base above the library also matches few of its buildings well (the
        library has no sprites of their new levels): 2-10 of 87 on the
        Town Hall 14 pictures, as few as on a wrong grid (2-8 of 87 on three
        Town Hall 13 pictures, whose counts then looked like TH14 or above).
        So for a base that looks above the library the grid must stand on
        evidence the sprites do not give: the picture's strong edges must
        fold at its size (`grid_support` of `GRID_SUPPORT` or more; 0.86-1.0
        on Town Hall 14 grids that look right on the overlay, 0.07-0.30 on
        the wrong grids)."""
        if self.well_matched is None:
            return False
        good, want = self.well_matched
        if good >= GRID_DOUBT * want:
            return False
        looks_above = self.th_guess is not None and self.th_guess.above is not None
        return not (looks_above and self.grid_support is not None and self.grid_support >= GRID_SUPPORT)

    @property
    def out_of_view(self) -> list[tuple[int, int]]:
        """Tiles with less than half of their ground inside the picture:
        nothing standing there could be seen (usually the map's top and
        bottom corners, which a wide screenshot cuts off)."""
        if self.in_view is None:
            return []
        return [(int(x), int(y)) for x, y in zip(*np.nonzero(self.in_view < 0.5))]

    @property
    def partly_in_view(self) -> list[tuple[int, int]]:
        """Tiles the picture's edge cuts, with half or more of their ground still in it."""
        if self.in_view is None:
            return []
        return [(int(x), int(y)) for x, y in zip(*np.nonzero((self.in_view >= 0.5) & (self.in_view < 1.0)))]

    def _cut_off(self) -> str:
        """Where the tiles outside the picture are, in words."""
        geometry, parts = MapGeometry(self.corners), []
        tiles = np.array(self.out_of_view, dtype=np.float64)
        ys = geometry.tile_to_pixel(tiles + 0.5)[:, 1]
        middle = geometry.tile_to_pixel(np.array([[MAP_SIZE / 2, MAP_SIZE / 2]]))[0, 1]
        for name, corner, part in (("top", (0, 0), tiles[ys < middle]), ("bottom", (MAP_SIZE - 1, MAP_SIZE - 1), tiles[ys >= middle])):
            if len(part):
                reach = int(np.abs(part - corner).sum(axis=1).max())
                parts.append(f"{len(part)} around the map's {name} corner {corner} (up to {reach} tiles from it)")
        return ", ".join(parts)

    @property
    def library_top(self) -> int | None:
        return None if self.th_guess is None else self.th_guess.library_top

    @property
    def valid(self) -> bool:
        return not self.problems

    @property
    def simulated_layout(self) -> list[Placement]:
        """The layout without the types the simulator does not model yet."""
        return simulated(self.layout)

    @property
    def unsimulated(self) -> list[Placement]:
        known = {p.name for p in self.simulated_layout}
        return [p for p in self.layout if p.name not in known]

    def warnings(self) -> list[str]:
        out = []
        if self.in_doubt:
            good, want = self.well_matched
            if self.th_guess is None:
                out.append(f"THE PARSE DOES NOT FIT THE PICTURE: only {good} of the {want} buildings a complete "
                           f"TH{self.th} base shows match well. The grid was probably read wrong (or the picture is "
                           f"not of a base, or mostly out of view), so do not trust the layout: check the overlay, "
                           f"and pass --corners.")
            else:
                out.append(f"THE PARSE DOES NOT FIT THE PICTURE, AND THE TOWN HALL LEVEL IS UNKNOWN: no town hall "
                           f"the parser knows was found, and only {good} of the {want} buildings a complete "
                           f"TH{self.th} base (the level the counts point to) shows match well. The grid was "
                           f"probably read wrong (or the picture is not of a base, or mostly out of view); counts "
                           f"read off it say nothing about the level, whatever they look like. Do not trust the "
                           f"layout or the level: check the overlay, and pass --corners (and --th if you know it).")
        if self.above_library is not None:
            out.append(f"TOWN HALL ABOVE WHAT THE PARSER KNOWS: no town hall the parser knows is in view and "
                       f"the rest of the base fits TH{self.library_top}, the highest level it has sprites of, or "
                       f"higher, so the base may be TH{self.above_library} or above. Buildings of higher levels "
                       f"are read as lower levels' look-alikes or missed, so the layout is not a reading of "
                       f"this base; label a picture of its level first, or give --th if you know it is "
                       f"TH{self.library_top} or below.")
        if self.th_guess is not None and not self.in_doubt:
            g = self.th_guess
            out.append("TOWN HALL NOT RECOGNISED: no town hall sprite in the picture matches one the parser knows "
                       "(a level it has no labelled picture of, or the town hall is out of view). "
                       + (f"Best guess from the rest of the base: {g.text()}. Counts and levels below are judged "
                          f"against TH{g.level}." if g.level is not None else g.text() + ".")
                       + " If you know the level, run again with --th N"
                       + (f" (e.g. --th {g.level})" if g.level is not None else "")
                       + "; the layout has no town hall, so add it by hand before simulating.")
        if self.grid is not None and not self.grid.confident:
            out.append("grid detection is not confident (weak grid pattern or no field edge in view): "
                       "check the overlay, or pass --corners")
        if not self.layout:
            out.append("nothing was recognised")
        if self.out_of_view:
            out.append(f"{len(self.out_of_view)} of the map's {MAP_SIZE * MAP_SIZE} tiles are outside the picture: "
                       f"{self._cut_off()}. What stands there was not seen: buildings and walls missing from the "
                       f"counts may be there (--report lists the tiles)")
        for name, (found, want) in sorted(self.shortfalls.items()):
            out.append(f"{name}: {found} found, a complete TH{self.th} base has {want}")
        for problem in self.problems:
            out.append(f"not a valid layout: {problem}")
        return out

    def report(self) -> dict:
        """Everything about the parse that is not the layout itself, as JSON."""
        return {
            "town_hall": self.th,
            "town_hall_recognised": self.town_hall_recognised,
            "town_hall_level_unknown": self.th_guess is not None and self.in_doubt,   # not recognised, and the parse does not fit
            "town_hall_guess": None if self.th_guess is None else self.th_guess.to_dict(),
            "above_library": self.above_library,
            "in_doubt": self.in_doubt,
            "grid_support": None if self.grid_support is None else round(float(self.grid_support), 2),
            "well_matched": None if self.well_matched is None else
                            {"found": self.well_matched[0], "expected": self.well_matched[1]},
            "valid": self.valid,
            "problems": list(self.problems),
            "not_simulated": layout_to_json(self.unsimulated),
            "shortfalls": {name: {"found": f, "expected": w} for name, (f, w) in sorted(self.shortfalls.items())},
            "out_of_view": {"tiles": [list(t) for t in self.out_of_view],          # less than half the tile is in the picture
                            "partly": [list(t) for t in self.partly_in_view]},     # cut by its edge, half or more in it
            "assumed_unseen": layout_to_json(self.assumed),
            "levels_assumed": [{"name": n, "x": x, "y": y, "why": why}
                               for (n, x, y), why in sorted(self.level_flags.items())],
            "notes": list(self.notes),
            "corners": [[round(float(v), 2) for v in c] for c in np.asarray(self.corners)],
        }


def load_parser(path: str | Path):
    """An exemplar library or a detector checkpoint, whichever the file is."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("kind") == "exemplars":
        return ExemplarLibrary.load(path)
    from .model import Detector
    return Detector.load(path)


def default_parser(labels_dir: str | Path = DEFAULT_LABELS, image_dirs=()):
    """The saved exemplar library if there is one, else one built on the spot
    from the seed labels (needs their screenshots on disk)."""
    if Path(DEFAULT_EXEMPLARS).is_file():
        return ExemplarLibrary.load(DEFAULT_EXEMPLARS)
    labels = load_labels(labels_dir, image_dirs)
    if not labels:
        raise FileNotFoundError(
            f"no parser: {DEFAULT_EXEMPLARS} does not exist and no labelled screenshots were found "
            f"(labels in {labels_dir}, pictures in data/screenshots). Build one with scripts/train_parser.py.")
    return ExemplarLibrary.from_labels(labels)


def refine_corners(corners, shift: tuple[int, int], frame) -> np.ndarray:
    """Map corners moved by the offset the matcher found (frame pixels)."""
    return shift_corners(corners, shift, frame)


def parse_image(image: Image.Image, parser, corners=None, th: int | None = None) -> ParseResult:
    """Screenshot -> layout. With the exemplar matcher the game's rules are
    applied (`rules.parse_with_rules`): the town hall level is read from the
    picture unless `th` is given, counts and levels stay within its limits,
    and the result says whether `clashrl.layouts.validate_layout` accepts it."""
    image = image.convert("RGB")
    grid = None
    if corners is None:
        grid = detect_grid(image)
        corners = grid.corners
    corners = np.asarray(corners, dtype=np.float64)
    if isinstance(parser, ExemplarLibrary):
        settled = None
        if grid is not None:                      # a grid that was given is not second-guessed
            corners, settled = settle_grid(parser, image, corners)
        # a grid the grid stage was not sure of has its whole tiles checked against fewer buildings beyond the
        # field (`rules.move_onto_field`)
        dec = parse_with_rules(parser, image, corners, th=th, corners_given=grid is None,
                               sure=grid is None or grid.confident)
        if grid is not None:
            dec = _rescue(parser, image, corners, th, dec)
        if tuple(dec.shift) != (0, 0):
            dec.notes.append(f"grid moved by {dec.shift[0]:+d}, {dec.shift[1]:+d} px of the {parser.frame.tile_w} x "
                             f"{parser.frame.tile_h} px tile frame to where the sprites match best")
        if settled:
            dec.notes.append(settled)
        result = ParseResult(dec.layout, dec.scores, dec.corners, grid,
                             th=dec.rules.th, notes=dec.notes, shortfalls=dec.shortfalls, assumed=dec.assumed,
                             level_flags=dec.level_flags, problems=check_layout(dec.layout),
                             th_guess=dec.th_guess, well_matched=dec.well_matched(),
                             in_view=tiles_in_view(dec.corners, *image.size))
        if dec.th_guess is not None and dec.th_guess.above is not None:
            result.grid_support = lattice_support(image, dec.corners)
        return result
    layout, scores = parser.parse(image, corners)
    return ParseResult(layout, scores, corners, grid, problems=check_layout(layout),
                       in_view=tiles_in_view(corners, *image.size))


def _rescue(parser: ExemplarLibrary, image: Image.Image, corners, th: int | None, dec):
    """A parse on a detected grid that does not fit (fewer well-matched
    buildings than `RESCUE_SHARE` of those the town hall has) is tried
    again on the other readings of the grid the buildings stand clearly
    better on (`rules.rescue_grid`); the one with the most well-matched
    buildings is kept when it has `RESCUE_BETTER` times as many and
    `RESCUE_MORE` more. However sure the detection was of the field's
    edges: they can be a ring of walls or a lava border."""
    good, want = dec.well_matched()
    if not want or good >= RESCUE_SHARE * want:
        return dec
    best, best_good = dec, good
    for answer, c, how in rescue_grid(parser, image, corners):
        alt = parse_with_rules(parser, image, c, th=th, sure=False)
        alt_good = alt.well_matched()[0]
        if alt_good >= RESCUE_BETTER * best_good and alt_good >= best_good + RESCUE_MORE:
            alt.notes.insert(0, f"grid read again from {how}: the parse on the grid found matched {good} of {want} "
                                f"buildings well, this one {alt_good} of {alt.well_matched()[1]} (the buildings stand "
                                f"on it {answer:.1f})")
            best, best_good = alt, alt_good
    return best


def corner_error_tiles(corners, true_corners) -> float:
    """Largest distance, in tiles, between where two sets of map corners put
    the same tile corner (measured at the four map corners and the centre)."""
    a, b = MapGeometry(corners), MapGeometry(true_corners)
    n = MAP_SIZE
    pts = np.array([[0, 0], [n, 0], [n, n], [0, n], [n / 2, n / 2]], dtype=np.float64)
    return float(np.abs(b.pixel_to_tile(a.tile_to_pixel(pts)) - pts).max())


def grid_checkpoint_errors(path: str | Path, image_dirs=()) -> list[dict]:
    """The grid detector against hand-measured points (`data/labels/
    grid_checkpoints.json`: pixel positions, read by eye from the raw
    screenshots, of spots whose tile coordinates are known). One row per
    point: the image, what it is, its kind ("corner" or "border"), the error
    in tiles (largest over the known coordinates) and the tolerance."""
    from .labels import find_image
    spec = json.loads(Path(path).read_text())
    tolerance = spec.get("tolerance_tiles", {})
    rows = []
    for name, points in sorted(spec["images"].items()):
        file = find_image(name, Path(path).parent, image_dirs)
        if file is None:
            continue
        geometry = MapGeometry(detect_grid(Image.open(file).convert("RGB")).corners)
        for point in points:
            found = geometry.pixel_to_tile(np.array([point["pixel"]], dtype=np.float64))[0]
            errors = [abs(float(f) - t) for f, t in zip(found, point["tile"]) if t is not None]
            kind = "corner" if None not in point["tile"] else "border"
            rows.append({"image": name, "what": point["what"], "kind": kind, "error": max(errors),
                         "tolerance": float(tolerance.get(kind, 0.25)), "found": [float(v) for v in found]})
    return rows


def layout_to_json(layout: list[Placement]) -> list[dict]:
    """Layout entries as the simulator's layout files have them (a "mode" key
    only where one was read: X-Bow, inferno tower)."""
    from .labels import placement_to_dict
    return [placement_to_dict(p) for p in layout]


def save_layout(layout: list[Placement], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(layout_to_json(layout), indent=1) + "\n")


def summarize(layout: list[Placement]) -> str:
    counts: dict[tuple[str, int], int] = {}
    for p in layout:
        counts[(p.name, p.level)] = counts.get((p.name, p.level), 0) + 1
    lines = [f"{len(layout)} buildings"]
    for (name, level), n in sorted(counts.items()):
        lines.append(f"  {n:3d} x {name} (level {level})")
    return "\n".join(lines)
