"""Screenshot in, layout out: the steps the command-line tools share.

    parser = load_parser("models/exemplars.pt")      # or a detector checkpoint
    result = parse_image(Image.open("base.jpg"), parser)
    result.layout                                     # list of Placement

The map corners are found automatically (`grid.detect_grid`) unless given.
Two kinds of parser share the interface `parse(image, corners) -> (layout,
scores)`: the exemplar matcher (`exemplar.ExemplarLibrary`) and the learned
detector (`model.Detector`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..world import MAP_SIZE, Placement
from .exemplar import ExemplarLibrary
from .geometry import MapGeometry
from .grid import GridEstimate, detect_grid
from .labels import load_labels

DEFAULT_LABELS = "data/labels"
DEFAULT_EXEMPLARS = "models/exemplars.pt"


@dataclass
class ParseResult:
    layout: list[Placement]
    scores: list[float]
    corners: np.ndarray
    grid: GridEstimate | None        # None when the corners were given

    def warnings(self) -> list[str]:
        out = []
        if self.grid is not None and not self.grid.confident:
            out.append("grid detection is not confident (weak grid pattern or no field edge in view): "
                       "check the overlay, or pass --corners")
        if not self.layout:
            out.append("nothing was recognised")
        return out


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


def parse_image(image: Image.Image, parser, corners=None) -> ParseResult:
    image = image.convert("RGB")
    grid = None
    if corners is None:
        grid = detect_grid(image)
        corners = grid.corners
    corners = np.asarray(corners, dtype=np.float64)
    layout, scores = parser.parse(image, corners)
    return ParseResult(layout, scores, corners, grid)


def corner_error_tiles(corners, true_corners) -> float:
    """Largest distance, in tiles, between where two sets of map corners put
    the same tile corner (measured at the four map corners and the centre)."""
    a, b = MapGeometry(corners), MapGeometry(true_corners)
    n = MAP_SIZE
    pts = np.array([[0, 0], [n, 0], [n, n], [0, n], [n / 2, n / 2]], dtype=np.float64)
    return float(np.abs(b.pixel_to_tile(a.tile_to_pixel(pts)) - pts).max())


def layout_to_json(layout: list[Placement]) -> list[dict]:
    return [{"name": p.name, "x": int(p.x), "y": int(p.y), "level": int(p.level)} for p in layout]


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
