"""Reading and writing "screenshot label" files (the format in PLAN.md):

    {"image": "th3_001.png",
     "corners": {"top": [x, y], "right": [x, y], "bottom": [x, y], "left": [x, y]},
     "layout": [{"name": "town_hall", "x": 20, "y": 20, "level": 3}, ...]}

A layout entry may carry a "mode" key where the sprite shows one: the X-Bow
("ground" or "ground_and_air"), the inferno tower ("single" or "multi") and
the multi-gear tower ("long_range" or "fast_attack"), as `Placement.mode` has it. Entries without it (every label before Town Hall
9) mean the simulator's default.

`image` is a bare file name. The picture is looked up next to the label file
first and then in the given image directories, so labels (plain data, kept in
the repository under data/labels/) and screenshots (game art, kept out of it
under data/screenshots/) can live apart. Corner coordinates may lie outside the
picture: layout screenshots are zoomed in and the map's corners are off-screen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..world import Placement
from .geometry import corners_to_array, corners_to_dict

IMAGE_DIRS = ("data/screenshots",)


@dataclass
class Label:
    image_name: str
    corners: np.ndarray            # (4, 2): top, right, bottom, left
    layout: list[Placement]
    path: Path | None = None       # the label file, when read from disk
    image_path: Path | None = None

    def load_image(self) -> Image.Image:
        if self.image_path is None:
            raise FileNotFoundError(f"no image found for label {self.path or self.image_name}")
        return Image.open(self.image_path).convert("RGB")

    def to_dict(self) -> dict:
        return {"image": self.image_name, "corners": corners_to_dict(self.corners),
                "layout": [placement_to_dict(p) for p in self.layout]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n")


def placement_to_dict(p: Placement) -> dict:
    """One layout entry: name, x, y, level, and the mode where one is set."""
    out = {"name": p.name, "x": int(p.x), "y": int(p.y), "level": int(p.level)}
    if getattr(p, "mode", None) is not None:
        out["mode"] = str(p.mode)
    return out


def placement_from_dict(b: dict) -> Placement:
    mode = b.get("mode")
    return Placement(str(b["name"]), int(b["x"]), int(b["y"]), int(b.get("level", 1)),
                     mode=None if mode is None else str(mode))


def find_image(name: str, label_dir: Path | None, image_dirs=()) -> Path | None:
    for d in ([label_dir] if label_dir else []) + [Path(d) for d in image_dirs] + [Path(d) for d in IMAGE_DIRS]:
        if d is not None and (Path(d) / name).is_file():
            return Path(d) / name
    return None


def load_label(path: str | Path, image_dirs=()) -> Label:
    path = Path(path)
    d = json.loads(path.read_text())
    layout = [placement_from_dict(b) for b in d["layout"]]
    name = Path(d["image"]).name
    return Label(name, corners_to_array(d["corners"]), layout, path, find_image(name, path.parent, image_dirs))


def load_labels(label_dir: str | Path, image_dirs=(), require_image: bool = True) -> list[Label]:
    """Every label file (*.json with image/corners/layout keys) in a directory."""
    out = []
    for p in sorted(Path(label_dir).glob("*.json")):
        try:
            label = load_label(p, image_dirs)
        except (KeyError, ValueError, TypeError):
            continue                # some other JSON file
        if label.image_path is None and require_image:
            continue
        out.append(label)
    return out
