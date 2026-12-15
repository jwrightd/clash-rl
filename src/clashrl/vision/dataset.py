"""Training examples for the learned detector.

An example is a top-down rectified picture of the map plus per-tile targets:

    image  (3, G*k, G*k) float in 0..1, G = pad_lo + 44 + pad_hi tiles, k px per tile
    cls    (44, 44) long   0 = no building starts here, 1 + catalog index at a top-left tile
    level  (44, 44) long   level - 1 at a top-left tile, -1 elsewhere
    occ    (44, 44) float  1 on every tile covered by a footprint

all indexed [row = tile y, column = tile x] to match the picture.

Sources: label files with their screenshots (`LabelExamples`) and the
synthetic renderer (`SynthExamples`). Both go through the same augmentation,
which imitates what differs between screenshots: zoom and resolution (the
source is resampled before rectifying), slightly wrong map corners (corner
jitter), colour and brightness, blur, and JPEG-like block noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageFilter

from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .geometry import MapGeometry, rectify, to_tensor
from .labels import Label

N = MAP_SIZE


@dataclass(frozen=True)
class InputSpec:
    px_per_tile: int = 8
    pad_lo: int = 4          # tiles before tile 0: room for the tops of buildings near the top corner
    pad_hi: int = 1

    @property
    def side(self) -> int:
        return (self.pad_lo + N + self.pad_hi) * self.px_per_tile


@dataclass(frozen=True)
class Augment:
    scale: tuple[float, float] = (0.6, 1.0)   # resample the screenshot to this fraction first
    corner_jitter: float = 0.12               # std of corner noise, in tiles
    brightness: float = 0.15
    contrast: float = 0.15
    colour: float = 0.08                      # per-channel gain
    blur: float = 0.3                         # chance of a blur
    noise: float = 0.02                       # std of pixel noise; block noise is half of it
    jpeg: float = 0.5                         # chance of 8x8 block noise

    @classmethod
    def none(cls) -> "Augment":
        return cls((1.0, 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def encode_targets(layout: list[Placement], catalog: Catalog) -> dict[str, torch.Tensor]:
    cls = torch.zeros(N, N, dtype=torch.long)
    level = torch.full((N, N), -1, dtype=torch.long)
    occ = torch.zeros(N, N)
    for p in layout:
        if p.name not in catalog:
            continue                       # something this catalog cannot name
        i = catalog.index(p.name)
        s = catalog.sizes[i]
        if not (0 <= p.x and 0 <= p.y and p.x + s <= N and p.y + s <= N):
            continue
        cls[p.y, p.x] = 1 + i
        level[p.y, p.x] = min(max(int(p.level), 1), catalog.max_levels[i]) - 1
        occ[p.y:p.y + s, p.x:p.x + s] = 1.0
    return {"cls": cls, "level": level, "occ": occ}


def decode_targets(cls: torch.Tensor, level: torch.Tensor, catalog: Catalog) -> list[Placement]:
    """The inverse of `encode_targets`: target grids back to a layout."""
    out = []
    for y, x in torch.nonzero(cls > 0).tolist():
        out.append(Placement(catalog.names[int(cls[y, x]) - 1], x, y, int(level[y, x]) + 1))
    return out


def make_input(image, corners, spec: InputSpec = InputSpec()) -> torch.Tensor:
    """Screenshot + map corners -> the detector's input picture."""
    return rectify(image, MapGeometry(corners), spec.px_per_tile, spec.pad_lo, spec.pad_hi)


def augment_source(image: Image.Image, corners: np.ndarray, rng: np.random.Generator,
                   aug: Augment) -> tuple[Image.Image, np.ndarray]:
    """Geometric part of the augmentation, on the screenshot itself."""
    corners = np.asarray(corners, dtype=np.float64).copy()
    f = float(rng.uniform(*aug.scale))
    if f < 0.999:
        w, h = image.size
        image = image.resize((max(int(w * f), 8), max(int(h * f), 8)), Image.BILINEAR)
        corners *= np.array([image.size[0] / w, image.size[1] / h])
    if aug.blur and rng.random() < aug.blur:
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.2))))
    if aug.corner_jitter:
        tile_px = np.linalg.norm(corners[1] - corners[0]) / N
        corners += rng.normal(0.0, aug.corner_jitter * tile_px, size=(4, 2))
    return image, corners


def augment_pixels(x: torch.Tensor, rng: np.random.Generator, aug: Augment) -> torch.Tensor:
    """Photometric part, on the rectified picture."""
    gain = 1.0 + rng.uniform(-aug.contrast, aug.contrast) if aug.contrast else 1.0
    shift = rng.uniform(-aug.brightness, aug.brightness) if aug.brightness else 0.0
    x = (x - 0.5) * gain + 0.5 + shift
    if aug.colour:
        x = x * torch.as_tensor(1.0 + rng.uniform(-aug.colour, aug.colour, size=(3, 1, 1)), dtype=x.dtype)
    if aug.noise:
        g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        x = x + torch.randn(x.shape, generator=g) * aug.noise
        if rng.random() < aug.jpeg:      # blocky errors, as lossy compression leaves
            h, w = x.shape[1:]
            blocks = torch.randn((3, (h + 7) // 8, (w + 7) // 8), generator=g) * (aug.noise / 2)
            x = x + blocks.repeat_interleave(8, dim=1).repeat_interleave(8, dim=2)[:, :h, :w]
    return x.clamp(0.0, 1.0)


def make_example(image: Image.Image, corners, layout: list[Placement], catalog: Catalog,
                 spec: InputSpec = InputSpec(), aug: Augment | None = None,
                 rng: np.random.Generator | None = None) -> dict[str, torch.Tensor]:
    if aug is not None:
        rng = rng or np.random.default_rng()
        image, corners = augment_source(image.convert("RGB"), corners, rng, aug)
    x = make_input(image, corners, spec)
    if aug is not None:
        x = augment_pixels(x, rng, aug)
    return {"image": x, **encode_targets(layout, catalog)}


class SynthExamples(torch.utils.data.Dataset):
    """`n` synthetic screenshots (see `synth`), rendered when asked for.
    Example i of a given seed is always the same picture; augmentation is
    part of it, so a held-out set is reproducible."""

    def __init__(self, n: int, seed: int = 0, catalog: Catalog | None = None, spec: InputSpec = InputSpec(),
                 aug: Augment | None = Augment(), size: tuple[int, int] | None = None):
        self.n, self.seed, self.spec, self.aug, self.size = n, seed, spec, aug, size
        self.catalog = catalog or building_catalog()

    def __len__(self) -> int:
        return self.n

    def source(self, i: int):
        from . import synth
        return synth.make_example([self.seed, i], self.catalog, self.size)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ex = self.source(i)
        rng = np.random.default_rng([self.seed, i, 1])
        return make_example(ex.image, ex.corners, ex.layout, self.catalog, self.spec, self.aug, rng)


class LabelExamples(torch.utils.data.Dataset):
    """Labelled screenshots, each repeated `repeat` times with fresh augmentation."""

    def __init__(self, labels: list[Label], catalog: Catalog | None = None, spec: InputSpec = InputSpec(),
                 aug: Augment | None = Augment(), repeat: int = 1, seed: int = 0):
        self.labels = [l for l in labels if l.image_path is not None]
        self.catalog = catalog or building_catalog()
        self.spec, self.aug, self.repeat, self.seed = spec, aug, repeat, seed
        self._images: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.labels) * self.repeat

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        k = i % len(self.labels)
        if k not in self._images:
            self._images[k] = self.labels[k].load_image()
        label = self.labels[k]
        rng = np.random.default_rng([self.seed, i, 2])
        return make_example(self._images[k], label.corners, label.layout, self.catalog, self.spec, self.aug, rng)


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def to_uint8(example: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Compact form for keeping many examples in memory."""
    return {"image": (example["image"] * 255).round().to(torch.uint8), "cls": example["cls"].to(torch.int16),
            "level": example["level"].to(torch.int8), "occ": example["occ"].to(torch.bool)}


def from_uint8(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"image": batch["image"].float() / 255, "cls": batch["cls"].long(),
            "level": batch["level"].long(), "occ": batch["occ"].float()}
