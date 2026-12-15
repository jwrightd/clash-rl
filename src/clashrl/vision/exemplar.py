"""Parse a screenshot by matching sprite crops cut from a few labelled ones.

The game draws every building type and level with one fixed sprite, at a
fixed place relative to its footprint. So one labelled example of a building
is, in principle, enough to find every other copy of it:

1. Warp each screenshot into a canonical isometric frame (`IsoFrame`): same
   tile size and same map position for every picture, buildings upright. The
   detected or labelled map corners give the scale, so sprites from pictures
   taken at different zooms line up pixel for pixel.
2. Exemplars. For every labelled building cut the crop that its sprite can
   occupy: the footprint diamond plus headroom above it (buildings are drawn
   above their tiles). Crops of the same (name, level) are averaged. One-tile
   pieces (walls, small traps) are kept per neighbour pattern, because a wall
   piece is drawn differently depending on which neighbours it joins.
3. Matching. A new screenshot is compared only at grid-snapped positions: for
   each footprint size, the crop at every anchor tile against every exemplar
   of that size. The score is a weighted zero-mean normalised correlation
   (insensitive to brightness and contrast, so sceneries, the watermark and
   the vignette matter little) times a colour agreement term (a gold wall is
   not a grey wall). The weights favour the sprite over the ground around
   it: an exemplar pixel counts in proportion to how far its colour is from
   the picture's ground colour, so a bomb on grass is matched on the bomb.
4. Decoding. Largest footprints first; within a size the best scores first; a
   building is accepted when its score passes the size's threshold and its
   tiles are still free. Buildings never overlap.

Limits: a building that never appears in a seed label cannot be found (it is
simply missing from the result, and its tiles may be claimed by look-alikes);
sprites hidden behind taller neighbours score lower; animated or state-
dependent art (a full versus an empty storage) needs an exemplar per state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .geometry import IsoFrame, MapGeometry, to_iso_frame, to_tensor

N = MAP_SIZE
NEIGHBOURS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class ExemplarKey:
    name: str
    level: int
    variant: int = 0      # for one-tile pieces: bitmask of same-name neighbours


def headroom_tiles(size: int) -> float:
    """Tile-heights of space kept above a footprint's top corner."""
    return 1.0 if size == 1 else 1.5


def crop_mask(size: int, frame: IsoFrame) -> np.ndarray:
    """Boolean (h, w) mask of the pixels a sprite on a size x size footprint
    can cover: the footprint diamond swept upward by the headroom."""
    w = size * frame.tile_w
    head = int(round(headroom_tiles(size) * frame.tile_h))
    h = size * frame.tile_h + head
    cx, cy = w / 2, head + size * frame.tile_h / 2
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    d = np.maximum(0, np.maximum((cy - head) - ys, ys - cy))
    return np.abs(xs - cx) / (w / 2) + d / (size * frame.tile_h / 2) <= 1.0


def _anchor_origin(frame: IsoFrame, size: int, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-left frame pixel of the crop for anchors (xs, ys)."""
    top = frame.project(np.stack([xs, ys], axis=1).astype(np.float64))
    left = np.round(top[:, 0] - size * frame.tile_w / 2).astype(np.int64)
    upper = np.round(top[:, 1] - headroom_tiles(size) * frame.tile_h).astype(np.int64)
    return left, upper


def extract(frame_img: torch.Tensor, frame: IsoFrame, size: int, xs, ys, shift=(0, 0)) -> torch.Tensor:
    """Masked crops for anchors (xs, ys) of one footprint size: (n, 3*d)
    floats. `shift` moves every crop by (dx, dy) frame pixels."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    mask = crop_mask(size, frame)
    mi, mj = np.nonzero(mask)
    left, upper = _anchor_origin(frame, size, xs, ys)
    rows = torch.as_tensor(upper[:, None] + mi[None, :] + int(shift[1]))
    cols = torch.as_tensor(left[:, None] + mj[None, :] + int(shift[0]))
    _, fh, fw = frame_img.shape
    rows.clamp_(0, fh - 1)
    cols.clamp_(0, fw - 1)
    return frame_img[:, rows, cols].permute(1, 0, 2).reshape(len(xs), -1)      # (n, 3 * d)


def ground_colour(frame_img: torch.Tensor) -> torch.Tensor:
    """The picture's dominant (ground) colour: per-channel median of the
    pixels inside the picture (the warp leaves black outside it)."""
    px = frame_img[:, ::8, ::8].reshape(3, -1)
    px = px[:, px.sum(0) > 0.05]
    return px.median(dim=1).values if px.shape[1] else torch.full((3,), 0.5)


def sprite_weights(crops: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
    """Per-pixel weights (n, d) for crops (n, 3*d): near 0.1 where the crop
    looks like plain ground, 1 where it clearly does not."""
    n = crops.shape[0]
    dist = (crops.reshape(n, 3, -1) - ground[None, :, None]).norm(dim=1)
    return ((dist - 0.06) / 0.18).clamp(0.1, 1.0)


COLOUR_SIGMA = 0.15      # tolerated difference in mean sprite colour (0..1 units)
VARIANCE_SIGMA = 0.12    # colour spread across sightings that marks a pixel as background
RESCORE_FLOOR = 0.25     # anchors scoring at least this are re-scored at small shifts
SHIFTS = tuple((dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2) if (dx, dy) != (0, 0))


def similarity(patches: torch.Tensor, templates: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Scores (n, m) of n crops against m exemplars; all crops are (·, 3*d).

    Weighted zero-mean normalised correlation, per colour channel means,
    multiplied by exp(-(mean colour difference)^2 / 2 sigma^2)."""
    n, m = patches.shape[0], templates.shape[0]
    p = patches.reshape(n, 3, -1)
    t = templates.reshape(m, 3, -1)
    w = weights                                              # (m, d)
    sw = w.sum(dim=1)                                        # (m,)
    mu_t = (t * w[:, None, :]).sum(dim=2) / sw[:, None]      # (m, 3)
    tc = (t - mu_t[:, :, None]) * w[:, None, :]              # weighted, centred
    var_t = (tc * (t - mu_t[:, :, None])).sum(dim=(1, 2))    # (m,)
    cross = torch.zeros(n, m)
    ep2 = torch.zeros(n, m)
    mu_p = torch.zeros(n, m, 3)
    for c in range(3):
        cross += p[:, c, :] @ tc[:, c, :].T
        ep2 += (p[:, c, :] ** 2) @ w.T
        mu_p[:, :, c] = (p[:, c, :] @ w.T) / sw[None, :]
    var_p = (ep2 - sw[None, :] * (mu_p ** 2).sum(dim=2)).clamp_min(1e-6)
    zncc = cross / (var_p * var_t[None, :].clamp_min(1e-6)).sqrt()
    colour = (mu_p - mu_t[None]).norm(dim=2)
    return zncc * torch.exp(-0.5 * (colour / COLOUR_SIGMA) ** 2)


def _variant(name: str, x: int, y: int, size: int, by_tile: dict) -> int:
    if size != 1:
        return 0
    bits = 0
    for k, (dx, dy) in enumerate(NEIGHBOURS):
        if by_tile.get((x + dx, y + dy)) == name:
            bits |= 1 << k
    return bits


@dataclass
class Candidate:
    score: float
    name: str
    level: int
    x: int
    y: int
    size: int


@dataclass
class ExemplarLibrary:
    frame: IsoFrame = IsoFrame(tile_w=32, tile_h=24)
    sizes: dict[str, int] = field(default_factory=dict)                  # footprint of every exemplar name
    keys: dict[int, list[ExemplarKey]] = field(default_factory=dict)      # per footprint size
    sums: dict[int, torch.Tensor] = field(default_factory=dict)           # (m, 3d) summed crops
    wsums: dict[int, torch.Tensor] = field(default_factory=dict)          # (m, d) summed sprite weights
    sqsums: dict[int, torch.Tensor] = field(default_factory=dict)         # (m, d) summed squared colours
    counts: dict[int, list[int]] = field(default_factory=dict)
    thresholds: dict[int, float] = field(default_factory=dict)

    DEFAULT_THRESHOLD = 0.55

    # ------------------------------------------------------------ building

    def add(self, image, corners, layout: list[Placement], catalog: Catalog | None = None) -> None:
        """Cut an exemplar from every building of one labelled screenshot."""
        catalog = catalog or building_catalog()
        img = to_iso_frame(image, MapGeometry(corners), self.frame)
        ground = ground_colour(img)
        by_tile = {}
        for p in layout:
            if p.name in catalog and catalog.size(p.name) == 1:
                by_tile[(p.x, p.y)] = p.name
        groups: dict[int, list[Placement]] = {}
        for p in layout:
            if p.name not in catalog:
                continue
            groups.setdefault(catalog.size(p.name), []).append(p)
        for size, items in groups.items():
            crops = extract(img, self.frame, size, [p.x for p in items], [p.y for p in items])
            weights = sprite_weights(crops, ground)
            keys = self.keys.setdefault(size, [])
            counts = self.counts.setdefault(size, [])
            squares = (crops ** 2).reshape(len(items), 3, -1).sum(dim=1)
            for p, crop, wgt, sq in zip(items, crops, weights, squares):
                self.sizes[p.name] = size
                key = ExemplarKey(p.name, int(p.level), _variant(p.name, p.x, p.y, size, by_tile))
                if key in keys:
                    i = keys.index(key)
                    self.sums[size][i] += crop
                    self.wsums[size][i] += wgt
                    self.sqsums[size][i] += sq
                    counts[i] += 1
                else:
                    keys.append(key)
                    counts.append(1)
                    for store, row in ((self.sums, crop), (self.wsums, wgt), (self.sqsums, sq)):
                        prev = store.get(size)
                        store[size] = row[None].clone() if prev is None else torch.cat([prev, row[None]])

    @classmethod
    def from_labels(cls, labels, catalog: Catalog | None = None, frame: IsoFrame | None = None) -> "ExemplarLibrary":
        lib = cls(frame=frame) if frame else cls()
        for label in labels:
            lib.add(label.load_image(), label.corners, label.layout, catalog)
        return lib

    def __len__(self) -> int:
        return sum(len(k) for k in self.keys.values())

    def describe(self) -> str:
        per: dict[tuple[str, int], int] = {}
        for size, keys in self.keys.items():
            for key, n in zip(keys, self.counts[size]):
                per[(key.name, key.level)] = per.get((key.name, key.level), 0) + n
        return ", ".join(f"{n} L{l} x{c}" for (n, l), c in sorted(per.items()))

    # -------------------------------------------------------------- saving

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "frame": {"tile_w": self.frame.tile_w, "tile_h": self.frame.tile_h,
                      "headroom": self.frame.headroom, "margin": self.frame.margin},
            "sizes": dict(self.sizes),
            "keys": {s: [[k.name, k.level, k.variant] for k in ks] for s, ks in self.keys.items()},
            "sums": {s: t.half() for s, t in self.sums.items()},
            "wsums": {s: t.half() for s, t in self.wsums.items()},
            "sqsums": {s: t.half() for s, t in self.sqsums.items()},
            "counts": {s: list(c) for s, c in self.counts.items()},
            "thresholds": dict(self.thresholds),
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "ExemplarLibrary":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(frame=IsoFrame(**d["frame"]), sizes=dict(d["sizes"]),
                   keys={int(s): [ExemplarKey(*k) for k in ks] for s, ks in d["keys"].items()},
                   sums={int(s): t.float() for s, t in d["sums"].items()},
                   wsums={int(s): t.float() for s, t in d["wsums"].items()},
                   sqsums={int(s): t.float() for s, t in d["sqsums"].items()},
                   counts={int(s): list(c) for s, c in d["counts"].items()},
                   thresholds={int(s): float(t) for s, t in d["thresholds"].items()})

    # ------------------------------------------------------------ matching

    def templates(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean crop (m, 3d) and matching weights (m, d) of one size's exemplars.

        The weights start as the sprite weights. Where an exemplar was seen
        several times, pixels that changed from one sighting to the next
        (whatever happened to stand behind the building) are turned down."""
        counts = torch.tensor(self.counts[size], dtype=torch.float32)[:, None]
        mean = self.sums[size] / counts
        weights = self.wsums[size] / counts
        m = mean.shape[0]
        var = (self.sqsums[size] / counts - (mean ** 2).reshape(m, 3, -1).sum(dim=1)).clamp_min(0)
        steady = torch.exp(-var / (2 * VARIANCE_SIGMA ** 2))
        weights = torch.where(counts >= 2, weights * steady.clamp_min(0.05), weights)
        return mean, weights

    def match(self, image, corners) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Best exemplar at every anchor tile, per footprint size.

        Returns {size: (score, index)} where both arrays are (44, 44) indexed
        [x, y]; `index` points into `self.keys[size]`. Anchors whose footprint
        would leave the map get score -1. Every anchor is scored once in
        place; the promising ones are scored again a couple of pixels off in
        each direction, to forgive small errors in the grid."""
        src = to_tensor(image)
        src = torch.cat([src, torch.ones_like(src[:1])])           # 4th channel: "inside the picture"
        img = to_iso_frame(src, MapGeometry(corners), self.frame)
        img, inside = img[:3], img[3:]
        img = torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]
        out = {}
        for size, keys in self.keys.items():
            templates, weights = self.templates(size)
            n = N - size + 1
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            xs, ys = gx.ravel(), gy.ravel()
            best = torch.full((len(xs),), -1.0)
            arg = torch.zeros(len(xs), dtype=torch.long)

            def score(sel: np.ndarray, shift) -> None:
                for start in range(0, len(sel), 512):
                    idx = sel[start:start + 512]
                    sims = similarity(extract(img, self.frame, size, xs[idx], ys[idx], shift), templates, weights)
                    b, a = sims.max(dim=1)
                    better = b > best[idx]
                    best[idx] = torch.where(better, b, best[idx])
                    arg[idx] = torch.where(better, a, arg[idx])

            # Only anchors whose whole crop is inside the picture can be judged.
            seen = extract(inside.expand(3, -1, -1), self.frame, size, xs, ys).mean(dim=1) > 0.995
            score(np.nonzero(seen.numpy())[0], (0, 0))
            near = np.nonzero((best >= RESCORE_FLOOR).numpy())[0]
            for shift in SHIFTS:
                score(near, shift)
            score_map = np.full((N, N), -1.0, dtype=np.float32)
            index_map = np.zeros((N, N), dtype=np.int64)
            score_map[xs, ys] = best.numpy()
            index_map[xs, ys] = arg.numpy()
            out[size] = (score_map, index_map)
        return out

    def candidates(self, image, corners, floor: float = 0.3) -> list[Candidate]:
        cands = []
        for size, (score, index) in self.match(image, corners).items():
            for x, y in zip(*np.nonzero(score >= floor)):
                key = self.keys[size][int(index[x, y])]
                cands.append(Candidate(float(score[x, y]), key.name, key.level, int(x), int(y), size))
        return cands

    def threshold(self, size: int) -> float:
        return self.thresholds.get(size, self.DEFAULT_THRESHOLD)

    def parse(self, image, corners, thresholds: dict[int, float] | None = None) -> tuple[list[Placement], list[float]]:
        """Screenshot + map corners -> (layout, score of each placement)."""
        thr = {**{s: self.threshold(s) for s in self.keys}, **(thresholds or {})}
        cands = [c for c in self.candidates(image, corners, floor=min(thr.values(), default=0.3))
                 if c.score >= thr[c.size]]
        return decode_candidates(cands)


def decode_candidates(cands: list[Candidate]) -> tuple[list[Placement], list[float]]:
    """Largest footprints first, best scores first; no two buildings overlap."""
    occ = np.zeros((N, N), dtype=bool)
    layout, scores = [], []
    for c in sorted(cands, key=lambda c: (-c.size, -c.score)):
        if c.x < 0 or c.y < 0 or c.x + c.size > N or c.y + c.size > N:
            continue
        if occ[c.x:c.x + c.size, c.y:c.y + c.size].any():
            continue
        occ[c.x:c.x + c.size, c.y:c.y + c.size] = True
        layout.append(Placement(c.name, c.x, c.y, c.level))
        scores.append(c.score)
    return layout, scores
