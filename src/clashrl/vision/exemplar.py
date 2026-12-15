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
   of that size. Each picture's ground colour is measured first, so every
   pixel is known to be "ground" or "something standing on it" whatever the
   scenery. The score is the product of a texture term (zero-mean normalised
   correlation over the exemplar's sprite pixels only; insensitive to
   brightness and contrast), a silhouette term (do the two crops have
   something standing in the same places) and a colour term (a gold wall is
   not a grey wall).
4. Decoding. Candidates above their size's threshold are taken best first
   (bigger footprints get a small head start); a building is accepted when
   its tiles are still free. Buildings never overlap.

Limits: a building that never appears in a seed label cannot be found (it is
simply missing from the result, and its tiles may be claimed by look-alikes);
sprites hidden behind taller neighbours score lower; animated or state-
dependent art (a full versus an empty storage) needs an exemplar per state.

A sprite alone is weak evidence (bare ground correlates a little with an army
camp, a tree with a gold mine), so the library also keeps counter-examples
from the labelled pictures: the tile next to a building, the corner of a
bigger one, a window shifted off a building, trees, rocks, bare ground. An
anchor that resembles a counter-example more than any exemplar is rejected.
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
    return frame_img[:, rows, cols].permute(1, 0, 2).reshape(len(xs), -1)      # (n, channels * d)


def ground_colour(frame_img: torch.Tensor) -> torch.Tensor:
    """The picture's dominant (ground) colour: per-channel median of the
    pixels inside the picture (the warp leaves black outside it)."""
    px = frame_img[:, ::8, ::8].reshape(3, -1)
    px = px[:, px.sum(0) > 0.05]
    return px.median(dim=1).values if px.shape[1] else torch.full((3,), 0.5)


def with_sprite_map(frame_img: torch.Tensor, ground: torch.Tensor | None = None) -> torch.Tensor:
    """Append a 4th channel to an RGB frame image: 0 where a pixel has the
    picture's ground colour, rising to 1 where it clearly does not. This is
    what makes matching independent of the scenery: grass, sand or rock all
    become 0, and anything standing on them becomes 1."""
    ground = ground_colour(frame_img) if ground is None else ground
    dist = (frame_img[:3] - ground[:, None, None]).norm(dim=0, keepdim=True)
    return torch.cat([frame_img[:3], ((dist - GROUND_NEAR) / (GROUND_FAR - GROUND_NEAR)).clamp(0.0, 1.0)])


GROUND_NEAR, GROUND_FAR = 0.06, 0.24   # colour distance from the ground: below = ground, above = sprite
COLOUR_SIGMA = 0.15      # tolerated difference in mean sprite colour (0..1 units)
VARIANCE_SIGMA = 0.12    # colour spread across sightings that marks a pixel as background
MIN_CONTRAST = 0.5       # crop contrast, as a fraction of the exemplar's, below which the score is scaled down
MAX_PER_KEY = 24         # sightings kept per (name, level, variant)
SIZE_BONUS = 0.08        # decoding head start per tile of footprint side
EMPTY = ""               # name of the counter-examples: places where no building of that size starts
MAX_EMPTY = {1: 400, 2: 250, 3: 120, 4: 60}   # counter-examples kept per picture, by footprint size
RESCORE_FLOOR = 0.25     # anchors scoring at least this are re-scored at small shifts
SHIFTS = tuple((dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2) if (dx, dy) != (0, 0))


def split_crops(crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Crops of a 4-channel frame image (n, 4d) -> colours (n, 3d), sprite map (n, d)."""
    n = crops.shape[0]
    c = crops.reshape(n, 4, -1)
    return c[:, :3].reshape(n, -1), c[:, 3]


def similarity(patches: torch.Tensor, patch_maps: torch.Tensor, templates: torch.Tensor,
               template_maps: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Scores (n, m) of n crops against m exemplars.

    Three factors, each in 0..1 for a good match:
    * texture: zero-mean normalised correlation of the colours, weighted by
      `weights` (the exemplar's sprite pixels), with a mean per channel;
    * silhouette: cosine between the two sprite maps (is there something
      standing where the exemplar has something, and ground where it has ground);
    * colour: exp(-(difference of mean sprite colour)^2 / 2 sigma^2).
    The texture factor is scaled down where the crop has much less contrast
    than the exemplar, because a flat patch correlates with anything by chance."""
    n, m = patches.shape[0], templates.shape[0]
    p = patches.reshape(n, 3, -1)
    t = templates.reshape(m, 3, -1)
    w = weights                                              # (m, d)
    sw = w.sum(dim=1).clamp_min(1e-6)                        # (m,)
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
    var_t = var_t[None, :].clamp_min(1e-6)
    texture = cross / (var_p * var_t).sqrt()
    texture = texture * ((var_p / var_t).sqrt() / MIN_CONTRAST).clamp(max=1.0)
    colour = torch.exp(-0.5 * ((mu_p - mu_t[None]).norm(dim=2) / COLOUR_SIGMA) ** 2)
    silhouette = (patch_maps @ template_maps.T) / (
        patch_maps.norm(dim=1, keepdim=True) * template_maps.norm(dim=1)[None, :]).clamp_min(1e-6)
    return texture * silhouette * colour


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
    """Every sighting of every labelled building, kept as its own exemplar
    (a home-village and a war-base sighting of one building stay separate;
    an anchor is scored by its best exemplar)."""

    frame: IsoFrame = IsoFrame(tile_w=32, tile_h=24)
    sizes: dict[str, int] = field(default_factory=dict)                  # footprint of every exemplar name
    keys: dict[int, list[ExemplarKey]] = field(default_factory=dict)      # per footprint size, one per crop
    sources: dict[int, list[str]] = field(default_factory=dict)           # which picture each crop came from
    crops: dict[int, torch.Tensor] = field(default_factory=dict)          # (m, 3d)
    maps: dict[int, torch.Tensor] = field(default_factory=dict)           # (m, d) sprite maps
    thresholds: dict[int, float] = field(default_factory=dict)

    DEFAULT_THRESHOLDS = {1: 0.40, 2: 0.45, 3: 0.35, 4: 0.34}   # from leave-one-out on the seed labels

    # ------------------------------------------------------------ building

    def add(self, image, corners, layout: list[Placement], catalog: Catalog | None = None,
            source: str = "") -> None:
        """Cut an exemplar from every building of one labelled screenshot."""
        catalog = catalog or building_catalog()
        img = to_iso_frame(image, MapGeometry(corners), self.frame)
        img = with_sprite_map(torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0])
        by_tile = {(p.x, p.y): p.name for p in layout if p.name in catalog and catalog.size(p.name) == 1}
        groups: dict[int, list[Placement]] = {}
        for p in layout:
            if p.name in catalog:
                groups.setdefault(catalog.size(p.name), []).append(p)
        for size, items in groups.items():
            keys = self.keys.setdefault(size, [])
            sources = self.sources.setdefault(size, [])
            keep = []
            for i, p in enumerate(items):
                key = ExemplarKey(p.name, int(p.level), _variant(p.name, p.x, p.y, size, by_tile))
                if keys.count(key) >= MAX_PER_KEY:
                    continue
                self.sizes[p.name] = size
                keys.append(key)
                sources.append(source)
                keep.append(i)
            if not keep:
                continue
            crops, maps = split_crops(
                extract(img, self.frame, size, [items[i].x for i in keep], [items[i].y for i in keep]))
            self._append(size, crops, maps)
        self._add_empty(img, layout, catalog, source)

    def _append(self, size: int, crops: torch.Tensor, maps: torch.Tensor) -> None:
        for store, rows in ((self.crops, crops), (self.maps, maps)):
            prev = store.get(size)
            store[size] = rows if prev is None else torch.cat([prev, rows])

    def _add_empty(self, img: torch.Tensor, layout: list[Placement], catalog: Catalog, source: str) -> None:
        """Counter-examples from a labelled picture: anchors where no building
        of the size starts although something is there or nearby: the edge of
        a bigger building, the tile next to one, a tree, a rock. A candidate
        that looks more like one of these than like any exemplar is dropped."""
        owner = np.full((N, N), -1, dtype=np.int64)
        starts: dict[int, set] = {}
        for i, p in enumerate(layout):
            if p.name not in catalog:
                continue
            size = catalog.size(p.name)
            owner[p.x:p.x + size, p.y:p.y + size] = i
            starts.setdefault(size, set()).add((p.x, p.y))
        near = owner >= 0
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                near |= np.roll(np.roll(owner >= 0, dx, axis=0), dy, axis=1)
        rng = np.random.default_rng(len(layout))
        _, fh, fw = img.shape
        for size in MAX_EMPTY:
            if size not in self.keys:
                continue
            n = N - size + 1
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            xs, ys = gx.ravel(), gy.ravel()
            left, upper = _anchor_origin(self.frame, size, xs, ys)
            mask_h, mask_w = crop_mask(size, self.frame).shape
            ok = (left >= 0) & (upper >= 0) & (left + mask_w <= fw) & (upper + mask_h <= fh)
            free = np.array([(x, y) not in starts.get(size, ()) and
                             (size > 1 or owner[x, y] < 0) for x, y in zip(xs, ys)])
            sel = np.nonzero(ok & free)[0]
            if len(sel) == 0:
                continue
            crops, maps = split_crops(extract(img, self.frame, size, xs[sel], ys[sel]))
            seen = crops.reshape(len(sel), 3, -1).sum(dim=1).min(dim=1).values > 0.02     # wholly inside the picture
            busy = (maps.mean(dim=1) > 0.12).numpy() | near[xs[sel], ys[sel]]
            pick = np.nonzero(seen.numpy() & busy)[0]
            rest = np.nonzero(seen.numpy() & ~busy)[0]
            pick = np.concatenate([pick, rng.permutation(rest)[:40]])
            pick = rng.permutation(pick)[:MAX_EMPTY[size]]
            self.keys[size] += [ExemplarKey(EMPTY, 0, 0)] * len(pick)
            self.sources[size] += [source] * len(pick)
            self._append(size, crops[pick], maps[pick])

    @classmethod
    def from_labels(cls, labels, catalog: Catalog | None = None, frame: IsoFrame | None = None) -> "ExemplarLibrary":
        lib = cls(frame=frame) if frame else cls()
        for label in labels:
            lib.add(label.load_image(), label.corners, label.layout, catalog, source=label.image_name)
        return lib

    def without(self, source: str) -> "ExemplarLibrary":
        """The same library minus the exemplars cut from one picture (to test
        on a labelled picture without letting it recognise itself)."""
        out = ExemplarLibrary(frame=self.frame, thresholds=dict(self.thresholds))
        for size, keys in self.keys.items():
            keep = [i for i, src in enumerate(self.sources[size]) if src != source]
            if not keep:
                continue
            out.keys[size] = [keys[i] for i in keep]
            out.sources[size] = [self.sources[size][i] for i in keep]
            out.crops[size] = self.crops[size][keep]
            out.maps[size] = self.maps[size][keep]
            for key in out.keys[size]:
                if key.name != EMPTY:
                    out.sizes[key.name] = size
        return out

    def __len__(self) -> int:
        return sum(len(k) for k in self.keys.values())

    def describe(self) -> str:
        per: dict[tuple[str, int], int] = {}
        for keys in self.keys.values():
            for key in keys:
                if key.name != EMPTY:
                    per[(key.name, key.level)] = per.get((key.name, key.level), 0) + 1
        return ", ".join(f"{n} L{l} x{c}" for (n, l), c in sorted(per.items()))

    # -------------------------------------------------------------- saving

    def save(self, path: str | Path) -> None:
        """Write the library. It holds crops of game art: keep it out of git."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "exemplars",
            "frame": {"tile_w": self.frame.tile_w, "tile_h": self.frame.tile_h,
                      "headroom": self.frame.headroom, "margin": self.frame.margin},
            "sizes": dict(self.sizes),
            "keys": {s: [[k.name, k.level, k.variant] for k in ks] for s, ks in self.keys.items()},
            "sources": {s: list(v) for s, v in self.sources.items()},
            "crops": {s: (t * 255).round().to(torch.uint8) for s, t in self.crops.items()},
            "maps": {s: (t * 255).round().to(torch.uint8) for s, t in self.maps.items()},
            "thresholds": dict(self.thresholds),
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "ExemplarLibrary":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(frame=IsoFrame(**d["frame"]), sizes=dict(d["sizes"]),
                   keys={int(s): [ExemplarKey(*k) for k in ks] for s, ks in d["keys"].items()},
                   sources={int(s): list(v) for s, v in d["sources"].items()},
                   crops={int(s): t.float() / 255 for s, t in d["crops"].items()},
                   maps={int(s): t.float() / 255 for s, t in d["maps"].items()},
                   thresholds={int(s): float(t) for s, t in d["thresholds"].items()})

    # ------------------------------------------------------------ matching

    def templates(self, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Colours (m, 3d), sprite maps (m, d) and texture weights (m, d) of
        one size's exemplars.

        The weights start as the sprite maps. Where a building was seen
        several times, pixels that changed from one sighting to the next
        (whatever happened to stand behind or in front of it) are turned
        down for all of its exemplars."""
        crops, maps = self.crops[size], self.maps[size]
        weights = maps.clone()
        groups: dict[ExemplarKey, list[int]] = {}
        for i, key in enumerate(self.keys[size]):
            groups.setdefault(key, []).append(i)
        for key, idx in groups.items():
            if len(idx) < 2 or key.name == EMPTY:
                continue
            c = crops[idx].reshape(len(idx), 3, -1)
            var = c.var(dim=0, unbiased=False).sum(dim=0)                     # (d,)
            weights[idx] *= torch.exp(-var / (2 * VARIANCE_SIGMA ** 2)).clamp_min(0.05)
        return crops, maps, weights.clamp_min(1e-3)

    def match_groups(self, image, corners) -> "MatchMaps":
        """Score every anchor tile against every exemplar, per footprint size,
        and keep the best exemplar of each (name, level) separately.

        Anchors whose crop is not wholly inside the picture keep score -1.
        Every anchor is scored once in place; the promising ones are scored
        again a couple of pixels off in each direction, to forgive small
        errors in the grid."""
        src = to_tensor(image)
        src = torch.cat([src, torch.ones_like(src[:1])])           # 4th channel: "inside the picture"
        img = to_iso_frame(src, MapGeometry(corners), self.frame)
        img, inside = img[:3], img[3:]
        ground = ground_colour(img)
        img = with_sprite_map(torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0], ground)
        out = MatchMaps()
        for size in self.keys:
            templates, maps, weights = self.templates(size)
            groups = sorted({(k.name, k.level) for k in self.keys[size] if k.name != EMPTY})
            if not groups:
                continue
            gindex = {g: i for i, g in enumerate(groups)}
            # counter-examples go to an extra last column
            gid = torch.tensor([gindex.get((k.name, k.level), len(groups)) for k in self.keys[size]])
            n = N - size + 1
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            xs, ys = gx.ravel(), gy.ravel()
            best = torch.full((len(xs), len(groups) + 1), -1.0)

            def score(sel: np.ndarray, shift) -> None:
                for start in range(0, len(sel), 256):
                    idx = sel[start:start + 256]
                    patches, patch_maps = split_crops(extract(img, self.frame, size, xs[idx], ys[idx], shift))
                    sims = similarity(patches, patch_maps, templates, maps, weights)
                    per = torch.full((len(idx), len(groups) + 1), -1.0)
                    per.scatter_reduce_(1, gid[None, :].expand(len(idx), -1), sims, "amax", include_self=True)
                    best[idx] = torch.maximum(best[idx], per)

            seen = extract(inside.expand(3, -1, -1), self.frame, size, xs, ys).mean(dim=1) > 0.995
            score(np.nonzero(seen.numpy())[0], (0, 0))
            near = np.nonzero((best[:, :-1].max(dim=1).values >= RESCORE_FLOOR).numpy())[0]
            for shift in SHIFTS:
                score(near, shift)
            score_map = np.full((N, N, len(groups)), -1.0, dtype=np.float32)
            empty_map = np.full((N, N), -1.0, dtype=np.float32)
            score_map[xs, ys] = best[:, :-1].numpy()
            empty_map[xs, ys] = best[:, -1].numpy()
            out.groups[size], out.scores[size], out.empty[size] = groups, score_map, empty_map
        return out

    def match(self, image, corners) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Best (name, level) at every anchor tile, per footprint size.

        Returns {size: (score, index)} where both arrays are (44, 44) indexed
        [x, y]; `index` points into `match_groups(...).groups[size]`. Anchors
        that resemble a counter-example more than any exemplar get score -1."""
        maps = self.match_groups(image, corners)
        out = {}
        for size, score in maps.scores.items():
            best, arg = score.max(axis=2), score.argmax(axis=2)
            best[maps.empty[size] >= best] = -1.0            # looks more like "nothing here"
            out[size] = (best, arg)
        return out

    def candidates(self, image, corners, floor: float = 0.3) -> list[Candidate]:
        return self.match_groups(image, corners).candidates(floor)

    def threshold(self, size: int) -> float:
        return self.thresholds.get(size, self.DEFAULT_THRESHOLDS.get(size, 0.45))

    def all_thresholds(self, overrides: dict[int, float] | None = None) -> dict[int, float]:
        return {**{s: self.threshold(s) for s in self.keys}, **(overrides or {})}

    def town_hall_levels(self) -> list[int]:
        """Town hall levels the library has an exemplar of."""
        return sorted({k.level for keys in self.keys.values() for k in keys if k.name == "town_hall"})

    def parse(self, image, corners, thresholds: dict[int, float] | None = None) -> tuple[list[Placement], list[float]]:
        """Screenshot + map corners -> (layout, score of each placement).
        `parse_with_rules` in `rules.py` does the same with the game's
        per-town-hall limits applied; this is the plain decode."""
        thr = self.all_thresholds(thresholds)
        cands = [c for c in self.candidates(image, corners, floor=min(thr.values(), default=0.3))
                 if c.score >= thr[c.size]]
        return decode_candidates(cands)


@dataclass
class MatchMaps:
    """What `ExemplarLibrary.match_groups` found: per footprint size, the score
    of every (name, level) at every anchor tile, and of the best counter-example."""

    groups: dict[int, list[tuple[str, int]]] = field(default_factory=dict)
    scores: dict[int, np.ndarray] = field(default_factory=dict)     # (44, 44, groups) indexed [x, y, g]; -1 = not scored
    empty: dict[int, np.ndarray] = field(default_factory=dict)      # (44, 44): best counter-example

    def levels(self, name: str) -> list[int]:
        return sorted({lv for groups in self.groups.values() for n, lv in groups if n == name})

    def candidates(self, floor: float = 0.3, allowed=None) -> list[Candidate]:
        """One candidate per anchor and building name: its best-scoring level.

        `allowed(name, level)` restricts which exemplars may be used (the
        levels a town hall permits). An anchor where the best counter-example
        scores at least as well as a name is not a candidate for that name."""
        cands = []
        for size, groups in self.groups.items():
            score, empty = self.scores[size], self.empty[size]
            by_name: dict[str, list[int]] = {}
            for g, (name, level) in enumerate(groups):
                if allowed is None or allowed(name, level):
                    by_name.setdefault(name, []).append(g)
            for name, gs in by_name.items():
                sub = score[:, :, gs]
                best, arg = sub.max(axis=2), sub.argmax(axis=2)
                for x, y in zip(*np.nonzero((best >= floor) & (best > empty))):
                    cands.append(Candidate(float(best[x, y]), name, groups[gs[int(arg[x, y])]][1], int(x), int(y), size))
        return cands


def decode_candidates(cands: list[Candidate], size_bonus: float = SIZE_BONUS) -> tuple[list[Placement], list[float]]:
    """Best candidates first; a candidate is kept when its tiles are still
    free, so no two buildings overlap. A bigger footprint gets a head start
    of `size_bonus` per tile of side: a 3x3 match is stronger evidence than
    an equally good 1x1 match on one of its tiles."""
    occ = np.zeros((N, N), dtype=bool)
    layout, scores = [], []
    for c in sorted(cands, key=lambda c: -(c.score + size_bonus * c.size)):
        if c.x < 0 or c.y < 0 or c.x + c.size > N or c.y + c.size > N:
            continue
        if occ[c.x:c.x + c.size, c.y:c.y + c.size].any():
            continue
        occ[c.x:c.x + c.size, c.y:c.y + c.size] = True
        layout.append(Placement(c.name, c.x, c.y, c.level))
        scores.append(c.score)
    return layout, scores
