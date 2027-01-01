"""Parse a screenshot by matching sprite templates cut from labelled ones.

The game draws every building type and level with one fixed sprite, at a
fixed place relative to its footprint. So the labelled sightings of a
building tell us exactly what to look for:

1. Warp each screenshot into a canonical isometric frame (`IsoFrame`): same
   tile size and same map position for every picture, buildings upright. The
   detected or labelled map corners give the scale, so sprites from pictures
   taken at different zooms line up pixel for pixel.
2. Sightings. For every labelled building cut the crop that its sprite can
   occupy: the footprint diamond plus headroom above it (buildings are drawn
   above their tiles). In a labelled picture the ground is known (everything
   outside the footprints, and the darker patch at the front corner of each
   footprint), so every crop also gets a sprite map: which of its pixels are
   not ground.
3. Templates. All sightings of one (name, level) are merged into one
   template: the per-pixel median colour, and a weight per pixel that is high
   only where the sightings agree with each other and are not ground. What
   stands behind or in front of a building changes from sighting to sighting,
   so it gets no weight; the sprite itself does. One-tile pieces (walls,
   small traps) get a template per neighbour pattern, because a wall piece
   is drawn differently depending on which neighbours it joins; a pattern
   seen too rarely to leave a well-supported template is dropped (a template
   with few trusted pixels also fits the tile beside a wall). The grids of
   the labels are each a little off in their own direction, so the labelled
   pictures are first aligned to each other (`from_labels`).
4. Matching. A new screenshot is compared only at grid-snapped positions:
   for each footprint size, the crop at every anchor tile against every
   template of that size. The score is the weighted share of the template's
   pixels that the crop reproduces (colour within a tolerance). A pixel may
   be blended towards white at a small cost, which is what a semi-transparent
   watermark or a snow flake does to it. The picture's own offset from the
   templates (its grid is rarely exact to a tenth of a tile) is estimated
   from its best matches and everything is scored there. A sprite cut by the
   picture's edge is scored on the part in view.
5. Decoding (`rules.py`) picks non-overlapping candidates under the town
   hall's caps.

Limits: a building or level that never appears in a label cannot be found
(its tiles may be claimed by look-alikes); a sprite mostly hidden behind
taller neighbours scores low; a template built from a single sighting still
carries that sighting's background.
"""

from __future__ import annotations

import functools
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .geometry import IsoFrame, MapGeometry, to_iso_frame, to_tensor
from .shading import unshaded

N = MAP_SIZE
NEIGHBOURS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class ExemplarKey:
    name: str
    level: int
    variant: int = 0      # for one-tile pieces: bitmask of same-name neighbours; for buildings
                          # with modes (MODES): 1 + the mode's index, 0 = mode not known


def headroom_tiles(size: int) -> float:
    """Tile-heights of space kept above a footprint's top corner."""
    return 1.0 if size == 1 else 1.5


@functools.lru_cache(maxsize=None)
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


@functools.lru_cache(maxsize=None)
def _mask_index(size: int, frame: IsoFrame) -> tuple[np.ndarray, np.ndarray]:
    return np.nonzero(crop_mask(size, frame))


def _anchor_origin(frame: IsoFrame, size: int, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-left frame pixel of the crop for anchors (xs, ys)."""
    top = frame.project(np.stack([xs, ys], axis=1).astype(np.float64))
    left = np.round(top[:, 0] - size * frame.tile_w / 2).astype(np.int64)
    upper = np.round(top[:, 1] - headroom_tiles(size) * frame.tile_h).astype(np.int64)
    return left, upper


def extract(frame_img: torch.Tensor, frame: IsoFrame, size: int, xs, ys, shift=(0, 0)) -> torch.Tensor:
    """Masked crops for anchors (xs, ys) of one footprint size: (n, channels,
    d) floats. `shift` moves every crop by (dx, dy) frame pixels."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    mi, mj = _mask_index(size, frame)
    left, upper = _anchor_origin(frame, size, xs, ys)
    rows = torch.as_tensor(upper[:, None] + mi[None, :] + int(shift[1]))
    cols = torch.as_tensor(left[:, None] + mj[None, :] + int(shift[0]))
    _, fh, fw = frame_img.shape
    rows.clamp_(0, fh - 1)
    cols.clamp_(0, fw - 1)
    return frame_img[:, rows, cols].permute(1, 0, 2)      # (n, channels, d)


# ------------------------------------------------------------ colour signature

HUE_BINS = 12


def colour_signature(crops: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Histogram of the colours of many crops together ((n, 3, d) in 0..1),
    each pixel counted by its weight ((n, d): how unlike the ground it is):
    three bins of grey by brightness, and for coloured pixels twelve hues
    times dark or light. Sums to 1. Walls of neighbouring levels differ
    mostly in colour (level 8 black, 9 black with gold, 10 lava orange),
    which a whole picture's walls show far more surely than one piece."""
    r, g, b = crops[:, 0], crops[:, 1], crops[:, 2]
    hi, lo = crops.max(dim=1).values, crops.min(dim=1).values
    span = (hi - lo).clamp_min(1e-6)
    hue = torch.where(hi == r, ((g - b) / span) % 6, torch.where(hi == g, (b - r) / span + 2, (r - g) / span + 4)) / 6
    sat = (hi - lo) / hi.clamp_min(1e-6)
    grey_bin = (hi * 3).clamp(0, 2.999).long()
    colour_bin = 3 + (hue * HUE_BINS).long().clamp(0, HUE_BINS - 1) * 2 + (hi >= 0.5).long()
    idx = torch.where(sat < 0.3, grey_bin, colour_bin)
    hist = torch.zeros(3 + 2 * HUE_BINS)
    hist.index_add_(0, idx.reshape(-1), weights.reshape(-1).float())
    return hist / hist.sum().clamp_min(1e-9)


# ---------------------------------------------------------------- the ground

REACH, REACH_WALL = 1.5, 0.7           # tile-heights a building / a wall piece can rise above its footprint
GROUND_NEAR, GROUND_FAR = 0.07, 0.17   # colour distance from the ground: below = ground, above = sprite
SHADE_LO, SHADE_HI = 0.55, 1.15        # how much darker / lighter than its colour ground may be (shadow, checker)


def _shade_distance(img: torch.Tensor, colour: torch.Tensor) -> torch.Tensor:
    """Distance of every pixel of a (3, H, W) picture from `colour` at any
    brightness between SHADE_LO and SHADE_HI."""
    s = ((img * colour[:, None, None]).sum(0) / (colour ** 2).sum().clamp_min(1e-6)).clamp(SHADE_LO, SHADE_HI)
    return (img - s[None] * colour[:, None, None]).norm(dim=0)


def ground_colours(frame_img: torch.Tensor, frame: IsoFrame, layout: list[Placement], catalog: Catalog) -> list[torch.Tensor]:
    """The ground colours of a labelled picture in the canonical frame: the
    open field (pixels far from every footprint) and the patch the game draws
    under a building (sampled just inside the front corner of every bigger
    footprint, where the patch is rarely covered)."""
    _, fh, fw = frame_img.shape
    occ = np.zeros((N, N), dtype=bool)
    for p in layout:
        if p.name in catalog:
            s = catalog.size(p.name)
            occ[max(p.x - 3, 0):p.x + s + 1, max(p.y - 3, 0):p.y + s + 1] = True
    step = 4
    py, px = np.mgrid[0:fh:step, 0:fw:step] + 0.5
    inv = np.linalg.inv(frame.tile_to_frame)
    tiles = np.stack([px.ravel(), py.ravel(), np.ones(px.size)]).T @ inv.T
    tx, ty = np.floor(tiles[:, 0]).astype(int), np.floor(tiles[:, 1]).astype(int)
    inside = (tx >= 0) & (ty >= 0) & (tx < N) & (ty < N)
    free = np.zeros(px.size, dtype=bool)
    free[inside] = ~occ[tx[inside], ty[inside]]
    sub = frame_img[:, ::step, ::step].reshape(3, -1)
    lit = (sub.sum(0) > 0.05).numpy()
    sel = torch.as_tensor(free & lit)
    if int(sel.sum()) < 50:
        sel = torch.as_tensor(lit)
    field_colour = sub[:, sel].median(dim=1).values if int(sel.sum()) else torch.full((3,), 0.5)
    out = [field_colour]
    samples = []
    for p in layout:
        if p.name not in catalog or catalog.size(p.name) < 2:
            continue
        s = catalog.size(p.name)
        pts = np.array([[p.x + s - a, p.y + s - b] for a in (0.15, 0.3, 0.45) for b in (0.15, 0.3, 0.45)])
        q = np.round(frame.project(pts)).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < fw) & (q[:, 1] < fh)
        if ok.sum() >= 5:
            c = frame_img[:, q[ok, 1], q[ok, 0]]
            if float(c.sum(0).min()) > 0.05:
                samples.append(c.median(dim=1).values)
    if len(samples) >= 3:
        out.append(torch.stack(samples).median(dim=0).values)
    return out


def clear_maps(frame: IsoFrame, layout: list[Placement], catalog: Catalog, items: list[Placement],
               size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For each of `items` (all of one footprint size): which pixels of its
    crop no other labelled sprite can reach. Two maps (n, d) each: counting
    only the sprites standing in front of it (which would hide it), and
    counting all of them (those behind show through wherever the sprite
    itself is not). A sprite's reach is its footprint swept upward by `REACH`
    tile-heights. Wall pieces do not count against each other: which
    neighbours a piece joins is part of its template (the variant)."""
    mask = crop_mask(size, frame)
    h, w = mask.shape
    placed = [p for p in layout if p.name in catalog]
    sizes = np.array([catalog.size(p.name) for p in placed])
    is_wall = np.array([p.name == "wall" for p in placed])
    px = np.array([[p.x, p.y] for p in placed], dtype=np.float64).reshape(-1, 2)
    tops = frame.project(px) if len(placed) else np.zeros((0, 2))
    reach = {(int(sz), bool(wl)): _reach_mask(int(sz), frame, REACH_WALL if wl else REACH)
             for sz, wl in set(zip(sizes.tolist(), is_wall.tolist()))}
    lefts, uppers = _anchor_origin(frame, size, np.array([p.x for p in items]), np.array([p.y for p in items]))
    front, anyone = np.zeros((len(items), h, w), dtype=bool), np.zeros((len(items), h, w), dtype=bool)
    for i, p in enumerate(items):
        depth = p.x + p.y + size
        near = np.nonzero((np.abs(px[:, 0] - p.x) < 9) & (np.abs(px[:, 1] - p.y) < 9))[0]
        for j in near:
            q = placed[j]
            if (q.x, q.y, q.name) == (p.x, p.y, p.name) or (p.name == "wall" and is_wall[j]):
                continue
            r = reach[(int(sizes[j]), bool(is_wall[j]))]
            left = int(round(tops[j, 0] - sizes[j] * frame.tile_w / 2)) - int(lefts[i])
            upper = int(round(tops[j, 1])) - (r.shape[0] - int(sizes[j]) * frame.tile_h) - int(uppers[i])
            y0, x0, y1, x1 = max(upper, 0), max(left, 0), min(upper + r.shape[0], h), min(left + r.shape[1], w)
            if y1 <= y0 or x1 <= x0:
                continue
            part = r[y0 - upper:y1 - upper, x0 - left:x1 - left]
            anyone[i, y0:y1, x0:x1] |= part
            if q.x + q.y + sizes[j] > depth:
                front[i, y0:y1, x0:x1] |= part
    return torch.as_tensor(~front[:, mask], dtype=torch.float32), torch.as_tensor(~anyone[:, mask], dtype=torch.float32)


def _reach_mask(size: int, frame: IsoFrame, reach: float) -> np.ndarray:
    w = size * frame.tile_w
    head = int(round(reach * frame.tile_h))
    h = size * frame.tile_h + head
    cx, cy = w / 2, head + size * frame.tile_h / 2
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    d = np.maximum(0, np.maximum((cy - head) - ys, ys - cy))
    return np.abs(xs - cx) / (w / 2) + d / (size * frame.tile_h / 2) <= 1.0


def sprite_map(frame_img: torch.Tensor, grounds: list[torch.Tensor]) -> torch.Tensor:
    """(1, H, W): 0 where a pixel has one of the ground colours (at any
    plausible shade), rising to 1 where it clearly does not."""
    dist = torch.stack([_shade_distance(frame_img[:3], g) for g in grounds]).min(dim=0).values
    return ((dist - GROUND_NEAR) / (GROUND_FAR - GROUND_NEAR)).clamp(0.0, 1.0)[None]


# ------------------------------------------------------------------ scoring

MATCH_SIGMA = 0.09       # colour difference (0..1 units, RGB distance) a template pixel tolerates
AGREE_SIGMA = 0.10       # ... and the same between sightings, when building a template
WHITE_MAX = 0.45         # strongest blend towards white a pixel may have (watermark, snow)
WHITE_COST = 0.35        # share of a pixel's score lost at the strongest blend
MIN_WEIGHT = 0.03        # template pixels below this weight are not compared
UNSEEN_ALONE = 0.25      # share of its weight left to a template pixel that other sprites reach in every sighting
MANY = 5                 # sightings from which a template is built by agreement alone
MIN_SUPPORT = 0.04       # a template whose weights add up to less than this share of its crop is "weak"
VARIANT_SUPPORT = 0.10   # ... and of a wall template for one way of joining its neighbours (few pixels: it fits tiles beside a wall too)
LOOK_ODD = 0.6           # sightings that match their own template worse than this may be another look of the building ...
LOOK_SAME = 0.6          # ... which is one when they match a template of their own this well
LOOKS_MOST = 6           # ... and no more than this many of one building
STAND_IN = 0.2           # good wall templates replace the weak ones of their level when they hold this share of its pieces
                         # (level 9: 21% held, and the parse is 1-5 points better without the weak; level 10: 3%, 30 worse)
OTHER_GROUND = 0.33      # share of a wall's pictures (two at least) that must show a pixel to be no ground ...
OTHER_GROUND_PICTURES = 3   # ... when it was seen in this many
GROUNDS_DIFFER = 0.36    # the grounds of a level's pictures plainly differ from here on (`grounds_differ`: levels 17-20
                         # 0.42-0.88, 0.38 at least with one of their pictures left out; the others at most 0.34) ...
GROUND_SEEN = 100        # ... judged on this many pixels of ground at least
PER_SOURCE = 8           # sightings kept per (name, level, variant) and picture
SIZE_BONUS = 0.04        # decoding head start per tile of footprint side
RESCORE_FLOOR = 0.3      # anchors scoring at least this are re-scored at small shifts
COARSE_STRIDE = 4        # first pass: every anchor against every template on every 4th template pixel
FINE_FLOOR = 0.2         # ... and (anchor, name and level) pairs reaching this are scored on all pixels
ROUGH = 4                # both passes look at every 4th of their pixels first ...
ROUGH_PIXELS = 24        # ... where that leaves at least this many ...
ROUGH_SLACK = 0.12       # ... and go on where the quick look comes this close to the score that matters
IMPROVE_SLACK = 0.06     # ... or, a couple of pixels off, this close to what the anchor scored in place
EVIDENCE_NEAR = 0.1      # `ExemplarLibrary.evidence` judges a piece by its templates that score within this of the best
SPRITE_WEIGHT = 0.3      # template pixels of this weight or more are surely the sprite's own (`ExemplarLibrary.evidence`)
PART_IN_VIEW = 0.5       # an anchor is scored when at least this share of its crop lies in the picture
MIN_IN_VIEW = 0.7        # ... and a template only when this share of its weight does
LITTLE_IN_VIEW = 0.2     # a building with less in view than that is still scored when this share of its crop is in the picture
MIN_LITTLE = 0.3         # ... and this share of the template's weight; such a match is marked (`MatchMaps.part`)
ALIGN_ROUNDS = 3         # times the labelled pictures are re-aligned to each other when a library is built
ALIGN_ANCHORS = 150      # best matches per footprint size that vote on a picture's offset
OWN_SHARE = 4            # ... judged by templates of which the picture itself supplied at most 1/OWN_SHARE
ALIGN_PER_TYPE = 24      # pieces of one type that vote on a labelled picture's offset
SHIFT_REACH = 6          # largest offset tried, frame pixels (a fifth of a tile)
SHIFTS = tuple((dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2) if (dx, dy) != (0, 0))
PHASE_STRIDE = 8         # the grid's phase is probed on every 8th template pixel
PHASE_FLOOR = 0.5        # ... by how far the anchors' best matches rise above this
STAND_FLOOR = 0.6        # ... and above this when two grids of different size are compared
PHASE_GAIN = 1.2         # ... and another phase is taken when that adds up to this much more
PHASE_CLEAR = 2.0        # the scan of a whole tile is believed when its best phase stands this far above the others ...
PHASE_SURE = 1.0         # ... and reaches this
SCAN_STEP = (4, 3)       # the scan's steps (frame pixels): sprites match only within 2 px of their place
SCAN_STRIDE = 16         # ... on every 16th template pixel of the 3x3 buildings, at every other anchor

FIT_ROUNDS = 5           # rounds of fitting the grid's size and place to the buildings (`fit_grid`)
FIT_LOOK = ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4))   # frame shifts at which each round looks for buildings
FIT_FLOOR = 0.5          # ... that match at least this well
FIT_LEAST = 8            # ... and as many as this
BEYOND = 12              # tiles around the field in which buildings are looked for (`beyond`) ...
BEYOND_FLOOR = 0.7       # ... that match at least this well
FIT_LOOSE = 1.5          # frame pixels a building may stand off the fitted grid (or twice the median, if that is more)


def fit_places(at: np.ndarray, places: np.ndarray) -> tuple[float, float, float, int]:
    """The shift and growth of a grid that put its buildings, standing at `at`
    ((n, 2) frame pixels from the map's centre), `places` away: least squares,
    one growth for both directions, buildings far off the fit left out.
    Returns (shift x, shift y, growth, buildings used)."""
    keep = np.ones(len(at), dtype=bool)
    sx = sy = grow = 0.0
    for _ in range(4):
        a = np.zeros((2 * int(keep.sum()), 3))
        a[0::2, 0] = a[1::2, 1] = 1.0
        a[:, 2] = at[keep].ravel()
        sx, sy, grow = np.linalg.lstsq(a, places[keep].ravel(), rcond=None)[0]
        off = np.linalg.norm(places - at * grow - (sx, sy), axis=1)
        keep = off <= max(FIT_LOOSE, 2.0 * float(np.median(off)))
        if keep.sum() < FIT_LEAST:
            break
    return float(sx), float(sy), float(grow), int(keep.sum())


@dataclass
class Template:
    key: ExemplarKey
    pixels: torch.Tensor     # (k,) indices into the crop's d pixels that carry weight
    colour: torch.Tensor     # (3, k) median colour
    weight: torch.Tensor     # (k,)
    sightings: int
    support: float = 1.0     # total trusted weight as a share of the crop
    _sampled: dict = field(default_factory=dict, repr=False, compare=False)

    def sampled(self, stride: int) -> "Template":
        """The same template on every `stride`-th of its pixels (a quick,
        slightly noisier estimate of the same score)."""
        if stride <= 1:
            return self
        if stride not in self._sampled:
            self._sampled[stride] = Template(self.key, self.pixels[::stride].contiguous(),
                                             self.colour[:, ::stride].contiguous(),
                                             self.weight[::stride].contiguous(), self.sightings, self.support)
        return self._sampled[stride]

    def match(self, crops: torch.Tensor) -> torch.Tensor:
        """How well each of the crops (n, 3, d) reproduces each pixel of this
        template: (n, k) in 0..1, the colour difference after the best blend
        towards white, through a Gaussian tolerance."""
        diff = crops[:, :, self.pixels] - self.colour[None]              # (n, 3, k)
        white = 1.0 - self.colour                                          # (3, k)
        a = ((diff * white[None]).sum(1) / (white ** 2).sum(0).clamp_min(1e-4)[None]).clamp_(0.0, WHITE_MAX)
        r2 = ((diff - a[:, None, :] * white[None]) ** 2).sum(1)
        return torch.exp(-r2 / (2 * MATCH_SIGMA ** 2)) * (1.0 - WHITE_COST * a / WHITE_MAX)

    def in_view(self, inside: torch.Tensor) -> torch.Tensor:
        """The share of this template's weight on pixels inside the picture, per crop (`inside`: (n, d))."""
        return (self.weight[None] * inside[:, self.pixels]).sum(1) / self.weight.sum().clamp_min(1e-6)

    def score(self, crops: torch.Tensor, inside: torch.Tensor | None = None, least: float | None = None) -> torch.Tensor:
        """Share (0..1) of this template that each of the crops (n, 3, d)
        reproduces. Per pixel: the colour difference after the best blend
        towards white, through a Gaussian tolerance. `inside` (n, d) marks
        the pixels that lie in the picture: a sprite at the picture's edge is
        judged by the part of it that is in view, and not at all (-1) when
        less than `least` (`MIN_IN_VIEW`) of the template's weight is."""
        k = self.match(crops)
        total = self.weight.sum().clamp_min(1e-6)
        if inside is None:
            return (k * self.weight[None]).sum(1) / total
        weight = self.weight[None] * inside[:, self.pixels]
        in_view = weight.sum(1)
        least = MIN_IN_VIEW if least is None else least
        return torch.where(in_view >= least * total, (k * weight).sum(1) / in_view.clamp_min(1e-6),
                           torch.full_like(in_view, -1.0))


def screened(template: Template, crops: torch.Tensor, stride: int, limit: float) -> torch.Tensor:
    """`template.sampled(stride).score(crops)`, computed only where a quicker
    look (every `ROUGH`-th of those pixels) comes within `ROUGH_SLACK` of
    `limit`; the other crops keep the quick look's score, or just under the
    limit where that is lower. Most anchors look nothing like most templates."""
    fine = template.sampled(stride)
    if len(fine.pixels) < ROUGH * ROUGH_PIXELS:
        return fine.score(crops)
    out = template.sampled(stride * ROUGH).score(crops)
    rows = torch.nonzero(out >= limit - ROUGH_SLACK)[:, 0]
    out.clamp_(max=limit - 1e-3)
    if len(rows):
        out[rows] = fine.score(crops[rows])
    return out


def _masked_median(values: torch.Tensor, use: torch.Tensor) -> torch.Tensor:
    """Median over dim 0 of `values` (m, c, d) using only the rows where
    `use` (m, d) is set (at least one row per pixel must be)."""
    m, c, d = values.shape
    v = torch.where(use[:, None, :] > 0, values, torch.tensor(float("nan")))
    return torch.nanmedian(v, dim=0).values


def _by_picture(crops: torch.Tensor, maps: torch.Tensor, use: torch.Tensor,
                sources: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sightings of one wall put together picture by picture: per picture the
    median sprite map (pictures, d) and the median colour (pictures, 3, d; nan
    where the picture does not show the pixel), and the middle one of those
    colours (3, d)."""
    nan, per, look = torch.tensor(float("nan")), [], []
    for name in sorted(set(sources)):
        rows = [i for i, s in enumerate(sources) if s == name]
        per.append(torch.nan_to_num(torch.nanmedian(torch.where(use[rows] > 0, maps[rows], nan), dim=0).values, nan=0.0))
        look.append(torch.nanmedian(torch.where(use[rows][:, None] > 0, crops[rows], nan), dim=0).values)
    return torch.stack(per), torch.stack(look), torch.nanmedian(torch.stack(look), dim=0).values


def grounds_differ(crops: torch.Tensor, maps: torch.Tensor, sources: list[str]) -> float:
    """How far apart the grounds of a level's pictures are, by its lone wall
    posts (open ground all round them): the RGB distance of the two pictures
    farthest from each other, over the pixels most pictures show as ground. 0 with too few pictures or too little ground to tell."""
    if len(set(sources)) < OTHER_GROUND_PICTURES:
        return 0.0
    per, look, _ = _by_picture(crops, maps, (crops.amax(dim=1) > 0.004).float(), sources)
    ground = per.median(dim=0).values < 0.25
    if int(ground.sum()) < GROUND_SEEN:
        return 0.0
    apart = (look[:, None] - look[None]).norm(dim=2)[:, :, ground].nanmedian(dim=2).values
    return float(apart.nan_to_num(0.0).max())


def build_template(key: ExemplarKey, crops: torch.Tensor, maps: torch.Tensor, unhidden: torch.Tensor,
                   clear: torch.Tensor, sources: list[str] | None = None, differ: bool = False) -> Template:
    """Merge the sightings of one key: crops (m, 3, d), sprite maps (m, d),
    and the two clear maps (m, d) of `clear_maps`.

    Per pixel the colour is the median over the sightings that show it and
    the weight is how well those agree, times how surely the pixel is not
    ground. With many sightings every one of them counts as showing every
    pixel: what stands behind or in front differs from sighting to sighting
    and loses by disagreement. With a few, a pixel is "shown" when nothing in
    front could hide it. With one or two, agreement proves little (a wall
    ring behind a cannon can look the same twice), so only pixels that no
    other sprite could reach at all count.

    `sources` (which picture each sighting is from; walls): a wall that has
    the colour of some pictures' ground (the olive stone of level 20 on a war
    map's sand) is taken for ground there, but not in the pictures whose
    ground is another colour. What a share of the pictures (`OTHER_GROUND`)
    shows to be no ground is the wall's own, if it looks the same in all. And
    where the pictures' grounds plainly differ (`differ`: `grounds_differ` of
    the level's lone posts), what has one colour in every picture is neither ground nor a shadow on it: the dark body
    of a lone level 20 post passes for a shadow in each picture by itself. (On
    much the same ground it proves nothing: four of the five pictures of level
    10 are on war sand, and walls were then found on bare sand.)"""
    m, _, d = crops.shape
    # What lies outside the picture is black in the crop: that part of the sighting shows nothing.
    inside = (crops.amax(dim=1) > 0.004).float()
    shown = inside * (1.0 if m >= MANY else (unhidden if m >= 3 else clear))
    clear = clear * inside
    n = shown.sum(0)                                                       # (d,)
    use = torch.where((n >= 1)[None, :], shown, inside)
    use = torch.where((use.sum(0) >= 1)[None, :], use, torch.ones_like(use))
    colour = _masked_median(crops, use) if m > 2 else (crops * use[:, None, :]).sum(0) / use.sum(0)[None]
    dev2 = ((crops - colour[None]) ** 2).sum(1)                            # (m, d)
    agree = (torch.exp(-dev2 / (2 * AGREE_SIGMA ** 2)) * use).sum(0) / use.sum(0)
    sprite = _masked_median(maps[:, None, :], use)[0] if m > 2 else (maps * use).sum(0) / use.sum(0)
    pictures = sorted(set(sources)) if sources is not None and key.name == "wall" and m >= MANY else []
    if len(pictures) >= OTHER_GROUND_PICTURES:
        per, look, middle = _by_picture(crops, maps, use, sources)
        ranked = per.sort(dim=0, descending=True).values
        sprite = torch.maximum(sprite, ranked[max(2, round(OTHER_GROUND * len(pictures))) - 1])
        if differ and key.variant >= 0:
            off = torch.nan_to_num(((look - middle[None]) ** 2).sum(1), nan=0.0).amax(dim=0)   # in the picture it fits worst
            known = (~look.isnan().any(dim=1)).sum(0) >= OTHER_GROUND_PICTURES
            sprite = torch.maximum(sprite, torch.exp(-off / (2 * AGREE_SIGMA ** 2)) * known)
    trust = torch.where(n >= min(m, 2), 1.0, torch.where(n >= 1, 0.5, 0.0)) * (inside.sum(0) >= 1)
    if m >= MANY and key.name != "wall":          # (walls do not count as in each other's way: `clear_maps`)
        # What stands around a building is not always random: X-Bows are nearly always walled in, and the ring of walls
        # agreed better than the bow. So the sightings where no other sprite reaches a pixel must show the same there.
        n_clear = clear.sum(0)
        alone = (torch.exp(-dev2 / (2 * AGREE_SIGMA ** 2)) * clear).sum(0) / n_clear.clamp_min(1.0)
        same = (alone / agree.clamp_min(1e-6)).clamp_max(1.0) ** 2
        veto = torch.where(n_clear >= 2, same, torch.where(n_clear >= 1, (UNSEEN_ALONE + same) / 2, UNSEEN_ALONE))
        trust = torch.where(n_clear < m / 2, trust * veto, trust)          # mostly alone: agreement says enough
    weight = sprite ** 2 * agree ** 2 * trust
    pixels = torch.nonzero(weight >= MIN_WEIGHT)[:, 0]
    support = float(weight[pixels].sum()) / d
    if len(pixels) < 8:                                                    # nothing certain at all: use what there is
        weight = (sprite ** 2 * agree ** 2).clamp_min(MIN_WEIGHT)
        pixels = torch.arange(d)
    return Template(key, pixels, colour[:, pixels].contiguous(), weight[pixels].contiguous(), m, support)


# Buildings whose sprite shows a setting the simulator models (`Placement.mode`):
# each mode gets its own templates (variant 1 + index), and the mode of a parsed
# one is read by comparing them (`ExemplarLibrary.read_modes`).
MODES: dict[str, tuple[str, ...]] = {
    "x_bow": ("ground", "ground_and_air"),
    "inferno_tower": ("single", "multi"),
    # A tall tower, or a low one with a wide gun. Merged into one template the two looks left the low one unfound:
    # all three of level 3 (TH18) were missed with their own picture left out, two are found now and the mode read.
    "multi_gear_tower": ("long_range", "fast_attack"),
}
MODE_MARGIN = 0.03       # a mode is read when its best template beats the other modes' by this much


def mode_variant(name: str, mode: str | None) -> int:
    modes = MODES.get(name, ())
    return modes.index(mode) + 1 if mode in modes else 0


def _variant(name: str, x: int, y: int, size: int, by_tile: dict, mode: str | None = None) -> int:
    if size != 1:
        return mode_variant(name, mode)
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
    part: float = 1.0     # below MIN_IN_VIEW: the picture's edge leaves that share of the sprite to judge by


@dataclass
class ExemplarLibrary:
    """Every sighting of every labelled building, and the templates merged
    from them. Sightings are kept (not just the templates) so that one
    picture's can be left out again (`without`)."""

    frame: IsoFrame = IsoFrame(tile_w=32, tile_h=24)
    sizes: dict[str, int] = field(default_factory=dict)                  # footprint of every exemplar name
    keys: dict[int, list[ExemplarKey]] = field(default_factory=dict)      # per footprint size, one per sighting
    sources: dict[int, list[str]] = field(default_factory=dict)           # which picture each sighting came from
    crops: dict[int, torch.Tensor] = field(default_factory=dict)          # (m, 3, d)
    maps: dict[int, torch.Tensor] = field(default_factory=dict)           # (m, d) sprite maps
    unhidden: dict[int, torch.Tensor] = field(default_factory=dict)       # (m, d) 1 = no labelled sprite in front reaches the pixel
    clear: dict[int, torch.Tensor] = field(default_factory=dict)          # (m, d) 1 = no other labelled sprite at all does
    thresholds: dict[int, float] = field(default_factory=dict)
    grids: dict[str, np.ndarray] = field(default_factory=dict, compare=False)   # corners each picture was cut at (`from_labels`)
    _templates: dict[int, list[Template]] = field(default_factory=dict, repr=False, compare=False)
    _signatures: dict[str, dict[int, torch.Tensor]] = field(default_factory=dict, repr=False, compare=False)
    _shown: dict[int, dict[str, set[int]]] | None = field(default=None, repr=False, compare=False)

    DEFAULT_THRESHOLDS = {1: 0.5, 2: 0.5, 3: 0.45, 4: 0.45}

    # ------------------------------------------------------------ building

    def _frame_image(self, image, corners) -> torch.Tensor:
        img = to_iso_frame(unshaded(image), MapGeometry(corners), self.frame)
        return torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]

    def add(self, image, corners, layout: list[Placement], catalog: Catalog | None = None,
            source: str = "", shift: tuple[int, int] = (0, 0)) -> None:
        """Cut a sighting from every building of one labelled screenshot.
        `shift` (frame pixels) moves every cut: the label's grid may sit a
        fraction of a tile off (see `from_labels`). `image` may also be a
        frame image already (a tensor from `_frame_image`)."""
        catalog = catalog or building_catalog()
        img = image if corners is None else self._frame_image(image, corners)
        if img.shape[0] == 3:
            img = torch.cat([img, sprite_map(img, ground_colours(img, self.frame, layout, catalog))])
        by_tile = {(p.x, p.y): p.name for p in layout if p.name in catalog and catalog.size(p.name) == 1}
        groups: dict[int, list[Placement]] = {}
        for p in layout:
            if p.name in catalog:
                groups.setdefault(catalog.size(p.name), []).append(p)
        for size, items in groups.items():
            keys = self.keys.setdefault(size, [])
            sources = self.sources.setdefault(size, [])
            seen: dict[ExemplarKey, int] = {}
            keep = []
            whole = extract(img[:3], self.frame, size, [p.x for p in items], [p.y for p in items], shift)
            in_view = (whole.amax(dim=1) > 0.004).float().mean(dim=1)
            for i, p in enumerate(items):
                key = ExemplarKey(p.name, int(p.level), _variant(p.name, p.x, p.y, size, by_tile, p.mode))
                if seen.get(key, 0) >= PER_SOURCE or in_view[i] < PART_IN_VIEW:
                    continue
                seen[key] = seen.get(key, 0) + 1
                self.sizes[p.name] = size
                keys.append(key)
                sources.append(source)
                keep.append(i)
            if not keep:
                continue
            c = extract(img, self.frame, size, [items[i].x for i in keep], [items[i].y for i in keep], shift)
            kept = [items[i] for i in keep]
            unhidden, clear = clear_maps(self.frame, layout, catalog, kept, size)
            for store, rows in ((self.crops, c[:, :3]), (self.maps, c[:, 3]), (self.unhidden, unhidden),
                                (self.clear, clear)):
                prev = store.get(size)
                store[size] = rows if prev is None else torch.cat([prev, rows])
        self._templates.clear()
        self._signatures.clear()
        self._shown = None

    @classmethod
    def from_labels(cls, labels, catalog: Catalog | None = None, frame: IsoFrame | None = None,
                    align: int = ALIGN_ROUNDS) -> "ExemplarLibrary":
        """A library from labelled screenshots. The grids of the labels are
        each a few hundredths of a tile off in their own direction and up to
        1% in size, which blurs the templates (0.2 tiles at the map's edges);
        so after a first build every picture's grid is fitted (`label_fit`)
        to where its buildings agree best with the templates of all the other
        pictures, and the library is cut again. The labels stay as they are:
        `grids` has the fitted corners."""
        catalog = catalog or building_catalog()
        base = cls(frame=frame) if frame else cls()
        grids = [np.asarray(label.corners, dtype=np.float64) for label in labels]

        def cut(k: int) -> torch.Tensor:
            img = base._frame_image(labels[k].load_image(), grids[k])
            return torch.cat([img, sprite_map(img, ground_colours(img, base.frame, labels[k].layout, catalog))])

        def build() -> "ExemplarLibrary":
            lib = cls(frame=base.frame)
            for label, img in zip(labels, frames):
                lib.add(img, None, label.layout, catalog, source=label.image_name)
            return lib

        frames = [cut(k) for k in range(len(labels))]
        lib = build()
        for _ in range(align if len(labels) > 2 else 0):
            fits = np.array([lib.label_fit(img[:3], label.layout, catalog, source=label.image_name)
                             for label, img in zip(labels, frames)])
            fits -= fits.mean(axis=0)                    # keep the pictures centred as a group
            moved = [k for k in range(len(labels))
                     if abs(fits[k, 2]) * N * base.frame.tile_w / 2 >= 0.5 or np.abs(fits[k, :2]).max() >= 0.5]
            if not moved:
                break
            for k in moved:
                grids[k] = base._regrid(grids[k], *fits[k])
                frames[k] = cut(k)
            lib = build()
        lib.grids = {label.image_name: grid for label, grid in zip(labels, grids)}
        return lib

    def label_fit(self, frame_img: torch.Tensor, layout: list[Placement], catalog: Catalog,
                  source: str) -> tuple[float, float, float]:
        """The shift (frame pixels) and growth of a labelled picture's grid
        that bring its buildings onto this library's templates of their type:
        first one shift for all (`layout_shift`), then each building on its
        own around it (`fit_places`)."""
        shift = self.layout_shift(frame_img, layout, catalog, source=source)
        at, places = [], []
        for size, by_group, items in self._foreign(layout, catalog, source):
            for g, ps in items.items() if size > 1 else ():
                for p in ps:
                    score = lambda dx, dy: max(float(t.sampled(2).score(
                        extract(frame_img, self.frame, size, [p.x], [p.y], (dx, dy)))[0]) for t in by_group[g])
                    place = self._best_shift(score, reach=4, centre=shift)
                    if score(*place) >= FIT_FLOOR:
                        at.append(self.frame.project(np.array([[p.x + size / 2, p.y + size / 2]]))[0] - self._middle())
                        places.append(place)
        if len(at) < FIT_LEAST:
            return float(shift[0]), float(shift[1]), 0.0
        sx, sy, grow, kept = fit_places(np.array(at), np.array(places, dtype=np.float64))
        return (sx, sy, grow) if kept >= FIT_LEAST else (float(shift[0]), float(shift[1]), 0.0)

    def _best_shift(self, total, reach: int = SHIFT_REACH, centre: tuple[int, int] = (0, 0)) -> tuple[int, int]:
        """Argmax of total(dx, dy) over whole-pixel shifts: every other pixel
        within `reach` of `centre`, then the neighbours of the best."""
        cx, cy = centre
        coarse = {(cx + dx, cy + dy): total(cx + dx, cy + dy)
                  for dx in range(-reach, reach + 1, 2) for dy in range(-reach, reach + 1, 2)}
        bx, by = max(coarse, key=lambda k: (coarse[k], -abs(k[0] - cx) - abs(k[1] - cy)))
        fine = {(bx + dx, by + dy): total(bx + dx, by + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)}
        fine[(bx, by)] = coarse[(bx, by)]
        return max(fine, key=lambda k: (fine[k], -abs(k[0]) - abs(k[1])))

    def _foreign(self, layout: list[Placement], catalog: Catalog, source: str | None):
        """Per footprint size: the templates of each (name, level) that are
        mostly made of other pictures' sightings than `source`'s, and the
        buildings of `layout` they can judge."""
        for size in self.keys:
            own: dict[ExemplarKey, int] = {}
            for key, src in zip(self.keys[size], self.sources[size]):
                if source is not None and src == source:
                    own[key] = own.get(key, 0) + 1
                    if size == 1:
                        generic = ExemplarKey(key.name, key.level, -1)
                        own[generic] = own.get(generic, 0) + 1
            by_group: dict[tuple[str, int], list[Template]] = {}
            for t in self.templates(size):
                if own.get(t.key, 0) * OWN_SHARE <= t.sightings:
                    by_group.setdefault((t.key.name, t.key.level), []).append(t)
            items: dict[tuple[str, int], list[Placement]] = {}
            for p in layout:
                if p.name in catalog and catalog.size(p.name) == size and (p.name, int(p.level)) in by_group:
                    items.setdefault((p.name, int(p.level)), []).append(p)
            yield size, by_group, items

    def layout_shift(self, frame_img: torch.Tensor, layout: list[Placement], catalog: Catalog | None = None,
                     source: str | None = None) -> tuple[int, int]:
        """The shift (frame pixels) of a labelled picture at which its
        buildings agree best with this library's templates of their type.
        With `source` (the picture is in the library itself): only the
        templates that are mostly made of other pictures' sightings count."""
        catalog = catalog or building_catalog()
        jobs = []                                   # (size, xs, ys, templates) per (name, level)
        for size, by_group, items in self._foreign(layout, catalog, source):
            for g, ps in items.items():
                ps = ps[::max(1, len(ps) // ALIGN_PER_TYPE)]
                jobs.append((size, np.array([p.x for p in ps]), np.array([p.y for p in ps]), by_group[g]))
        if not jobs:
            return (0, 0)

        def total(dx: int, dy: int) -> float:
            out = 0.0
            for size, xs, ys, templates in jobs:
                crops = extract(frame_img, self.frame, size, xs, ys, (dx, dy))
                best = torch.stack([t.score(crops) for t in templates]).max(dim=0).values
                out += float(best.sum()) * (1 if size == 1 else 3)
            return out

        return self._best_shift(total)

    def without(self, source: str) -> "ExemplarLibrary":
        """The same library minus the sightings cut from one picture (to test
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
            out.clear[size] = self.clear[size][keep]
            out.unhidden[size] = self.unhidden[size][keep]
            for key in out.keys[size]:
                out.sizes[key.name] = size
        return out

    def __len__(self) -> int:
        return sum(len(k) for k in self.keys.values())

    def describe(self) -> str:
        per: dict[tuple[str, int], int] = {}
        for keys in self.keys.values():
            for key in keys:
                per[(key.name, key.level)] = per.get((key.name, key.level), 0) + 1
        return ", ".join(f"{n} L{l} x{c}" for (n, l), c in sorted(per.items()))

    # -------------------------------------------------------------- saving

    def save(self, path: str | Path) -> None:
        """Write the library. It holds crops of game art: keep it out of git."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "exemplars",
            "version": 2,
            "frame": {"tile_w": self.frame.tile_w, "tile_h": self.frame.tile_h,
                      "headroom": self.frame.headroom, "margin": self.frame.margin},
            "sizes": dict(self.sizes),
            "keys": {s: [[k.name, k.level, k.variant] for k in ks] for s, ks in self.keys.items()},
            "sources": {s: list(v) for s, v in self.sources.items()},
            "crops": {s: (t * 255).round().to(torch.uint8) for s, t in self.crops.items()},
            "maps": {s: (t * 255).round().to(torch.uint8) for s, t in self.maps.items()},
            "clear": {s: t.to(torch.uint8) for s, t in self.clear.items()},
            "unhidden": {s: t.to(torch.uint8) for s, t in self.unhidden.items()},
            "thresholds": dict(self.thresholds),
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "ExemplarLibrary":
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.get("version") != 2:
            raise ValueError(f"{path} was written by an older parser: rebuild it with scripts/train_parser.py")
        return cls(frame=IsoFrame(**d["frame"]), sizes=dict(d["sizes"]),
                   keys={int(s): [ExemplarKey(*k) for k in ks] for s, ks in d["keys"].items()},
                   sources={int(s): list(v) for s, v in d["sources"].items()},
                   crops={int(s): t.float() / 255 for s, t in d["crops"].items()},
                   maps={int(s): t.float() / 255 for s, t in d["maps"].items()},
                   clear={int(s): t.float() for s, t in d["clear"].items()},
                   unhidden={int(s): t.float() for s, t in d["unhidden"].items()},
                   thresholds={int(s): float(t) for s, t in d["thresholds"].items()})

    def levels_shown(self, th: int | None) -> dict[str, set[int]]:
        """The levels of every piece in the library's pictures of town hall
        `th` (a picture's town hall is the one labelled in it): name ->
        levels. Empty when the library has no picture of that town hall.

        A piece whose art does not change at a town hall keeps its old level
        in the labels (seeking air mines are level 4 in every Town Hall 14
        and 15 label, though Town Hall 15 allows 5), so what the labelled
        pictures of a town hall show is a better guess at a level that could
        not be read than the town hall's maximum (`rules.judge_levels`)."""
        if self._shown is None:
            hall: dict[str, int] = {}
            for keys, sources in zip(self.keys.values(), self.sources.values()):
                for key, source in zip(keys, sources):
                    if key.name == "town_hall":
                        hall[source] = key.level
            shown: dict[int, dict[str, set[int]]] = {}
            for keys, sources in zip(self.keys.values(), self.sources.values()):
                for key, source in zip(keys, sources):
                    if source in hall:
                        shown.setdefault(hall[source], {}).setdefault(key.name, set()).add(key.level)
            self._shown = shown
        return self._shown.get(th, {}) if th is not None else {}

    def colour_signatures(self, name: str) -> dict[int, torch.Tensor]:
        """Per level of `name` (one-tile pieces: walls), the colour signature
        (`colour_signature`) of all its sightings together."""
        if name not in self._signatures:
            out = {}
            size = self.sizes.get(name)
            if size is not None:
                keys = self.keys[size]
                for level in sorted({k.level for k in keys if k.name == name}):
                    idx = [i for i, k in enumerate(keys) if k.name == name and k.level == level]
                    out[level] = colour_signature(self.crops[size][idx], self.maps[size][idx])
            self._signatures[name] = out
        return self._signatures[name]

    # ------------------------------------------------------------ matching

    def _other_looks(self, size: int, main: Template, idx: list[int]) -> list[Template]:
        """Further looks of one building (a geared-up tower, an X-Bow facing
        the other way, the banners of different heroes): among the sightings
        its main template matches badly, the largest group that agrees with
        one of its members makes a template, then the next, while a group
        shows up in two pictures or more. (Two in one picture can agree on
        what stands around them.) One-tile pieces are many and small: a look of
        theirs needs `MANY` sightings and `VARIANT_SUPPORT`. Walls get none:
        a second look of a wall is mostly another way of joining, and fits the
        tiles beside a run as well as the run (TH9 walls lost 14 points)."""
        least, support = (MANY, VARIANT_SUPPORT) if size == 1 else (2, MIN_SUPPORT)

        def build(rows: list[int]) -> Template:
            return build_template(main.key, self.crops[size][rows], self.maps[size][rows], self.unhidden[size][rows],
                                  self.clear[size][rows])

        def pictures(rows: list[int]) -> int:
            return len({self.sources[size][i] for i in rows})

        odd = [i for i, v in zip(idx, main.score(self.crops[size][idx])) if v < LOOK_ODD]
        looks: list[Template] = []
        if len(odd) < 2:
            return looks
        alike = torch.stack([build([i]).score(self.crops[size][odd]) for i in odd]) >= LOOK_SAME
        alike |= torch.eye(len(odd), dtype=torch.bool)
        left = torch.ones(len(odd), dtype=torch.bool)
        while len(looks) < LOOKS_MOST and int(left.sum()) >= least:
            groups = [[odd[j] for j in torch.nonzero(row & left)[:, 0].tolist()] if free else [] for row, free in zip(alike, left)]
            rows = max(groups, key=lambda g: (pictures(g), len(g)))
            if pictures(rows) < 2 or len(rows) < least:
                break
            look = build(rows)
            fits = look.score(self.crops[size][odd]) >= LOOK_SAME
            if look.support >= support and float(look.score(self.crops[size][rows]).mean()) >= LOOK_SAME:
                looks.append(look)
                left &= ~fits
            left &= ~torch.tensor([i in rows for i in odd])
        return looks

    def templates(self, size: int) -> list[Template]:
        """The templates of one footprint size: one per (name, level,
        variant: wall joins, or a building's mode), plus for one-tile pieces one per (name, level) merged from
        all its variants (variant -1: what every wall piece of a level has in
        common, whatever it joins). A template with hardly any pixels to
        compare is left out when its (name, level) has a better one that can
        stand in for it."""
        if size not in self._templates:
            groups: dict[ExemplarKey, list[int]] = {}
            for i, key in enumerate(self.keys[size]):
                groups.setdefault(key, []).append(i)
                if size == 1:
                    groups.setdefault(ExemplarKey(key.name, key.level, -1), []).append(i)
            of = lambda idx: [self.sources[size][i] for i in idx]
            differ = {key.level for key, idx in groups.items() if key.name == "wall" and key.variant == 0
                      and grounds_differ(self.crops[size][idx], self.maps[size][idx], of(idx)) >= GROUNDS_DIFFER}
            built = [build_template(key, self.crops[size][idx], self.maps[size][idx], self.unhidden[size][idx],
                                    self.clear[size][idx], of(idx), key.name == "wall" and key.level in differ)
                     for key, idx in sorted(groups.items(), key=lambda t: (t[0].name, t[0].level, t[0].variant))]
            looks = []           # beside the main template, never in its place
            for t in built:      # a second look (a geared-up tower, an X-Bow facing the other way) gets its own template
                if t.sightings >= MANY and t.key.name != "wall" and (size > 1 or t.key.variant < 0):
                    looks += self._other_looks(size, t, groups[t.key])
            # Ways of joining are held to VARIANT_SUPPORT, or to half the best one's support where a level has none
            # much above it. A fixed cut-off alone is a cliff: level 9 and 10 walls have 0.01 to 0.13, so one variant
            # at 0.101 used to displace sixteen at 0.03 to 0.099, and at 0.099 all seventeen stayed.
            best: dict[tuple[str, int], float] = {}
            for t in built:
                if t.key.variant > 0 and t.sightings >= MANY:
                    best[(t.key.name, t.key.level)] = max(best.get((t.key.name, t.key.level), 0.0), t.support)
            ok = lambda t: (t.support >= MIN_SUPPORT if t.key.variant <= 0 or size > 1 else
                            t.support >= min(VARIANT_SUPPORT, best.get((t.key.name, t.key.level), 0.0) / 2)
                            and t.sightings >= MANY)
            # Good templates stand in for the weak ones of their level only when they cover it: the merged one does,
            # and so do ways of joining that hold most of the level's pieces. A crossing is no stand-in for a run.
            total, held = Counter(), Counter()
            for t in built:
                g = (t.key.name, t.key.level)
                if t.key.variant >= 0:
                    total[g] += t.sightings
                if ok(t):
                    held[g] += len(self.keys[size]) if t.key.variant < 0 else t.sightings
            solid = {g for g in held if size > 1 or held[g] >= STAND_IN * total[g]}
            self._templates[size] = [t for t in built if ok(t) or (t.key.name, t.key.level) not in solid] + looks
        return self._templates[size]

    def match_groups(self, image, corners, align: bool = True, allowed=None) -> "MatchMaps":
        """Score every anchor tile against every template, per footprint size,
        and keep the best template of each (name, level).

        `allowed(name, level)`, when given, limits the templates that are
        tried (the levels a town hall permits): fewer templates, less time,
        and nothing to confuse with what cannot be there.

        An anchor whose crop is cut by the picture's edge is scored on the
        part in view; one that is mostly outside keeps score -1.

        Coarse to fine: every anchor is first scored in place against every
        template on a sample of its pixels (every `COARSE_STRIDE`-th). From
        the best matches the offset of the whole picture is estimated (the
        grid is rarely exact to a tenth of a tile, and the templates are
        sharper than that), each judged by the templates of its own best
        (name, level) only. Then only the (anchor, name and level) pairs
        whose coarse score reaches `FINE_FLOOR` are scored on all pixels at
        that offset (after a second coarse pass there), and the promising
        ones a couple of pixels off in each direction as well. Anchors cut
        by the picture's edge are always scored in full. The rest keep their
        coarse score: they lie far below anything the decoder accepts.

        The picture is matched with the shading along its top and bottom
        edges taken out (`shading.unshaded`). A building the picture's edge
        leaves less than `MIN_IN_VIEW` of (down to `MIN_LITTLE` of a
        template, `LITTLE_IN_VIEW` of its crop) is scored on what shows, and
        `MatchMaps.part` says how little that was."""
        src = unshaded(image)
        src = torch.cat([src, torch.ones_like(src[:1])])           # 4th channel: "inside the picture"
        img = to_iso_frame(src, MapGeometry(corners), self.frame)
        img, inside = img[:3], img[3:]
        img = torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]
        out = MatchMaps()
        work = {}
        for size in self.keys:
            templates = [t for t in self.templates(size) if allowed is None or allowed(t.key.name, t.key.level)]
            if not templates:
                continue
            groups = sorted({(t.key.name, t.key.level) for t in templates})
            gindex = {g: i for i, g in enumerate(groups)}
            tgroup = [gindex[(t.key.name, t.key.level)] for t in templates]
            n = N - size + 1
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            xs, ys = gx.ravel(), gy.ravel()
            view = extract(inside, self.frame, size, xs, ys)[:, 0].mean(dim=1).numpy()
            seen = np.nonzero(view > PART_IN_VIEW)[0]
            work[size] = (templates, tgroup, groups, xs, ys, seen, view > 0.995, view)

        def score(size: int, sel: np.ndarray, shift, best: torch.Tensor | None = None,
                  pairs: np.ndarray | None = None, stride: int = 1, improve: bool = False) -> torch.Tensor:
            """Raise `best` (anchors, groups) to the scores of the anchors
            `sel` at `shift`; with `pairs` (anchors, groups) only where it is
            set, and with `improve` only where a quick look comes close to it."""
            templates, tgroup, groups, xs, ys, _, whole, _ = work[size]
            best = torch.full((len(xs), len(groups)), -1.0) if best is None else best
            for part in (sel[whole[sel]], sel[~whole[sel]]):          # wholly in the picture; cut by its edge
                cut = len(part) > 0 and not whole[part[0]]
                for start in range(0, len(part), 384):
                    idx = part[start:start + 384]
                    crops = extract(img, self.frame, size, xs[idx], ys[idx], shift)
                    mask = (extract(inside, self.frame, size, xs[idx], ys[idx], shift)[:, 0] > 0.995).float() if cut else None
                    for t, g in zip(templates, tgroup):
                        if pairs is None:
                            s = screened(t, crops, stride, FINE_FLOOR) if mask is None else t.sampled(stride).score(crops, mask)
                            best[idx, g] = torch.maximum(best[idx, g], s)
                            continue
                        t = t.sampled(stride)
                        rows = np.nonzero(pairs[idx, g])[0]
                        if improve and len(rows) and mask is None and len(t.pixels) >= ROUGH * ROUGH_PIXELS:
                            rough = t.sampled(ROUGH).score(crops[rows])
                            rows = rows[(rough > best[idx[rows], g] - IMPROVE_SLACK).numpy()]
                        if len(rows):
                            s = t.score(crops[rows], None if mask is None else mask[rows])
                            best[idx[rows], g] = torch.maximum(best[idx[rows], g], s)
            return best

        # 1. coarse, in place; 2. the whole picture's offset from the best matches; 3. in full there, and nearby
        coarse = {size: score(size, work[size][5], (0, 0), stride=COARSE_STRIDE) for size in work}
        top = {}
        for size, best in coarse.items():
            value, arg = best.max(dim=1)
            order = torch.argsort(value, descending=True)[:ALIGN_ANCHORS]
            order = order[value[order] >= RESCORE_FLOOR].numpy()
            pairs = np.zeros(tuple(best.shape), dtype=bool)
            pairs[order, arg[order].numpy()] = True
            top[size] = (order, pairs)

        def total(dx: int, dy: int) -> float:
            return sum(float(score(size, sel, (dx, dy), pairs=pairs)[sel].max(dim=1).values.sum()) * (1 if size == 1 else 3)
                       for size, (sel, pairs) in top.items() if len(sel))

        out.shift = self._best_shift(total) if align else (0, 0)
        for size, (templates, tgroup, groups, xs, ys, seen, whole, view) in work.items():
            if out.shift != (0, 0):          # a sprite a few pixels off its template scores far lower
                coarse[size] = score(size, seen, out.shift, stride=COARSE_STRIDE)
            pairs = (coarse[size] >= FINE_FLOOR).numpy()
            cut = np.zeros(len(xs), dtype=bool)
            cut[seen] = ~whole[seen]
            pairs[cut] = True                # partly in view: the sample may miss what is in view
            best = torch.where(torch.as_tensor(pairs), torch.tensor(-1.0), coarse[size])
            rows = np.nonzero(pairs.any(axis=1))[0]
            score(size, rows, out.shift, best, pairs)
            pairs = (best >= RESCORE_FLOOR).numpy()
            near = np.nonzero(pairs.any(axis=1))[0]
            for dx, dy in SHIFTS:
                score(size, near, (out.shift[0] + dx, out.shift[1] + dy), best, pairs, improve=True)
            part = None
            if size > 1:
                # Buildings with little in view (a third of the sprite, a fifth of the crop): scored on what is in
                # view, and marked so the decoder believes only a very good match (`rules.PART_SCORE`).
                little = np.nonzero((view > LITTLE_IN_VIEW) & ~whole)[0]
                little = little[(best[little] < 0).any(dim=1).numpy()] if len(little) else little
                if len(little):
                    part = torch.ones(tuple(best.shape))
                    for shift in [out.shift] + [(out.shift[0] + dx, out.shift[1] + dy) for dx, dy in SHIFTS]:
                        crops = extract(img, self.frame, size, xs[little], ys[little], shift)
                        mask = (extract(inside, self.frame, size, xs[little], ys[little], shift)[:, 0] > 0.995).float()
                        for t, g in zip(templates, tgroup):
                            new = t.score(crops, mask, least=MIN_LITTLE)
                            new = torch.where(part[little, g] < 1.0, new, torch.where(best[little, g] < 0, new, torch.tensor(-1.0)))
                            better = new > best[little, g]
                            best[little, g] = torch.where(better, new, best[little, g])
                            part[little, g] = torch.where(better, t.in_view(mask).clamp_max(MIN_IN_VIEW - 0.01), part[little, g])
            score_map = np.full((N, N, len(groups)), -1.0, dtype=np.float32)
            score_map[xs, ys] = best.numpy()
            out.groups[size], out.scores[size] = groups, score_map
            if part is not None:
                out.part[size] = np.ones((N, N, len(groups)), dtype=np.float32)
                out.part[size][xs, ys] = part.numpy()
        out.frame_img, out.inside = img, inside
        return out

    def _prober(self, image, corners, allowed=None):
        """A function (footprint size, frame shifts, pixel stride, every how
        many anchors) -> per shift, how well the picture answers there."""
        src = unshaded(image)
        src = torch.cat([src, torch.ones_like(src[:1])])
        img = to_iso_frame(src, MapGeometry(corners), self.frame)
        img, inside = img[:3], img[3:]
        img = torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]

        def probe(size: int, shifts, stride: int, every: int = 1, floor: float = PHASE_FLOOR) -> np.ndarray:
            """How far the best matches rise above `floor`, summed over the anchors, per shift."""
            sums = np.zeros(len(shifts))
            templates = [t for t in self.templates(size)
                         if allowed is None or allowed(t.key.name, t.key.level)]
            n = N - size + 1
            gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            xs, ys = gx.ravel(), gy.ravel()
            whole = extract(inside, self.frame, size, xs, ys)[:, 0].min(dim=1).values.numpy() > 0.995
            xs, ys = xs[whole][::every], ys[whole][::every]
            if not templates or not len(xs):
                return sums
            for k, shift in enumerate(shifts):
                best = torch.zeros(len(xs))
                for start in range(0, len(xs), 512):
                    crops = extract(img, self.frame, size, xs[start:start + 512], ys[start:start + 512], shift)
                    for t in templates:
                        best[start:start + 512] = torch.maximum(best[start:start + 512], screened(t, crops, stride, floor))
                sums[k] = float((best - floor).clamp_min(0).sum())
            return sums

        return probe

    def stand(self, image, corners, every: int = 2) -> tuple[tuple[int, int], float]:
        """The phase (frame shift) at which the 3x3 buildings of the picture
        stand best on a grid's tiles, and how well: the best matches above
        `STAND_FLOOR`, summed (chance matches on a wrong grid are many, but
        few reach it). That falls off within 1% of the right tile size, so it
        tells a good grid from a bad one (`rules.settle_grid`); much quicker
        than `grid_phase`, which weighs every footprint size. `every`: the
        phase is looked for at every how many anchors (more is quicker)."""
        if 3 not in self.keys:
            return (0, 0), 0.0
        probe = self._prober(image, corners)
        hw, hh = self.frame.tile_w // 2, self.frame.tile_h // 4
        shifts = [(dx, dy) for dy in range(-hh, hh, SCAN_STEP[1]) for dx in range(-hw, hw, SCAN_STEP[0])]
        phase = shifts[int(np.argmax(probe(3, shifts, SCAN_STRIDE, every=every, floor=STAND_FLOOR)))]
        for step in (2, 1):
            around = [(phase[0] + dx, phase[1] + dy) for dx in (0, -step, step) for dy in (0, -step, step)]
            phase = around[int(np.argmax(probe(3, around, SCAN_STRIDE, every=every)))]
        return phase, float(probe(3, [phase], SCAN_STRIDE, floor=STAND_FLOOR)[0])

    def grid_phase(self, image, corners, allowed=None) -> tuple[tuple[int, int], list[float]]:
        """The phase of a picture's grid within one tile: the frame shift at
        which its buildings match best. A detected grid can be right in size
        and still a third or half a tile off (from town hall 12 on, the bright
        line along the middle of the walls draws it half a tile up or down);
        every sprite then falls between two anchors, out of reach of
        `match_groups`' offset search.

        The whole tile is scanned in small steps with the 3x3 buildings,
        counting only good matches: at the right phase dozens of buildings
        pass `STAND_FLOOR`, elsewhere next to nothing does. Where that is not
        clear (few buildings the library knows), a few probes with every
        footprint size decide, and only for a gain of `PHASE_GAIN`. Then the
        phase is closed in on to a pixel. Returns the shift (frame pixels) and
        the best matches' sums at no shift and at the best phase. Half a tile
        down is the same phase as half a tile up, so after a move the whole
        tiles have to be read again (`grid.whole_tiles`)."""
        probe = self._prober(image, corners, allowed)
        phase, totals = None, [0.0, 0.0]
        if 3 in self.keys:
            # (one tile along x is (tile_w / 2, tile_h / 2) in the frame, so half its height is enough)
            hw, hh = self.frame.tile_w // 2, self.frame.tile_h // 4
            scan = [(dx, dy) for dy in range(-hh, hh, SCAN_STEP[1]) for dx in range(-hw, hw, SCAN_STEP[0])]

            def beside(a: tuple[int, int], b: tuple[int, int]) -> bool:
                """Neighbouring steps of the scan, which goes round: a whole tile further is the same phase."""
                return any(abs(a[0] - b[0] + hw * (i - k)) <= SCAN_STEP[0] and abs(a[1] - b[1] + 2 * hh * (i + k)) <= SCAN_STEP[1]
                           for i in (-1, 0, 1) for k in (-1, 0, 1))

            for every in (2, 1):
                found = probe(3, scan, SCAN_STRIDE, every=every, floor=STAND_FLOOR)
                j = int(np.argmax(found))
                away = [v for v, at in zip(found, scan) if not beside(at, scan[j])]
                if found[j] >= PHASE_SURE and found[j] >= PHASE_CLEAR * max(away):
                    phase, totals = scan[j], [float(found[scan.index((0, 0))]), float(found[j])]
                    break
        if phase is None:
            # `match_groups` searches SHIFT_REACH px around the grid it is given: from these, any offset is in its
            # reach. Half a tile along one axis only is not probed: a quarter reaches it.
            qx, qy = self.frame.tile_w // 8, self.frame.tile_h // 8
            phases = [(0, 0), (qx, qy), (-qx, qy), (qx, -qy), (-qx, -qy), (0, self.frame.tile_h // 2)]
            found = sum((probe(size, phases, PHASE_STRIDE) * (1 if size == 1 else 3) for size in self.keys),
                        np.zeros(len(phases)))
            k = int(np.argmax(found))
            phase = phases[k] if found[k] > found[0] * PHASE_GAIN else (0, 0)
            totals = [float(found[0]), float(max(found[k], found[0]))]
            if 3 not in self.keys:
                return phase, totals
        for step in (3, 2, 1):
            around = [(phase[0] + dx, phase[1] + dy) for dx in (0, -step, step) for dy in (0, -step, step)]
            phase = around[int(np.argmax(probe(3, around, SCAN_STRIDE)))]
        return phase, totals

    def beyond(self, image, corners, floor: float = BEYOND_FLOOR) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
        """3x3 buildings seen in the picture on the grid of `corners`, whether
        or not they stand on the 44 x 44 field it puts there: (x, y, score) of
        those wholly on the field, and of those that are not. A building off
        the field means the grid is whole tiles out of place."""
        src = unshaded(image)
        src = torch.cat([src, torch.ones_like(src[:1])])
        templates = [t for t in self.templates(3) if t.sightings >= 3]
        tiles = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=np.float64)
        seen: dict[tuple[int, int], float] = {}
        n = N - 2
        gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        gx, gy = gx.ravel(), gy.ravel()
        for du, dv in ((0, 0), (-BEYOND, 0), (BEYOND, 0), (0, -BEYOND), (0, BEYOND)):
            img = to_iso_frame(src, MapGeometry(MapGeometry(corners).tile_to_pixel(tiles + (du, dv))), self.frame)
            img, inside = img[:3], img[3:]
            img = torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]
            want = extract(inside, self.frame, 3, gx, gy)[:, 0].min(dim=1).values.numpy() > 0.995
            want &= np.array([(int(x) + du, int(y) + dv) not in seen for x, y in zip(gx, gy)])
            xs, ys = gx[want], gy[want]
            best = torch.zeros(len(xs))
            for part in range(0, len(xs), 512):
                crops = extract(img, self.frame, 3, xs[part:part + 512], ys[part:part + 512])
                for t in templates:
                    best[part:part + 512] = torch.maximum(best[part:part + 512], screened(t, crops, COARSE_STRIDE, floor))
            seen.update({(int(x) + du, int(y) + dv): float(b) for x, y, b in zip(xs, ys, best)})
        kept: list[tuple[int, int, float]] = []
        for (x, y), score in sorted(seen.items(), key=lambda t: -t[1]):
            if score < floor:
                break
            if all(abs(x - a) >= 3 or abs(y - b) >= 3 for a, b, _ in kept):
                kept.append((x, y, score))
        on = [k for k in kept if min(k[:2]) >= 0 and max(k[:2]) + 3 <= N]
        return on, [k for k in kept if k not in on]

    def _middle(self) -> np.ndarray:
        """The map's centre in the frame."""
        return self.frame.project(np.array([[N / 2, N / 2]], dtype=np.float64))[0]

    def _regrid(self, corners, sx: float, sy: float, grow: float) -> np.ndarray:
        """`corners` with the grid scaled by 1 + grow about the map's centre
        and shifted by (sx, sy) frame pixels."""
        tiles = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=np.float64)
        moved = self._middle() + (self.frame.project(tiles) - self._middle()) * (1.0 + grow) + (sx, sy)
        back = np.linalg.inv(self.frame.tile_to_frame)
        return MapGeometry(corners).tile_to_pixel(moved @ back[:2, :2].T + back[:2, 2])

    def fit_grid(self, image, corners, allowed=None) -> tuple[np.ndarray, dict]:
        """Fit a grid's size and place to the 3x3 buildings standing on it.

        A grid whose tiles are 1% too wide is right in the middle of the map
        and half a tile off at its edges, and no shift of the whole picture
        mends that. So every building that matches well is moved about on its
        own to where it matches best, and the grid is scaled and shifted to
        those places (least squares, the outliers left out); a few rounds,
        because each brings buildings further out into reach. Returns the
        corners (as given, when the buildings do not answer better on the
        fitted grid) and what was found."""
        info = {"size": 1.0, "buildings": 0, "before": 0.0, "after": 0.0}
        start = np.asarray(corners, dtype=np.float64)
        if 3 not in self.keys:
            return start, info
        templates = [t for t in self.templates(3) if allowed is None or allowed(t.key.name, t.key.level)]
        src = unshaded(image)
        src = torch.cat([src, torch.ones_like(src[:1])])
        n = N - 2
        gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        gx, gy = gx.ravel(), gy.ravel()
        best_corners, best_total, size, corners = start, None, 1.0, start
        for _ in range(FIT_ROUNDS):
            img = to_iso_frame(src, MapGeometry(corners), self.frame)
            img, inside = img[:3], img[3:]
            img = torch.nn.functional.avg_pool2d(img[None], 3, stride=1, padding=1)[0]
            whole = extract(inside, self.frame, 3, gx, gy)[:, 0].min(dim=1).values.numpy() > 0.995
            xs, ys = gx[whole], gy[whole]
            score, which = torch.zeros(len(xs)), np.zeros(len(xs), dtype=int)
            near = np.zeros((len(xs), 2), dtype=int)
            for dx, dy in FIT_LOOK:
                for part in range(0, len(xs), 512):
                    crops = extract(img, self.frame, 3, xs[part:part + 512], ys[part:part + 512], (dx, dy))
                    for k, t in enumerate(templates):
                        s = screened(t, crops, SCAN_STRIDE, FIT_FLOOR)
                        rows = torch.nonzero(s > score[part:part + 512])[:, 0]
                        score[part + rows] = s[rows]
                        which[part + rows.numpy()] = k
                        near[part + rows.numpy()] = (dx, dy)
            found = []                                    # the best matches that do not overlap
            for i in torch.argsort(score, descending=True).tolist():
                if score[i] < FIT_FLOOR:
                    break
                if all(abs(xs[i] - xs[j]) >= 3 or abs(ys[i] - ys[j]) >= 3 for j in found):
                    found.append(i)
            if len(found) < FIT_LEAST:
                break
            places, total = np.zeros((len(found), 2)), 0.0
            for row, i in enumerate(found):
                t = templates[which[i]].sampled(COARSE_STRIDE)
                at = lambda dx, dy: float(t.score(extract(img, self.frame, 3, xs[i:i + 1], ys[i:i + 1], (dx, dy)))[0])
                total += max(at(0, 0) - PHASE_FLOOR, 0.0)
                places[row] = self._best_shift(at, reach=4, centre=tuple(near[i]))
            if best_total is None:
                info["before"] = total
            if best_total is None or total > best_total:
                best_corners, best_total, info["size"], info["buildings"] = corners, total, size, len(found)
            else:
                break
            at = self.frame.project(np.stack([xs[found] + 1.5, ys[found] + 1.5], axis=1)) - self._middle()
            sx, sy, grow, kept = fit_places(at, places)
            if kept < FIT_LEAST or (abs(grow) * N * self.frame.tile_w / 2 < 1.0 and max(abs(sx), abs(sy)) < 1.0):
                break
            corners = self._regrid(corners, sx, sy, grow)
            size *= 1.0 + grow
        info["after"] = best_total or 0.0
        return best_corners, info

    def read_modes(self, maps: "MatchMaps", layout: list[Placement]) -> dict[int, tuple[str | None, str]]:
        """The mode of every placed building that has modes (MODES), read by
        comparing the templates of each mode at its anchor (the picture's
        offset applied). Index in `layout` -> (mode or None, why). None: the
        library has no template for a mode, or the modes score within
        MODE_MARGIN of each other."""
        out = {}
        img = maps.frame_img
        if img is None:
            return out
        for i, p in enumerate(layout):
            modes = MODES.get(p.name)
            size = self.sizes.get(p.name)
            if not modes or size is None or size not in self.keys:
                continue
            per = {}
            crops = extract(img, self.frame, size, [p.x], [p.y], maps.shift)
            for t in self.templates(size):
                if t.key.name == p.name and t.key.level == p.level and t.key.variant > 0:
                    per[modes[t.key.variant - 1]] = max(per.get(modes[t.key.variant - 1], -1.0), float(t.score(crops)[0]))
            if not per:
                out[i] = (None, "the library has no sprite of its modes at this level")
                continue
            ranked = sorted(per, key=per.get, reverse=True)
            if len(ranked) == 1:
                out[i] = (None, f"the library knows only its {ranked[0]} mode at this level")
                continue
            lead = per[ranked[0]] - per[ranked[1]]
            if lead < MODE_MARGIN:
                out[i] = (None, f"{ranked[0]} and {ranked[1]} look alike here (scores within {lead:.2f})")
            else:
                out[i] = (ranked[0], f"{ranked[0]} ({per[ranked[0]]:.2f} against {per[ranked[1]]:.2f})")
        return out

    def bare_ground(self, maps: "MatchMaps", layout: list[Placement], catalog: Catalog | None = None) -> torch.Tensor | None:
        """(1, H, W) over the picture in the library's frame: 0 where it shows
        bare ground (`ground_colours` of the picture with `layout` on it), 1
        where something stands (`sprite_map`). None without the picture."""
        if maps.frame_img is None:
            return None
        return sprite_map(maps.frame_img, ground_colours(maps.frame_img, self.frame, layout, catalog or building_catalog()))

    def evidence(self, maps: "MatchMaps", layout: list[Placement], catalog: Catalog | None = None,
                 sprites: torch.Tensor | None = None, known: dict | None = None) -> dict[int, tuple[float, float]]:
        """What a placed piece's match really rests on. Index in `layout` ->
        (on ground, behind):

        * on ground: the share of its match (a template's matching pixels,
          by weight; the least over the templates of its name that match
          within `EVIDENCE_NEAR` of the best, whatever their level) that
          lies where this picture shows bare ground (`sprites`: the
          `bare_ground` of a layout; of `layout` if not given). A template
          whose colours are close to this picture's ground (a sandy training
          yard on dry grass, a trap labelled on the dark dirt of a war base's
          border) matches an empty tile well; such a match shows the ground.
        * behind: the share of its template (by weight) that lies on the
          sprite of a building of `layout` standing in front of it (that
          building's own template pixels of weight `SPRITE_WEIGHT` or more).
          A wall "seen" there is the top of the tower in front, or a
          collector's pipes.

        Pieces the library has no template of are left out. `known`: a
        dict the caller keeps between calls on one picture with the same
        `sprites`; pieces judged before (by name and place) are not matched again."""
        catalog = catalog or building_catalog()
        known = {} if known is None else known
        img = maps.frame_img
        if img is None:
            return {}
        _, fh, fw = img.shape
        inside = maps.inside if maps.inside is not None else torch.ones_like(img[:1])
        full = torch.cat([img, self.bare_ground(maps, layout, catalog) if sprites is None else sprites, inside])
        # 1. per piece: the reading (a template of its name, any level) that lies least on bare ground, among those
        #    that match about as well as the best. A wall of one level can match the ground beside a wall of another.
        seen: dict[int, tuple[Template, torch.Tensor, float]] = {}
        by_name: dict[str, list[int]] = {}
        for i, p in enumerate(layout):
            if (p.name, p.x, p.y) in known:
                seen[i] = known[(p.name, p.x, p.y)]
            elif self.sizes.get(p.name) in self.keys:
                by_name.setdefault(p.name, []).append(i)
        for name, idx in by_name.items():
            size = self.sizes[name]
            templates = [t for t in self.templates(size) if t.key.name == name]
            if not templates:
                continue
            crops = extract(full, self.frame, size, [layout[i].x for i in idx], [layout[i].y for i in idx], maps.shift)
            ground = 1.0 - crops[:, 3]                                                   # (n, d)
            score, share = [], []
            for t in templates:
                hit = t.weight[None] * crops[:, 4][:, t.pixels] * t.match(crops[:, :3])  # (n, k)
                total = (t.weight[None] * crops[:, 4][:, t.pixels]).sum(1).clamp_min(1e-6)
                score.append(hit.sum(1) / total)
                share.append((hit * ground[:, t.pixels]).sum(1) / hit.sum(1).clamp_min(1e-6))
            score, share = torch.stack(score), torch.stack(share)                        # (templates, n)
            share = torch.where(score >= score.max(dim=0).values[None] - EVIDENCE_NEAR, share, torch.tensor(2.0))
            least, arg = share.min(dim=0)
            for j, i in enumerate(idx):
                t = templates[int(arg[j])]
                seen[i] = known[(name, layout[i].x, layout[i].y)] = (t, crops[j, 4][t.pixels], float(least[j]))
        # 2. the front-most building sprite on every pixel of the frame, and how much of each piece lies behind one
        depth = np.full((fh, fw), -1.0, dtype=np.float32)
        where = {}
        for i, (t, _, _) in seen.items():
            p, size = layout[i], self.sizes[layout[i].name]
            mi, mj = _mask_index(size, self.frame)
            left, upper = _anchor_origin(self.frame, size, np.array([p.x]), np.array([p.y]))
            pixels = t.pixels.numpy()
            rows = np.clip(upper[0] + mi[pixels] + int(maps.shift[1]), 0, fh - 1)
            cols = np.clip(left[0] + mj[pixels] + int(maps.shift[0]), 0, fw - 1)
            where[i] = (rows, cols, p.x + p.y + size)
            if size > 1:
                own = (t.weight >= SPRITE_WEIGHT).numpy()
                np.maximum.at(depth, (rows[own], cols[own]), p.x + p.y + size)
        out = {}
        for i, (t, in_view, on_ground) in seen.items():
            rows, cols, front = where[i]
            w = t.weight * in_view
            hidden = torch.as_tensor(depth[rows, cols] > front)
            out[i] = (on_ground, float((w * hidden).sum() / w.sum().clamp_min(1e-6)))
        return out

    def candidates(self, image, corners, floor: float = 0.3) -> list[Candidate]:
        return self.match_groups(image, corners).candidates(floor)

    def threshold(self, size: int) -> float:
        return self.thresholds.get(size, self.DEFAULT_THRESHOLDS.get(size, 0.5))

    def all_thresholds(self, overrides: dict[int, float] | None = None) -> dict[int, float]:
        return {**{s: self.threshold(s) for s in self.keys}, **(overrides or {})}

    def parse(self, image, corners, thresholds: dict[int, float] | None = None) -> tuple[list[Placement], list[float]]:
        """Screenshot + map corners -> (layout, score of each placement),
        with the game's per-town-hall limits applied (see `rules.py`)."""
        from .rules import parse_with_rules
        dec = parse_with_rules(self, image, corners, thresholds=thresholds)
        return dec.layout, dec.scores


@dataclass
class MatchMaps:
    """What `ExemplarLibrary.match_groups` found: per footprint size, the score
    of every (name, level) at every anchor tile."""

    groups: dict[int, list[tuple[str, int]]] = field(default_factory=dict)
    scores: dict[int, np.ndarray] = field(default_factory=dict)     # (44, 44, groups) indexed [x, y, g]; -1 = not scored
    shift: tuple[int, int] = (0, 0)                                  # offset of the picture found by matching, frame pixels
    frame_img: torch.Tensor | None = field(default=None, repr=False)  # the picture in the library's frame (smoothed)
    inside: torch.Tensor | None = field(default=None, repr=False)     # (1, H, W) of that frame: 1 = inside the picture
    part: dict[int, np.ndarray] = field(default_factory=dict)        # per size, where the picture's edge leaves little of a
                                                                     # building: [x, y, g] the share of the template in view
                                                                     # (below MIN_IN_VIEW there; 1 elsewhere)

    def levels(self, name: str) -> list[int]:
        return sorted({lv for groups in self.groups.values() for n, lv in groups if n == name})

    def candidates(self, floor: float = 0.3, allowed=None, discount=None) -> list[Candidate]:
        """One candidate per anchor and building name: its best-scoring level.
        `allowed(name, level)` restricts which templates may be used (the
        levels a town hall permits); `discount(name, level)` is taken off
        their scores (levels that are unlikely in this picture)."""
        cands = []
        for size, groups in self.groups.items():
            score = self.scores[size]
            by_name: dict[str, list[int]] = {}
            for g, (name, level) in enumerate(groups):
                if allowed is None or allowed(name, level):
                    by_name.setdefault(name, []).append(g)
            for name, gs in by_name.items():
                sub = score[:, :, gs]
                if discount is not None:
                    sub = sub - np.array([discount(name, groups[g][1]) for g in gs], dtype=sub.dtype)
                best, arg = sub.max(axis=2), sub.argmax(axis=2)
                part = self.part.get(size)
                for x, y in zip(*np.nonzero(best >= floor)):
                    g = gs[int(arg[x, y])]
                    cands.append(Candidate(float(best[x, y]), name, groups[g][1], int(x), int(y), size,
                                           1.0 if part is None else float(part[x, y, g])))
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
