"""Find the map grid in a screenshot without any clicks.

`detect_grid(image)` returns the pixel positions of the map's four corners
(which usually lie outside the picture: layout screenshots are zoomed in on the
base). It works from the tile grid itself, in four steps:

1. Tile size. Walls, the two-tone grass checker and footprint patches all
   repeat along the two tile directions. The picture's autocorrelation along
   those directions therefore has a comb of peaks at whole numbers of tile
   steps; the comb's spacing is the length of one tile edge on screen.
2. Fine scale and phase. Straight edges that follow the tile directions
   (footprint patches, wall rows, checker squares) lie on tile lines. Their
   positions across the line, folded by one tile, pile up at one phase; the
   scale that makes the pile sharpest and the phase of the pile give the grid
   up to a whole number of tiles.
3. Whole-tile offset. The buildable 44x44 field is brighter than the land
   around it. Per tile-wide strip, along both axes, the median colour is
   compared with its neighbours'; the field's two ends in each axis are the
   lines where the strips turn bright and turn dark again. If both ends are
   in view they must be 44 tiles apart, which also double-checks the tile
   size. One visible end per axis is enough for the offset.
4. The smooth field (`_smooth_field`). The buildable field is smooth ground
   (the lawn's checker, the war base's sand); around it lie rough grass,
   rock and forest. Where a clear outline of smooth pixels is in view, the
   grid's field is fitted to it in whole-tile steps; if no position frames
   it, a grid at the outline's size (the tile pattern's estimate nearest
   it, else the sharpest fold of the tile lines near it, else the outline's
   own size and phase) is tried instead, and kept if it frames it.
   Brightness alone takes the wrong edge in the classic scenery, where a
   band of rough grass a few tiles wide, as bright as the lawn, lies
   between the field and the forest. A grid that leaves the smooth outline
   in view unframed is not `confident`.
5. The corners are tiles (0,0), (44,0), (44,44), (0,44) under that grid.

Every step above reads the size near one estimate at a time (the comb's,
the outline's). `lattice_grids` offers other readings from a scan of all
tile sizes at once (`lattice_scan`), and `lawn_grids` from the lawn's
outline; the buildings decide between them (`rules.settle_grid`).

Zoomed-out pictures (the Town Hall 6 and 7 screenshots show the whole field)
hold small sprites and a lot of straight scenery edges (paths, tree lines),
and steps 1-2 can lock on to a multiple or a fraction of the tile there. So
the whole field is also fitted directly as a bright diamond (`_whole_field`:
tile size and position that give the largest brightness step across all
four field edges at once). When that fit is clean and disagrees with steps
1-2 on the tile size, its size and phase are used, with the whole-tile
offset still read by step 3 nearby. A fit a little less even is still used
when the tile pattern is unclear and the lattice below folds clearly
sharper at the fit's size than at the pattern's.

In the classic scenery the bright ground runs a few tiles beyond the 44x44
field (the rough grass band), so the bright diamond can come out up to 14%
too big. The whole-field size is therefore checked against the picture's own
lattice (`_lattice_fold`): the strongest 5% of edge pixels, folded by one tile
along both tile directions, pile up sharpest at the true tile size. When that
size differs from the diamond's by more than 3% and folds clearly sharper, it
wins. Step 4 then places the field on the smooth ground. (Up to round 5 the
field was centred in the bright diamond instead, and five labels, three
Town Hall 7 ones among them, were made on grids 2-4 tiles off the smooth
field; they were moved onto it.) When the bright outline and the tile
pattern agree on the size to 3%, the lattice picks the finer of the two.

What this assumes about a screenshot (all true for the game's village and
war-base views, and for the synthetic renderer):

- the camera is the game's fixed orthographic view: tile edges run along
  (1, +-aspect) on screen with aspect about 0.75, no rotation, no perspective;
- there is enough grid-aligned structure to lock on to: a few wall rows or
  several buildings on their grass patches;
- for the whole-tile offset, at least one edge of the bright field per axis
  is inside the picture. If not, the layout is still right relative to itself
  but may be shifted by whole tiles; `GridEstimate.anchored` says which axes
  were pinned by a visible field edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from ..world import MAP_SIZE
from .geometry import TILE_CORNERS

N = MAP_SIZE
WORK_WIDTH = 1280
MIN_TILES_ACROSS = 24    # a picture is at least this many tile widths wide
MIN_EDGE_STEP = 12.0     # colour step (0..255 units) that counts as a field edge
SCALE_FACTORS = (1.0, 3 / 4, 4 / 3, 2 / 3, 3 / 2, 1 / 2, 2.0, 3 / 5, 5 / 3)


@dataclass
class GridEstimate:
    corners: np.ndarray               # (4, 2) pixels: top, right, bottom, left
    tile_w: float                     # pixels
    tile_h: float
    periodicity: float                # comb strength of the autocorrelation (0..1)
    sharpness: float                  # how tightly edges pile up on tile lines (0..1)
    anchored: tuple[bool, bool]       # was a field edge found for the x axis / y axis
    info: dict = field(default_factory=dict)

    @property
    def confident(self) -> bool:
        checked = self.info.get("smooth", {}).get("fits")
        if checked is not None:
            return bool(checked)              # the whole smooth field is in view: does the grid frame it?
        if self.info.get("whole_field", {}).get("trusted"):
            return True                       # the whole field's outline was found and fits
        return self.periodicity > 0.03 and self.sharpness > 0.05 and all(self.anchored)


# ------------------------------------------------------------- 1. tile size

def _ray_samples(ac: np.ndarray, lags: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Bilinear samples of a wrapped autocorrelation image along a ray."""
    hh, ww = ac.shape
    xs, ys = lags * dx, lags * dy
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    g = lambda yy, xx: ac[yy % hh, xx % ww]
    return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy)
            + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)


def _tile_edge_length(gray: Image.Image, aspect: float) -> tuple[float, float, dict]:
    """Length in work pixels of one tile edge, from the autocorrelation comb."""
    fine = np.asarray(gray.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    coarse = np.asarray(gray.filter(ImageFilter.GaussianBlur(8.0)), dtype=np.float32)
    a = fine - coarse
    h, w = a.shape
    spec = np.fft.rfft2(a, s=(2 * h, 2 * w))
    ac = np.fft.irfft2(np.abs(spec) ** 2, s=(2 * h, 2 * w))
    ac /= max(ac[0, 0], 1e-9)
    norm = math.hypot(1.0, aspect)
    dx, dy = 1.0 / norm, aspect / norm

    def ray(lags: np.ndarray) -> np.ndarray:
        return _ray_samples(ac, lags, dx, dy) + _ray_samples(ac, lags, -dx, dy)

    def comb(length: np.ndarray, harmonics: int = 4) -> np.ndarray:
        # Peak height above the midpoints between peaks. A smooth decay scores
        # zero, and so do half the true step (every other tooth is a gap) and
        # twice the true step (the midpoints are teeth as well).
        total = np.zeros_like(length)
        for k in range(1, harmonics + 1):
            total += ray(k * length) - 0.5 * (ray((k - 0.5) * length) + ray((k + 0.5) * length))
        return total / (2 * harmonics)

    # Tile widths from w/90 to w/24: a layout screenshot shows the whole base,
    # so a tile is never wider than that (the most zoomed-in pictures, at Town
    # Hall 3, have tiles of w/32). Allowed wider, the comb locked on to the
    # wall compartments, four tiles across, in some Town Hall 9-10 pictures.
    lo, hi = w / 90 * norm / 2, w / MIN_TILES_ACROSS * norm / 2
    lengths = np.arange(lo, hi, 0.1)
    c = comb(lengths)
    # A tooth of the comb is a peak. At the ends of the range the score can
    # also be largest without one (a slow trend when the tile is small and
    # the picture holds little that repeats): those are not candidates.
    peak = np.zeros(len(c), dtype=bool)
    peak[1:-1] = (c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])
    length = float(lengths[int(np.argmax(np.where(peak, c, -np.inf)))]) if peak.any() \
        else float(lengths[int(np.argmax(c))])
    fine_l = np.arange(length - 0.3, length + 0.3, 0.01)
    cf = comb(fine_l)
    return float(fine_l[int(np.argmax(cf))]), float(cf.max()), {}


# -------------------------------------------------- 2. fine scale and phase

def _ground_mask(rgb: np.ndarray, tol: float = 60.0) -> np.ndarray:
    """Pixels whose colour is near the field's (the picture's median colour).
    Grass, the darker patches under buildings and the checker all pass;
    walls and buildings mostly do not."""
    ref = np.median(rgb[::4, ::4].reshape(-1, 3), axis=0)
    return np.linalg.norm(rgb - ref, axis=2) < tol


def _line_edges(rgb: np.ndarray, aspect: float, length: float, keep: float = 0.06):
    """Points on long straight ground edges that follow each tile direction.

    For each of the two directions: the colour derivative across the line,
    averaged (with its sign) along the line over about one tile edge, so grass
    texture cancels and straight edges remain. Only edges with ground on both
    sides count: those are the outlines of the patches under buildings and
    the checker squares, which lie exactly on tile lines. (Edges of walls and
    buildings are also periodic, but sit at art-dependent places inside a
    tile.) Returns for each family the pixel coordinates and weights of the
    strongest `keep` fraction."""
    gy, gx = np.gradient(rgb, axis=(0, 1))
    ground = _ground_mask(rgb).astype(np.float32)
    norm = math.hypot(1.0, aspect)
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    out = []
    half = max(length * 0.5, 4.0)
    steps = np.arange(-half, half + 0.01, 2.0)
    for sgn in (1, -1):
        tx, ty = sgn / norm, aspect / norm               # along the line
        g = gx * (-ty) + gy * tx                         # across the line
        acc = np.zeros_like(g)
        shifts = {(int(round(s * ty)), int(round(s * tx))) for s in steps}
        for sy, sx in shifts:
            acc += np.roll(g, (sy, sx), axis=(0, 1))
        r = np.sqrt(((acc / len(shifts)) ** 2).sum(2))
        # Ground on both sides, a few pixels across the line (normal = (-ty, tx)).
        side = max(int(round(length * 0.12)), 3)
        oy, ox = int(round(side * tx)), int(round(-side * ty))
        both = np.roll(ground, (oy, ox), axis=(0, 1)) * np.roll(ground, (-oy, -ox), axis=(0, 1))
        r = r * both
        thr = float(np.quantile(r, 1 - keep))
        m = r > max(thr, 1e-6)
        wgt = np.minimum(r[m], 3 * thr) - thr
        out.append((xx[m].astype(np.float64), yy[m].astype(np.float64), wgt / max(wgt.sum(), 1e-9)))
    return out


def _fold(edges, a: float, b: float) -> tuple[complex, complex]:
    """First Fourier coefficient of the edge positions folded by one tile.
    Family 0 follows +x tile steps (a, b): those are lines of constant tile y.
    Family 1 follows +y tile steps (-a, b): lines of constant tile x."""
    (x0, y0, w0), (x1, y1, w1) = edges
    zy = (w0 * np.exp(2j * np.pi * ((-x0 / a + y0 / b) / 2))).sum()
    zx = (w1 * np.exp(2j * np.pi * ((x1 / a + y1 / b) / 2))).sum()
    return zx, zy


def _refine_scale(edges, a0: float, aspect: float, span: float = 0.05) -> tuple[float, complex, complex]:
    """Best half tile width within +-span of a0 (the aspect is the game's constant)."""
    best = (-1.0, a0)
    for rel in (span / 5, span / 20, span / 80, span / 320):
        centre = best[1]
        for i in range(-5, 6):
            a = centre * (1 + i * rel)
            zx, zy = _fold(edges, a, a * aspect)
            if abs(zx) + abs(zy) > best[0]:
                best = (abs(zx) + abs(zy), a)
    a = best[1]
    zx, zy = _fold(edges, a, a * aspect)
    return a, zx, zy


def _scan_scale(edges, a0: float, aspect: float, reach: float) -> tuple[float, complex, complex]:
    """Sharpest fold of the tile-line edges for half tile widths within
    +-reach of a0, in fine steps (no simple fraction of the tile lies that
    close, so the fold cannot alias)."""
    sharp = lambda z: min(abs(z[0]), abs(z[1]))
    best = None
    for k in np.arange(1 - reach, 1 + reach + 1e-9, 0.004):
        z = _fold(edges, a0 * k, a0 * k * aspect)
        if best is None or sharp(z) > sharp(best[1]):
            best = (k, z)
    k0 = best[0]
    for k in np.arange(k0 - 0.004, k0 + 0.0041, 0.0005):
        z = _fold(edges, a0 * k, a0 * k * aspect)
        if sharp(z) > sharp(best[1]):
            best = (k, z)
    return a0 * best[0], best[1][0], best[1][1]


def _pick_octave(edges, a0: float, aspect: float) -> tuple[float, complex, complex]:
    """The autocorrelation can lock on to twice the tile when a base has few
    walls (the checker's squares are two tiles wide). Edges on tile lines fold
    sharply for the true tile and for any fraction of it, but not for a
    multiple: if halving the tile makes the fold much sharper, halve it."""
    full = _refine_scale(edges, a0, aspect)
    half = _refine_scale(edges, a0 * 0.5, aspect)
    sharp = lambda c: min(abs(c[1]), abs(c[2]))
    return half if sharp(full) < 0.6 * sharp(half) else full


# ---------------------------------------------------- 3. whole-tile offset

def _strip_medians(rgb: np.ndarray, coord: np.ndarray, min_count: int = 150):
    """Median colour of each tile-wide strip. Returns (first strip index,
    medians (n, 3), valid mask)."""
    idx = np.floor(coord).astype(np.int64).ravel()
    lo = int(idx.min())
    idx -= lo
    n = int(idx.max()) + 1
    order = np.argsort(idx, kind="stable")
    counts = np.bincount(idx, minlength=n)
    starts = np.concatenate([[0], np.cumsum(counts)])
    flat = rgb.reshape(-1, 3)[order]
    med = np.zeros((n, 3))
    for i in range(n):
        if counts[i] >= min_count:
            med[i] = np.median(flat[starts[i]:starts[i + 1]], axis=0)
    return lo, med, counts >= min_count


def _edge_steps(med: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per tile line i (between strips i-1 and i): how strongly the strips
    get brighter (`up`) or darker (`down`) across it. The colour change over
    one strip counts fully, the change over two strips half (the field fades
    a little towards its edge, which spreads the step)."""
    n = len(med)
    lum = med.mean(axis=1)
    up, down = np.zeros(n + 1), np.zeros(n + 1)
    for i in range(1, n):
        if not (valid[i] and valid[i - 1]):
            continue
        d = float(np.linalg.norm(med[i] - med[i - 1]))
        sgn = lum[i] - lum[i - 1]
        if 2 <= i < n - 1 and valid[i - 2] and valid[i + 1]:
            wide = 0.5 * (med[i] + med[i + 1]) - 0.5 * (med[i - 1] + med[i - 2])
            d += 0.5 * float(np.linalg.norm(wide))
            sgn += wide.mean()
        if sgn > 0:
            up[i] = d
        else:
            down[i] = d
    return up, down


def _field_span(lo: int, med: np.ndarray, valid: np.ndarray, near: int | None = None,
                reach: int = 2) -> tuple[int, float, str]:
    """Strip index of tile 0 along one axis, from the field's edges.

    The field starts at the line where the strips turn bright and ends,
    exactly 44 tiles later, at the line where they turn dark again. Every
    candidate position is scored by the two steps together; when one end is
    outside the picture only the visible end counts, at half weight, so a
    matching pair always beats a single stronger step (such as the tree line
    further out). With `near`, only tile-0 positions within `reach` strips
    of it are considered. Returns (strip index, score, ends seen)."""
    up, down = _edge_steps(med, valid)
    n = len(med)
    best = (0.0, 0, "none")
    for i in range(-N + 1, n):
        if near is not None and abs(i + lo - near) > reach:
            continue
        low = up[i] if 0 < i < n else 0.0
        high = down[i + N] if 0 < i + N < n else 0.0
        both = low >= MIN_EDGE_STEP and high >= MIN_EDGE_STEP
        total = (low + high) if both else 0.5 * max(low, high)
        if total > best[0]:
            best = (total, i, "both" if both else ("low" if low > high else "high"))
    return best[1] + lo, float(best[0]), best[2]


# ------------------------------------------- whole field in view (zoomed out)

FIELD_BAND = 2           # tiles on each side of a field edge whose brightness is compared
FIELD_CONTRAST = 17.0    # mean brightness step (0..255) every field edge must show to trust the fit
FIELD_EVEN_LOOSE = 0.7   # ... or this share, when the lattice of strong edges also prefers the outline's size
FIELD_EVEN = 0.8         # ... and the weakest edge must reach this share of the mean
FIELD_AGREE = 0.03      # relative tile size within which the outline and the tile pattern agree
FIELD_PATTERN = 0.5      # ... and beyond it, how well a clear tile pattern must line up at the outline's size
FIELD_PATTERN_CLEAR = 0.2   # fold strength (see `_fold`) from which the tile pattern counts as clear


def _diamond_fit(lum: np.ndarray, xx: np.ndarray, yy: np.ndarray, a: float, aspect: float,
                 sub: int, step: int, near: tuple[float, float] | None = None,
                 phase: tuple[float, float] = (0.0, 0.0), reach: int | None = None) -> tuple[float, float, float, float]:
    """The 44 x 44 field as a bright diamond, at half tile width `a` (work
    pixels): over all field positions (in steps of 1/`sub` tile), the mean
    brightness step across the four field edges (`lum` sampled every `step`
    pixels) (a band of `FIELD_BAND`
    tiles inside against one outside). Only positions where every edge is
    mostly in the picture count. Returns (mean step, weakest step, u, v):
    the field's tile (0, 0) lies at (u, v) in the picture's own tile
    coordinates, u = (x / a + y / b) / 2 and v = (-x / a + y / b) / 2.
    `near` (u, v) limits the search to field positions within a tile of it;
    `phase` (u, v) moves the positions tried off whole multiples of 1/sub;
    `reach` (cells, default `sub`: one tile) is how far from `near` to look."""
    b = a * aspect
    iu = np.floor(((xx / a + yy / b) / 2 - phase[0]) * sub).astype(np.int64)
    iv = np.floor(((-xx / a + yy / b) / 2 - phase[1]) * sub).astype(np.int64)
    u0, v0 = int(iu.min()), int(iv.min())
    iu -= u0
    iv -= v0
    nu, nv = int(iu.max()) + 1, int(iv.max()) + 1
    size, band = N * sub, FIELD_BAND * sub
    pad = band + size
    shape = (nu + 2 * pad, nv + 2 * pad)
    idx = (iu + pad) * shape[1] + (iv + pad)
    s = np.bincount(idx, weights=lum, minlength=shape[0] * shape[1]).reshape(shape)
    c = np.bincount(idx, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float64)
    integral_s = np.zeros((shape[0] + 1, shape[1] + 1))
    integral_c = np.zeros_like(integral_s)
    integral_s[1:, 1:] = s.cumsum(0).cumsum(1)
    integral_c[1:, 1:] = c.cumsum(0).cumsum(1)
    # field origins (in padded cells) that keep every band inside the padded array
    lo_u, hi_u, lo_v, hi_v = band, shape[0] - size - band + 1, band, shape[1] - size - band + 1
    if near is not None:
        cu = int(round((near[0] - phase[0]) * sub)) - u0 + pad
        cv = int(round((near[1] - phase[1]) * sub)) - v0 + pad
        r = sub if reach is None else reach
        lo_u, hi_u = max(lo_u, cu - r), min(hi_u, cu + r + 1)
        lo_v, hi_v = max(lo_v, cv - r), min(hi_v, cv + r + 1)
        if lo_u >= hi_u or lo_v >= hi_v:
            return -1.0, -1.0, 0.0, 0.0
    ou, ov = np.meshgrid(np.arange(lo_u, hi_u), np.arange(lo_v, hi_v), indexing="ij")
    need = 0.4 * band * size * (2 * a * b / step ** 2) / sub ** 2     # samples a band holds when wholly in view

    def mean(r0, r1, c0, c1):
        total = integral_s[r1, c1] - integral_s[r0, c1] - integral_s[r1, c0] + integral_s[r0, c0]
        count = integral_c[r1, c1] - integral_c[r0, c1] - integral_c[r1, c0] + integral_c[r0, c0]
        return total / np.maximum(count, 1.0), count >= need

    steps = []
    for inner, outer in (((ou, ou + band), (ou - band, ou)), ((ou + size - band, ou + size), (ou + size, ou + size + band))):
        mi, ki = mean(inner[0], inner[1], ov, ov + size)
        mo, ko = mean(outer[0], outer[1], ov, ov + size)
        steps.append(np.where(ki & ko, mi - mo, np.nan))
    for inner, outer in (((ov, ov + band), (ov - band, ov)), ((ov + size - band, ov + size), (ov + size, ov + size + band))):
        mi, ki = mean(ou, ou + size, inner[0], inner[1])
        mo, ko = mean(ou, ou + size, outer[0], outer[1])
        steps.append(np.where(ki & ko, mi - mo, np.nan))
    steps = np.stack(steps)
    total = steps.mean(axis=0)
    if not np.isfinite(total).any():
        return -1.0, -1.0, 0.0, 0.0
    k = np.unravel_index(int(np.nanargmax(total)), total.shape)
    return (float(total[k]), float(steps[(slice(None),) + k].min()),
            (ou[k] - pad + u0) / sub + phase[0], (ov[k] - pad + v0) / sub + phase[1])


def _samples(rgb: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brightness (or the value of a one-channel map), x and y of every
    `step`-th pixel in both directions."""
    hh, ww = rgb.shape[:2]
    yy, xx = np.mgrid[0:hh:step, 0:ww:step]
    part = rgb[::step, ::step]
    return ((part if part.ndim == 2 else part.mean(axis=2)).ravel().astype(np.float64),
            xx.ravel().astype(np.float64), yy.ravel().astype(np.float64))


def _whole_field(rgb: np.ndarray, aspect: float) -> tuple[float, float, float, float, float]:
    """Tile size and position from the field's outline, for pictures that
    show the whole 44 x 44 field (zoomed out). Coarse scan of the tile size
    at half-tile positions, then the best few again in finer steps.
    Returns (half tile width a, field origin u, v in tiles, mean edge step,
    weakest edge step), all in work pixels / tiles."""
    ww = rgb.shape[1]
    samples = [_samples(rgb, 5) + (5,), _samples(rgb, 2) + (2,)]
    coarse = []
    for tw in np.exp(np.arange(np.log(ww / 75), np.log(ww / 34), 0.012)):
        fit = _diamond_fit(*samples[0][:3], tw / 2, aspect, 2, samples[0][3])
        coarse.append((fit[0] + fit[1], tw, fit[2:]))     # every edge should show: mean plus weakest step
    coarse.sort(key=lambda t: -t[0])
    best = None
    for _, tw, near in coarse[:3]:
        for t in tw * np.exp(np.arange(-0.012, 0.0121, 0.004)):
            fit = _diamond_fit(*samples[1][:3], t / 2, aspect, 4, samples[1][3], near)
            if best is None or fit[0] + fit[1] > best[0][0] + best[0][1]:
                best = (fit, t)
    (score, weakest, u, v), tw = best
    return tw / 2, u, v, score, weakest


# ------------------------------------------------------------ smooth field

SMOOTH_TEX = 4.5         # fine texture (grey levels) below which a pixel counts as smooth ground
SMOOTH_CONTRAST = 25.0   # mean step in smooth share (percent) every outline edge must show ...
SMOOTH_EVEN = 0.5       # ... with the weakest edge at least this share of the mean ...
EDGE_PLENTY = 1.5        # ... the mean counted as at most this many times the step asked for (`_clear_outline`)
SMOOTH_RATIO = 1.015     # tile size / the smooth outline's (the outline comes out a little small: 1.004-1.044 on the labels)
SMOOTH_TOL = 0.04        # ... and how far from that a tile size may be
FOLD_CLEAR = 0.05        # fold strength from which the tile lines set the size and phase
SMOOTH_SHARE = 0.6       # ... and at the grid's own size, this share of the outline's own step


def _smoothness(work: Image.Image) -> np.ndarray:
    """100 where the picture is smooth (fine texture: the grey level's
    distance from a 2-pixel blur of itself, smoothed, below `SMOOTH_TEX`)."""
    gray = work.convert("L")
    fine = np.asarray(gray, dtype=np.float32) - np.asarray(gray.filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)
    scaled = Image.fromarray(np.clip(np.abs(fine) * 4.0, 0, 255).astype(np.uint8))      # quarter grey levels
    tex = np.asarray(scaled.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 4.0
    return np.where(tex < SMOOTH_TEX, 100.0, 0.0)


def _clear_outline(mean: float, weakest: float, contrast: float) -> bool:
    """Is a fitted outline (`_diamond_fit`'s mean and weakest edge step) the
    field's? Every edge must show, the weakest at least `SMOOTH_EVEN` of the
    mean. But an edge that is plain in itself is not made doubtful by sharper
    ones: a row of buildings along one side of the field halves that edge's
    step and leaves the others as they are (th12_defence_155: 21 of a mean of
    53, and the picture was read at the wrong size). So a mean beyond
    `EDGE_PLENTY` times `contrast` asks no more of the weakest edge."""
    return mean >= contrast and weakest >= SMOOTH_EVEN * min(mean, EDGE_PLENTY * contrast)


def _smooth_field(work: Image.Image, aspect: float, a: float, ux: float, uy: float, pattern, edges, sc: float):
    """Check and correct a grid (half tile width `a`, tile 0 at picture tile
    coordinates (ux, uy)) against the outline of the smooth field. Returns
    (a, ux, uy, info); info["fits"] is True when the grid frames the whole
    smooth field, False when the whole field is in view and it does not,
    and None when there is nothing to check against (no clear smooth
    outline, or the field the grid puts there is not wholly in view).

    The grid's field is fitted to the smooth map at the grid's size and
    phase, in whole-tile steps. When no position frames it, and the tile
    size disagrees with the outline's, the size is replaced by the tile
    pattern's estimate (any of the simple fractions tried) closest to the
    outline's, else the sharpest fold of the tile lines near it, else the
    outline's own size and phase; the new grid is kept if it frames the
    field."""
    smooth = _smoothness(work)
    info: dict = {"fits": None}
    sa, su, sv, sscore, sweak = _whole_field(smooth, aspect)
    outline = _clear_outline(sscore, sweak, SMOOTH_CONTRAST)
    info["outline"] = {"tile_w": 2 * sa / sc, "step": sscore, "weakest": sweak, "clear": bool(outline)}
    if not outline:
        return a, ux, uy, info                      # no smooth field stands out: nothing to check against
    lum, xx, yy = _samples(smooth, 2)

    def fit(a: float, ux: float, uy: float):
        phase = (ux % 1.0, uy % 1.0)
        here = _diamond_fit(lum, xx, yy, a, aspect, 1, 2, near=(ux, uy), phase=phase, reach=0)
        best = _diamond_fit(lum, xx, yy, a, aspect, 1, 2, phase=phase)
        return here, best

    def good(f) -> bool:
        return _clear_outline(f[0], f[1], SMOOTH_CONTRAST) and f[0] >= SMOOTH_SHARE * sscore

    here, best = fit(a, ux, uy)
    target = SMOOTH_RATIO * sa
    if not (best[0] >= 0 and good(best)):
        near = [c for c in pattern if abs(c[0] / target - 1.0) <= SMOOTH_TOL and abs(c[0] / a - 1.0) > 0.005]
        if near:
            a2, zx, zy = min(near, key=lambda c: abs(c[0] / target - 1.0))
        else:
            a2, zx, zy = _scan_scale(edges, target, aspect, SMOOTH_TOL)
        if min(abs(zx), abs(zy)) >= FOLD_CLEAR:
            pu, pv = np.angle(zx) / (2 * np.pi), np.angle(zy) / (2 * np.pi)
        else:
            a2, pu, pv = target, su % 1.0, sv % 1.0
        # tile 0 where the outline's centre puts it, on the phase found
        sb, b2 = sa * aspect, a2 * aspect
        org = np.array([sa * (su - sv), sb * (su + sv) + N * sb]) - np.array([0.0, N * b2])
        u0, v0 = (org[0] / a2 + org[1] / b2) / 2, (-org[0] / a2 + org[1] / b2) / 2
        ux2, uy2 = round(u0 - pu) + pu, round(v0 - pv) + pv
        here2, best2 = fit(a2, ux2, uy2)
        if best2[0] >= 0 and good(best2):
            info["rescaled"] = (2 * a / sc, 2 * a2 / sc)
            a, ux, uy, here, best = a2, ux2, uy2, here2, best2
    info["fit"] = {"here": here[:2], "best": best[:2]}
    if best[0] >= 0 and good(best):
        info["fits"] = True
        info["moved"] = (int(round(best[2] - ux)), int(round(best[3] - uy)))
        ux, uy = best[2], best[3]
    elif here[0] >= 0:
        info["fits"] = good(here)       # the grid's field is in view, and it does not frame the smooth ground
    return a, ux, uy, info


def whole_tiles(image: Image.Image, corners: np.ndarray, reach: int = 1) -> tuple[int, int]:
    """How many whole tiles (along x, along y) a grid of the right tile size
    and phase has to move to frame the field: the best position within
    `reach` tiles, by the outline of the smooth ground, or by that of the
    lawn's colour where that one is clearer; (0, 0) when neither is in view.
    For a grid whose phase was corrected after `detect_grid` (which read the
    whole tiles at the wrong phase)."""
    work, sc = _work(image)
    c = np.asarray(corners, dtype=np.float64) * sc
    a, b = float(np.ptp(c[:, 0])) / (2 * N), float(np.ptp(c[:, 1])) / (2 * N)
    ux, uy = (c[0, 0] / a + c[0, 1] / b) / 2, (-c[0, 0] / a + c[0, 1] / b) / 2
    found = []
    for field, contrast in ((_smoothness(work), SMOOTH_CONTRAST), (_lawn(work), LAWN_CONTRAST)):
        mean, weakest, u, v = _diamond_fit(*_samples(field, 2), a, b / a, 1, 2, near=(ux, uy),
                                           phase=(ux % 1.0, uy % 1.0), reach=reach)
        if _clear_outline(mean, weakest, contrast):
            found.append((mean, int(round(u - ux)), int(round(v - uy))))
    return max(found)[1:] if found else (0, 0)


def best_frame(image: Image.Image, corners: np.ndarray, moves: list[tuple[int, int]]) -> tuple[int, int]:
    """Of several whole-tile moves of a grid, the one at which the field it
    draws is framed best by the smooth ground and the lawn's colour together
    (the nearest one, when neither says anything). A clearing in the forest
    can be as smooth as the field, or as green, but it has no buildings on
    it: `moves` are those at which the buildings found stand on the field."""
    work, sc = _work(image)
    c = np.asarray(corners, dtype=np.float64) * sc
    a, b = float(np.ptp(c[:, 0])) / (2 * N), float(np.ptp(c[:, 1])) / (2 * N)
    ux, uy = (c[0, 0] / a + c[0, 1] / b) / 2, (-c[0, 0] / a + c[0, 1] / b) / 2
    samples = [_samples(m, 4) for m in (_smoothness(work), _lawn(work))]

    def framed(move: tuple[int, int]) -> float:
        near = ux + move[0], uy + move[1]
        fits = [_diamond_fit(*m, a, b / a, 1, 4, near=near, phase=(ux % 1.0, uy % 1.0), reach=0) for m in samples]
        return sum(max(f[0], 0.0) for f in fits)

    return max(moves, key=lambda m: (round(framed(m), 1), -abs(m[0]) - abs(m[1])))


RIM_FIELD = (10.0, 5.0)  # a tile row is bare of field when at most this share (percent) of it is lawn / smooth ground ...
RIM_ALIKE = 15.0         # ... and its mean colour is this close (0..255, the widest channel) to the two rows beyond it
RIM_STEP = 20.0          # the lawn or the smooth ground must end this sharply (percent) one row further in
RIM_MARGIN = 4           # tiles left out at both ends of a row (the field's corners)
RIM_SEEN = 0.3           # share of a row that must be in the picture


def rim_tiles(image: Image.Image, corners: np.ndarray) -> tuple[int, int]:
    """(-1, -1) when a grid stands one tile too low, else (0, 0): the last
    tile row inside BOTH of its lower edges is bare of field and looks like
    the rows outside, and the lawn or the smooth ground ends sharply one row
    further in.

    The outline fits (`_diamond_fit`) compare two-tile bands across all four
    edges. Along the two upper edges the outermost rows are hidden by
    whatever stands on the next rows (sprites rise up the picture), so a
    wall ring one tile inside the field's edge, as bases that fill the whole
    field have from Town Hall 16 on, makes those edges look a tile further
    in, and the fit takes the grid one tile down (th16_defence_87: every
    piece one tile off). Along the lower edges nothing hides the ground: the
    field ends where the lawn does. On the 77 labelled pictures the last row
    of a right grid is never bare (smooth share 8 and more on both axes)."""
    work, sc = _work(image)
    c = np.asarray(corners, dtype=np.float64) * sc
    a, b = float(np.ptp(c[:, 0])) / (2 * N), float(np.ptp(c[:, 1])) / (2 * N)
    hh, ww = work.size[1], work.size[0]
    yy, xx = np.mgrid[0:hh, 0:ww]
    px, py = (xx.ravel() + 0.5 - c[0, 0]) / a, (yy.ravel() + 0.5 - c[0, 1]) / b
    tx, ty = (px + py) / 2, (py - px) / 2                       # tile coordinates of every work pixel
    rgb = np.asarray(work.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32).reshape(-1, 3)
    lawn, smooth = _lawn(work).ravel(), _smoothness(work).ravel()
    need = RIM_SEEN * (N - 2 * RIM_MARGIN) * 2 * a * b
    for along, across in ((tx, ty), (ty, tx)):
        inside = (across > RIM_MARGIN) & (across < N - RIM_MARGIN)
        rows = [inside & (along >= k) & (along < k + 1) for k in range(N - 2, N + 2)]      # two rows in, two rows out
        if min(int(r.sum()) for r in rows) < need:
            return 0, 0
        last = rows[1]
        beyond = (rgb[rows[2]].mean(axis=0) + rgb[rows[3]].mean(axis=0)) / 2
        bare = (lawn[last].mean() <= RIM_FIELD[0] and smooth[last].mean() <= RIM_FIELD[1]
                and float(np.abs(rgb[last].mean(axis=0) - beyond).max()) <= RIM_ALIKE)
        step = max(lawn[rows[0]].mean() - lawn[last].mean(), smooth[rows[0]].mean() - smooth[last].mean())
        if not (bare and step >= RIM_STEP):
            return 0, 0
    return -1, -1


# ------------------------------------------------------------ the lawn's colour

LAWN_TOL = 20.0          # a pixel is lawn when every channel is this close to the ground's commonest colour
LAWN_CONTRAST = 14.0     # mean step in lawn share (percent) an outline must show
LAWN_RATIO = (0.985, 1.075)   # tile size / the lawn outline's (0-3% on the labels; more under a crowded base)
LAWN_FOLD = 1.5          # how much sharper than at the usual size the strong edges must fold at a size worth trying
LAWN_SIZES = 2           # sizes offered at most, the sharpest first ...
LAWN_APART = 0.015       # ... at least this far apart


def _work(image: Image.Image) -> tuple[Image.Image, float]:
    img = image.convert("RGB")
    sc = WORK_WIDTH / img.width
    return img.resize((WORK_WIDTH, max(int(round(img.height * sc)), 8)), Image.BILINEAR), sc


def _lawn(work: Image.Image) -> np.ndarray:
    """100 where the picture has the colour of the field's ground: the
    commonest colour of its middle part."""
    rgb = np.asarray(work.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    hh, ww = rgb.shape[:2]
    middle = rgb[int(hh * 0.15):int(hh * 0.85), ww // 4:3 * ww // 4].reshape(-1, 3)
    q = (middle // 12).astype(np.int64) @ np.array([10000, 100, 1])
    values, counts = np.unique(q, return_counts=True)
    colour = middle[q == values[np.argmax(counts)]].mean(axis=0)
    return np.where(np.abs(rgb - colour).max(axis=2) < LAWN_TOL, 100.0, 0.0)


def lawn_grids(image: Image.Image, aspect: float = 0.75) -> list[np.ndarray]:
    """Other readings of the grid, independent of `detect_grid`'s: the
    field's place from the outline of the lawn's colour, the tile size from
    the sharpest folds of the picture's strong edges near the outline's size.
    Buildings all over the field leave little smooth ground, and
    `detect_grid` can then settle on a wrong size (town hall 11 and up in the
    home scenery); the lawn's colour still shows between them. Corners in
    picture pixels; none where no outline or no clear fold is found. The
    phase within a tile is as rough as the outline's; the sprites settle it
    (`rules.settle_grid`)."""
    work, sc = _work(image)
    a, u, v, step, weakest = _whole_field(_lawn(work), aspect)
    if not _clear_outline(step, weakest, LAWN_CONTRAST):
        return []
    centre = np.array([a * (u - v), a * aspect * (u + v + N)])
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    sizes = a * np.arange(LAWN_RATIO[0], LAWN_RATIO[1], 0.0025)
    folds = np.array([_lattice_strength(gray, centre, size, aspect) for size in sizes])
    out = []
    for k in np.argsort(-folds):
        if folds[k] < LAWN_FOLD * float(np.median(folds)) or len(out) == LAWN_SIZES:
            break
        if all(abs(sizes[k] / size - 1.0) >= LAWN_APART for size in out):
            out.append(sizes[k])
    return [(centre + N * size * np.array([[0, -aspect], [1, 0], [0, aspect], [-1, 0]])) / sc for size in out]


def _lawn_centre(work: Image.Image, aspect: float) -> np.ndarray | None:
    """The centre (work pixels) of the lawn colour's outline, None when it is not clear."""
    a, u, v, step, weakest = _whole_field(_lawn(work), aspect)
    if not _clear_outline(step, weakest, LAWN_CONTRAST):
        return None
    return np.array([a * (u - v), a * aspect * (u + v + N)])


# ------------------------------------------------------- the wide lattice scan

SCAN_MIN = 0.04          # fold strength from which a size of the wide lattice scan is offered as a reading of the grid
SCAN_APART = 0.04        # ... when it is this far (relative) from the grid's own size and from a sharper size offered
SCAN_SHARE = 0.5         # ... and folds at least this share as sharply as the sharpest size
SCAN_SIZES = 2           # sizes offered at most
SCAN_STEP = 0.0025       # relative step of the scan (the fold's peak is about 2% wide), refined to a tenth of it


def _strong_edges(gray: np.ndarray):
    """Pixel positions and weights of the strongest 5% of the picture's edges."""
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > np.quantile(mag, 0.95))
    w = mag[ys, xs]
    return xs.astype(np.float64), ys.astype(np.float64), w / w.sum()


def _lattice_folds(edges, a: float, aspect: float, centre: np.ndarray) -> tuple[complex, complex]:
    """`_lattice_strength`'s two folds (along tile x and y) of `_strong_edges`, about `centre`."""
    xs, ys, w = edges
    px, py = xs - centre[0], ys - centre[1]
    u, v = (px / a + py / (a * aspect)) / 2, (-px / a + py / (a * aspect)) / 2
    return (w * np.exp(2j * np.pi * u)).sum(), (w * np.exp(2j * np.pi * v)).sum()


def lattice_scan(gray: np.ndarray, aspect: float = 0.75) -> list[tuple[float, float]]:
    """The tile widths (work pixels) at which the picture's strong edges fold
    sharpest onto the tile lattice, over the whole range a layout screenshot's
    tiles can have (`MIN_TILES_ACROSS` to 90 tiles across), sharpest first:
    (tile width, fold strength) at each peak, refined.

    The autocorrelation comb (`_tile_edge_length`) and the field's outline
    are read near one size at a time; this looks at every size at once, and
    the strength of a fold does not depend on where the grid lies. A multiple
    of the tile folds no sharper than the tile (its lines miss most edges),
    and the fractions of the tile lie below the range. On the 53 labelled
    pictures the sharpest size is the tile to 0.7% in every Town Hall 7, 8,
    12 and 13 one but th7_defence_250 (1.6%), with folds of 0.07-0.15; in
    small or sparse bases (Town Hall 3-6, some 9-11) it can be a multiple or a
    half of the tile, with folds of 0.03-0.09."""
    edges = _strong_edges(gray)
    ww = gray.shape[1]
    sizes = np.exp(np.arange(np.log(ww / 90), np.log(ww / MIN_TILES_ACROSS), SCAN_STEP))
    zero = np.zeros(2)
    strength = lambda tw: min(abs(z) for z in _lattice_folds(edges, tw / 2, aspect, zero))
    folds = np.array([strength(tw) for tw in sizes])
    peaks = [i for i in range(1, len(folds) - 1) if folds[i] > folds[i - 1] and folds[i] >= folds[i + 1]]
    out = []
    for i in sorted(peaks, key=lambda i: -folds[i])[:4 * SCAN_SIZES]:
        fine = sizes[i] * np.exp(np.arange(-SCAN_STEP, SCAN_STEP + 1e-9, SCAN_STEP / 10))
        values = [strength(tw) for tw in fine]
        k = int(np.argmax(values))
        out.append((float(fine[k]), float(values[k])))
    return sorted(out, key=lambda t: -t[1])


RESCUE_PEAKS = 6         # sizes of the wide lattice scan offered when a parse does not fit (`rescue_readings`) ...
RESCUE_RANGE = (0.5, 2.0)   # ... within this range of the grid's own size


def rescue_readings(image: Image.Image, corners, aspect: float = 0.75) -> list[tuple[np.ndarray, str]]:
    """Every reading of the grid worth a try when the parse on `corners`
    does not fit the picture: the sharpest sizes of the wide lattice scan
    (`RESCUE_PEAKS`, near the grid's own size too), each with the tile lines
    where the fold puts them and the field centred on the lawn's outline and,
    when that is elsewhere, on `corners`' centre; and the lawn's readings
    (`lawn_grids`). (corners in picture pixels, where it came from).

    `detect_grid` can be confident and still wrong: a ring of walls or a
    lava border read as the field's edges gives a tile a few percent off and
    a field many tiles out of place (one corner off the picture). Only the
    sprites can tell; `rules.rescue_grid` asks them. The whole tiles are
    settled after that, by the buildings (`rules.move_onto_field`)."""
    work, sc = _work(image)
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    c = np.asarray(corners, dtype=np.float64) * sc
    own = float(np.ptp(c[:, 0])) / N
    centres = [c.mean(axis=0)]
    lawn = _lawn_centre(work, aspect)
    if lawn is not None and np.abs(lawn - centres[0]).max() > own / 2:
        centres.insert(0, lawn)
    edges = _strong_edges(gray)
    out = []
    peaks = [tw for tw, fold in lattice_scan(gray, aspect) if RESCUE_RANGE[0] <= tw / own <= RESCUE_RANGE[1]]
    for tw in peaks[:RESCUE_PEAKS]:
        a, b = tw / 2, tw / 2 * aspect
        for k, centre in enumerate(centres):
            zu, zv = _lattice_folds(edges, a, aspect, centre)
            pu, pv = np.angle(zu) / (2 * np.pi), np.angle(zv) / (2 * np.pi)
            mid = centre + pu * np.array([a, b]) + pv * np.array([-a, b])
            where = "the lawn's outline" if k == 0 and lawn is not None and len(centres) == 2 else "the grid found"
            out.append(((mid + N * a * np.array([[0, -aspect], [1, 0], [0, aspect], [-1, 0]])) / sc,
                        f"the lattice of strong edges (tiles {tw / sc:.1f} px), centred on {where}"))
    out += [(g, "the lawn's outline and the lattice of strong edges") for g in lawn_grids(image, aspect)]
    return out


SUPPORT_NEAR = 0.01      # relative size around a grid's own within which `lattice_support` looks for its fold


def lattice_support(image: Image.Image, corners, aspect: float = 0.75) -> float:
    """How well the picture's strong edges back a grid's tile size: their
    fold within `SUPPORT_NEAR` of it, as a share of the fold at the sharpest
    size over the whole range (`lattice_scan`). Near 1 when the grid has the
    size the lattice prefers, a fifth to a third on the round 9 grids that
    were 13-25% off. It does not depend on the sprites, so it still speaks
    for a base whose buildings the library has no sprites of."""
    work, sc = _work(image)
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    peaks = lattice_scan(gray, aspect)
    if not peaks or peaks[0][1] <= 0:
        return 0.0
    edges = _strong_edges(gray)
    tw = float(np.ptp(np.asarray(corners, dtype=np.float64)[:, 0])) * sc / N
    own = max(min(abs(z) for z in _lattice_folds(edges, tw * k / 2, aspect, np.zeros(2)))
              for k in np.linspace(1 - SUPPORT_NEAR, 1 + SUPPORT_NEAR, 21))
    return float(min(own / peaks[0][1], 1.0))


def lattice_grids(image: Image.Image, corners, aspect: float = 0.75) -> list[np.ndarray]:
    """Other readings of the grid from the wide lattice scan (`lattice_scan`):
    the sharpest sizes that are `SCAN_APART` or more from the size of
    `corners` (detect_grid's), with the tile lines where the fold puts them
    and the field centred on the lawn's outline, or where `corners` centre
    it when that is not clear. Corners in picture pixels; none when every
    sharp size is about the grid's own.

    `detect_grid` reads the size near the comb's and the field outline's,
    and both go wrong in a crowded base on scenery whose bright ground is not
    the field: in the Town Hall 13 war scenery the field's outer few tiles are
    as dark as the rocks around it, so the lawn's outline and the field's
    bright edges are 37-40 tiles wide, and fitting 44 tiles to them gave
    tiles 13-17% too small (th13_war_318, th13_war_322); in th13_defence_152
    the comb took 3/4 of the tile. The lattice folds sharply at the true
    size in all three (0.11-0.15, 3-28 times as sharp as at the size found).
    The sprites decide between the readings (`rules.settle_grid`): a wrong
    sharp size (a multiple of the tile in a small base) wins nothing there."""
    work, sc = _work(image)
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    c = np.asarray(corners, dtype=np.float64) * sc
    own = float(np.ptp(c[:, 0])) / N
    peaks = lattice_scan(gray, aspect)
    if not peaks:
        return []
    top = peaks[0][1]
    chosen: list[float] = []
    for tw, fold in peaks:
        if fold < SCAN_MIN or fold < SCAN_SHARE * top or len(chosen) == SCAN_SIZES:
            break
        if abs(tw / own - 1.0) >= SCAN_APART and all(abs(tw / t - 1.0) >= SCAN_APART for t in chosen):
            chosen.append(tw)
    if not chosen:
        return []
    centre = _lawn_centre(work, aspect)
    if centre is None:
        centre = c.mean(axis=0)
    edges = _strong_edges(gray)
    out = []
    for tw in chosen:
        a, b = tw / 2, tw / 2 * aspect
        zu, zv = _lattice_folds(edges, a, aspect, centre)
        pu, pv = np.angle(zu) / (2 * np.pi), np.angle(zv) / (2 * np.pi)
        mid = centre + pu * np.array([a, b]) + pv * np.array([-a, b])      # a tile corner: the field's centre
        out.append((mid + N * a * np.array([[0, -aspect], [1, 0], [0, aspect], [-1, 0]])) / sc)
    return out


# --------------------------------------------------------------- top level

LATTICE_RANGE = (0.84, 1.04)   # tile size relative to the outline's, searched by `_lattice_fold`
LATTICE_MIN = 0.06       # fold strength the lattice needs at another size to override the outline
LATTICE_GAIN = 2.5       # ... and how much sharper than at the outline's size it must fold there
LATTICE_VOTE = 1.3       # how much sharper the lattice must fold at the outline's size to prefer it to the pattern's
LATTICE_FAINT = 0.1      # tile pattern fold below which a near tie in the lattice vote goes to the outline (0.05-0.09 on war bases, 0.11-0.13 where the pattern was right)
LATTICE_TIE = 1.1        # ... a near tie: the pattern's size folds at most this much sharper
LATTICE_DIFF = 0.03      # relative size difference below which the outline's size is kept


def _lattice_strength(gray: np.ndarray, centre: np.ndarray, a: float, aspect: float) -> float:
    """How sharply the strongest 5% of edges fold onto the tile lattice of
    half tile width `a` (the weaker of the two tile directions)."""
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > np.quantile(mag, 0.95))
    w = mag[ys, xs] / mag[ys, xs].sum()
    px, py = xs - centre[0], ys - centre[1]
    u, v = (px / a + py / (a * aspect)) / 2, (-px / a + py / (a * aspect)) / 2
    return float(min(abs((w * np.exp(2j * np.pi * u)).sum()), abs((w * np.exp(2j * np.pi * v)).sum())))


def _lattice_fold(gray: np.ndarray, centre: np.ndarray, a: float, aspect: float):
    """The tile size that makes all strong edges of the picture (walls,
    buildings, patches) fold sharpest, searched within `LATTICE_RANGE` of the
    half tile width `a` with the grid scaled about the field's centre pixel
    `centre`. Returns (relative size, its fold strength, the strength at the
    size `a`, the fold's phase along tile x and y at the best size)."""
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > np.quantile(mag, 0.95))
    w = mag[ys, xs]
    w = w / w.sum()
    px, py = xs - centre[0], ys - centre[1]

    def fold(k: float):
        aa, bb = a * k, a * k * aspect
        u, v = (px / aa + py / bb) / 2, (-px / aa + py / bb) / 2
        return (w * np.exp(2j * np.pi * u)).sum(), (w * np.exp(2j * np.pi * v)).sum()

    def strength(k: float) -> float:
        zu, zv = fold(k)
        return min(abs(zu), abs(zv))

    ks = np.arange(LATTICE_RANGE[0], LATTICE_RANGE[1] + 1e-9, 0.01)
    k = max(ks, key=strength)
    k = max(np.arange(k - 0.01, k + 0.0101, 0.002), key=strength)
    zu, zv = fold(k)
    return float(k), strength(k), strength(1.0), (float(np.angle(zu) / (2 * np.pi)), float(np.angle(zv) / (2 * np.pi)))


def detect_grid(image: Image.Image, aspect: float = 0.75) -> GridEstimate:
    """Locate the 44x44 map in `image`. See the module docstring.

    `aspect` is tile height / tile width on screen, a constant of the game's
    camera (measured as 0.750 on real screenshots)."""
    img = image.convert("RGB")
    w0, h0 = img.size
    sc = WORK_WIDTH / w0
    work = img.resize((WORK_WIDTH, max(int(round(h0 * sc)), 8)), Image.BILINEAR)

    length, periodicity, info = _tile_edge_length(work.convert("L"), aspect)
    norm = math.hypot(1.0, aspect)

    rgb = np.asarray(work.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    edges = _line_edges(rgb, aspect, length)
    a, zx, zy = _pick_octave(edges, length / norm, aspect)
    hh, ww = rgb.shape[:2]
    yy, xx = np.mgrid[0:hh:2, 0:ww:2]
    sub = rgb[::2, ::2]

    def strips(a: float, zx: complex, zy: complex):
        """Median colour per tile-wide strip along both axes (tile lines at integers)."""
        b = a * aspect
        cx, cy = np.angle(zx) / (2 * np.pi), np.angle(zy) / (2 * np.pi)
        sx = _strip_medians(sub, (xx / a + yy / b) / 2 - cx)
        sy = _strip_medians(sub, (-xx / a + yy / b) / 2 - cy)
        return cx, cy, sx, sy

    # If both ends of the field are in view they are 44 tiles apart, which
    # checks the tile size. The autocorrelation occasionally locks on to a
    # simple fraction of the tile (2/3 is common, 4/3, 3/5 and 2 occur); try those too and keep
    # the scale whose field edges fit best, preferring the first estimate.
    best = None
    pattern = []
    for factor in SCALE_FACTORS:
        cand = (a, zx, zy) if factor == 1.0 else _refine_scale(edges, a * factor, aspect, span=0.03)
        pattern.append(cand)
        cx, cy, sx, sy = strips(*cand)
        fx, fy = _field_span(*sx), _field_span(*sy)
        fit = sum(f[1] for f in (fx, fy) if f[2] == "both") * (1.0 if factor == 1.0 else 0.6)
        if best is None or fit > best[0]:
            best = (fit, factor, cand, cx, cy, fx, fy)
    _, factor, (a, zx, zy), cx, cy, (ox, score_x, how_x), (oy, score_y, how_y) = best
    info["rescaled"] = factor

    # A zoomed-out picture shows the whole field: its outline then fixes the
    # tile size and position better than the tile pattern (sprites are small
    # and the scenery around the field is full of straight edges). Where the
    # two agree on the size, the pattern's finer phase is kept and only the
    # whole-tile offset is taken from the outline.
    wa, wu, wv, wscore, weakest = _whole_field(rgb, aspect)
    whole = wscore >= FIELD_CONTRAST and weakest >= FIELD_EVEN * wscore
    info["whole_field"] = {"tile_w": 2 * wa / sc, "step": wscore, "weakest": weakest, "used": False}
    if whole and abs(wa / a - 1.0) > FIELD_AGREE:
        # a bright diamond is not enough on its own (a zoomed-in picture can
        # hold one): where the tile pattern is clear at another size, it must
        # line up at the outline's size about as well
        own = min(abs(zx), abs(zy))
        _, ux_, uy_ = _refine_scale(edges, wa, aspect, span=0.01)
        info["whole_field"]["pattern"] = (float(min(abs(ux_), abs(uy_))), float(own))
        whole = own < FIELD_PATTERN_CLEAR or min(abs(ux_), abs(uy_)) >= FIELD_PATTERN * own
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    wb = wa * aspect
    centre = np.array([wa * (wu - wv), wb * (wu + wv) + N * wb])
    if (not whole and wscore >= FIELD_CONTRAST and weakest >= FIELD_EVEN_LOOSE * wscore
            and abs(wa / a - 1.0) > FIELD_AGREE and min(abs(zx), abs(zy)) < FIELD_PATTERN_CLEAR):
        # A fairly even outline at another size than an unclear tile
        # pattern's: the lattice of the picture's strong edges decides.
        own, out = _lattice_strength(gray, centre, a, aspect), _lattice_strength(gray, centre, wa, aspect)
        info["whole_field"]["lattice_rescue"] = (own, out)
        whole = out > LATTICE_VOTE * own
    info["whole_field"]["trusted"] = whole
    if whole and abs(wa / a - 1.0) <= FIELD_AGREE and wa != a:
        # The two agree to within a few percent, which at the field's corners
        # can still be half a tile. The lattice of the picture's strong edges
        # (walls above all) decides: the outline's size when the lattice
        # folds clearly sharper there, else the pattern's.
        own, out = _lattice_strength(gray, centre, a, aspect), _lattice_strength(gray, centre, wa, aspect)
        info["whole_field"]["lattice_vote"] = (own, out)
        fold = float(min(abs(zx), abs(zy)))
        info["whole_field"]["lattice_vote"] = (own, out, fold)
        # the outline's size when the lattice folds clearly sharper there, or
        # when the tile pattern is faint and the lattice folds about as
        # sharply at both sizes
        outline_wins = out > LATTICE_VOTE * own or (fold < LATTICE_FAINT and own <= LATTICE_TIE * out)
    else:
        outline_wins = False
    if whole and (abs(wa / a - 1.0) > FIELD_AGREE or outline_wins):
        # The outline's size and phase; the whole-tile offset as the strips
        # read it at that size (their convention for where tile 0 starts is
        # the one the labels use: in the war scenery the brightest sand runs
        # a tile beyond it), searched within two tiles of the outline.
        a, cx, cy = wa, wu % 1.0, wv % 1.0
        zx = zy = complex(1.0)
        sx = _strip_medians(sub, (xx / a + yy / (a * aspect)) / 2 - cx)
        sy = _strip_medians(sub, (-xx / a + yy / (a * aspect)) / 2 - cy)
        ox, score_x, how_x = _field_span(*sx, near=int(round(wu - cx)))
        oy, score_y, how_y = _field_span(*sy, near=int(round(wv - cy)))
        info["whole_field"]["used"] = True
    ux, uy = ox + cx, oy + cy
    if whole:
        # In some pictures the bright ground runs a few tiles beyond the
        # buildable 44x44 field, so the outline overstates the tile. The
        # lattice of all the base's edges (walls above all) then folds much
        # more sharply at a smaller size. The field is taken as centred in the
        # outline and the fold's phase puts the tile lines in place.
        k, sharp_k, sharp_1, (pu, pv) = _lattice_fold(gray, centre, wa, aspect)
        info["whole_field"]["lattice"] = (k, sharp_k, sharp_1)
        if abs(k - 1.0) > LATTICE_DIFF and sharp_k >= LATTICE_MIN and sharp_k >= LATTICE_GAIN * sharp_1:
            a = wa * k
            b = a * aspect
            pc = centre + pu * np.array([a, b]) + pv * np.array([-a, b])
            org = pc - np.array([0.0, N * b])
            ux, uy = (org[0] / a + org[1] / b) / 2, (-org[0] / a + org[1] / b) / 2
            zx = zy = complex(sharp_k)
            info["whole_field"]["lattice_used"] = True
    b = a * aspect
    anchored = (score_x > MIN_EDGE_STEP, score_y > MIN_EDGE_STEP)

    # 5. The smooth field. The buildable field is smooth ground (lawn, sand);
    # around it lie rough grass, rock and forest. Where the whole field is in
    # view its outline is found in a map of smooth pixels; the tile size must
    # agree with it, and at the tile size found the outline gives the
    # whole-tile offset (brightness alone can take the edge of the forest,
    # or of a band of rough grass as bright as the lawn, for the field's).
    a, ux, uy, smooth_info = _smooth_field(work, aspect, a, ux, uy, pattern, edges, sc)
    info["smooth"] = smooth_info
    b = a * aspect
    if smooth_info.get("fits"):
        anchored = (True, True)
        zx = zy = complex(max(abs(zx), abs(zy), 1.0))

    # Tile (x, y) -> work pixel: p = origin + x*(a, b) + y*(-a, b).
    origin = np.array([a * (ux - uy), b * (ux + uy)])
    ex, ey = np.array([a, b]), np.array([-a, b])
    corners = np.array([origin + t[0] * ex + t[1] * ey for t in TILE_CORNERS]) / sc
    info.update({"edges_seen": (how_x, how_y), "edge_score": (score_x, score_y),
                 "phase_strength": (float(abs(zx)), float(abs(zy)))})
    return GridEstimate(corners=corners, tile_w=2 * a / sc, tile_h=2 * b / sc,
                        periodicity=periodicity, sharpness=float(min(abs(zx), abs(zy))),
                        anchored=anchored, info=info)
