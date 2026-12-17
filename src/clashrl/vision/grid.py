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
4. The corners are tiles (0,0), (44,0), (44,44), (0,44) under that grid.

Zoomed-out pictures (the Town Hall 6 and 7 screenshots show the whole field)
hold small sprites and a lot of straight scenery edges (paths, tree lines),
and steps 1-2 can lock on to a multiple or a fraction of the tile there. So
the whole field is also fitted directly as a bright diamond (`_whole_field`:
tile size and position that give the largest brightness step across all
four field edges at once). When that fit is clean and disagrees with steps
1-2 on the tile size, its size and phase are used, with the whole-tile
offset still read by step 3 nearby.

In some Town Hall 7 pictures the bright ground runs a few tiles beyond the
44x44 field on some sides, so the diamond fit comes out about 11% too big.
The whole-field size is therefore checked against the picture's own lattice
(`_lattice_fold`): the strongest 5% of edge pixels, folded by one tile along
both tile directions, pile up sharpest at the true tile size. When that size
differs from the diamond's by more than 3% and folds clearly sharper, it wins,
and the field is centred on the diamond at that size with the fold's phase.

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

    lo, hi = w / 90 * norm / 2, w / 12 * norm / 2        # tile widths from w/90 to w/12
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
FIELD_EVEN = 0.8         # ... and the weakest edge must reach this share of the mean
FIELD_AGREE = 0.03       # relative tile size within which the edge-based estimate is kept anyway
FIELD_PATTERN = 0.5      # ... and beyond it, how well a clear tile pattern must line up at the outline's size
FIELD_PATTERN_CLEAR = 0.2   # fold strength (see `_fold`) from which the tile pattern counts as clear


def _diamond_fit(lum: np.ndarray, xx: np.ndarray, yy: np.ndarray, a: float, aspect: float,
                 sub: int, step: int, near: tuple[float, float] | None = None,
                 phase: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float, float, float]:
    """The 44 x 44 field as a bright diamond, at half tile width `a` (work
    pixels): over all field positions (in steps of 1/`sub` tile), the mean
    brightness step across the four field edges (`lum` sampled every `step`
    pixels) (a band of `FIELD_BAND`
    tiles inside against one outside). Only positions where every edge is
    mostly in the picture count. Returns (mean step, weakest step, u, v):
    the field's tile (0, 0) lies at (u, v) in the picture's own tile
    coordinates, u = (x / a + y / b) / 2 and v = (-x / a + y / b) / 2.
    `near` (u, v) limits the search to field positions within a tile of it;
    `phase` (u, v) moves the positions tried off whole multiples of 1/sub."""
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
        lo_u, hi_u = max(lo_u, cu - sub), min(hi_u, cu + sub + 1)
        lo_v, hi_v = max(lo_v, cv - sub), min(hi_v, cv + sub + 1)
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
    """Brightness, x and y of every `step`-th pixel in both directions."""
    hh, ww = rgb.shape[:2]
    yy, xx = np.mgrid[0:hh:step, 0:ww:step]
    return (rgb[::step, ::step].mean(axis=2).ravel().astype(np.float64),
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


# --------------------------------------------------------------- top level

LATTICE_RANGE = (0.84, 1.04)   # tile size relative to the outline's, searched by `_lattice_fold`
LATTICE_MIN = 0.06       # fold strength the lattice needs at another size to override the outline
LATTICE_GAIN = 2.5       # ... and how much sharper than at the outline's size it must fold there
LATTICE_DIFF = 0.03      # relative size difference below which the outline's size is kept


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
    for factor in SCALE_FACTORS:
        cand = (a, zx, zy) if factor == 1.0 else _refine_scale(edges, a * factor, aspect, span=0.03)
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
    info["whole_field"]["trusted"] = whole
    if whole and abs(wa / a - 1.0) > FIELD_AGREE:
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
        wb = wa * aspect
        centre = np.array([wa * (wu - wv), wb * (wu + wv) + N * wb])
        gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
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

    # Tile (x, y) -> work pixel: p = origin + x*(a, b) + y*(-a, b).
    origin = np.array([a * (ux - uy), b * (ux + uy)])
    ex, ey = np.array([a, b]), np.array([-a, b])
    corners = np.array([origin + t[0] * ex + t[1] * ey for t in TILE_CORNERS]) / sc
    info.update({"edges_seen": (how_x, how_y), "edge_score": (score_x, score_y),
                 "phase_strength": (float(abs(zx)), float(abs(zy)))})
    return GridEstimate(corners=corners, tile_w=2 * a / sc, tile_h=2 * b / sc,
                        periodicity=periodicity, sharpness=float(min(abs(zx), abs(zy))),
                        anchored=(score_x > MIN_EDGE_STEP, score_y > MIN_EDGE_STEP), info=info)
