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


def _field_span(lo: int, med: np.ndarray, valid: np.ndarray) -> tuple[int, float, str]:
    """Strip index of tile 0 along one axis, from the field's edges.

    The field starts at the line where the strips turn bright and ends,
    exactly 44 tiles later, at the line where they turn dark again. Every
    candidate position is scored by the two steps together; when one end is
    outside the picture only the visible end counts, at half weight, so a
    matching pair always beats a single stronger step (such as the tree line
    further out). Returns (strip index, score, ends seen)."""
    up, down = _edge_steps(med, valid)
    n = len(med)
    best = (0.0, 0, "none")
    for i in range(-N + 1, n):
        low = up[i] if 0 < i < n else 0.0
        high = down[i + N] if 0 < i + N < n else 0.0
        both = low >= MIN_EDGE_STEP and high >= MIN_EDGE_STEP
        total = (low + high) if both else 0.5 * max(low, high)
        if total > best[0]:
            best = (total, i, "both" if both else ("low" if low > high else "high"))
    return best[1] + lo, float(best[0]), best[2]


# --------------------------------------------------------------- top level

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
    b = a * aspect
    info["rescaled"] = factor

    # Tile (x, y) -> work pixel: p = origin + x*(a, b) + y*(-a, b).
    ux, uy = ox + cx, oy + cy
    origin = np.array([a * (ux - uy), b * (ux + uy)])
    ex, ey = np.array([a, b]), np.array([-a, b])
    corners = np.array([origin + t[0] * ex + t[1] * ey for t in TILE_CORNERS]) / sc
    info.update({"edges_seen": (how_x, how_y), "edge_score": (score_x, score_y),
                 "phase_strength": (float(abs(zx)), float(abs(zy)))})
    return GridEstimate(corners=corners, tile_w=2 * a / sc, tile_h=2 * b / sc,
                        periodicity=periodicity, sharpness=float(min(abs(zx), abs(zy))),
                        anchored=(score_x > MIN_EDGE_STEP, score_y > MIN_EDGE_STEP), info=info)
