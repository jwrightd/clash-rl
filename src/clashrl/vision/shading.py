"""The dark bands along a screenshot's top and bottom edges.

Layout screenshots are darkened towards their top and bottom edges: the
game lays a soft shadow under its interface there. Every labelled picture
shows the same one: over about the outer sixth of the height the colours
fall off evenly, to about three quarters of their brightness at the very
edge. A wall piece that matches its template at 0.9 in the middle of the
picture matches at 0.5 a twentieth of the height below the top edge and at
0.3 right at it, so the map's top and bottom corners (the only parts of the
map that reach into those bands) were where the parser made its mistakes.

The shading is checked in the picture itself, on its lawn: the lawn has one
colour all over the picture, so pixels of that hue get darker towards an
edge exactly as the shading does. Per edge a straight ramp describes it (how
dark at the edge, how far it reaches): the usual one or none, whichever the
lawn fits better, or the picture's own where its lawn says so clearly. The picture is divided by it before it is
matched (`unshaded`).
"""

from __future__ import annotations

import weakref

import numpy as np
import torch

from .geometry import to_tensor

BANDS = 48               # the picture's rows are judged in this many bands
DARK = 0.6               # a colour darker than this (red + green + blue) is not taken for the lawn
REACH_MOST = 0.3         # the shading reaches at most this share of the height in from an edge
DEPTH_MOST = 0.5         # ... and takes at most this share of the brightness at the edge
DEPTH_LEAST = 0.05       # less than that at the edge is no shading
USUAL = (0.26, 0.16)     # depth and reach of the shading the game's layout screenshots have (the labelled pictures
                         # whose lawn reaches both edges all come out within a few hundredths of it, and so do
                         # their walls: how much darker than their templates they are at each height)
OWN_FIT = 0.25           # a picture's own ramp is used when it leaves this share of the usual ramp's misfit or less
NEAR_EDGE = 0.12         # an edge's shading is judged by ground seen this close to it (the usual ramp takes 8% there)
HUE = 0.015              # a pixel is ground when each share of red, green and blue is this close to a ground colour's
DARKEST, LIGHTEST = 0.45, 1.25    # ... and its brightness within these factors of it
GROUND_PIXELS = 150      # a band tells the ground's brightness from at least this many pixels (of every 3rd in each direction)


CENTRE = (0.35, 0.65)     # rows whose commonest colour is the ground
OUTSIDE = ((0.7, 0.82), (0.18, 0.3))   # ... and, where that shows near neither edge, the rows just clear of the usual shading
                         # below and above (a wooden floor, th19_defence_23, is lighter under the base than around it)


def ground_colour(rgb: np.ndarray, rows: tuple[float, float] = CENTRE, columns: tuple[float, float] = (0.3, 0.7)) -> np.ndarray | None:
    """The ground colour (3,) of a picture (H, W, 3 in 0..1): the commonest
    colour of its centre, dark ones apart: the lawn, wherever the village
    leaves it bare. The shading does not reach that far in, so that is the
    lawn as it really looks. `rows`, `columns`: the part looked at (shares
    of the height and width)."""
    h, w, _ = rgb.shape
    pixels = rgb[int(h * rows[0]):int(h * rows[1]), int(w * columns[0]):int(w * columns[1])].reshape(-1, 3)
    pixels = pixels[pixels.sum(axis=1) >= DARK]
    if len(pixels) < 100:
        return None
    q = (pixels * 31).round().astype(np.int64)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    values, counts = np.unique(key, return_counts=True)
    return pixels[key == values[counts.argmax()]].mean(axis=0)


def ground_brightness(rgb: np.ndarray, colour: np.ndarray, bands: int = BANDS) -> tuple[np.ndarray, np.ndarray]:
    """Per band of rows (top to bottom): how bright the ground of `colour`
    is there, relative to the middle of the picture, and from how many
    pixels that was read (too few: the brightness is nan)."""
    h = rgb.shape[0]
    gain, seen = np.full(bands, np.nan), np.zeros(bands)
    total = float(colour.sum())
    share = colour / total
    for b in range(bands):
        rows = rgb[int(h * b / bands):max(int(h * (b + 1) / bands), int(h * b / bands) + 1)].reshape(-1, 3)
        s = rows.sum(axis=1)
        like = (np.abs(rows / np.maximum(s[:, None], 1e-3) - share).max(axis=1) < HUE) & (s > DARKEST * total) & (s < LIGHTEST * total)
        seen[b] = like.sum()
        if seen[b] >= GROUND_PIXELS:
            gain[b] = float(np.percentile(s[like], 70)) / total        # a lawn's lighter squares
    middle = gain[int(bands * 0.3):int(bands * 0.7)]
    if np.isfinite(middle).sum() < 3:
        return np.full(bands, np.nan), np.zeros(bands)
    return gain / np.nanmedian(middle), np.where(np.isfinite(gain), seen, 0.0)


def ramp(distance: np.ndarray, depth: float, reach: float) -> np.ndarray:
    """What a shading of `depth` at the edge, fading evenly over `reach`, leaves of the brightness at `distance`."""
    return 1.0 - depth * np.maximum(0.0, 1.0 - distance / reach) if depth else np.ones_like(distance, dtype=np.float64)


def fit_ramp(distance: np.ndarray, gain: np.ndarray, weight: np.ndarray, own: bool = True) -> tuple[float, float] | None:
    """(depth, reach) of the shading along one edge, from the ground's
    brightness `gain` at `distance` from it (shares of the picture's
    height): the usual one or none (0, 0), whichever the ground fits
    better, or the picture's own where that fits far better than either
    (unless `own` is off).
    None when no ground shows near enough to the edge to tell."""
    ok = np.isfinite(gain) & (weight > 0) & (distance < REACH_MOST)
    if not (ok & (distance < NEAR_EDGE)).any():
        return None
    d, g, w = distance[ok], np.clip(gain[ok], 0.0, 1.0), np.sqrt(weight[ok])

    def misfit(depth: float, reach: float) -> float:
        return float((w * np.abs(ramp(d, depth, reach) - g)).sum())

    none, usual = misfit(0.0, 1.0), misfit(*USUAL)
    best = min(((misfit(depth, reach), float(depth), float(reach))
                for reach in np.arange(0.06, REACH_MOST + 1e-9, 0.01)
                for depth in np.arange(DEPTH_LEAST, DEPTH_MOST + 1e-9, 0.01)), key=lambda t: t[0])
    if own and best[0] <= OWN_FIT * min(usual, none):
        return best[1], best[2]
    return USUAL if usual < none else (0.0, 0.0)


def edge_shading(image) -> tuple[tuple[float, float], tuple[float, float]]:
    """((depth, reach) at the top edge, at the bottom edge) of a picture
    (PIL image, array or (3, H, W) tensor). An edge whose own ground says
    nothing is taken to be shaded like the other (the game shades both
    alike). When neither says anything the ground just clear of the shading is
    asked instead (`OUTSIDE`; it is of less even a colour, so it says only
    whether the usual shading is there), and when that is silent too the picture is left
    as it is (the map's lawn then does not reach into where the shading would be)."""
    if isinstance(image, torch.Tensor):
        rgb = image[:3].permute(1, 2, 0).numpy()
    else:
        rgb = np.asarray(image, dtype=np.float32)
        rgb = rgb[:, :, :3] / 255.0 if rgb.ndim == 3 else None
    if rgb is None or rgb.shape[0] < 2 * BANDS:
        return (0.0, 0.0), (0.0, 0.0)
    rgb = np.ascontiguousarray(rgb[::3, ::3])
    centre = (np.arange(BANDS) + 0.5) / BANDS
    half = BANDS // 2
    for rows, columns in ((CENTRE, (0.3, 0.7)), *((rows, (0.2, 0.8)) for rows in OUTSIDE)):
        colour = ground_colour(rgb, rows, columns)
        if colour is None:
            continue
        gain, seen = ground_brightness(rgb, colour)
        top = fit_ramp(centre[:half], gain[:half], seen[:half], own=rows == CENTRE)
        bottom = fit_ramp(1.0 - centre[half:], gain[half:], seen[half:], own=rows == CENTRE)
        if top is not None or bottom is not None:
            return (top if top is not None else bottom), (bottom if bottom is not None else top)
    return (0.0, 0.0), (0.0, 0.0)


def row_gain(image) -> np.ndarray | None:
    """Per row of a picture, how much of its brightness the shading along
    the top and bottom edges leaves (1 in the middle); None for a picture
    without such shading, or whose ground does not show enough to tell."""
    found = edge_shading(image)
    if found[0][0] == 0.0 and found[1][0] == 0.0:
        return None
    h = image.shape[1] if isinstance(image, torch.Tensor) else np.asarray(image).shape[0]
    y = (np.arange(h) + 0.5) / h
    return ramp(y, *found[0]) * ramp(1.0 - y, *found[1])


_last: list = []          # the last picture `unshaded` was asked for, and its answer


def unshaded(image) -> torch.Tensor:
    """The picture as a (3, H, W) tensor in 0..1 with the shading along its
    top and bottom edges taken out (`row_gain`); as it is when there is
    none. The answer for the last picture is kept (a parse asks many times
    for the same one): do not write into it."""
    if not isinstance(image, torch.Tensor) and _last and _last[0]() is image:
        return _last[1]
    src = image[:3].clone() if isinstance(image, torch.Tensor) else to_tensor(image)
    gain = row_gain(src)
    if gain is not None:
        src = (src / torch.as_tensor(gain, dtype=src.dtype)[None, :, None]).clamp_(0.0, 1.0)
    if not isinstance(image, torch.Tensor):
        try:
            _last[:] = [weakref.ref(image), src]
        except TypeError:                       # an array: nothing to hold on to
            _last.clear()
    return src
