"""Synthetic "screenshots" for testing the parser's plumbing.

THIS IS NOT WHAT THE REAL GAME LOOKS LIKE. Every building type is drawn as a
plain extruded shape with its own colour, and the level is shown with a
coloured band and a row of dots. Nothing here is copied from the game's art.
The generator exists so that geometry, datasets, training, decoding, corner
detection and metrics can be exercised end to end before any real labelled
screenshot exists. Accuracy measured on these images says the pipeline works;
it says nothing about accuracy on real screenshots.

What it does try to get right is the *geometry* of a real screenshot:

- an isometric view of the 44x44 map with a random camera (zoom, pan, image
  size, tile aspect near the game's roughly 4:3 diamond);
- buildings are tall and drawn above their footprint, so they overlap the
  tiles behind them and occlude each other back to front;
- clutter that is not in the layout: scenery around the map, obstacles on
  free tiles, user-interface boxes along the screen edges.
"""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import basegen
from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .geometry import MapGeometry, corners_to_dict

N = MAP_SIZE

# Level cue colours (cycled if a building has more levels than colours).
LEVEL_COLORS = [
    (236, 236, 228), (244, 204, 52), (222, 74, 58), (156, 84, 212), (62, 198, 214),
    (250, 142, 44), (40, 44, 60), (240, 120, 190), (120, 220, 90), (90, 110, 250),
]
N_SHAPES = 5


def _rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0), 1), min(max(v, 0), 1))
    return int(r * 255), int(g * 255), int(b * 255)


def _shade(c, f: float) -> tuple[int, int, int]:
    return tuple(int(min(max(v * f, 0), 255)) for v in c)


@dataclass(frozen=True)
class Style:
    color: tuple[int, int, int]
    shape: int
    height: float   # in tile-heights
    inset: float    # tiles of bare ground kept around the body


def building_style(catalog: Catalog, name: str) -> Style:
    """Deterministic look for a building type (derived from its place in the
    catalog, so new buildings get a look without any code change)."""
    i = catalog.index(name)
    size = catalog.sizes[i]
    if catalog.categories[i] == "wall" or size == 1:
        return Style(_rgb(0.09 + 0.31 * i, 0.12, 0.62), 0, 0.55, 0.08)
    hue = 0.02 + i * 0.6180339887
    color = _rgb(hue, 0.55 + 0.2 * ((i * 7) % 3) / 2, 0.86 - 0.14 * ((i * 5) % 3) / 2)
    return Style(color, i % N_SHAPES, 0.7 + 0.33 * size + 0.3 * ((i * 3) % 4) / 3, 0.22)


# ------------------------------------------------------------------ layouts

def _free(occ: np.ndarray, x: int, y: int, s: int, pad: int = 0) -> bool:
    if x < 0 or y < 0 or x + s > N or y + s > N:
        return False
    return not occ[max(x - pad, 0):x + s + pad, max(y - pad, 0):y + s + pad].any()


def random_layout(rng: np.random.Generator, catalog: Catalog | None = None) -> list[Placement]:
    """Random valid placements: a packed cluster of buildings of any type and
    level plus straight runs of walls. Less structured than `generate_base`,
    so the parser also sees unusual positions, touching buildings and every
    level."""
    catalog = catalog or building_catalog()
    occ = np.zeros((N, N), dtype=bool)
    out: list[Placement] = []
    walls = [i for i, c in enumerate(catalog.categories) if c == "wall"]
    others = [i for i, c in enumerate(catalog.categories) if c != "wall"]
    cx, cy = rng.uniform(9, N - 9, size=2)
    spread = rng.uniform(4.0, 11.0)
    pad = int(rng.choice([0, 0, 1]))
    seen_th = False

    for _ in range(int(rng.integers(6, 42))):
        i = int(rng.choice(others))
        if catalog.categories[i] == "town_hall":
            if seen_th:
                continue
            seen_th = True
        s = catalog.sizes[i]
        for _ in range(30):
            x = int(round(rng.normal(cx, spread) - s / 2))
            y = int(round(rng.normal(cy, spread) - s / 2))
            if _free(occ, x, y, s, pad):
                occ[x:x + s, y:y + s] = True
                out.append(Placement(catalog.names[i], x, y, int(rng.integers(1, catalog.max_levels[i] + 1))))
                break

    if walls:
        for _ in range(int(rng.integers(0, 12))):
            i = int(rng.choice(walls))
            level = int(rng.integers(1, catalog.max_levels[i] + 1))
            x = int(round(rng.normal(cx, spread)))
            y = int(round(rng.normal(cy, spread)))
            dx, dy = ((1, 0), (0, 1))[int(rng.integers(2))]
            for _ in range(int(rng.integers(3, 22))):
                if _free(occ, x, y, 1):
                    occ[x, y] = True
                    out.append(Placement(catalog.names[i], x, y, level))
                x, y = x + dx, y + dy
                if rng.random() < 0.08:      # the run turns a corner
                    dx, dy = dy, dx
    return out


def sample_layout(rng: np.random.Generator, catalog: Catalog | None = None) -> list[Placement]:
    """A layout to render: mostly `generate_base` villages (often with every
    building's level re-drawn at random), otherwise `random_layout`."""
    catalog = catalog or building_catalog()
    if rng.random() < 0.4:
        return random_layout(rng, catalog)
    # Town halls the parser has sprites for; later ones only change what each seed draws.
    th = int(rng.choice([t for t in sorted(basegen.TH_PRESETS) if t <= 12]))
    layout = [p for p in basegen.generate_base(th, rng) if p.name in catalog]
    if rng.random() < 0.6:
        wall_level: dict[str, int] = {}
        for p in layout:
            top = catalog.max_levels[catalog.index(p.name)]
            if catalog.size(p.name) == 1 and rng.random() < 0.9:
                p.level = wall_level.setdefault(p.name, int(rng.integers(1, top + 1)))
            else:
                p.level = int(rng.integers(1, top + 1))
    return layout


# ------------------------------------------------------------------- camera

SCREEN_SIZES = [(1280, 720), (1334, 750), (1600, 900), (1920, 1080), (1560, 720), (1440, 1080)]


def game_camera(rng: np.random.Generator, size: tuple[int, int] | None = None) -> tuple[tuple[int, int], np.ndarray]:
    """A camera like the one in real layout screenshots: exactly affine, tile
    height 0.75 of tile width, zoomed in so the map's corners are off screen
    while the base in the middle and stretches of the field's edge are in view."""
    w, h = size or SCREEN_SIZES[int(rng.integers(len(SCREEN_SIZES)))]
    tw = (w / N) * rng.uniform(0.95, 1.35)
    th = tw * 0.75
    cx = w / 2 + rng.uniform(-0.04, 0.04) * w
    cy = h / 2 + rng.uniform(-0.04, 0.04) * h
    half_w, half_h = N * tw / 2, N * th / 2
    return (w, h), np.array([[cx, cy - half_h], [cx + half_w, cy], [cx, cy + half_h], [cx - half_w, cy]])


def random_camera(rng: np.random.Generator, size: tuple[int, int] | None = None) -> tuple[tuple[int, int], np.ndarray]:
    """A screen size and the pixel positions of the map's four corners.

    The view is the game's: a diamond about 4:3 wide to tall, zoomed so the
    whole map is (nearly) on screen, shifted a little off centre. A sub-pixel
    amount of independent noise on each corner makes the mapping slightly
    non-affine, as hand-placed or detected corners are.
    """
    w, h = size or SCREEN_SIZES[int(rng.integers(len(SCREEN_SIZES)))]
    aspect = 0.75 * rng.uniform(0.96, 1.04)                 # tile height / tile width
    fit = min(w / N, (h / (N + 3)) / aspect)                # widest tile that keeps the map on screen
    tw = fit * rng.uniform(0.80, 1.0)
    th = tw * aspect
    cx = w / 2 + rng.uniform(-0.03, 0.03) * w
    cy = h / 2 + 1.0 * th + rng.uniform(-0.02, 0.02) * h
    half_w, half_h = N * tw / 2, N * th / 2
    corners = np.array([[cx, cy - half_h], [cx + half_w, cy], [cx, cy + half_h], [cx - half_w, cy]])
    corners += rng.normal(0, 0.5, size=(4, 2))
    return (w, h), corners


# ---------------------------------------------------------------- rendering

class _Painter:
    def __init__(self, img: Image.Image, geom: MapGeometry):
        self.d = ImageDraw.Draw(img)
        self.g = geom
        self.tw, self.th = geom.tile_size()

    def pts(self, tiles, z: float = 0.0) -> list[tuple[float, float]]:
        p = self.g.tile_to_pixel(np.asarray(tiles, dtype=np.float64))
        p[:, 1] -= z * self.th
        return [(float(a), float(b)) for a, b in p]

    def quad(self, x0, y0, x1, y1, z, color, outline=None):
        self.d.polygon(self.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z), fill=color, outline=outline)

    def box(self, x0, y0, x1, y1, z0, z1, color, top=None):
        """Extruded box: left face, right face, top face."""
        wb, sb, eb = self.pts([(x0, y1), (x1, y1), (x1, y0)], z0)
        nt, et, st, wt = self.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z1)
        self.d.polygon([wb, sb, st, wt], fill=_shade(color, 0.80))
        self.d.polygon([sb, eb, et, st], fill=_shade(color, 0.62))
        self.d.polygon([nt, et, st, wt], fill=top or color, outline=_shade(color, 0.5))

    def pyramid(self, x0, y0, x1, y1, z0, z1, color):
        nb, eb, sb, wb = self.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0)
        (a,) = self.pts([((x0 + x1) / 2, (y0 + y1) / 2)], z1)
        self.d.polygon([wb, nb, a], fill=_shade(color, 0.95))
        self.d.polygon([nb, eb, a], fill=_shade(color, 0.75))
        self.d.polygon([wb, sb, a], fill=_shade(color, 0.85))
        self.d.polygon([sb, eb, a], fill=_shade(color, 0.6))

    def cylinder(self, cx, cy, r, z0, z1, color, top=None):
        (b,) = self.pts([(cx, cy)], z0)
        (t,) = self.pts([(cx, cy)], z1)
        rx, ry = r * self.tw * 0.7071, r * self.th * 0.7071
        self.d.ellipse([b[0] - rx, b[1] - ry, b[0] + rx, b[1] + ry], fill=_shade(color, 0.66))
        self.d.rectangle([t[0] - rx, t[1], t[0] + rx, b[1]], fill=_shade(color, 0.74))
        self.d.rectangle([t[0] - rx, t[1], t[0], b[1]], fill=_shade(color, 0.86))
        self.d.ellipse([t[0] - rx, t[1] - ry, t[0] + rx, t[1] + ry], fill=top or color, outline=_shade(color, 0.5))

    def disc(self, cx, cy, r, z, color):
        (c,) = self.pts([(cx, cy)], z)
        rx, ry = r * self.tw * 0.7071, r * self.th * 0.7071
        self.d.ellipse([c[0] - rx, c[1] - ry, c[0] + rx, c[1] + ry], fill=color)


def _draw_building(pa: _Painter, catalog: Catalog, p: Placement) -> None:
    st = building_style(catalog, p.name)
    s = catalog.size(p.name)
    lc = LEVEL_COLORS[(p.level - 1) % len(LEVEL_COLORS)]
    x0, y0, x1, y1 = p.x + st.inset, p.y + st.inset, p.x + s - st.inset, p.y + s - st.inset
    cx, cy = p.x + s / 2, p.y + s / 2
    h = st.height

    if s == 1:  # wall piece: the whole top shows the level
        pa.box(x0, y0, x1, y1, 0, h, st.color, top=lc)
        return

    pa.quad(p.x + 0.06, p.y + 0.06, p.x + s - 0.06, p.y + s - 0.06, 0, _shade(st.color, 0.45))
    band = 0.32
    if st.shape == 0:      # block
        pa.box(x0, y0, x1, y1, 0, h - band, st.color)
        pa.box(x0, y0, x1, y1, h - band, h, lc, top=st.color)
    elif st.shape == 1:    # house with a pointed roof
        pa.box(x0, y0, x1, y1, 0, h * 0.55, st.color)
        pa.box(x0, y0, x1, y1, h * 0.55, h * 0.55 + band, lc)
        pa.pyramid(x0, y0, x1, y1, h * 0.55 + band, h + 0.5, _shade(st.color, 1.15))
    elif st.shape == 2:    # round tower
        r = (s - 2 * st.inset) / 2
        pa.cylinder(cx, cy, r, 0, h - band, st.color)
        pa.cylinder(cx, cy, r, h - band, h, lc, top=st.color)
    elif st.shape == 3:    # low base with a narrow tower
        pa.box(x0, y0, x1, y1, 0, h * 0.35, _shade(st.color, 0.8))
        q = s * 0.24
        pa.box(cx - q, cy - q, cx + q, cy + q, h * 0.35, h + 0.3 - band, st.color)
        pa.box(cx - q, cy - q, cx + q, cy + q, h + 0.3 - band, h + 0.3, lc, top=st.color)
        h = h + 0.3
    else:                  # block with a two-tone roof
        pa.box(x0, y0, x1, y1, 0, h - band, st.color)
        pa.box(x0, y0, x1, y1, h - band, h, lc, top=_shade(st.color, 1.2))
        pa.quad(x0, y0, (x0 + x1) / 2, y1, h, _shade(st.color, 0.7))

    if st.shape != 1:      # dots on the roof, one per level
        n = p.level
        r = min(0.16 + 0.03 * s, 0.9 * (s - 2 * st.inset) / (2.4 * max(n, 1)))
        span = (s - 2 * st.inset) * 0.36 if st.shape != 3 else s * 0.17
        for k in range(n):
            t = 0.0 if n == 1 else (k / (n - 1) * 2 - 1)
            pa.disc(cx + t * span, cy - t * span, r, h, lc)


def render(layout: list[Placement], corners, size: tuple[int, int],
           rng: np.random.Generator | None = None, catalog: Catalog | None = None,
           game_ground: bool = False) -> Image.Image:
    """Draw `layout` as seen by the camera described by `corners`.

    `game_ground` lays the ground out the way the real game does, which is
    what automatic grid detection relies on: a checkerboard of 2x2-tile
    squares on the field, a clearly darker band around it, and no interface
    boxes on top."""
    rng = rng or np.random.default_rng()
    catalog = catalog or building_catalog()
    w, h = size
    geom = MapGeometry(corners)

    # Ground colours: the map is grass; the land around it is a different shade.
    gh, gs, gv = rng.uniform(0.22, 0.36), rng.uniform(0.45, 0.75), rng.uniform(0.55, 0.78)
    ground = _rgb(gh, gs, gv)
    dv = rng.uniform(0.10, 0.26) * (-1 if rng.random() < 0.75 else 1)
    if game_ground:
        dv = -rng.uniform(0.20, 0.30)
    outside = _rgb(gh + rng.uniform(-0.06, 0.06), gs + rng.uniform(-0.15, 0.15), gv + dv)

    img = Image.new("RGB", (w, h), outside)
    pa = _Painter(img, geom)
    d = pa.d
    tw = pa.tw

    # Scenery around the map (some of it right at the edge).
    for _ in range(int(rng.integers(40, 140))):
        t = rng.uniform(-14, N + 14, size=2)
        margin = 3.0 if game_ground else 0.3
        inside = -margin < t[0] < N + margin and -margin < t[1] < N + margin
        if inside:
            continue
        (c,) = pa.pts([t])
        r = tw * rng.uniform(0.5, 1.6)
        col = _rgb(rng.uniform(0.2, 0.4), rng.uniform(0.3, 0.8), rng.uniform(0.2, 0.6))
        d.ellipse([c[0] - r, c[1] - r * 1.2, c[0] + r, c[1] + r * 0.4], fill=col)

    # The map itself, with a faint checkerboard.
    d.polygon(pa.pts([(0, 0), (N, 0), (N, N), (0, N)]), fill=ground)
    check = rng.uniform(0.05, 0.09) if game_ground else rng.uniform(0.0, 0.06)
    step = 2 if game_ground else 1
    if check > 0.01:
        dark = _shade(ground, 1 - check)
        grid = geom.tile_to_pixel(np.stack(np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij"), -1).reshape(-1, 2).astype(float))
        grid = grid.reshape(N + 1, N + 1, 2)
        for x in range(0, N, step):
            for y in range(step * ((x // step) % 2), N, 2 * step):
                d.polygon([tuple(grid[x, y]), tuple(grid[x + step, y]), tuple(grid[x + step, y + step]),
                           tuple(grid[x, y + step])], fill=dark)

    occ = np.zeros((N, N), dtype=bool)
    for p in layout:
        s = catalog.size(p.name)
        occ[p.x:p.x + s, p.y:p.y + s] = True

    # Obstacles on free tiles: visible, but not part of the layout.
    items: list[tuple[float, int, object]] = []
    for _ in range(int(rng.integers(0, 14))):
        s = int(rng.integers(1, 3))
        x, y = (int(v) for v in rng.integers(0, N - s + 1, size=2))
        if occ[x:x + s, y:y + s].any():
            continue
        occ[x:x + s, y:y + s] = True
        col = _rgb(rng.uniform(0.05, 0.45), rng.uniform(0.1, 0.6), rng.uniform(0.25, 0.6))
        items.append((x + y + s, 0, (x + s / 2, y + s / 2, s * rng.uniform(0.25, 0.42), col)))
    for p in layout:
        items.append((p.x + p.y + catalog.size(p.name), 1, p))

    # Back to front, so nearer buildings cover the ones behind them.
    for _, kind, it in sorted(items, key=lambda t: (t[0], t[1])):
        if kind == 0:
            cx, cy, r, col = it
            pa.disc(cx, cy, r, 0.0, _shade(col, 0.7))
            pa.disc(cx, cy, r * 0.8, 0.5, col)
        else:
            _draw_building(pa, catalog, it)

    # User-interface boxes along the screen edges.
    for _ in range(0 if game_ground else int(rng.integers(3, 10))):
        bw, bh = rng.uniform(0.04, 0.16) * w, rng.uniform(0.04, 0.10) * h
        side = int(rng.integers(4))
        x = rng.uniform(0, w - bw) if side < 2 else (0.01 * w if side == 2 else w - bw - 0.01 * w)
        y = (0.01 * h if side == 0 else h - bh - 0.01 * h) if side < 2 else rng.uniform(0, h - bh)
        col = _rgb(rng.uniform(0, 1), rng.uniform(0.0, 0.7), rng.uniform(0.2, 0.95))
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=min(bw, bh) * 0.25, fill=col, outline=(20, 20, 20), width=2)
        d.rectangle([x + bw * 0.15, y + bh * 0.4, x + bw * 0.85, y + bh * 0.6], fill=_shade(col, 1.5))

    # Uneven lighting: a smooth brightness field over the whole picture.
    field = rng.uniform(0.9, 1.1, size=(max(h // 96, 2), max(w // 96, 2))).astype(np.float32)
    field = np.asarray(Image.fromarray(field).resize((w, h), Image.BICUBIC))
    arr = np.asarray(img, dtype=np.float32) * field[:, :, None] * rng.uniform(0.9, 1.08)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------- examples

@dataclass
class SynthExample:
    image: Image.Image
    corners: np.ndarray        # (4, 2): top, right, bottom, left
    layout: list[Placement]


def make_example(seed, catalog: Catalog | None = None, size: tuple[int, int] | None = None,
                 game_view: bool = False) -> SynthExample:
    """One synthetic screenshot with its exact label. `seed` may be an int or
    a sequence of ints; the same seed always gives the same example.
    `game_view` uses the real screenshots' camera and ground pattern (zoomed
    in, map corners off screen), with a village in the middle of the map."""
    rng = np.random.default_rng(seed)
    catalog = catalog or building_catalog()
    if game_view:
        th = int(rng.choice([t for t in sorted(basegen.TH_PRESETS) if t <= 12]))
        layout = [p for p in basegen.generate_base(th, rng) if p.name in catalog]
        size, corners = game_camera(rng, size)
    else:
        layout = sample_layout(rng, catalog)
        size, corners = random_camera(rng, size)
    return SynthExample(render(layout, corners, size, rng, catalog, game_ground=game_view), corners, layout)


def label_dict(image_name: str, corners, layout: list[Placement]) -> dict:
    """The shared "screenshot label" JSON structure (see PLAN.md)."""
    return {"image": image_name, "corners": corners_to_dict(corners),
            "layout": [{"name": p.name, "x": int(p.x), "y": int(p.y), "level": int(p.level)} for p in layout]}


def write_dataset(out_dir: str | Path, n: int, seed: int = 0, size: tuple[int, int] | None = None) -> list[Path]:
    """Write n synthetic screenshots and their label JSONs, in exactly the
    format real labelled screenshots use. Returns the label paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        ex = make_example([seed, i], size=size)
        name = f"synth_{seed}_{i:04d}"
        ex.image.save(out / f"{name}.png")
        path = out / f"{name}.json"
        path.write_text(json.dumps(label_dict(f"{name}.png", ex.corners, ex.layout), indent=1))
        paths.append(path)
    return paths
