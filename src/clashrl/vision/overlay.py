"""Review overlays: a screenshot with the detected grid and a layout drawn on
top, so one picture is enough to check a parse (or a label) by eye.

Each footprint is outlined on the ground, filled lightly, and tagged with a
short code and level ("AT4" = archer tower level 4). One-tile pieces (walls,
small traps) get an outline, a centre dot in a per-type colour and just their
level digit. A legend under the picture explains the codes.
"""

from __future__ import annotations

import colorsys
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..world import MAP_SIZE, Placement
from .catalog import Catalog, building_catalog
from .geometry import MapGeometry

N = MAP_SIZE


def short_codes(names) -> dict[str, str]:
    """Unique 1-3 letter codes: initials for multi-word names ("archer_tower"
    -> "AT"), the first letters otherwise ("cannon" -> "Can")."""
    codes: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        words = [w for w in name.split("_") if w]
        cands = []
        if len(words) > 1:
            cands.append("".join(w[0] for w in words).upper())
            cands.append((words[0][0] + words[1][:2]).title())
        cands += [name[:k].title() for k in (3, 4, 5, len(name))]
        code = next((c for c in cands if c not in used), name)
        used.add(code)
        codes[name] = code
    return codes


def _color(i: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((0.07 + i * 0.6180339887) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:        # very old Pillow: fixed-size bitmap font
        return ImageFont.load_default()


def draw_overlay(image: Image.Image, corners, layout: list[Placement] | None = None,
                 catalog: Catalog | None = None, title: str | None = None,
                 grid: bool = True, coords: bool = True, legend: bool = True,
                 scores: list[float] | None = None, light: bool = False) -> Image.Image:
    """Return a copy of `image` with the map grid and `layout` drawn on it.

    `coords` writes the tile coordinates "x,y" at every fourth grid crossing,
    which is what makes it possible to read positions off the picture.
    `scores` (one per placement) are appended to the tags when given.
    `light` draws outlines only (no fill; walls as a bare dot), so the sprites
    stay visible: the style for checking a label against the picture.
    """
    catalog = catalog or building_catalog()
    geom = MapGeometry(corners)
    tw, th = geom.tile_size()
    base = image.convert("RGB")
    w, h = base.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def px(pts):
        return [(float(a), float(b)) for a, b in geom.tile_to_pixel(np.asarray(pts, dtype=np.float64))]

    if grid:
        for i in range(N + 1):
            strong = i % 4 == 0
            col = (255, 255, 255, (110 if strong else 45) if light else (150 if strong else 70))
            d.line(px([(i, 0), (i, N)]), fill=col, width=2 if strong and not light else 1)
            d.line(px([(0, i), (N, i)]), fill=col, width=2 if strong and not light else 1)
        d.line(px([(0, 0), (N, 0), (N, N), (0, N), (0, 0)]), fill=(255, 40, 40, 230), width=4)

    names = list(catalog.names)
    extra = sorted({p.name for p in layout or []} - set(names))
    codes = short_codes(names + extra)
    order = {n: i for i, n in enumerate(names + extra)}
    f_tag = _font(max(int(th * 0.42), 11))
    f_small = _font(max(int(th * 0.32), 9))

    tags = []
    for k, p in enumerate(layout or []):
        s = catalog.size(p.name) if p.name in catalog else 1
        col = _color(order[p.name])
        poly = px([(p.x, p.y), (p.x + s, p.y), (p.x + s, p.y + s), (p.x, p.y + s)])
        (c,) = px([(p.x + s / 2, p.y + s / 2)])
        is_wall = p.name in catalog and catalog.categories[catalog.index(p.name)] == "wall"
        if light:
            if is_wall:
                r = max(th * 0.11, 2)
                d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col + (255,), outline=(0, 0, 0, 255))
                continue
            d.line(poly + [poly[0]], fill=(0, 0, 0, 255), width=4)
            d.line(poly + [poly[0]], fill=col + (255,), width=2)
            text = f"{codes[p.name]}{p.level}"
            if scores is not None:
                text += f" {scores[k]:.2f}"
            tags.append(((c[0], c[1] + (s - 1) * th * 0.3), text, f_small if s == 1 else f_tag))
            continue
        d.polygon(poly, fill=col + (60,))
        d.line(poly + [poly[0]], fill=col + (255,), width=3 if s > 1 else 2)
        if s == 1:
            r = max(th * 0.13, 2)
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col + (255,), outline=(0, 0, 0, 255))
            if p.name in catalog and catalog.categories[catalog.index(p.name)] != "wall":
                tags.append((c, f"{codes[p.name]}{p.level}", f_small))
            elif th >= 30:
                tags.append(((c[0], c[1] - th * 0.3), str(p.level), f_small))
        else:
            text = f"{codes[p.name]}{p.level}"
            if scores is not None:
                text += f" {scores[k]:.2f}"
            tags.append((c, text, f_tag))

    if grid and coords:
        f_xy = _font(max(int(th * 0.26), 9))
        for x in range(0, N + 1, 4):
            for y in range(0, N + 1, 4):
                (c,) = px([(x, y)])
                if 0 <= c[0] < w and 0 <= c[1] < h:
                    d.text(c, f"{x},{y}", font=f_xy, fill=(255, 255, 255, 235), anchor="mm",
                           stroke_width=2, stroke_fill=(0, 0, 0, 235))
    for c, text, font in tags:
        d.text(c, text, font=font, fill=(255, 255, 255, 255), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 255))

    out = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
    if not (legend or title):
        return out

    # Legend strip under the picture.
    counts = Counter((p.name, p.level) for p in layout or [])
    by_name: dict[str, list[str]] = {}
    for (name, level), n in sorted(counts.items(), key=lambda t: (order[t[0][0]], t[0][1])):
        by_name.setdefault(name, []).append(f"L{level}x{n}")
    f_leg = _font(max(h // 48, 12))
    line_h = int(f_leg.size * 1.5) if hasattr(f_leg, "size") else 18
    entries = [(name, f"{codes[name]} = {name}  " + " ".join(v)) for name, v in by_name.items()]
    col_w = max(w // 3, 1)
    rows = (len(entries) + 2) // 3 + (1 if title else 0)
    strip = Image.new("RGB", (w, rows * line_h + 12), (24, 24, 24))
    ds = ImageDraw.Draw(strip)
    y0 = 6
    if title:
        ds.text((10, y0), title, font=f_leg, fill=(255, 255, 255))
        y0 += line_h
    for i, (name, text) in enumerate(entries):
        x = 10 + (i % 3) * col_w
        y = y0 + (i // 3) * line_h
        ds.rectangle([x, y + 3, x + line_h - 8, y + line_h - 5], fill=_color(order[name]))
        ds.text((x + line_h, y), text, font=f_leg, fill=(235, 235, 235))
    canvas = Image.new("RGB", (w, h + strip.size[1]), (24, 24, 24))
    canvas.paste(out, (0, 0))
    canvas.paste(strip, (0, h))
    return canvas
