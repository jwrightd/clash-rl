"""Builds the browser pages (replay viewer, base editor) as single HTML files.

The pages share their drawing code: `iso.js` (projection, primitives, ground,
building, troop and spell art), `logic.js` (the editor's layout validation and
homography) and `replay_logic.js` (how the viewer reads a replay) live in this
directory and are inlined into each page template at build time, together
with the page's data. The result works from file:// with no network access.
"""

from __future__ import annotations

import importlib
import json
import re
import time
from pathlib import Path

from .. import stats

WEB_DIR = Path(__file__).parent
EDITOR_TEMPLATE = WEB_DIR.parent / "editor.html"
EDITOR_DATA_PLACEHOLDER = "/*__EDITOR_DATA__*/null"

# `/*__INLINE:iso.js__*/` in a template is replaced by that file's content.
_INLINE = re.compile(r"/\*__INLINE:([\w.\-]+)__\*/")


def inline_shared(html: str) -> str:
    """Replace every inline marker with the named file from this directory."""
    return _INLINE.sub(lambda m: (WEB_DIR / m.group(1)).read_text(), html)


def embed_json(data) -> str:
    """JSON that is safe to paste inside a <script> element."""
    text = json.dumps(data, separators=(",", ":"))
    # A "</script>" inside a string would end the script element early.
    return text.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _building_names() -> list[str]:
    """Names in the building table, however the stats module exposes them."""
    names = getattr(stats, "building_names", None)
    if callable(names):
        return list(names())
    load = getattr(stats, "_load", None)
    if callable(load):
        try:
            return list(load("buildings.toml").keys())
        except Exception:
            pass
    import tomllib

    data_dir = Path(getattr(stats, "DATA_DIR", Path(stats.__file__).parent / "data"))
    with open(data_dir / "buildings.toml", "rb") as f:
        return list(tomllib.load(f).keys())


def building_catalog() -> list[dict]:
    """Every building the simulator knows, read from the stats tables."""
    out = []
    for name in _building_names():
        try:
            st = stats.building(name)
            out.append({
                "name": name,
                "size": int(st.size),
                "category": str(st.category),
                "max_level": int(stats.max_level("building", name)),
            })
        except Exception:  # an entry that is not a placeable building
            continue
    return out


def _layouts():
    """The layouts module (caps, levels, validation), or None without it."""
    try:
        return importlib.import_module(f"{__package__.rsplit('.', 1)[0]}.layouts")
    except Exception:
        return None


def _cap_levels(layouts) -> list[int]:
    """Every town hall level the caps table covers."""
    out = []
    for th in range(1, 31):
        try:
            layouts.building_caps(th)
        except Exception:
            if out:
                break
            continue
        out.append(th)
    return out


def caps_by_town_hall() -> dict[str, dict[str, int]] | None:
    """Per-town-hall building count caps, or None when they are not available."""
    layouts = _layouts()
    if layouts is None or not callable(getattr(layouts, "building_caps", None)):
        return None
    caps = {}
    for th in _cap_levels(layouts):
        try:
            caps[str(th)] = {str(k): int(v) for k, v in layouts.building_caps(th).items()}
        except Exception:
            continue
    return caps or None


def levels_by_town_hall() -> dict[str, dict[str, int]] | None:
    """Highest level of every catalog building at each town hall level
    (0 = not available there), or None when the layouts module cannot say."""
    layouts = _layouts()
    top = getattr(layouts, "max_building_level", None)
    if layouts is None or not callable(top):
        return None
    out = {}
    for th in _cap_levels(layouts):
        row = {}
        for name in _building_names():
            try:
                level = top(name, th)
            except Exception:
                continue
            if level is not None:
                row[name] = int(level)
        out[str(th)] = row
    return out or None


def town_hall_choices() -> list[int]:
    """Town hall levels the editor offers: the ones bases can be built for."""
    layouts = _layouts()
    try:
        return [int(th) for th in layouts.supported_ths()]
    except Exception:
        pass
    try:
        return list(range(1, stats.max_level("building", "town_hall") + 1))
    except Exception:
        return list(range(1, 6))


def real_sizes() -> dict[str, int]:
    """Footprints of real buildings the simulator has no data for yet (the
    validator still checks them for bounds and overlaps)."""
    sizes = getattr(_layouts(), "_REAL_SIZES", None)
    known = set(_building_names())
    return {str(k): int(v) for k, v in sizes.items() if k not in known} if isinstance(sizes, dict) else {}


def _plain_layout(layout) -> list[dict]:
    """Layout entries (Placement objects or dicts) as plain dicts."""
    out = []
    for p in layout:
        d = p if isinstance(p, dict) else p.__dict__
        out.append({"name": str(d["name"]), "x": int(d["x"]), "y": int(d["y"]),
                    "level": int(d.get("level", 1))})
    return out


def _map_size() -> int:
    try:
        from ..world import MAP_SIZE
        return int(MAP_SIZE)
    except Exception:
        return 44


def editor_data(layout=None, layout_name: str | None = None) -> dict:
    data = {
        "map_size": _map_size(),
        "catalog": building_catalog(),
        "caps": caps_by_town_hall(),
        "levels": levels_by_town_hall(),
        "ths": town_hall_choices(),
        "real_sizes": real_sizes(),
        "layout": None,
        "layout_name": layout_name,
        "build": "",
    }
    if layout is not None:
        data["layout"] = _plain_layout(layout)
        # A fresh id per build: the page shows the embedded layout instead of
        # its autosave the first time each build is opened.
        data["build"] = f"{time.time():.3f}"
    return data


def render_editor(data: dict) -> str:
    """The editor page as a string, with the shared code and `data` inlined."""
    html = EDITOR_TEMPLATE.read_text()
    assert EDITOR_DATA_PLACEHOLDER in html
    return inline_shared(html).replace(EDITOR_DATA_PLACEHOLDER, embed_json(data))


def build_editor(out: str | Path, layout=None, layout_name: str | None = None) -> Path:
    """Write the self-contained editor page. `layout` (optional) is preloaded."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_editor(editor_data(layout, layout_name)))
    return out
