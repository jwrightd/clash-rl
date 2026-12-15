"""Builds the browser pages (replay viewer, base editor) as single HTML files.

The pages share their drawing code: `iso.js` (projection, primitives, ground,
building and troop art) and `logic.js` (layout validation, homography) live in
this directory and are inlined into each page template at build time, together
with the page's data. The result works from file:// with no network access.
"""

from __future__ import annotations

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


def caps_by_town_hall() -> dict[str, dict[str, int]] | None:
    """Per-town-hall building count caps, or None when they are not available."""
    try:
        from ..layouts import building_caps
    except Exception:
        return None
    try:
        th_levels = range(1, stats.max_level("building", "town_hall") + 1)
    except Exception:
        th_levels = range(1, 6)
    caps = {}
    for th in th_levels:
        try:
            caps[str(th)] = {str(k): int(v) for k, v in building_caps(th).items()}
        except Exception:
            continue
    return caps or None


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
