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
        pass
    try:
        return [int(th) for th in stats.th_levels()]
    except Exception:
        return []     # the page then offers every level it has caps for


def real_sizes() -> dict[str, int]:
    """Footprints of real buildings the simulator has no data for yet (the
    validator still checks them for bounds and overlaps)."""
    sizes = getattr(_layouts(), "_REAL_SIZES", None)
    known = set(_building_names())
    return {str(k): int(v) for k, v in sizes.items() if k not in known} if isinstance(sizes, dict) else {}


def _plain_layout(layout) -> list[dict]:
    """Layout entries (Placement objects or dicts) as plain dicts. The
    optional keys are kept when they are set, the way clashrl.layouts.to_json
    writes them: "facing" (air sweeper, firespitter), "troops" (clan castle, hero hall)
    and "mode" (X-Bow, skeleton trap).
    An empty troops list is kept too: on a hero hall it means "no defending
    heroes", which is not the same as leaving it out."""
    out = []
    for p in layout:
        d = p if isinstance(p, dict) else p.__dict__
        row = {"name": str(d["name"]), "x": int(d["x"]), "y": int(d["y"]),
               "level": int(d.get("level", 1))}
        facing = d.get("facing")
        if facing is not None:
            row["facing"] = int(facing)
        troops = d.get("troops")
        if troops is not None:
            row["troops"] = json.loads(json.dumps(list(troops)))
        mode = d.get("mode")
        if mode is not None:
            row["mode"] = str(mode)
        out.append(row)
    return out


def placement_options() -> dict:
    """What the editor needs to edit and check the optional placement keys:

        sweepers   {building: {"range", "min_range", "cone"[, "step", "fire"]}}:
                   buildings whose "facing" matters, and the cone to draw for
                   them; "step" (in 45 degree steps) when it turns in bigger
                   steps (a firespitter: 2, 90 degrees), "fire" for one whose
                   cone is the arc it spits fire over
        holders    {building: "troops" | "heroes"}: buildings whose "troops"
                   matter (a clan castle holds troops, a hero hall its heroes)
        capacity   {building: [housing space at level 1, 2, ...]}
        units      {troop: {"housing", "max_level", "hero", "defends"}}:
                   "defends" = the simulator can field it as a defending troop
        guards     {town hall level: [heroes that defend a base of that level]}
        modes      {building or trap: {"modes": [...], "default", "ranges":
                   {mode: range}, "air": {mode: hits air}, "from": {mode:
                   lowest level}}}: the ones whose "mode" matters (an X-Bow,
                   an inferno tower, a spell tower, a skeleton trap); "from"
                   only when a mode needs more than level 1 (a spell tower's
                   poison from 2, invisibility from 3), ranges and air at
                   that level; a guardian's post (the town hall, the
                   guardian shrine) has "levels": {level: {"modes",
                   "default", "what": "guardian" | "troops"}}, the modes each
                   level takes (a level not listed takes none)
        slots      {building: [hero slots at level 1, 2, ...]} (the hero hall)

    Everything is read defensively: a simulator without one of these features
    gives an empty table and the page hides that control."""
    sweepers, holders, capacity, units, guards = {}, {}, {}, {}, {}
    for name in _building_names():
        try:
            st = stats.building(name)
        except Exception:
            continue
        if float(getattr(st, "push", 0.0) or 0.0) > 0.0:
            sweepers[name] = {"range": float(getattr(st, "range", 0.0) or 0.0),
                              "min_range": float(getattr(st, "min_range", 0.0) or 0.0),
                              "cone": float(getattr(st, "cone", 0.0) or 0.0)}
        elif float(getattr(st, "arc", 0.0) or 0.0) > 0.0:
            # A firespitter: fires over an arc round where it faces, turns in steps of 90 degrees.
            sweepers[name] = {"range": float(getattr(st, "range", 0.0) or 0.0),
                              "min_range": float(getattr(st, "min_range", 0.0) or 0.0),
                              "cone": float(st.arc), "step": 2, "fire": True}
    # The simulator ties these two options to the buildings by name.
    for name, what in (("clan_castle", "troops"), ("hero_hall", "heroes")):
        if name not in _building_names():
            continue
        holders[name] = what
        if what == "troops":
            try:
                capacity[name] = [int(getattr(stats.building(name, lv), "capacity", 0) or 0)
                                  for lv in range(1, stats.max_level("building", name) + 1)]
            except Exception:
                pass
    try:
        troop_names = list(stats.troop_names())
    except Exception:
        troop_names = []
    for name in troop_names:
        try:
            st = stats.troop(name)
            units[name] = {
                "housing": int(getattr(st, "housing", 1)),
                "max_level": int(stats.max_level("troop", name)),
                "hero": bool(getattr(st, "hero", False)),
                "defends": not bool(getattr(st, "suicide", False)) and float(getattr(st, "dps", 0.0)) > 0.0,
            }
        except Exception:
            continue
    defends = getattr(stats, "hero_defends", None)
    if callable(defends):
        layouts = _layouts()
        for th in (_cap_levels(layouts) if layouts is not None and callable(getattr(layouts, "building_caps", None)) else []):
            try:
                guards[str(th)] = [n for n, u in units.items() if u["hero"] and defends(n, th)]
            except Exception:
                continue
    modes, slots = _modes_and_slots()
    return {"sweepers": sweepers, "holders": holders, "capacity": capacity, "units": units, "guards": guards,
            "modes": modes, "slots": slots}


def _modes_and_slots() -> tuple[dict, dict]:
    """The placement modes the simulator reads (an X-Bow's from its stats, a
    skeleton trap's "ground"/"air", which World._add_trap checks) and the hero
    hall's slots per level. Read defensively: missing features give {}."""
    modes, slots = {}, {}
    names = list(_building_names())
    try:
        names += [n for n in stats.trap_names() if n not in names]
    except Exception:
        pass
    for name in names:
        try:
            st = stats.building(name)
        except Exception:
            continue
        listed = tuple(getattr(st, "modes", ()) or ())
        if listed:
            entry = {"modes": list(listed), "default": str(getattr(st, "mode", "") or listed[0]), "ranges": {}, "air": {}}
            try:
                top = int(stats.max_level("building", name))
            except Exception:
                top = 1
            low = {}
            for m in listed:
                # The lowest level that can hold the mode (a spell tower's poison
                # comes at level 2): stats.building refuses it below that.
                for lv in range(1, max(1, top) + 1):
                    try:
                        ms = stats.building(name, lv, m)
                    except Exception:
                        continue
                    low[m] = lv
                    entry["ranges"][m] = float(getattr(ms, "range", 0.0) or 0.0)
                    entry["air"][m] = bool(getattr(ms, "hits_air", False))
                    break
            if any(lv > 1 for lv in low.values()):
                entry["from"] = low
            modes[name] = entry
        elif getattr(st, "category", "") == "trap" and int(getattr(st, "spawned", 0) or 0) > 0:
            modes[name] = {"modes": ["ground", "air"], "default": "ground", "ranges": {}, "air": {"ground": False, "air": True}}
        elif int(getattr(st, "guardian_from", 0) or 0) > 0:
            # A guardian's post (the town hall at 18, the guardian shrine): its mode names the
            # guardian; a level 19 town hall's names the troops it holds. Which, per level.
            entry = _post_modes(name)
            if entry:
                modes[name] = entry
        if name == "hero_hall":
            try:
                n = stats.max_level("building", name)
                levels = [int(getattr(stats.building(name, lv), "slots", 0) or 0) for lv in range(1, n + 1)]
            except Exception:
                levels = []
            if any(levels):
                slots[name] = levels
    return modes, slots


def _post_modes(name: str) -> dict | None:
    """The modes of a guardian's post by level: {"modes": every one, "default",
    "ranges": {}, "air": {}, "levels": {level: {"modes", "default", "what":
    "guardian" | "troops"}}}. A level missing from "levels" takes no mode
    (a town hall below 18). None when no level has any."""
    try:
        top = int(stats.max_level("building", name))
    except Exception:
        return None
    levels, every = {}, []
    for lv in range(1, max(1, top) + 1):
        try:
            here = stats.building(name, lv)
        except Exception:
            continue
        guardians = [str(g) for g in (getattr(here, "guardians", ()) or ())]
        troops = [str(t[0]) for t in (getattr(here, "hall_troops", ()) or ())]
        if guardians:
            levels[str(lv)] = {"modes": guardians, "default": guardians[0], "what": "guardian"}
        elif troops:
            pick = str(getattr(here, "hall_default", "") or troops[0])
            levels[str(lv)] = {"modes": troops, "default": pick if pick in troops else troops[0], "what": "troops"}
        else:
            continue
        every += [m for m in levels[str(lv)]["modes"] if m not in every]
    if not levels:
        return None
    last = levels[max(levels, key=int)]
    return {"modes": every, "default": last["default"], "ranges": {}, "air": {}, "levels": levels}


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
        "options": placement_options(),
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
