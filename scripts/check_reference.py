"""Validate the reference stat tables and compare the simulator's data to them.

    uv run python scripts/check_reference.py            # validate + list mismatches
    uv run python scripts/check_reference.py --all      # also list values that match

Part 1 checks every file in reference/stats/ against the schema described in
reference/stats/README.md plus basic sanity rules (levels contiguous from 1,
hitpoints never drop with level, counts never drop with Town Hall level, no
nulls in verified entries, ...). Any failure makes the script exit with 1.

Part 2 prints, for every building and troop level the simulator has in
src/clashrl/data/*.toml, the simulator's value next to the reference value.
Mismatches there are the to-do list for the simulator; they do not change the
exit code.

Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference" / "stats"
SIM_DATA = ROOT / "src" / "clashrl" / "data"
SIM_STATS = ROOT / "src" / "clashrl" / "stats.py"

FILES = {
    "defenses.json": "defenses",
    "traps.json": "traps",
    "buildings.json": "buildings",
    "troops.json": "troops",
    "spells.json": "spells",
    "heroes.json": "heroes",
    "siege_machines.json": "siege_machines",
    "pets.json": "pets",
    "town_halls.json": "town_halls",
    "constants.json": "constants",
}
BUILDING_CATEGORIES = {"town_hall", "wall", "resource", "other"}
DAMAGE_TYPES = {"single", "splash", "multi_target", "none", "heal_splash", "chain"}
FAVORITE_TARGETS = {"none", "defenses", "walls", "resources", "air_defense", "highest_housing_space", "heroes", "town_hall",
                    "rubble"}
NUM = (int, float)


# --------------------------------------------------------------------------
# Part 1: validation
# --------------------------------------------------------------------------
class Checker:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checks = 0

    def ok(self, cond: bool, msg: str) -> bool:
        self.checks += 1
        if not cond:
            self.errors.append(msg)
        return cond

    def need(self, obj: dict, key: str, types, where: str) -> bool:
        if not self.ok(key in obj, f"{where}: missing '{key}'"):
            return False
        val = obj[key]
        good = isinstance(val, types) and not (isinstance(val, bool) and types in (NUM, int, float))
        return self.ok(good, f"{where}: '{key}' has wrong type ({type(val).__name__})")


def is_num(v) -> bool:
    return isinstance(v, NUM) and not isinstance(v, bool)


def find_nulls(obj, path: str, out: list[str]) -> None:
    if obj is None:
        out.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            find_nulls(v, f"{path}.{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            find_nulls(v, f"{path}[{i}]", out)


def check_numbers(c: Checker, obj, path: str) -> None:
    """Every number in the file must be finite and not negative."""
    if is_num(obj):
        c.ok(obj >= 0 and obj == obj and obj not in (float("inf"),), f"{path}: bad number {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_numbers(c, v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_numbers(c, v, f"{path}[{i}]")


def check_levels(c: Checker, levels, where: str, start: int = 1, require=(), monotone=("hp",)) -> None:
    if not c.ok(isinstance(levels, list) and len(levels) > 0, f"{where}: 'levels' must be a non-empty list"):
        return
    prev: dict[str, float] = {}
    for i, lv in enumerate(levels):
        w = f"{where} level#{i + 1}"
        if not c.ok(isinstance(lv, dict), f"{w}: not an object"):
            continue
        c.ok(lv.get("level") == start + i, f"{w}: levels must be contiguous from {start} (got {lv.get('level')!r})")
        for key in require:
            c.ok(is_num(lv.get(key)), f"{w}: missing numeric '{key}'")
        for key, val in lv.items():
            if isinstance(val, (dict, list)):
                continue
            c.ok(is_num(val), f"{w}: '{key}' is not a number")
        for key in monotone:
            if is_num(lv.get(key)):
                if key in prev:
                    c.ok(lv[key] >= prev[key], f"{w}: '{key}' drops from {prev[key]} to {lv[key]}")
                prev[key] = lv[key]


def check_hit_consistency(c: Checker, entry: dict, where: str) -> None:
    """damage_per_hit should equal dps * attack_speed (catches shifted columns).

    A defense that fires in bursts (time_between_bursts, shots_per_burst) states
    dps averaged over the burst cycle: dps * time_between_bursts / shots_per_burst.
    """
    if entry.get("damage_per_hit_matches_dps") is False:
        # the source's own dps and damage per hit disagree; allowed only when the entry says so in 'conflicts'
        c.ok(any("damage_per_hit" in x for x in entry.get("conflicts", [])),
             f"{where}: damage_per_hit_matches_dps is false but no 'conflicts' entry explains it")
        return
    speed = entry.get("attack_speed")
    if is_num(entry.get("time_between_bursts")) and is_num(entry.get("shots_per_burst")):
        cycle = entry["time_between_bursts"]
        if entry.get("time_between_bursts_is_pause") is True and is_num(speed):
            # the pause after a burst whose shots are attack_speed apart (Firespitter)
            cycle += (entry["shots_per_burst"] - 1) * speed
        speed = cycle / entry["shots_per_burst"]
    if not is_num(speed):
        return
    for lv in entry.get("levels", []):
        for per_s, per_hit in (("dps", "damage_per_hit"), ("heal_per_second", "heal_per_pulse")):
            if is_num(lv.get(per_s)) and is_num(lv.get(per_hit)):
                want = lv[per_s] * speed
                c.ok(abs(want - lv[per_hit]) <= max(0.06, 0.01 * want),
                     f"{where} level {lv.get('level')}: {per_hit} {lv[per_hit]} != {per_s} {lv[per_s]} x attack_speed {speed}")


def check_attack_fields(c: Checker, obj: dict, where: str, need_damage_type: bool = True) -> None:
    for key in ("range", "min_range"):
        c.need(obj, key, NUM, where)
    for key in ("hits_ground", "hits_air"):
        c.need(obj, key, bool, where)
    if need_damage_type:
        c.need(obj, "attack_speed", NUM, where)
        if c.need(obj, "damage_type", str, where):
            c.ok(obj["damage_type"] in DAMAGE_TYPES, f"{where}: unknown damage_type {obj['damage_type']!r}")


def check_entry_common(c: Checker, key: str, entry: dict, where: str, source_ids: set[str]) -> None:
    c.ok(entry.get("name") == key, f"{where}: 'name' must equal its key")
    c.need(entry, "verified", bool, where)
    if c.need(entry, "sources", list, where):
        c.ok(len(entry["sources"]) > 0, f"{where}: no sources")
        for s in entry["sources"]:
            c.ok(s in source_ids, f"{where}: source {s!r} is not listed in the file's sources")
    for field, src in (entry.get("field_sources") or {}).items():
        c.ok(src in source_ids, f"{where}: field_sources.{field} names unlisted source {src!r}")
    if entry.get("verified", False):
        nulls: list[str] = []
        find_nulls(entry, where, nulls)
        c.ok(not nulls, f"{where}: null in a verified entry at {', '.join(nulls[:3])}")
    if "favorite_target" in entry:
        c.ok(entry["favorite_target"] in FAVORITE_TARGETS, f"{where}: unknown favorite_target {entry['favorite_target']!r}")
    for note_key in ("notes", "conflicts"):
        if note_key in entry:
            c.ok(isinstance(entry[note_key], list) and all(isinstance(n, str) for n in entry[note_key]),
                 f"{where}: '{note_key}' must be a list of strings")


def check_defense(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "defense", f"{w}: category must be 'defense'")
    c.need(e, "size", int, w)
    c.need(e, "unlock_town_hall", int, w)
    c.need(e, "favorite_target", str, w)
    check_levels(c, e.get("levels"), w, require=("hp", "town_hall_required"), monotone=("hp", "town_hall_required", "dps"))
    modes = e.get("modes", {})
    c.ok(isinstance(modes, dict), f"{w}: 'modes' must be an object")
    if e.get("crafted_defense_host") is True:
        # hosts a seasonal crafted defense whose stats are not recorded: no attack fields of its own
        c.ok("range" not in e and not modes, f"{w}: a crafted_defense_host has no attack fields")
        return
    full_modes = [m for m in modes.values() if isinstance(m, dict) and "range" in m and "hits_ground" in m]
    if "range" in e:
        # a defense that only hits back when it is hit (Spiky Tower) has no attack_speed of its own
        retaliates = e.get("retaliates_only") is True
        check_attack_fields(c, e, w, need_damage_type=not retaliates)
        if retaliates and c.need(e, "damage_type", str, w):
            c.ok(e["damage_type"] in DAMAGE_TYPES, f"{w}: unknown damage_type {e['damage_type']!r}")
        check_hit_consistency(c, e, w)
    else:
        c.ok(len(full_modes) > 0, f"{w}: needs range/targets at the top level or in a mode")
    for mname, mode in modes.items():
        mw = f"{w} mode '{mname}'"
        check_attack_fields(c, mode, mw, need_damage_type="attack_speed" in mode)
        if "levels" in mode:
            check_levels(c, mode["levels"], mw, start=mode.get("min_level", 1), monotone=("dps", "dps_initial"))
            c.ok(mode["levels"][-1]["level"] == e["levels"][-1]["level"], f"{mw}: levels must run up to the building's top level")


def check_trap(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "trap", f"{w}: category must be 'trap'")
    c.need(e, "size", int, w)
    c.need(e, "trigger_radius", NUM, w)
    c.need(e, "unlock_town_hall", int, w)
    check_levels(c, e.get("levels"), w, require=("town_hall_required",),
                 monotone=("damage", "town_hall_required", "spring_capacity", "spawned_units"))
    if "modes" not in e:
        c.need(e, "hits_ground", bool, w)
        c.need(e, "hits_air", bool, w)
    for mname, mode in e.get("modes", {}).items():
        check_levels(c, mode.get("skeleton_levels"), f"{w} mode '{mname}'", require=("hp", "dps"))


def check_building(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") in BUILDING_CATEGORIES, f"{w}: unknown category {e.get('category')!r}")
    c.need(e, "size", int, w)
    c.need(e, "counts_toward_destruction", bool, w)
    c.ok(e.get("counts_toward_destruction") == (e.get("category") != "wall"), f"{w}: only walls are excluded from destruction")
    c.need(e, "unlock_town_hall", int, w)
    check_levels(c, e.get("levels"), w, require=("hp", "town_hall_required"), monotone=("hp", "town_hall_required"))


def check_troop(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "troop", f"{w}: category must be 'troop'")
    c.ok(e.get("resource") in ("elixir", "dark_elixir"), f"{w}: bad resource")
    c.need(e, "flying", bool, w)
    # a troop that attacks nothing (Furnace: it only spawns units) needs no attack_speed / range
    no_attack = e.get("damage_type") == "none" and e.get("hits_ground") is False and e.get("hits_air") is False
    keys = ("speed",) if no_attack else ("speed", "range") if e.get("suicide") is True else ("speed", "attack_speed", "range")
    for key in keys:
        c.need(e, key, NUM, w)
    for key in ("hits_ground", "hits_air"):
        c.need(e, key, bool, w)
    if c.need(e, "damage_type", str, w):
        c.ok(e["damage_type"] in DAMAGE_TYPES, f"{w}: unknown damage_type")
    c.need(e, "favorite_target", str, w)
    if "summoned_by" not in e:
        c.need(e, "housing", int, w)
        c.need(e, "unlock_town_hall", int, w)
        check_levels(c, e.get("levels"), w, require=("hp", "town_hall_required"), monotone=("hp", "town_hall_required"))
    else:
        check_levels(c, e.get("levels"), w, require=("hp",))
    if "speed_internal" in e:
        c.ok(abs(e["speed_internal"] / 100 - e.get("speed_tiles_per_second", -1)) < 1e-9,
             f"{w}: speed_tiles_per_second must be speed_internal / 100")
        c.ok(abs(e["speed_internal"] / 12.5 - e["speed"]) <= 0.5, f"{w}: speed_internal / 12.5 should round to speed")
    check_hit_consistency(c, e, w)


def check_siege_machine(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "siege_machine", f"{w}: category must be 'siege_machine'")
    c.ok(e.get("resource") == "elixir", f"{w}: bad resource")
    c.need(e, "flying", bool, w)
    no_attack = e.get("damage_type") == "none"
    bursts = is_num(e.get("time_between_bursts")) and is_num(e.get("shots_per_burst"))
    # a machine without an attack (Siege Barracks) needs no attack fields; a burst-firing one
    # (Flame Flinger) gives time_between_bursts / shots_per_burst instead of attack_speed
    keys = ("speed",) if no_attack else ("speed", "range") if bursts else ("speed", "attack_speed", "range")
    for key in keys:
        c.need(e, key, NUM, w)
    for key in ("hits_ground", "hits_air"):
        c.need(e, key, bool, w)
    if no_attack:
        c.ok(e.get("hits_ground") is False and e.get("hits_air") is False, f"{w}: a machine with damage_type 'none' hits nothing")
    if c.need(e, "damage_type", str, w):
        c.ok(e["damage_type"] in DAMAGE_TYPES, f"{w}: unknown damage_type")
    c.need(e, "favorite_target", str, w)
    c.need(e, "housing", int, w)
    c.need(e, "workshop_required", int, w)
    c.need(e, "unlock_town_hall", int, w)
    need = ("hp", "town_hall_required") if no_attack else ("hp", "dps", "town_hall_required")
    check_levels(c, e.get("levels"), w, require=need, monotone=("hp", "dps", "town_hall_required"))
    if "speed_internal" in e:
        c.ok(abs(e["speed_internal"] / 100 - e.get("speed_tiles_per_second", -1)) < 1e-9,
             f"{w}: speed_tiles_per_second must be speed_internal / 100")
        c.ok(abs(e["speed_internal"] / 12.5 - e["speed"]) <= 0.5, f"{w}: speed_internal / 12.5 should round to speed")
    check_hit_consistency(c, e, w)


def check_pet(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "pet", f"{w}: category must be 'pet'")
    c.need(e, "flying", bool, w)
    for key in ("speed", "attack_speed", "range"):
        c.need(e, key, NUM, w)
    for key in ("hits_ground", "hits_air"):
        c.need(e, key, bool, w)
    if c.need(e, "damage_type", str, w):
        c.ok(e["damage_type"] in DAMAGE_TYPES, f"{w}: unknown damage_type")
    c.need(e, "favorite_target", str, w)
    c.need(e, "pet_house_required", int, w)
    c.need(e, "unlock_town_hall", int, w)
    check_levels(c, e.get("levels"), w, require=("hp", "pet_house_required", "town_hall_required"),
                 monotone=("hp", "dps", "heal_per_second", "pet_house_required", "town_hall_required"))
    levels = e.get("levels") or [{}]
    c.ok(levels[0].get("pet_house_required") == e.get("pet_house_required"),
         f"{w}: level 1 must need the pet's own pet_house_required")
    c.ok(levels[0].get("town_hall_required") == e.get("unlock_town_hall"), f"{w}: level 1 must need unlock_town_hall")
    if e.get("damage_type") != "none":
        c.ok(all(is_num(lv.get("dps")) for lv in e.get("levels", [])), f"{w}: an attacking pet needs dps at every level")
    if "speed_internal" in e:
        c.ok(abs(e["speed_internal"] / 100 - e.get("speed_tiles_per_second", -1)) < 1e-9,
             f"{w}: speed_tiles_per_second must be speed_internal / 100")
        c.ok(abs(e["speed_internal"] / 12.5 - e["speed"]) <= 0.5, f"{w}: speed_internal / 12.5 should round to speed")
    check_hit_consistency(c, e, w)


def check_pet_caps(c: Checker, pets: dict, buildings: dict) -> None:
    """Each Pet House level's pet_level_caps must match the pets' own pet_house_required columns."""
    house = buildings.get("pet_house")
    if not house:
        c.ok(not pets, "pets.json: pets need a pet_house in buildings.json")
        return
    for lv in house.get("levels", []):
        caps = lv.get("pet_level_caps", {})
        for name, e in pets.items():
            own = max([x["level"] for x in e.get("levels", []) if x.get("pet_house_required", 99) <= lv["level"]] or [0])
            if own or name in caps:
                c.ok(caps.get(name) == own,
                     f"buildings.json:pet_house level {lv['level']}: cap of {name} is {caps.get(name)!r}, the pet's levels give {own}")


def check_town_hall_weapons(c: Checker, th: dict) -> None:
    """buildings.json town_hall.weapon: one stat line per Town Hall level that has a weapon."""
    weapon = th.get("weapon", {})
    for name, wd in weapon.items():
        if not isinstance(wd, dict):
            continue
        w = f"buildings.json:town_hall.weapon.{name}"
        c.need(wd, "town_hall_level", int, w)
        for key in ("range", "min_range", "attack_speed", "dps", "damage_per_hit", "hp", "max_targets"):
            c.need(wd, key, NUM, w)
        for key in ("hits_ground", "hits_air"):
            c.need(wd, key, bool, w)
        if c.need(wd, "damage_type", str, w):
            c.ok(wd["damage_type"] in DAMAGE_TYPES, f"{w}: unknown damage_type")
        if all(is_num(wd.get(k)) for k in ("dps", "attack_speed", "damage_per_hit")):
            want = wd["dps"] * wd["attack_speed"]
            c.ok(abs(want - wd["damage_per_hit"]) <= max(0.06, 0.01 * want),
                 f"{w}: damage_per_hit {wd['damage_per_hit']} != dps x attack_speed")
        lvl = wd.get("town_hall_level")
        rows = [lv for lv in th.get("levels", []) if lv.get("level") == lvl]
        if rows and is_num(wd.get("hp")):
            c.ok(rows[0].get("hp") == wd["hp"], f"{w}: hp must be the Town Hall's hp at level {lvl}")


def check_super_troops(c: Checker, doc: dict, source_ids: set[str]) -> None:
    """troops.json 'super_troops': level numbers are the base troop's, starting at base_level_required."""
    troops = doc.get("entries", {})
    for key, e in doc.get("super_troops", {}).items():
        w = f"troops.json:super_troops.{key}"
        check_entry_common(c, key, e, w, source_ids)
        c.ok(e.get("base_troop") in troops, f"{w}: unknown base_troop {e.get('base_troop')!r}")
        if not c.need(e, "base_level_required", int, w):
            continue
        c.need(e, "housing", int, w)
        c.need(e, "speed", NUM, w)
        base = troops.get(e.get("base_troop"), {})
        levels = e.get("levels", [])
        check_levels(c, levels, w, start=e["base_level_required"], require=("hp",), monotone=("hp",))
        if levels and base.get("levels"):
            c.ok(levels[-1]["level"] <= len(base["levels"]), f"{w}: levels run past the base troop's top level")


def check_spell(c: Checker, e: dict, w: str) -> None:
    c.ok(e.get("category") == "spell", f"{w}: category must be 'spell'")
    c.ok(e.get("resource") in ("elixir", "dark_elixir"), f"{w}: bad resource")
    c.need(e, "housing", int, w)
    c.need(e, "unlock_town_hall", int, w)
    check_levels(c, e.get("levels"), w, require=("town_hall_required",), monotone=("town_hall_required",))
    has_radius = is_num(e.get("radius")) or all(is_num(lv.get("radius")) for lv in e.get("levels", [{}]))
    c.ok(has_radius, f"{w}: needs a radius (constant or per level)")


def check_hero(c: Checker, e: dict, w: str, equipment: dict) -> None:
    c.ok(e.get("category") == "hero", f"{w}: category must be 'hero'")
    c.need(e, "flying", bool, w)
    for key in ("speed", "attack_speed", "range", "search_radius"):
        c.need(e, key, NUM, w)
    for key in ("hits_ground", "hits_air"):
        c.need(e, key, bool, w)
    c.need(e, "unlock_town_hall", int, w)
    check_levels(c, e.get("levels"), w, require=("hp", "dps", "town_hall_required", "hero_hall_required"),
                 monotone=("hp", "dps", "town_hall_required", "hero_hall_required"))
    check_hit_consistency(c, e, w)
    for name in e.get("equipment", []):
        c.ok(name in equipment, f"{w}: equipment {name!r} not defined")


def check_equipment(c: Checker, key: str, e: dict, w: str, heroes: dict) -> None:
    c.ok(e.get("category") == "hero_equipment", f"{w}: category must be 'hero_equipment'")
    c.ok(e.get("hero") in heroes, f"{w}: unknown hero {e.get('hero')!r}")
    c.ok(e.get("ability_type") in ("active", "passive"), f"{w}: bad ability_type")
    check_levels(c, e.get("levels"), w, monotone=())


def check_town_halls(c: Checker, doc: dict, docs: dict) -> None:
    entries = doc["entries"]
    keys = list(entries)
    c.ok(keys == [str(i) for i in range(1, len(keys) + 1)], "town_halls: keys must be '1'..'N' in order")
    known = {}
    for fn in ("defenses.json", "buildings.json", "traps.json", "troops.json", "spells.json", "heroes.json", "siege_machines.json",
               "pets.json"):
        if fn in docs:
            known[fn] = docs[fn]["entries"]
    structures = {**known.get("defenses.json", {}), **known.get("buildings.json", {})}
    groups = {"buildings": structures, "traps": known.get("traps.json", {}), "troops": known.get("troops.json", {}),
              "spells": known.get("spells.json", {}), "heroes": known.get("heroes.json", {}),
              "siege_machines": known.get("siege_machines.json", {}), "pets": known.get("pets.json", {})}
    weapons = known.get("buildings.json", {}).get("town_hall", {}).get("weapon", {})
    # buildings that are merged into another (merged_from, e.g. two Cannons into a Ricochet Cannon) may drop in count
    merged_into: dict[str, set[str]] = {}
    for tgt, ent in structures.items():
        for src in (ent.get("merged_from") or {}) if isinstance(ent, dict) else ():
            if src in structures:
                merged_into.setdefault(src, set()).add(tgt)
    # ... or into the Town Hall's weapon (the Eagle Artillery into the Inferno Artillery)
    for wd in weapons.values():
        for src in (wd.get("merged_from") or {}) if isinstance(wd, dict) else ():
            if src in structures:
                merged_into.setdefault(src, set()).add("town_hall")
    prev = None
    for k in keys:
        e = entries[k]
        w = f"town_halls[{k}]"
        nulls: list[str] = []
        find_nulls(e, w, nulls)
        c.ok(not nulls, f"{w}: contains null")
        c.ok(e.get("town_hall") == int(k), f"{w}: 'town_hall' must equal its key")
        counts = e.get("counts", {})
        levels = e.get("max_levels", {})
        for part in ("buildings", "traps"):
            for name, n in counts.get(part, {}).items():
                c.ok(name in groups[part], f"{w}: counts.{part} names unknown entity {name!r}")
                c.ok(isinstance(n, int) and n > 0, f"{w}: counts.{part}.{name} must be a positive integer")
                c.ok(name in levels.get(part, {}), f"{w}: {name} has a count but no max level")
        c.ok(isinstance(counts.get("walls"), int), f"{w}: counts.walls must be an integer")
        for part, group in groups.items():
            for name, lvl in levels.get(part, {}).items():
                if not c.ok(name in group, f"{w}: max_levels.{part} names unknown entity {name!r}"):
                    continue
                top = len(group[name]["levels"])
                c.ok(isinstance(lvl, int) and 1 <= lvl <= top, f"{w}: max_levels.{part}.{name}={lvl!r} outside 1..{top}")
        for key in ("army_camp_capacity", "spell_capacity"):
            c.ok(isinstance(e.get(key), int), f"{w}: '{key}' must be an integer")
        cc = e.get("clan_castle_capacity", {})
        c.ok(all(isinstance(cc.get(x), int) for x in ("troops", "spells", "siege_machines")), f"{w}: bad clan_castle_capacity")
        if "town_hall_weapon" in e:
            tw = e["town_hall_weapon"]
            wd = weapons.get(tw.get("name"))
            c.ok(isinstance(wd, dict) and wd.get("town_hall_level") == int(k),
                 f"{w}: town_hall_weapon {tw.get('name')!r} is not a weapon of Town Hall {k} in buildings.json")
        c.ok(bool(levels.get("pets")) == ("pet_house" in counts.get("buildings", {})),
             f"{w}: max_levels.pets must be present exactly when there is a Pet House")
        if prev is not None:
            pw = f"town_halls[{k}] vs [{int(k) - 1}]"
            for part in ("buildings", "traps"):
                for name, n in prev["counts"].get(part, {}).items():
                    if any(counts.get("buildings", {}).get(t, 0) > 0 for t in merged_into.get(name, ())):
                        continue
                    c.ok(counts.get(part, {}).get(name, 0) >= n, f"{pw}: count of {name} drops")
            c.ok(counts.get("walls", 0) >= prev["counts"].get("walls", 0), f"{pw}: wall count drops")
            for part in groups:
                for name, lvl in prev["max_levels"].get(part, {}).items():
                    if name in merged_into and name not in counts.get("buildings", {}):
                        continue  # merged away entirely at this Town Hall
                    c.ok(levels.get(part, {}).get(name, 0) >= lvl, f"{pw}: max level of {name} drops")
            for key in ("army_camp_capacity", "spell_capacity"):
                c.ok(e.get(key, 0) >= prev.get(key, 0), f"{pw}: {key} drops")
            for x in ("troops", "spells", "siege_machines"):
                c.ok(cc.get(x, 0) >= prev["clan_castle_capacity"].get(x, 0), f"{pw}: clan castle {x} capacity drops")
        prev = e


def validate() -> tuple[Checker, dict]:
    c = Checker()
    docs: dict[str, dict] = {}
    for fn, category in FILES.items():
        path = REF / fn
        if not c.ok(path.exists(), f"{fn}: file missing"):
            continue
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            c.ok(False, f"{fn}: invalid JSON ({exc})")
            continue
        docs[fn] = doc
        c.ok(doc.get("schema_version") == 1, f"{fn}: schema_version must be 1")
        c.ok(doc.get("category") == category, f"{fn}: category must be {category!r}")
        c.ok(isinstance(doc.get("retrieved"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", doc.get("retrieved", "")) is not None,
             f"{fn}: 'retrieved' must be a YYYY-MM-DD date")
        c.ok(isinstance(doc.get("game_update"), dict), f"{fn}: missing game_update")
        sources = doc.get("sources")
        source_ids: set[str] = set()
        if c.ok(isinstance(sources, list) and len(sources) > 0, f"{fn}: needs a non-empty 'sources' list"):
            for s in sources:
                # A source is a web page (https url) or project evidence kept in
                # the repository (paths of the files, for example labelled
                # screenshots).
                good = isinstance(s, dict) and isinstance(s.get("id"), str) and (
                    str(s.get("url", "")).startswith("https://")
                    or (isinstance(s.get("paths"), list) and len(s["paths"]) > 0
                        and all(isinstance(x, str) for x in s["paths"])))
                c.ok(good, f"{fn}: every source needs an id and an https url (or a list of repository paths)")
                if good:
                    source_ids.add(s["id"])
        if not c.ok(isinstance(doc.get("entries"), dict) and len(doc["entries"]) > 0, f"{fn}: needs non-empty 'entries'"):
            continue
        check_numbers(c, doc["entries"], fn)
        if category == "town_halls":
            continue
        for key, e in doc["entries"].items():
            w = f"{fn}:{key}"
            if not c.ok(isinstance(e, dict), f"{w}: not an object"):
                continue
            check_entry_common(c, key, e, w, source_ids)
            if category == "defenses":
                check_defense(c, e, w)
            elif category == "traps":
                check_trap(c, e, w)
            elif category == "buildings":
                check_building(c, e, w)
            elif category == "troops":
                check_troop(c, e, w)
            elif category == "spells":
                check_spell(c, e, w)
            elif category == "heroes":
                check_hero(c, e, w, doc.get("equipment", {}))
            elif category == "siege_machines":
                check_siege_machine(c, e, w)
            elif category == "pets":
                check_pet(c, e, w)
        if category == "troops":
            check_numbers(c, doc.get("super_troops", {}), f"{fn}:super_troops")
            check_super_troops(c, doc, source_ids)
        if category == "heroes":
            for key, e in doc.get("equipment", {}).items():
                w = f"{fn}:equipment.{key}"
                check_entry_common(c, key, e, w, source_ids)
                check_equipment(c, key, e, w, doc["entries"])
    if "buildings.json" in docs:
        bents = docs["buildings.json"]["entries"]
        check_town_hall_weapons(c, bents.get("town_hall", {}))
        if "pets.json" in docs:
            check_pet_caps(c, docs["pets.json"]["entries"], bents)
    if "town_halls.json" in docs:
        check_town_halls(c, docs["town_halls.json"], docs)
    # entity names must be unique across the structure files
    seen: dict[str, str] = {}
    for fn in ("defenses.json", "traps.json", "buildings.json"):
        for key in docs.get(fn, {}).get("entries", {}):
            c.ok(key not in seen, f"{fn}:{key}: name already used in {seen.get(key)}")
            seen[key] = fn
    # and across the unit files
    seen = {}
    for fn in ("troops.json", "spells.json", "heroes.json", "siege_machines.json", "pets.json"):
        for key in docs.get(fn, {}).get("entries", {}):
            c.ok(key not in seen, f"{fn}:{key}: name already used in {seen.get(key)}")
            seen[key] = fn
    return c, docs


# --------------------------------------------------------------------------
# Part 2: simulator vs reference
# --------------------------------------------------------------------------
# Places where the simulator knowingly differs from the reference tables. Each
# is listed in src/clashrl/data/SOURCES.md; the reference itself records them as
# unresolved differences between the wiki and the game-file extract. They are
# reported as KNOWN, not as MISMATCH. Keyed by (entity, value).
_EXTRACT = "sim follows the game-file extract (reference: unresolved wiki / extract difference)"
KNOWN_DIFFERENCES = {
    ("building cannon", "L2 th"): _EXTRACT,
    ("building barracks", "L2 th"): _EXTRACT,
    ("building barracks", "L3 th"): _EXTRACT,
    ("building clan_castle", "L1 th"): "sim counts it from Town Hall 3, where it can be rebuilt",
    ("town hall 1", "cannon level"): _EXTRACT,
    ("town hall 1", "barracks level"): _EXTRACT,
    ("town hall 1", "archer level"): "follows from the barracks level",
    ("town hall 1", "giant level"): "follows from the barracks level",
    ("troop headhunter", "speed"): "sim follows the game files and the Troop Movement Speed page (internal 300, shown 24); "
                                   "the reference keeps her own page's 32 and calls it uncertain",
}


class Report:
    def __init__(self, show_all: bool) -> None:
        self.show_all = show_all
        self.rows: list[tuple[str, str, str, object, object, str]] = []

    def add(self, kind: str, name: str, what: str, sim, ref, note: str = "") -> None:
        who = f"{kind} {name}"
        if ref is None:
            status = "NO-REF"
        elif same(sim, ref):
            status = "ok"
        elif (who, what) in KNOWN_DIFFERENCES:
            status, note = "KNOWN", KNOWN_DIFFERENCES[(who, what)]
        else:
            status = "MISMATCH"
        self.rows.append((status, who, what, sim, ref, note))

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r[0] == status)

    def print(self) -> None:
        last = None
        for status, who, what, sim, ref, note in self.rows:
            if status == "ok" and not self.show_all:
                continue
            if who != last:
                print(f"  {who}")
                last = who
            ref_txt = "(not in reference)" if ref is None else fmt(ref)
            tail = f"   [{note}]" if note else ""
            print(f"    {status:<8} {what:<22} sim={fmt(sim):<8} ref={ref_txt}{tail}")


def fmt(v) -> str:
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if is_num(a) and is_num(b):
        return abs(a - b) < 1e-9
    return a == b


def sim_speed_factor() -> float | None:
    """Read SPEED_TO_TILES from the simulator source without importing it."""
    if not SIM_STATS.exists():
        return None
    m = re.search(r"^SPEED_TO_TILES\s*=\s*([\d.]+)\s*(?:/\s*([\d.]+))?", SIM_STATS.read_text(), flags=re.M)
    if not m:
        return None
    return float(m.group(1)) / float(m.group(2) or 1)


def ref_levels_of(r: dict, i: int) -> dict:
    """The reference's level i row of an entry ({} if it has none)."""
    levels = r.get("levels", [])
    return levels[i - 1] if i <= len(levels) else {}


def compare_buildings(docs: dict, rep: Report) -> list[str]:
    sim = tomllib.loads((SIM_DATA / "buildings.toml").read_text())
    ref_all = {**docs["defenses.json"]["entries"], **docs["buildings.json"]["entries"], **docs["traps.json"]["entries"]}
    for name, s in sim.items():
        r = ref_all.get(name)
        if r is None:
            rep.add("building", name, "(whole entry)", "present", None)
            continue
        ref_cat = r["category"]
        rep.add("building", name, "category", s.get("category"), ref_cat)
        rep.add("building", name, "size", s.get("size"), r.get("size"))
        if s.get("category") == "defense":
            # A defense with modes (X-Bow): the plain keys are its default mode's.
            plain = {**r, **r.get("modes", {}).get(s.get("default_mode", ""), {})}
            for key in ("range", "min_range", "attack_speed", "splash_radius", "hits_ground", "hits_air"):
                if key in s:
                    rep.add("building", name, key, s[key], plain.get(key, 0 if key in ("min_range", "splash_radius")
                                                                      and "modes" in r else None))
            for mode, ms in s.get("modes", {}).items():
                rm = r.get("modes", {}).get(mode, {})
                for key in ("range", "hits_air"):
                    if key in ms:
                        rep.add("building", name, f"mode {mode} {key}", ms[key], rm.get(key))
                # DEF-34: the multi-gear tower's modes, one with bursts.
                for key, ref_key in (("attack_speed", "attack_speed"), ("burst_shots", "shots_per_burst"),
                                     ("burst_pause", "time_between_bursts")):
                    if key in ms:
                        rep.add("building", name, f"mode {mode} {key}", ms[key], rm.get(ref_key))
                if "burst_pause" in ms:
                    rep.add("building", name, f"mode {mode} pause after the burst", True,
                            rm.get("time_between_bursts_is_pause"), "sim: World._burst")
                if not ms.get("ramp") and not ms.get("multi") and rm.get("levels") and "attack_speed" in ms:
                    for i, lv in enumerate(s.get("levels", []), start=1):
                        rl = rm["levels"][i - 1] if i <= len(rm["levels"]) else {}
                        own = lv.get(mode, lv if mode == s.get("default_mode") else {})
                        for key in ("dps", "damage_per_hit"):
                            rep.add("building", name, f"mode {mode} L{i} {key}", own.get(key), rl.get(key))
                # Spell tower (DEF-28): each spell's numbers.
                for key, ref_key in (("min_level", "min_level"), ("spell_radius", "spell_radius"),
                                     ("recharge", "recharge_time"), ("duration", "duration"),
                                     ("boost", "damage_increase_percent"), ("poison_dps", "max_dps"),
                                     ("poison_slow", "speed_decrease_percent")):
                    if key in ms:
                        rep.add("building", name, f"mode {mode} {key}", ms[key], rm.get(ref_key))
                if "dwell" in ms:
                    rep.add("building", name, f"mode {mode} dwell", ms["dwell"], 1.2 if rm.get("trigger") ==
                            "attacker_in_range" else None, "ref: the notes' 1.2 s for an attacker_in_range trigger")
                # Inferno tower (DEF-16): single mode's damage steps, multi mode's targets.
                ref_ml = rm.get("levels", [])
                if ms.get("ramp"):
                    ref_times = rm.get("ramp_times")
                    rep.add("building", name, f"mode {mode} ramp_times", list(s.get("ramp_times", [])),
                            None if ref_times is None else list(ref_times[1:]), "ref starts with the 0 of the first step")
                for i, lv in enumerate(s.get("levels", []), start=1):
                    rl = ref_ml[i - 1] if i <= len(ref_ml) else None
                    if not ref_ml:
                        continue
                    if ms.get("ramp"):
                        for key, ref_key in (("dps", "dps_initial"), ("dps2", "dps_after_1_5s"),
                                             ("dps3", "dps_after_5_25s")):
                            if key in lv:
                                rep.add("building", name, f"mode {mode} L{i} {key}", lv[key],
                                        None if rl is None else rl.get(ref_key))
                    if ms.get("multi"):
                        rep.add("building", name, f"mode {mode} L{i} dps", lv.get("dps"),
                                None if rl is None else rl.get("dps"))
                        rep.add("building", name, f"mode {mode} L{i} max_targets", lv.get("max_targets"),
                                None if rl is None else rl.get("max_targets"))
            # DEF-35: the firespitter's bursts, its line of fire and its arc.
            for key, ref_key in (("burst_shots", "shots_per_burst"), ("burst_pause", "time_between_bursts"),
                                 ("line_targets", "max_targets_per_shot"), ("arc", "arc_degrees")):
                if key in s:
                    rep.add("building", name, key, s[key], r.get(ref_key))
            if "burst_pause" in s:
                rep.add("building", name, "pause after the burst", True, r.get("time_between_bursts_is_pause"),
                        "sim: World._burst")
            if "arc" in s:
                rep.add("building", name, "facing directions", 4, r.get("facing_directions"),
                        "sim: World._add_building turns it in steps of 90 degrees")
            # Air sweeper: the reference gives the turn to either side, the simulator the whole cone.
            if "cone" in s:
                each = r.get("rotation_each_side_degrees")
                rep.add("building", name, "cone", s["cone"], None if each is None else 2 * each,
                        "ref = 2 x rotation_each_side_degrees")
            if "gust_arc" in s:
                rep.add("building", name, "gust_arc", s["gust_arc"], r.get("gust_arc_degrees"))
            # Scattershot (DEF-24): its cone behind the target.
            if "scatter_cone" in s:
                shape = r.get("splash_shape", {})
                rep.add("building", name, "scatter_cone", s["scatter_cone"], shape.get("cone_degrees"))
                rep.add("building", name, "scatter_inner", s.get("scatter_inner"), shape.get("inner_hitbox_tiles"))
                rep.add("building", name, "scatter_outer", s.get("scatter_outer"), shape.get("outer_hitbox_tiles"))
                rep.add("building", name, "one layer per shot", not s.get("scatter_both", False),
                        r.get("damages_one_layer_per_shot"),
                        "sim: World._scatter hits the target's layer (both with `scatter_both`, DEF-41)")
        if s.get("category") == "trap":
            for key in ("trigger_radius", "hits_ground", "hits_air"):
                if key in s:
                    # A trap with modes (skeleton trap): the simulator's default is the ground mode.
                    rep.add("building", name, key, s[key], r.get(key, r.get("modes", {}).get("ground", {}).get(key)))
            if "splash_radius" in s:
                # A trap that hits one unit has no damage radius in the reference: the simulator says 0.
                ref_radius = r.get("damage_radius", 0 if r.get("damage_type") == "single" else None)
                rep.add("building", name, "splash_radius", s["splash_radius"], ref_radius, "ref = damage_radius")
            if "min_housing" in s:
                rep.add("building", name, "min_housing", s["min_housing"], r.get("min_target_housing"))
            # TRAP-9: the giga bomb.
            if "group_housing" in s:
                rep.add("building", name, "group_housing", s["group_housing"], r.get("trigger_housing_space"))
            if "visible" in s:
                rep.add("building", name, "visible", s["visible"], r.get("visible"))
            if "knockback" in s:
                rep.add("building", name, "knocks back", s["knockback"] > 0, r.get("knockback"))
        if "trigger_radius" in s and s.get("category") != "trap":
            # A hidden tesla's is called trigger_range in the reference.
            rep.add("building", name, "trigger_radius", s["trigger_radius"],
                    r.get("trigger_radius", r.get("trigger_range")))
        if "hidden" in s:
            rep.add("building", name, "hidden", s["hidden"], r.get("hidden"))
        # Death blast (bomb tower, DEF-14).
        if "death_radius" in s:
            rep.add("building", name, "death_radius", s["death_radius"], r.get("death_damage_radius"))
        if "death_delay" in s:
            rep.add("building", name, "death_delay", s["death_delay"], r.get("death_damage_delay"))
        # A skeleton trap's skeletons in air mode.
        if "air_speed" in s:
            rep.add("building", name, "air_speed", s["air_speed"],
                    r.get("modes", {}).get("air", {}).get("skeleton_speed"))
        # Eagle artillery (DEF-19).
        for key, ref_key in (("burst", "shots_per_burst"), ("burst_interval", "time_between_bursts"),
                             ("shock_radius", "shockwave_radius"), ("activation", "activation_housing_space")):
            if key in s:
                rep.add("building", name, key, s[key], r.get(ref_key))
        # Town hall 16: the ricochet cannon's bounce (DEF-30), the
        # multi-archer tower's archers (DEF-31).
        chain = r.get("chain", {})
        for key, ref_v in (("chain_targets", chain.get("max_targets")), ("chain_distance", chain.get("chain_distance")),
                           ("chain_decay", chain.get("damage_decay_percent")), ("archers", r.get("max_targets"))):
            if key in s:
                rep.add("building", name, key, s[key], ref_v)
        # Town hall 18: the revenge tower's stages (DEF-37), the town hall's
        # guardians (DEF-36), the super wizard tower's flat chain (DEF-38).
        if "stage_at" in s:
            rep.add("building", name, "stage_at", s["stage_at"], r.get("stage_thresholds_buildings_destroyed"))
            for stage, ms in s.get("stages", {}).items():
                rm = r.get("modes", {}).get(stage, {})
                rc = rm.get("chain", {})
                for key, ref_v in (("range", rm.get("range")), ("attack_speed", rm.get("attack_speed")),
                                   ("chain_targets", rc.get("max_targets", 1 if rm.get("damage_type") == "single"
                                                            else None)),
                                   ("chain_distance", rc.get("chain_distance")),
                                   ("chain_decay", rc.get("damage_decay_percent"))):
                    if key in ms or key == "chain_targets":
                        rep.add("building", name, f"{stage} {key}", ms.get(key, 1), ref_v)
                for i, lv in enumerate(s.get("levels", []), start=1):
                    rl = rm.get("levels", [])[i - 1] if i <= len(rm.get("levels", [])) else {}
                    own = lv.get(stage, {})
                    for key in ("dps", "damage_per_hit"):
                        rep.add("building", name, f"{stage} L{i} {key}", own.get(key), rl.get(key))
                    hit, decay = own.get("damage_per_hit", 0), ms.get("chain_decay", 0) / 100
                    for k, ref_key in ((1, "chain_damage"), (2, "chain_damage_2")):
                        if ref_key in rl:
                            rep.add("building", name, f"{stage} L{i} {ref_key}", round(hit * (1 - decay) ** k, 4),
                                    rl[ref_key], "sim = damage_per_hit x (1 - chain_decay) per bounce")
        if s.get("chain_flat"):
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = ref_levels_of(r, i)
                rep.add("building", name, f"L{i} chain_damage", round(lv["damage_per_hit"] * (1 - s["chain_decay"] / 100), 4),
                        rl.get("chain_damage"), "sim = damage_per_hit x (1 - chain_decay), the same for every unit")
        # Town hall 19: the spiky tower (DEF-40), the town hall's troops (DEF-39).
        if "spin_up" in s:
            rep.add("building", name, "retaliates only", True, r.get("retaliates_only"))
            rep.add("building", name, "spin_up", s["spin_up"], r.get("activation_delay"))
            rep.add("building", name, "works frozen", True, r.get("works_when_frozen"), "sim: World._spike")
            rep.add("building", name, "hits invisible", True, r.get("hits_invisible"), "sim: World._spike")
            rep.add("building", name, "boosts apply", False, r.get("damage_boosts_apply"), "sim: World._spike")
            for i, lv in enumerate(s.get("levels", []), start=1):
                rep.add("building", name, f"L{i} retaliate", lv.get("retaliate"),
                        ref_levels_of(r, i).get("damage_percent_of_attacker_max_hp"))
        if "hall_troops" in s:
            ht, rt = s["hall_troops"], r.get("town_hall_troops", {})
            for key in ("from_level", "trigger_radius", "default"):
                rep.add("building", name, f"hall troops {key}", ht.get(key), rt.get(key))
            ropts = rt.get("options", {})
            rep.add("building", name, "hall troops options", sorted(ht["options"]), sorted(ropts) if ropts else None)
            for opt, o in ht["options"].items():
                ro = ropts.get(opt, {})
                rep.add("building", name, f"hall troops {opt} count", o.get("count"), ro.get("count"))
                rep.add("building", name, f"hall troops {opt} group", o.get("group"), ro.get("group_size"),
                        "" if "group_size" in ro else "ASSUMPTION (DEF-39): one at a time")
                rep.add("building", name, f"hall troops {opt} min_level", o.get("min_level", 1),
                        ro.get("requires_troop_level", 1 if ro else None))
        if "guardian_from" in s and s.get("category") != "town_hall":
            # DEF-36: the guardian shrine.
            rep.add("building", name, "guardian post", True, r.get("role") == "guardian")
        if "guardians" in s and s.get("category") == "town_hall":
            ref_g = r.get("guardians", {})
            rep.add("building", name, "guardians", sorted(s["guardians"]), sorted(ref_g) if ref_g else None)
            rep.add("building", name, "default guardian", s["guardians"][0],
                    next((g for g, v in ref_g.items() if v.get("default")), None))
            rep.add("building", name, "weapon to_level", s.get("weapon", {}).get("to_level"),
                    r.get("weapon", {}).get("max_level"))
        if "activation" in s:
            w = r.get("activation_weights", {})
            rep.add("building", name, "activation hero weight", 25, w.get("hero"), "sim: a hero counts his trap housing, 25")
            rep.add("building", name, "activation spell weight", 5, w.get("spell_per_housing_space"),
                    "sim: World.deploy counts 5 per spell housing space")
        ref_levels = r["levels"]
        # A town hall's weapon (DEF-22, the Giga Tesla): its fixed keys, and
        # the per-level ones from the weapon of that town hall level.
        weapon = s.get("weapon")
        ref_weapons = {}
        if weapon is not None and "turret" in r:
            # DEF-25 / MISC-10: an armed builder's hut, its turret and its builder.
            tur, bld = r["turret"], r.get("builder", {})
            rep.add("building", name, "weapon from_level", weapon.get("from_level"), tur.get("from_level"))
            for key, ref_key in (("range", "range"), ("attack_speed", "attack_speed"), ("hits_ground", "hits_ground"),
                                 ("hits_air", "hits_air")):
                rep.add("building", name, f"weapon {key}", weapon.get(key), tur.get(ref_key))
            rep.add("building", name, "weapon single target", not weapon.get("multi") and not weapon.get("splash_radius"),
                    tur.get("damage_type") == "single")
            for key, ref_key in (("repair_range", "range"), ("repair_speed", "repair_speed"),
                                 ("builder_speed", "speed")):
                rep.add("building", name, f"builder {key}", weapon.get(key), bld.get(ref_key))
            weapon = None
        if weapon is not None:
            ref_weapons = {w["town_hall_level"]: w for w in r.get("weapon", {}).values() if isinstance(w, dict)}
            rw = ref_weapons.get(weapon["from_level"], {})
            for key, ref_key in (("range", "range"), ("min_range", "min_range"), ("attack_speed", "attack_speed"),
                                 ("splash_radius", "splash_radius"), ("hits_ground", "hits_ground"),
                                 ("hits_air", "hits_air"), ("death_radius", "death_damage_radius")):
                rep.add("building", name, f"weapon {key}", weapon.get(key), rw.get(ref_key))
            rep.add("building", name, "weapon multi", weapon.get("multi"),
                    None if "damage_type" not in rw else rw["damage_type"] == "multi_target")
            rep.add("building", name, "weapon wake_at", weapon.get("wake_at"),
                    rw.get("activates_when", {}).get("destruction_percent"))
            rep.add("building", name, "weapon wakes when hit", True,
                    rw.get("activates_when", {}).get("town_hall_damaged"), "sim: World._damage_building")
        # The simulator's key -> the reference's key for a per-level value
        # (a defense whose damage is per mode, the inferno tower, is above).
        dps_keys = ("dps",) if not any("levels" in m for m in r.get("modes", {}).values()) else ()
        level_keys = {"hp": ("hp",), "dps": dps_keys, "damage": ("damage",), "push": ("push_strength",),
                      "damage_per_hit": ("damage_per_hit",), "shock_damage": ("shockwave_damage",),
                      "duration": ("duration",), "total_damage": ("total_damage",),
                      "radius": ("damage_radius",), "death_damage": ("death_damage",),
                      "spawned": ("spawned_units",), "skeleton_level": ("skeleton_level",),
                      "slots": ("hero_slots",), "siege": ("siege_capacity",),
                      "max_targets": ("max_targets",),
                      "bonus_percent": ("bonus_damage_percent_of_target_max_hp",),
                      "inner_min": ("inner_splash_damage_min",), "outer_max": ("outer_splash_damage_max",),
                      "outer_min": ("outer_splash_damage_min",),
                      "capacity": ("spring_capacity", "troop_capacity", "spell_capacity"),
                      "repair": ("repair_per_second",)}
        for i, lv in enumerate(s.get("levels", []), start=1):
            rl = ref_levels[i - 1] if i <= len(ref_levels) else None
            if rl is not None and i in ref_weapons:
                rl = {**ref_weapons[i], **rl}      # the town hall's weapon at this level
            if weapon is not None and weapon["from_level"] <= i <= weapon.get("to_level", i):
                # What a level changes in the weapon (DEF-23: the Giga Inferno).
                rw = ref_weapons.get(i)
                eff = {**weapon, **lv.get("weapon", {})}
                if rw is not None and i != weapon["from_level"]:
                    for key in ("range", "attack_speed", "hits_ground", "hits_air"):
                        rep.add("building", name, f"L{i} weapon {key}", eff.get(key), rw.get(key))
                    if not eff.get("artillery"):
                        rep.add("building", name, f"L{i} weapon death_radius", eff.get("death_radius"),
                                rw.get("death_damage_radius"))
                    rep.add("building", name, f"L{i} weapon multi", bool(eff.get("multi") or eff.get("artillery")),
                            rw.get("damage_type") == "multi_target", "sim: the inferno artillery's volleys too")
                    when = rw.get("activates_when", {})
                    rep.add("building", name, f"L{i} weapon wake_at", eff.get("wake_at"),
                            0 if when.get("battle_start") else when.get("destruction_percent"),
                            "ref battle_start = 0" if when.get("battle_start") else "")
                    if eff.get("artillery"):
                        # DEF-33: the inferno artillery's fire pools; no blast when the hall falls.
                        pool = rw.get("fire_pool", {})
                        rep.add("building", name, f"L{i} weapon fire_dps", eff.get("fire_dps"), pool.get("max_dps"))
                        rep.add("building", name, f"L{i} weapon fire_time", eff.get("fire_time"), pool.get("duration"))
                        rep.add("building", name, f"L{i} death blast", "death_damage" in lv, "death_damage" in rw)
                if rw is not None:
                    effect = rw.get("death_effect", {})
                    slow = effect.get("speed_decrease_percent")
                    rep.add("building", name, f"L{i} weapon death_slow", eff.get("death_slow", 0.0),
                            (slow or 0) / 100.0, "ref in percent; no death_effect: 0")
                    if effect:
                        rep.add("building", name, f"L{i} weapon death_slow (attack)", eff.get("death_slow", 0.0),
                                (effect.get("attack_rate_decrease_percent") or 0) / 100.0,
                                "sim: one share for speed and attack rate")
                        rep.add("building", name, f"L{i} weapon death_slow_time", eff.get("death_slow_time"),
                                effect.get("duration"))
                        # DEF-26: the Town Hall 14 Giga Inferno's poison cloud.
                        rep.add("building", name, f"L{i} weapon death_poison", eff.get("death_poison", 0.0),
                                effect.get("poison_max_dps", 0))
            for key, ref_keys in level_keys.items():
                if key in lv and ref_keys:
                    ref_v = None if rl is None else next((rl[k] for k in ref_keys if k in rl), None)
                    rep.add("building", name, f"L{i} {key}", lv[key], ref_v)
            if "th" in lv and name != "town_hall":
                rep.add("building", name, f"L{i} th", lv["th"], None if rl is None else rl.get("town_hall_required"))
    return sorted(set(ref_all) - set(sim))


def compare_heroes(docs: dict, rep: Report) -> list[str]:
    """Heroes (troops.toml entries with hero = true) and their equipment."""
    sim = {k: v for k, v in tomllib.loads((SIM_DATA / "troops.toml").read_text()).items() if v.get("hero")}
    ref_all = docs["heroes.json"]["entries"]
    for name, s in sim.items():
        r = ref_all.get(name)
        if r is None:
            rep.add("hero", name, "(whole entry)", "present", None)
            continue
        rep.add("hero", name, "speed", s.get("speed"), r.get("speed"), "in-game speed number")
        if "speed_internal" in s:
            rep.add("hero", name, "speed tiles/s", round(s["speed_internal"] / 100, 4), r.get("speed_tiles_per_second"))
        for key in ("range", "attack_speed", "search_radius", "splash_radius"):
            if key in s:
                rep.add("hero", name, key, s[key], r.get(key))
        rep.add("hero", name, "flying", s.get("flying", False), r.get("flying"))
        if "modes" in s:
            rep.add("hero", name, "modes", sorted(s["modes"]), sorted(r.get("modes", {})))
        if "jumps_walls" in s:
            rep.add("hero", name, "jumps_walls", s["jumps_walls"], r.get("abilities", {}).get("jumps_walls"))
        rep.add("hero", name, "hits_air", s.get("hits_air", False), r.get("hits_air"))
        rep.add("hero", name, "equipment", list(s.get("equipment", [])), list(r.get("equipment", []))[:len(s.get("equipment", []))],
                "the first pieces the reference lists are the default ones")
        ref_levels = r["levels"]
        for i, lv in enumerate(s.get("levels", []), start=1):
            rl = ref_levels[i - 1] if i <= len(ref_levels) else {}
            for key, ref_key in (("hp", "hp"), ("dps", "dps"), ("recovery", "health_recovery"), ("th", "town_hall_required")):
                if key in lv:
                    rep.add("hero", name, f"L{i} {key}", lv[key], rl.get(ref_key))
        ref_low = {row["town_hall"]: row for row in r.get("low_town_hall_scaling", [])}
        for row in s.get("low_th", []):
            rl = ref_low.get(row.get("th"), {})
            for key, ref_key in (("hp", "hp"), ("dps", "dps"), ("recovery", "health_recovery")):
                if key in row:
                    rep.add("hero", name, f"TH{row.get('th')} {key}", row[key], rl.get(ref_key))
    path = SIM_DATA / "equipment.toml"
    ref_eq = docs["heroes.json"].get("equipment", {})
    if path.exists():
        # The simulator's key -> the reference's keys (they depend on the piece).
        keys = {"summoned": ("summoned_barbarians", "summoned_archers"),
                "summon_level": ("henchmen_level",), "orb_damage": ("projectile_damage",),
                "slow": ("slow_down_percent",), "slow_duration": ("slow_down_duration_seconds",),
                "invisible": ("archer_invisibility_duration_seconds",),
                "duration": ("ability_duration_seconds",), "shot_damage": ("damage_per_shot_increase",),
                "blacksmith": ("blacksmith_required",),
                "damage_increase": ("barbarian_damage_increase_percent", "damage_increase_percent"),
                "speed_increase": ("barbarian_speed_increase", "movement_speed_increase"),
                "hp": ("hero_hp_increase",), "dps": ("hero_dps_increase",), "recovery": ("hero_hp_recovery_increase",),
                "tome_duration": ("ability_duration_seconds",), "aura_hp_percent": ("hp_increase_percent",),
                "shield_damage": ("projectile_damage_per_target",),
                "aura_hp_cap": ("max_hp_increase",)}
        for name, s in tomllib.loads(path.read_text()).items():
            r = ref_eq.get(name)
            if r is None:
                rep.add("equipment", name, "(whole entry)", "present", None)
                continue
            rep.add("equipment", name, "hero", s.get("hero"), r.get("hero"))
            consts = r.get("constants", {})
            for key, ref_key in (("rage_duration", "barbarian_rage_duration"), ("duration", "ability_duration"),
                                 ("invisible_hero", "invisibility"), ("orb_radius", "damage_radius"),
                                 ("shield_targets", "max_targets")):
                if key in s:
                    rep.add("equipment", name, key, s[key], consts.get(ref_key))
            ref_levels = r["levels"]
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = ref_levels[i - 1] if i <= len(ref_levels) else {}
                for key, ref_keys in keys.items():
                    if key in lv:
                        ref_v = next((rl[k] for k in ref_keys if k in rl), None)
                        if ref_v is None and key == "summoned":
                            ref_v = consts.get("summoned_henchmen")     # the same at every level
                        rep.add("equipment", name, f"L{i} {key}", lv[key], ref_v)
            ref_low = {row["town_hall"]: row for row in r.get("low_town_hall_scaling", [])}
            for row in s.get("low_th", []):
                rl = ref_low.get(row.get("th"), {})
                for key, ref_keys in keys.items():
                    if key in row:
                        rep.add("equipment", name, f"TH{row.get('th')} {key}", row[key],
                                next((rl[k] for k in ref_keys if k in rl), None))
    return sorted(set(ref_all) - set(sim))


def _levels_at(levels: list, key: str, limit: int, default: int) -> int:
    return sum(1 for lv in levels if lv.get(key, default) <= limit)


def compare_town_halls(docs: dict, rep: Report) -> None:
    """How many of everything a town hall has, and the highest level of each
    building, trap, troop, spell and hero there. The simulator derives the levels
    from the `th` / `lab` keys of its level lists, as stats.py does."""
    path = SIM_DATA / "town_halls.toml"
    if not path.exists():
        return
    sim = tomllib.loads(path.read_text())
    sim_b = tomllib.loads((SIM_DATA / "buildings.toml").read_text())
    sim_t = tomllib.loads((SIM_DATA / "troops.toml").read_text())
    sim_s = tomllib.loads((SIM_DATA / "spells.toml").read_text()) if (SIM_DATA / "spells.toml").exists() else {}
    ref = docs["town_halls.json"]["entries"]

    def building_level(name: str, th: int) -> int:
        levels = sim_b[name].get("levels", [])
        return min(th, len(levels)) if name == "town_hall" else _levels_at(levels, "th", th, 1)

    for key in sorted(sim, key=lambda k: int(k[2:])):
        th = int(key[2:])
        who = str(th)
        r = ref.get(who)
        if r is None:
            rep.add("town hall", who, "(whole entry)", "present", None)
            continue
        ref_counts = {**r["counts"]["buildings"], "wall": r["counts"]["walls"], **r["counts"]["traps"]}
        sim_counts = {**sim[key].get("buildings", {}), **sim[key].get("traps", {})}
        for name in sorted(set(sim_counts) | set(ref_counts)):
            if name in sim_b:        # things the simulator does not have are listed below the table
                rep.add("town hall", who, f"{name} count", sim_counts.get(name, 0), ref_counts.get(name, 0))
        ml = r["max_levels"]
        for name, level in {**ml["buildings"], **ml["traps"]}.items():
            if name in sim_b:
                rep.add("town hall", who, f"{name} level", building_level(name, th), level)
        lab = building_level("laboratory", th) if "laboratory" in sim_b else 0
        ref_units = {**ml["troops"], **ml["spells"], **ml["heroes"], **ml.get("siege_machines", {})}
        for name, s in {**sim_t, **sim_s}.items():
            if s.get("summoned_only") or s.get("super_of"):
                continue                # never trained (golemites, trap skeletons); super troops below
            if s.get("hero"):
                have = building_level("hero_hall", th) >= s.get("hero_hall", 1)
                level = _levels_at(s["levels"], "th", th, 1) if have else 0
            else:
                if name in sim_s and "dark_spell_factory" in s:
                    maker, need = "dark_spell_factory", s["dark_spell_factory"]
                elif name in sim_s:
                    maker, need = "spell_factory", s.get("spell_factory", 1)
                elif s.get("siege"):
                    maker, need = "workshop", s.get("workshop", 1)
                elif "dark_barracks" in s:
                    maker, need = "dark_barracks", s["dark_barracks"]
                else:
                    maker, need = "barracks", s.get("barracks", 1)
                made = building_level(maker, th) if maker in sim_b else 0
                level = _levels_at(s["levels"], "lab", lab, 0) if made >= need else 0
            rep.add("town hall", who, f"{name} level", level, ref_units.get(name, 0))
        camps = sim[key].get("buildings", {}).get("army_camp", 0)
        camp_levels = sim_b.get("army_camp", {}).get("levels", [])
        if camps and all("capacity" in lv for lv in camp_levels):
            level = building_level("army_camp", th)
            rep.add("town hall", who, "army capacity", camps * camp_levels[level - 1]["capacity"], r.get("army_camp_capacity"),
                    "sim = camps x capacity of their level")
        capacity, known = 0, True
        for maker in ("spell_factory", "dark_spell_factory"):
            levels = sim_b.get(maker, {}).get("levels", [])
            known = known and all("capacity" in lv for lv in levels)
            level = building_level(maker, th) if sim[key].get("buildings", {}).get(maker) else 0
            capacity += levels[level - 1]["capacity"] if level and known else 0
        if known:
            rep.add("town hall", who, "spell capacity", capacity, r.get("spell_capacity"),
                    "sim = spell factory + dark spell factory")


def compare_troops(docs: dict, rep: Report) -> list[str]:
    sim = tomllib.loads((SIM_DATA / "troops.toml").read_text())
    ref_all = docs["troops.json"]["entries"]
    factor = sim_speed_factor()
    target_map = {"any": "none"}
    for name, s in sim.items():
        if s.get("hero"):
            continue                    # compare_heroes
        r = ref_all.get(name)
        if s.get("super_of"):
            r = docs["troops.json"].get("super_troops", {}).get(name)
            if r is not None:
                rep.add("troop", name, "super_of", s["super_of"], r.get("base_troop"))
                rep.add("troop", name, "first_level", s.get("first_level"), r.get("base_level_required"))
        if s.get("siege"):
            r = docs.get("siege_machines.json", {}).get("entries", {}).get(name)
            if r is not None:
                rep.add("troop", name, "workshop", s.get("workshop"), r.get("workshop_required"))
                for key, ref_key in (("slam_radius", "secondary_splash_radius"),
                                     ("slam_wall_mult", "secondary_walls_damage_mult"),
                                     ("lifetime", "lifetime"), ("decay", "hp_decay_per_second"),
                                     ("point_blank_radius", "point_blank_radius")):
                    if key in s:
                        rep.add("troop", name, key, s[key], r.get(ref_key))
                # Town hall 13: the log launcher's log (MISC-8), what a siege barracks lets out (MISC-7).
                for key, ref_key in (("log_range", "max_distance"), ("log_hits", "max_buildings_hit")):
                    if key in s:
                        rep.add("troop", name, key, s[key], r.get("log", {}).get(ref_key))
                if "stun_time" in s:
                    rep.add("troop", name, "burrows", s.get("burrows"), r.get("abilities", {}).get("burrows"))
                if "wagon" in s:
                    # MISC-25: what a sky wagon's barrels hold.
                    for i, lv in enumerate(s.get("levels", []), start=1):
                        rl = r["levels"][i - 1] if i <= len(r["levels"]) else {}
                        rep.add("troop", name, f"L{i} throws", lv.get("throws"), rl.get("barrels"))
                        for unit, n, level in zip(s["wagon"], lv.get("wagon", []), lv.get("wagon_levels", [])):
                            rep.add("troop", name, f"L{i} barrel {unit}s", n, rl.get(f"barrel_{unit}s"))
                            rep.add("troop", name, f"L{i} barrel {unit} level", level, rl.get(f"barrel_{unit}_level"))
                if "spawns" in s:
                    for i, lv in enumerate(s.get("levels", []), start=1):
                        rl = r["levels"][i - 1] if i <= len(r["levels"]) else {}
                        for unit, n in zip(s["spawns"], lv.get("spawned", [])):
                            rep.add("troop", name, f"L{i} spawned {unit}", n, rl.get(f"spawned_{unit}s"))
        if s.get("pet"):
            # MISC-11: pets are in pets.json.
            r = docs.get("pets.json", {}).get("entries", {}).get(name)
            if r is not None:
                rule = r.get("target_rule", {})
                rep.add("troop", name, "pet_house", s.get("pet_house"), r.get("pet_house_required"))
                rep.add("troop", name, "pet_rule", s.get("pet_rule"),
                        "sneezy" if rule.get("attacks_only_when_hero_down") else
                        "hero_target" if rule.get("attacks_hero_target") or rule.get("otherwise_attacks_hero_target")
                        else
                        "heal_hero" if rule.get("heals_own_hero") else
                        "near" if "targets_within_tiles_of_hero" in rule else
                        "resources_near" if rule.get("prefers_resources_near_hero") else None)
                if s.get("pet_rule") == "resources_near":
                    # MISC-27: the greedy raven.
                    rep.add("troop", name, "targets", s.get("targets"), r.get("favorite_target"))
                    rep.add("troop", name, "favorite_damage_mult", s.get("favorite_damage_mult"),
                            r.get("favorite_target_damage_mult"))
                if "pet_radius" in s:
                    rep.add("troop", name, "pet_radius", s["pet_radius"], rule.get("targets_within_tiles_of_hero"),
                            "" if "targets_within_tiles_of_hero" in rule else "ASSUMPTION (MISC-27)")
                # MISC-26: Sneezy's boogers.
                booger = r.get("booger", {})
                for key, ref_v in (("keep_away", rule.get("keeps_tiles_from_hero")),
                                   ("booger_every", booger.get("spawn_interval")),
                                   ("booger_max", booger.get("max_alive"))):
                    if key in s:
                        rep.add("troop", name, key, s[key], ref_v)
                rage = r.get("rage_when_hero_down", {})
                for key, ref_key in (("rage_time", "duration"), ("rage_speed", "speed_increase"),
                                     ("rage_damage", "damage_increase_percent")):
                    if key in s:
                        rep.add("troop", name, key, s[key], rage.get(ref_key))
                if "triggers_traps" in s:
                    rep.add("troop", name, "triggers_traps", s["triggers_traps"],
                            r.get("abilities", {}).get("triggers_traps"))
                # Town hall 15 pets (MISC-18).
                if "fights_units" in s:
                    rep.add("troop", name, "fights_units", s["fights_units"],
                            rule.get("prefers_heroes_and_troops_in_range_of_hero"))
                if "burrows" in s:
                    rep.add("troop", name, "burrows", s["burrows"], r.get("abilities", {}).get("burrows"))
                for i, lv in enumerate(s.get("levels", []), start=1):
                    rl = r["levels"][i - 1] if i <= len(r["levels"]) else {}
                    for key, ref_key in (("stun_time", "stun_duration"), ("revive_time", "revive_duration"),
                                         ("invisible", "invisibility_duration"), ("brainwash", "brainwash_duration")):
                        if key in lv:
                            rep.add("troop", name, f"L{i} {key}", lv[key], rl.get(ref_key))
                for i, lv in enumerate(s.get("levels", []), start=1):
                    rl = r["levels"][i - 1] if i <= len(r["levels"]) else {}
                    rep.add("troop", name, f"L{i} th", lv.get("th"), rl.get("town_hall_required"))
                    rep.add("troop", name, f"L{i} pet_house", lv.get("pet_house", s.get("pet_house")),
                            rl.get("pet_house_required"))
        if s.get("summoned_by") in sim and sim[s["summoned_by"]].get("boogers") == name:
            # MISC-26: a booger's numbers are on Sneezy's entry in pets.json.
            pr = docs.get("pets.json", {}).get("entries", {}).get(s["summoned_by"], {})
            b = pr.get("booger", {})
            rep.add("troop", name, "flying", s.get("flying", False), b.get("flying"))
            rep.add("troop", name, "speed", s.get("speed"), b.get("speed"), "in-game speed number")
            rep.add("troop", name, "attack_speed", s.get("attack_speed"), b.get("attack_speed"))
            rep.add("troop", name, "hits_air", s.get("hits_air"), b.get("hits_air"))
            rep.add("troop", name, "targets", target_map.get(s.get("targets"), s.get("targets")),
                    b.get("favorite_target"), "sim 'any' = ref 'none'")
            rep.add("troop", name, "housing", s.get("housing"), b.get("counts_as_housing"))
            rep.add("troop", name, "triggers_traps", s.get("triggers_traps", True), b.get("triggers_traps"))
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = pr["levels"][i - 1] if i <= len(pr.get("levels", [])) else {}
                rep.add("troop", name, f"L{i} hp", lv.get("hp"), rl.get("booger_hp"), "ref = Sneezy's booger_hp")
                rep.add("troop", name, f"L{i} dps", lv.get("dps"), rl.get("booger_dps"), "ref = Sneezy's booger_dps")
            continue
        if s.get("guardian"):
            # DEF-36: guardians are on the town hall's entry in buildings.json.
            gr = docs["buildings.json"]["entries"]["town_hall"].get("guardians", {}).get(name)
            if gr is None:
                rep.add("troop", name, "(whole entry)", "present", None)
                continue
            rep.add("troop", name, "speed", s.get("speed"), gr.get("speed"), "in-game speed number")
            rep.add("troop", name, "speed_internal", s.get("speed_internal"), round(gr["speed"] * 12.5, 4),
                    "ref = speed x 12.5 (the conversion every other unit follows)")
            for key, ref_key in (("attack_speed", "attack_speed"), ("range", "range"),
                                 ("patrol_radius", "patrol_radius"), ("search_radius", "search_radius"),
                                 ("trigger_radius", "trigger_radius"), ("hits_air", "hits_air"),
                                 ("death_radius", "death_damage_radius"), ("pushback", "pushback")):
                if key in s and (key != "death_radius" or s[key]):
                    rep.add("troop", name, key, s[key], gr.get(ref_key))
            rep.add("troop", name, "splash_radius", s.get("splash_radius"), gr.get("splash_radius"),
                    "" if "splash_radius" in gr else "ASSUMPTION (DEF-36): the page gives '??'")
            if gr.get("splash_hits_one_layer"):
                rep.add("troop", name, "splash hits one layer", not s.get("splash_both"), True)
            rage = gr.get("rage_when_town_hall_destroyed", {})
            for key, ref_key in (("hall_rage_speed", "speed_increase"), ("hall_rage_damage", "damage_increase_percent")):
                if key in s or ref_key in rage:
                    rep.add("troop", name, key, s.get(key), rage.get(ref_key))
            if gr.get("death_rage_spell") or "death_rage_radius" in s:
                rep.add("troop", name, "leaves a rage spell", "death_rage_radius" in s, gr.get("death_rage_spell"))
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = gr["levels"][i - 1] if i <= len(gr["levels"]) else {}
                for key, ref_key in (("hp", "hp"), ("dps", "dps"), ("damage_per_hit", "damage_per_hit"),
                                     ("death_damage", "death_damage"), ("log_roll", "log_roll_distance")):
                    if key in lv:
                        rep.add("troop", name, f"L{i} {key}", lv[key], rl.get(ref_key))
                rep.add("troop", name, f"L{i} th", lv.get("th"), rl.get("town_hall_required", 18),
                        "" if "town_hall_required" in rl else "ref: no town hall column; 18, as the notes take it")
            if len(gr["levels"]) != len(s.get("levels", [])):
                rep.add("troop", name, "levels", len(s.get("levels", [])), len(gr["levels"]))
            continue
        if s.get("summoned_by") == "skeleton_trap":
            # A skeleton trap's skeletons: the reference has them under the
            # trap, in its ground mode (the witch's skeletons are another unit).
            r = _trap_skeleton_ref(docs, s)
        if s.get("decoy") and s.get("summoned_by", "").endswith("_spell"):
            # SPELL-19: a totem's hit points are its spell's.
            sr = docs["spells.json"]["entries"].get(s["summoned_by"], {})
            rep.add("troop", name, "decay", s.get("decay"), sr.get("totem_hp_decay_per_second"))
            rep.add("troop", name, "trap_housing", s.get("trap_housing"), sr.get("totem_counts_as_housing"))
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = sr["levels"][i - 1] if i <= len(sr.get("levels", [])) else {}
                rep.add("troop", name, f"L{i} hp", lv.get("hp"), rl.get("totem_hp"), "ref = the spell's totem_hp")
            continue
        if r is None:
            rep.add("troop", name, "(whole entry)", "present", None)
            continue
        if "housing" in r or not s.get("summoned_only"):
            rep.add("troop", name, "housing", s.get("housing"), r.get("housing"))
        rep.add("troop", name, "flying", s.get("flying", False), r.get("flying"))
        if "hits_air" in s:
            rep.add("troop", name, "hits_air", s["hits_air"], r.get("hits_air"))
        if "barracks" in s:
            rep.add("troop", name, "barracks", s["barracks"], r.get("barracks_required"))
        if "dark_barracks" in s:
            rep.add("troop", name, "dark_barracks", s["dark_barracks"], r.get("dark_barracks_required"))
        if "jumps_walls" in s:
            # A miner passes under walls: the reference says so under its burrow ability.
            ab = r.get("abilities", {})
            rep.add("troop", name, "jumps_walls", s["jumps_walls"],
                    ab.get("jumps_walls", ab.get("burrow", {}).get("bypasses_walls",
                                                                   True if ab.get("burrows") else None)))
        if "burrows" in s:
            ab = r.get("abilities", {})
            rep.add("troop", name, "burrows", s["burrows"],
                    ab.get("burrow", {}).get("untargetable_while_moving", ab.get("burrows")))
        if "resource_damage_mult" in s:
            rep.add("troop", name, "resource_damage_mult", s["resource_damage_mult"], r.get("resource_damage_mult"))
        if "triggers_traps" in s and "summoned_by" in r and r["summoned_by"].endswith("_spell"):
            rep.add("troop", name, "summoned_by", s.get("summoned_by"), r.get("summoned_by"))
        rep.add("troop", name, "speed", s.get("speed"), r.get("speed"), "in-game speed number")
        if "speed_internal" in s and "speed_tiles_per_second" in r:
            rep.add("troop", name, "speed tiles/s", round(s["speed_internal"] / 100, 4), r["speed_tiles_per_second"],
                    "sim = speed_internal / 100; ref = internal speed / 100")
        elif factor is not None and "speed" in s and "speed_tiles_per_second" in r:
            rep.add("troop", name, "speed tiles/s", round(s["speed"] * factor, 4), r["speed_tiles_per_second"],
                    "sim = speed x SPEED_TO_TILES; ref = internal speed / 100")
        rep.add("troop", name, "range", s.get("range"), r.get("range"))
        rep.add("troop", name, "attack_speed", s.get("attack_speed"), r.get("attack_speed"))
        rep.add("troop", name, "targets", target_map.get(s.get("targets"), s.get("targets")), r.get("favorite_target"),
                "sim 'any' = ref 'none'")
        rep.add("troop", name, "splash_radius", s.get("splash_radius"), r.get("splash_radius"))
        # A super troop's entry leaves out what it shares with its base troop.
        base_ref = ref_all.get(s.get("super_of", ""), {})
        rep.add("troop", name, "suicide", s.get("suicide", False), r.get("suicide", base_ref.get("suicide", False)),
                "super troop: the base troop's" if s.get("super_of") and "suicide" not in r else "")
        ref_mult = r.get("favorite_target_damage_mult", 1) if r.get("favorite_target") == "walls" \
            else r.get("walls_damage_mult", 1)
        rep.add("troop", name, "wall_damage_mult", s.get("wall_damage_mult", 1.0), ref_mult)
        if s.get("targets") in ("defenses", "heroes") and "favorite_target_damage_mult" in r:
            rep.add("troop", name, "favorite_damage_mult", s.get("favorite_damage_mult", 1.0),
                    r["favorite_target_damage_mult"])
        mites = r.get("abilities", {}).get("spawns_yetimites", {})
        for key, ref_key in (("mite_first", "first_after_damage_taken"), ("mite_every", "then_every_damage_taken")):
            if key in s:
                rep.add("troop", name, key, s[key], mites.get(ref_key))
        if s.get("death_radius") and not s.get("suicide") and "death_damage_radius" in r:
            rep.add("troop", name, "death_radius", s["death_radius"], r["death_damage_radius"])
        if "hurls" in s:
            rep.add("troop", name, "hurls", s["hurls"], r.get("spawns"))      # MISC-24: the meteor golem
        if "splits_into" in s:
            ref_child = next((k for k, v in ref_all.items() if v.get("summoned_by") == name), None)
            rep.add("troop", name, "splits_into", s["splits_into"], ref_child)
        if "summons" in s:          # a witch
            ref_child = next((k for k, v in ref_all.items() if v.get("summoned_by") == name), None)
            rep.add("troop", name, "summons", s["summons"], ref_child)
            rep.add("troop", name, "summon_interval", s.get("summon_interval"), r.get("summon_cooldown"))
        chain = r.get("chain", {})
        for key, ref_v in (("chain_targets", chain.get("max_targets")), ("chain_distance", chain.get("chain_distance")),
                           ("chain_decay", chain.get("damage_decay_percent")),
                           ("freeze_radius", r.get("death_freeze_radius_offense")),
                           ("freeze_radius_defense", r.get("death_freeze_radius_defense")),
                           ("slow", r.get("abilities", {}).get("slow_on_hit", {}).get("attack_rate_decrease_percent")),
                           ("slow_time", r.get("abilities", {}).get("slow_on_hit", {}).get("duration"))):
            if key in s:
                rep.add("troop", name, key, s[key], ref_v)
        if "aura_hp" in str(s.get("levels", "")):     # an apprentice warden (HERO-6)
            rep.add("troop", name, "aura_radius", s.get("aura_radius"), r.get("aura_radius"))
        if "aura_speed" in s:                         # an electro titan (MISC-12)
            rep.add("troop", name, "aura_radius", s.get("aura_radius"), r.get("aura", {}).get("radius"))
            rep.add("troop", name, "aura_speed", s["aura_speed"], r.get("aura", {}).get("attack_speed"))
        for key, ref_key in (("heal_chain", "heal_chain_targets"), ("transform_after", "transform_after"),
                             ("transforms_into", "transforms_into"),       # a druid (MISC-13)
                             ("burst", "shots_per_burst"), ("fire_time", "fire_area_duration")):  # MISC-14
            if key in s:
                rep.add("troop", name, key, s[key], r.get(ref_key))
        if "burst" in s:
            rep.add("troop", name, "time between bursts", s.get("attack_speed"), r.get("time_between_bursts"),
                    "sim: attack_speed")
        # Town hall 15: the root rider's way with walls (MISC-15), the furnace
        # (MISC-16) and its firemites, the battle drill (MISC-17).
        if "wall_speed" in s:
            rep.add("troop", name, "wall_speed", s["wall_speed"], r.get("attack_speed_vs_walls"))
        if "lifetime" in s and not s.get("siege"):
            rep.add("troop", name, "lifetime", s["lifetime"], r.get("lifetime"))
            rep.add("troop", name, "spawns", list(s.get("spawns", [])), [r["spawns"]] if "spawns" in r else None)
        if "fire_time" in s and "flame_duration" in r:
            rep.add("troop", name, "fire_time", s["fire_time"], r["flame_duration"])
        # Town hall 16: the ruin witch (MISC-20), the troop launcher (MISC-21),
        # the spirit fox (MISC-22) and the angry jelly (MISC-23).
        if "rubble_summons" in s:
            rep.add("troop", name, "rubble_summons", s["rubble_summons"], r.get("spawns"))
            rep.add("troop", name, "targets rubble", s.get("targets"), r.get("favorite_target"))
        if "invisible_every" in s:
            rep.add("troop", name, "invisible_every", s["invisible_every"], r.get("invisibility_cooldown"))
        if "barrel" in s:
            for i, lv in enumerate(s.get("levels", []), start=1):
                rl = r["levels"][i - 1] if i <= len(r["levels"]) else {}
                rep.add("troop", name, f"L{i} lifetime", lv.get("lifetime"), rl.get("lifetime"))
                rep.add("troop", name, f"L{i} barrels", lv.get("barrels"), rl.get("barrels"))
                rep.add("troop", name, f"L{i} barrel_level", lv.get("barrel_level"), rl.get("barrel_troop_level"))
                for unit, n in zip(s["barrel"], lv.get("barrel", [])):
                    rep.add("troop", name, f"L{i} barrel {unit}", n, rl.get(f"barrel_{unit}s"))
        if "tantrum_radius" in s:   # a baby dragon
            rep.add("troop", name, "tantrum_radius", s["tantrum_radius"],
                    r.get("abilities", {}).get("tantrum", {}).get("no_friendly_air_within_tiles"))
        ref_levels = r["levels"]
        for i, lv in enumerate(s.get("levels", []), start=1):
            rl = ref_levels[i - 1] if i <= len(ref_levels) else None
            rep.add("troop", name, f"L{i} hp", lv.get("hp"), None if rl is None else rl.get("hp"))
            if s.get("suicide"):
                rep.add("troop", name, f"L{i} dps", lv.get("dps"), None if rl is None else rl.get("damage"),
                        "suicide troop: sim dps = ref damage (one explosion)")
                if s.get("mega_bomb") and "death_damage" in lv:
                    rep.add("troop", name, f"L{i} death_damage", lv["death_damage"],
                            None if rl is None else rl.get("damage_when_destroyed"))
            elif "heal" in lv:
                # A healer: no damage in the reference, healing per second instead.
                rep.add("troop", name, f"L{i} dps", lv.get("dps"), None if rl is None else rl.get("dps", 0))
                rep.add("troop", name, f"L{i} heal", lv["heal"], None if rl is None else rl.get("heal_per_second"))
                if "heal_hero" in lv:
                    rep.add("troop", name, f"L{i} heal_hero", lv["heal_hero"],
                            None if rl is None else rl.get("heal_per_second_heroes"))
            else:
                rep.add("troop", name, f"L{i} dps", lv.get("dps"), None if rl is None else rl.get("dps"))
            if "death_damage" in lv and not s.get("suicide"):
                rep.add("troop", name, f"L{i} death_damage", lv["death_damage"],
                        None if rl is None else rl.get("death_damage"))
            for key, ref_keys in (("strike_damage", ("death_damage",)), ("strikes", ("death_strikes",)),
                                  ("freeze", ("death_freeze_time_offense",)),
                                  ("freeze_defense", ("death_freeze_time_defense",)),
                                  ("splits", ("golemites_spawned", "lava_pups_offense")),
                                  ("splits_defense", ("lava_pups_defense",)),
                                  ("summon", ("skeletons_per_summon",)),
                                  ("summon_max", ("max_skeletons", "max_ruin_knights")),
                                  ("summon_level", ("skeleton_level", "ruin_knight_level")), ("armor", ("armor_hp",)),
                                  ("tantrum_hit", ("enraged_damage_per_hit",)), ("tantrum_dps", ("enraged_dps",)),
                                  ("mites", ("yetimites",)), ("poison_dps", ("poison_max_dps",)),
                                  ("poison_slow", ("poison_speed_decrease_percent",)),
                                  ("poison_attack", ("poison_attack_rate_decrease_percent",)),
                                  ("slam_min", ("secondary_damage_min",)), ("slam_max", ("secondary_damage_max",)),
                                  ("aura_hp", ("aura_hp_increase_percent",)),
                                  ("point_blank", ("point_blank_damage",)),
                                  ("aura_damage", ("aura_damage_per_hit",)),
                                  ("damage_per_hit", ("damage_per_hit",)),
                                  ("fire_dps", ("flame_max_dps", "flame_max_dps_offense")),
                                  ("wall_hit", ("damage_vs_walls",))):
                if key in lv:
                    rep.add("troop", name, f"L{i} {key}", lv[key],
                            None if rl is None else next((rl[k] for k in ref_keys if k in rl), None))
            if rl is not None and s.get("suicide") and rl.get("damage"):
                # A yetimite: its damage against the town hall and resource buildings.
                for key, ref_key in (("town_hall_damage_mult", "damage_vs_town_hall"),
                                     ("resource_damage_mult", "damage_vs_resources")):
                    if key in s and ref_key in rl:
                        rep.add("troop", name, f"L{i} {key}", s[key], rl[ref_key] / rl["damage"],
                                f"ref = {ref_key} / damage")
            if rl is not None and not s.get("summoned_only"):
                rep.add("troop", name, f"L{i} lab", lv.get("lab", 0), rl.get("laboratory_required", 0))
    return sorted(k for k in set(ref_all) - set(sim) if "summoned_by" not in ref_all[k])


def compare_super_troop_levels(docs: dict, rep: Report) -> None:
    """A super troop's level at a town hall: its base troop's level there,
    from town hall 11 and once that reaches the first level it has; the
    reference lists which super troops each town hall can boost."""
    sim_t = tomllib.loads((SIM_DATA / "troops.toml").read_text())
    ref = docs["troops.json"]
    rules = ref.get("super_troop_rules", {})
    rep.add("super troops", "rules", "first town hall", 11, rules.get("unlock_town_hall"))
    rep.add("super troops", "rules", "at most at a time", 2, rules.get("max_active"))
    th_ref = docs["town_halls.json"]["entries"]
    for name, s in sim_t.items():
        if not s.get("super_of"):
            continue
        r = ref.get("super_troops", {}).get(name, {})
        for th_key in sorted(th_ref, key=int):
            boostable = name in th_ref[th_key].get("super_troops_boostable", [])
            base_max = th_ref[th_key]["max_levels"]["troops"].get(s["super_of"], 0)
            want = base_max if boostable and base_max >= r.get("base_level_required", 99) else 0
            first = s.get("first_level", 1)
            have = 0
            if int(th_key) >= 11 and base_max >= first:
                have = min(base_max, first + len(s["levels"]) - 1)
            if want and have < want and int(th_key) > max(int(k[2:]) for k in tomllib.loads(
                    (SIM_DATA / "town_halls.toml").read_text())):
                continue        # a town hall the simulator does not have yet
            rep.add("super troops", name, f"TH{th_key} level", have, want)


def _trap_skeleton_ref(docs: dict, s: dict) -> dict | None:
    """The reference's skeleton trap skeletons (ground mode) in the shape of a
    troops.json entry."""
    trap = docs["traps.json"]["entries"].get(s.get("summoned_by", ""))
    mode = (trap or {}).get("modes", {}).get("ground")
    if mode is None:
        return None
    return {"flying": False, "hits_air": mode.get("hits_air"), "speed": mode.get("skeleton_speed"),
            "speed_tiles_per_second": mode.get("skeleton_speed") / 8 if "skeleton_speed" in mode else None,
            "range": mode.get("skeleton_range"), "attack_speed": mode.get("skeleton_attack_speed"),
            "favorite_target": trap.get("favorite_target"), "splash_radius": 0,
            "levels": mode.get("skeleton_levels", [])}


def compare_spells(docs: dict, rep: Report) -> list[str]:
    path = SIM_DATA / "spells.toml"
    ref_all = docs["spells.json"]["entries"]
    if not path.exists():
        return sorted(ref_all)
    sim = tomllib.loads(path.read_text())
    for name, s in sim.items():
        r = ref_all.get(name)
        if r is None:
            rep.add("spell", name, "(whole entry)", "present", None)
            continue
        rep.add("spell", name, "housing", s.get("housing"), r.get("housing"))
        if "radius" in s and not any("radius" in lv for lv in s.get("levels", [])):
            rep.add("spell", name, "radius", s["radius"], r.get("radius"))
        if "stun" in s:
            rep.add("spell", name, "stun", s["stun"], r.get("stun_time"))
        if "spell_factory" in s:
            rep.add("spell", name, "spell_factory", s["spell_factory"], r.get("spell_factory_required"))
        if "dark_spell_factory" in s:
            rep.add("spell", name, "dark_spell_factory", s["dark_spell_factory"], r.get("dark_spell_factory_required"))
        if "linger" in s:
            rep.add("spell", name, "linger", s["linger"], r.get("linger_after_leaving"))
        for key in ("pulses", "pulse_interval"):
            if key in s:
                rep.add("spell", name, key, s[key], r.get(key))
        if "pulses" in s and "pulse_interval" in s and "duration" in r:
            rep.add("spell", name, "duration", round((s["pulses"] - 1) * s["pulse_interval"], 6), r.get("duration"),
                    "sim = (pulses - 1) x pulse_interval")
        if "boost_time" in s:
            rep.add("spell", name, "boost_time", s["boost_time"], r.get("boost_time"))
        if "summons" in s:
            rep.add("spell", name, "summons", s["summons"], r.get("summons", "spell_skeleton" if "skeleton" in name else None))
        if "lifespan" in s:
            rep.add("spell", name, "lifespan", s["lifespan"], r.get("clone_lifespan"))
        if s.get("effect") == "totem":
            rep.add("spell", name, "eagle_weight", s.get("eagle_weight"), r.get("totem_eagle_activation_housing"))
        if s.get("effect") == "recall":
            # SPELL-15: a hero takes 25 of its capacity (World._recall uses a hero's trap_housing).
            rep.add("spell", name, "hero housing", 25, r.get("recall_housing", {}).get("hero"),
                    "sim: a hero's trap_housing")
        ref_levels = r["levels"]
        for i, lv in enumerate(s.get("levels", []), start=1):
            rl = ref_levels[i - 1] if i <= len(ref_levels) else None
            if "radius" in s and rl is not None and "radius" in rl and "radius" not in lv:
                rep.add("spell", name, f"L{i} radius", s["radius"], rl["radius"])
            for key, ref_keys in (("damage", ("damage",)), ("heal", ("heal", "heal_per_pulse")), ("duration", ("duration",)),
                                  ("freeze", ("freeze_time",)), ("count", ("skeletons", "bats")),
                                  ("summon_level", ("bat_level",)), ("capacity", ("clone_capacity", "recall_capacity")),
                                  ("damage_percent", ("damage_percent", "building_damage_percent")),
                                  ("speed_increase", ("speed_increase",)), ("radius", ("radius",)),
                                  ("max_dps", ("max_dps",)), ("speed_decrease", ("speed_decrease_percent",)),
                                  ("attack_rate_decrease", ("attack_rate_decrease_percent",)),
                                  ("reduction", ("damage_reduction_percent",)),
                                  ("hero_percent", ("hero_heal_percent",)), ("anger_time", ("anger_duration",)),
                                  ("totem_hp", ("totem_hp",))):
                if key in lv:
                    rep.add("spell", name, f"L{i} {key}", lv[key],
                            None if rl is None else next((rl[k] for k in ref_keys if k in rl), None))
            if "heal" in lv and "hero_percent" in s and "pulses" in s and rl is not None:
                rep.add("spell", name, f"L{i} hero heal", round(lv["heal"] * s["pulses"] * s["hero_percent"] / 100, 6),
                        rl.get("total_heal_heroes"), "sim = heal x pulses x hero_percent; ref = total_heal_heroes")
            if rl is not None:
                rep.add("spell", name, f"L{i} lab", lv.get("lab", 0), rl.get("laboratory_required", 0))
    return sorted(set(ref_all) - set(sim))


def compare(docs: dict, show_all: bool) -> None:
    print()
    print("=" * 72)
    print("Part 2: simulator data vs reference")
    print("=" * 72)
    if not SIM_DATA.exists():
        print("  simulator data directory not found, nothing to compare")
        return
    rep = Report(show_all)
    missing_b = compare_buildings(docs, rep)
    missing_t = compare_troops(docs, rep)
    compare_super_troop_levels(docs, rep)
    missing_s = compare_spells(docs, rep)
    missing_h = compare_heroes(docs, rep)
    sim_t = tomllib.loads((SIM_DATA / "troops.toml").read_text())
    missing_m = sorted(set(docs.get("siege_machines.json", {}).get("entries", {})) - set(sim_t))
    missing_p = sorted(set(docs.get("pets.json", {}).get("entries", {})) - set(sim_t))
    compare_town_halls(docs, rep)
    rep.print()
    n_ok, n_bad, n_noref, n_known = rep.count("ok"), rep.count("MISMATCH"), rep.count("NO-REF"), rep.count("KNOWN")
    print()
    print(f"  compared {len(rep.rows)} simulator values: {n_ok} match, {n_bad} MISMATCH, {n_noref} have no reference value, "
          f"{n_known} known differences (KNOWN, explained above)")
    factor = sim_speed_factor()
    if factor is not None:
        units = docs["constants.json"]["entries"]["units"]["movement_speed"]
        ref_factor = units["in_game_to_internal"] / units["internal_per_tile_per_second"]
        print(f"  speed conversion: sim SPEED_TO_TILES = {factor:g} tiles/s per speed point; reference rule of thumb = "
              f"{ref_factor:g} (exact per troop: speed_tiles_per_second)")
    by_entity: dict[str, int] = {}
    for status, who, *_ in rep.rows:
        if status == "MISMATCH":
            by_entity[who] = by_entity.get(who, 0) + 1
    if by_entity:
        print("  mismatches per entity: " + ", ".join(f"{k.split(' ', 1)[1]} {v}" for k, v in by_entity.items()))
    th = docs["town_halls.json"]["entries"]
    top = max(int(k) for k in th)
    print(f"  in the reference but not in the simulator (through Town Hall {top}):")
    print("    structures and traps: " + (", ".join(missing_b) or "none"))
    print("    troops: " + (", ".join(missing_t) or "none"))
    print("    spells: " + (", ".join(missing_s) or "none"))
    print("    heroes: " + (", ".join(missing_h) or "none"))
    print("    siege machines: " + (", ".join(missing_m) or "none"))
    print("    pets: " + (", ".join(missing_p) or "none"))
    # levels the reference has within the early Town Halls that the simulator lacks
    sim_b = tomllib.loads((SIM_DATA / "buildings.toml").read_text())
    sim_t = tomllib.loads((SIM_DATA / "troops.toml").read_text())
    short = []
    for th_key in sorted(th, key=int):
        ml = th[th_key]["max_levels"]
        for name, lvl in {**ml["buildings"], **ml["troops"]}.items():
            have = len((sim_b.get(name) or sim_t.get(name) or {}).get("levels", []))
            if have and lvl > have:
                short.append((name, have, int(th_key), lvl))
    first: dict[str, tuple[int, int, int]] = {}
    for name, have, th_n, lvl in short:
        first.setdefault(name, (have, th_n, lvl))
    if first:
        print("  simulator level lists that stop short of the Town Hall cap (name: sim levels, first Town Hall needing more):")
        print("    " + ", ".join(f"{n}: {h} (TH{t} allows {l})" for n, (h, t, l) in first.items()))


def main() -> int:
    show_all = "--all" in sys.argv[1:]
    print("=" * 72)
    print("Part 1: reference validation")
    print("=" * 72)
    c, docs = validate()
    for fn in FILES:
        if fn in docs:
            entries = docs[fn]["entries"]
            n_levels = sum(len(e.get("levels", [])) for e in entries.values() if isinstance(e, dict))
            extra = ""
            if fn == "heroes.json":
                eq = docs[fn].get("equipment", {})
                extra = f", {len(eq)} equipment ({sum(len(e.get('levels', [])) for e in eq.values())} level rows)"
            unverified = sum(1 for e in entries.values() if isinstance(e, dict) and e.get("verified") is False)
            print(f"  {fn:<18} {len(entries):>3} entries, {n_levels:>4} level rows{extra}"
                  + (f", {unverified} unverified" if unverified else ""))
    print(f"  {c.checks} checks, {len(c.errors)} failed")
    for err in c.errors:
        print(f"  FAIL {err}")
    if len(docs) == len(FILES):
        compare(docs, show_all)
    return 1 if c.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
