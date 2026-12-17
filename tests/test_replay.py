"""Replay recorder, replay viewer build and base editor build."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from clashrl import layouts, stats, web
from clashrl.baselines import RandomAgent
from clashrl.env import CHALLENGE_ARMIES, ClashAttackEnv
from clashrl.replay import (DATA_PLACEHOLDER, DEATH_EJECTED, FLAG_FLYING, TRAP_ARMED, TRAP_SPENT, TRAP_TRIGGERED,
                            Recorder, _static, record_episode, write_viewer)
from clashrl.world import Placement, World

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _script_module(name: str):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _embedded(html: str, const: str):
    """The JSON value a page assigns to `const NAME = ...;` on one line."""
    m = re.search(rf"^const {const} = (.*);$", html, re.M)
    assert m, f"no `const {const} = ...;` line in the page"
    return json.loads(m.group(1))


def _page_scripts(html: str) -> str:
    return "\n".join(re.findall(r"<script>(.*?)</script>", html, re.S))


@pytest.fixture(scope="module")
def replay():
    env = ClashAttackEnv(th_level=1)  # the smallest base: quick to play out
    return record_episode(env, RandomAgent(0), seed=3, label="random · test")


# A small town hall 5 base with one of each trap, laid out so a scripted attack
# sets them all off: ground troops walk west to east over the bomb and the
# spring trap on their way to the cannon, a balloon comes in from the east
# over the air bomb, and lightning hits the cannon (which survives it).
TH5_LAYOUT = [
    Placement("town_hall", 20, 20, 5),
    Placement("cannon", 14, 20, 6),
    Placement("air_defense", 26, 20, 3),
    Placement("bomb", 9, 21, 3),
    Placement("spring_trap", 11, 21, 1),
    Placement("air_bomb", 35, 21, 2),
]
TH5_PLAN = [(0.0, "giant", 4, 21), (0.5, "barbarian", 4, 21), (0.6, "barbarian", 4, 21), (0.7, "barbarian", 4, 22),
            (1.0, "balloon", 38, 21), (3.0, "lightning_spell", 15, 21)]
CANNON, BOMB, SPRING, AIR_BOMB = 1, 0, 1, 2   # building id of the cannon; trap ids


def drive(world: World, plan, seconds: float = 30.0) -> Recorder:
    """Play a scripted attack on a World, recording every tick."""
    rec = Recorder(world)
    rec(world)
    todo = list(plan)
    while not world.done and world.time < seconds:
        while todo and todo[0][0] <= world.time + 1e-9:
            _, name, x, y = todo.pop(0)
            assert world.deploy(name, x, y), (name, x, y)
        world.step()
        rec(world)
    return rec


@pytest.fixture(scope="module")
def th5_replay():
    army = {"barbarian": 3, "giant": 1, "balloon": 1, "lightning_spell": 1}
    levels = {name: stats.troop_level_at_th(name, 5) for name in army}
    world = World(TH5_LAYOUT, army, levels, seed=0)
    return drive(world, TH5_PLAN).replay("th5 · scripted")


# ---------------------------------------------------------------- recorder

def test_replay_is_plain_json_with_the_expected_keys(replay):
    again = json.loads(json.dumps(replay))
    assert again == replay
    assert set(replay) >= {"label", "seed", "static", "frames", "deploys", "result"}
    assert set(replay["static"]) >= {"map_size", "tick", "troop_types", "buildings", "army"}
    assert set(replay["result"]) == {"destruction", "stars", "th_destroyed", "time"}
    for b in replay["static"]["buildings"]:
        assert set(b) >= {"id", "name", "category", "x", "y", "size", "level", "range", "min_range"}
    for f in replay["frames"]:
        assert set(f) >= {"t", "b", "tr", "sh", "fd", "ft", "d", "s"}
        assert set(f) <= {"t", "b", "tr", "sh", "fd", "ft", "d", "s", "tp", "dd", "bs", "pj"}
        assert all(f[k] for k in ("tp", "dd", "bs", "pj") if k in f)   # optional records are never empty
    for d in replay["deploys"]:
        assert set(d) >= {"frame", "t", "troop", "x", "y"}


def test_replay_frames_describe_the_attack(replay):
    frames, static = replay["frames"], replay["static"]
    n_buildings = len(static["buildings"])
    assert [b["id"] for b in static["buildings"]] == list(range(n_buildings))
    # Frame 0 is the untouched base: every building at full health, no troops.
    assert sorted(frames[0]["b"]) == [[i, 1.0] for i in range(n_buildings)]
    assert frames[0]["tr"] == [] and frames[0]["t"] == 0
    assert len(frames) > 10 and len(replay["deploys"]) > 0
    assert [f["t"] for f in frames] == sorted(f["t"] for f in frames)

    n_types = len(static["troop_types"])
    seen = set()
    for f in frames:
        for row in f["tr"]:
            tid, kind, x, y, hp, target, wall, flags = row
            assert flags == 0   # nothing flies at town hall 1
            assert 0 <= kind < n_types and 0 <= hp <= 1
            assert -1 <= target < n_buildings and -1 <= wall < n_buildings
            seen.add(tid)
        for bid, hp in f["b"]:
            assert 0 <= bid < n_buildings and 0 <= hp <= 1
    assert seen == {d["id"] for d in replay["deploys"]} == set(range(len(replay["deploys"])))
    assert {d["troop"] for d in replay["deploys"]} <= set(static["troop_types"])
    assert sum(static["army"].values()) >= len(replay["deploys"])

    last, result = frames[-1], replay["result"]
    assert last["d"] == pytest.approx(result["destruction"], abs=1e-3)
    assert last["s"] == result["stars"]


def test_recorder_copes_with_unknown_units_and_missing_optional_fields():
    """New sim features must not break recording: anything optional has a default."""
    defense = SimpleNamespace(name="tesla", category="defense", size=2, hp=100.0, is_defense=True, attack_speed=1.0)
    troop_stats = SimpleNamespace(name="dragon", hp=10.0, flying=True)  # no range, attack_speed, suicide...
    troop = SimpleNamespace(id=0, x=1.0, y=2.0, hp=5.0, stats=troop_stats, target=None, cooldown=0.0,
                            blocking_wall=None, alive=True)
    building = SimpleNamespace(id=0, x=3, y=4, hp=40.0, stats=defense, target=troop, cooldown=1.0, alive=True)
    troop.target = building
    world = SimpleNamespace(buildings=[building], troops=[troop], time=0.1, destruction=0.0, stars=0)

    rec = Recorder(world, ["barbarian"])
    rec(world)
    frame = rec.frames[0]
    assert rec.troop_types == ["barbarian", "dragon"]
    assert frame["tr"] == [[0, 1, 1.0, 2.0, 0.5, 0, -1, FLAG_FLYING]]
    assert frame["b"] == [[0, 0.4]]
    assert frame["sh"] == [[0, 0]] and frame["fd"] == [[0, 0, 1.0, 2.0]]
    assert rec.deploys[0]["troop"] == "dragon" and rec.deploys[0]["t"] == 0.1
    assert rec.troop_info["dragon"]["flying"] is True

    static = _static(world, rec.troop_types, rec.troop_info)
    assert static["army"] == {"dragon": 1}
    assert static["buildings"][0]["name"] == "tesla" and static["buildings"][0]["range"] == 0.0
    # A world with no traps, spells or projectiles records none, and says so.
    assert static["traps"] == [] and static["spell_info"] == {} and "projectiles" not in rec.replay("x")["static"]
    assert set(frame) == {"t", "b", "tr", "sh", "fd", "ft", "d", "s"} and rec.spells == []
    json.dumps([static, rec.frames, rec.deploys])


def test_recorder_works_on_a_world_driven_by_hand(tmp_path):
    world = World([Placement("town_hall", 20, 20), Placement("builder_hut", 30, 30)], {"barbarian": 3}, seed=0)
    rec = Recorder(world)
    rec(world)
    for i in range(3):
        assert world.deploy("barbarian", 16, 21 + i)
    while not world.done:
        world.step()
        rec(world)
    replay = rec.replay("by hand")
    assert replay["label"] == "by hand" and len(replay["deploys"]) == 3
    assert replay["frames"][-1]["s"] == replay["result"]["stars"] == world.stars
    assert replay["result"]["destruction"] == world.destruction
    assert "by hand" in write_viewer([replay], tmp_path / "r.html").read_text()


def test_th5_attack_records_traps_spells_and_flying(th5_replay):
    r = th5_replay
    assert json.loads(json.dumps(r)) == r   # plain JSON, no numpy scalars
    static, frames = r["static"], r["frames"]

    # Traps: listed up front, then only their changes.
    assert [(t["id"], t["name"], t["x"], t["y"], t["level"]) for t in static["traps"]] == [
        (BOMB, "bomb", 9, 21, 3), (SPRING, "spring_trap", 11, 21, 1), (AIR_BOMB, "air_bomb", 35, 21, 2)]
    for t in static["traps"]:
        assert set(t) >= {"trigger_radius", "splash", "delay", "speed", "air", "ground"} and t["trigger_radius"] > 0
    assert [t["air"] for t in static["traps"]] == [False, False, True]
    assert "tp" not in frames[0]   # all armed at the start: nothing to say
    history = {i: [] for i in range(3)}
    for k, f in enumerate(frames):
        for trap, state, px, py, at, troop in f.get("tp", []):
            history[trap].append((k, state, px, py, at, troop))
    for trap, rows in history.items():
        states = [row[1] for row in rows]
        assert states[0] == TRAP_TRIGGERED and states[-1] == TRAP_SPENT, (trap, states)
        assert TRAP_ARMED not in states
        k, _, _, _, at, troop = rows[0]
        # The trigger time is the sim's, and the frame it shows up in is the next tick.
        assert at == pytest.approx(frames[k]["t"] - static["tick"], abs=0.051) and troop >= 0
    # Ground traps stay put; the air bomb leaves its tile and chases the balloon.
    assert {(px, py) for _, _, px, py, _, _ in history[BOMB]} == {(9.5, 21.5)}
    flight = [(px, py) for _, state, px, py, _, _ in history[AIR_BOMB]]
    assert len(set(flight)) > 3 and flight[-1] != (35.5, 21.5)
    balloon = next(d["id"] for d in r["deploys"] if d["troop"] == "balloon")
    assert {row[5] for row in history[AIR_BOMB]} == {balloon}

    # The spell: in its own list and in the deploy list, in drop order.
    assert len(r["spells"]) == 1
    spell = r["spells"][0]
    assert spell["name"] == "lightning_spell" and (spell["x"], spell["y"]) == (15.5, 21.5)
    assert spell["t"] == 3.0 and spell["radius"] == stats.spell("lightning_spell").radius and spell["level"] >= 1
    assert spell["stunned"] == [CANNON] and spell["stun"] > 0   # hit, not destroyed: stunned
    cast = [d for d in r["deploys"] if d.get("spell")]
    assert cast == [{"frame": spell["frame"], "t": 3.0, "troop": "lightning_spell", "x": 15.5, "y": 21.5,
                     "spell": True, "level": spell["level"], "radius": spell["radius"]}]
    assert r["deploys"][-1] is cast[0] and [d["frame"] for d in r["deploys"]] == sorted(d["frame"] for d in r["deploys"])
    # The strike shows in the same frame: the cannon loses health there.
    assert any(bid == CANNON and hp < 1 for bid, hp in frames[spell["frame"]]["b"])
    assert static["spell_info"]["lightning_spell"]["radius"] == spell["radius"]
    assert static["army"]["lightning_spell"] == 1 and "lightning_spell" not in static["troop_types"]

    # Troops: ids still count the troops only; the balloon's rows carry the flying flag.
    troops = [d for d in r["deploys"] if not d.get("spell")]
    assert [d["id"] for d in troops] == list(range(5))
    kinds = {d["id"]: d["troop"] for d in troops}
    seen_flags = {}
    for f in frames:
        for row in f["tr"]:
            assert len(row) == 8
            seen_flags.setdefault(kinds[row[0]], set()).add(row[7])
    assert seen_flags["balloon"] == {FLAG_FLYING} and seen_flags["giant"] == {0} and seen_flags["barbarian"] == {0}
    assert static["troop_info"]["balloon"]["flying"] is True and static["troop_info"]["balloon"]["death_radius"] > 0
    assert static["troop_info"]["giant"]["death_radius"] == 0

    # Deaths, each exactly once; the spring trap's victim is marked as thrown out.
    deaths = [(k, *d) for k, f in enumerate(frames) for d in f.get("dd", [])]
    assert len({d[1] for d in deaths}) == len(deaths) >= 2
    thrown = [d for d in deaths if d[4] & DEATH_EJECTED]
    assert len(thrown) == 1
    k, tid, x, y, _ = thrown[0]
    assert history[SPRING][-1][0] == k and history[SPRING][-1][5] == tid   # the frame the spring went off, same troop
    assert abs(x - 11.5) <= 1 and abs(y - 21.5) <= 1
    assert all(tid not in {row[0] for row in f["tr"]} for f in frames[k:])
    assert balloon in {d[1] for d in deaths}


def test_recorder_reads_projectiles_when_the_world_has_them():
    """world.projectiles is optional: recorded per frame when present, absent otherwise."""
    stats_ = SimpleNamespace(name="mortar", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=5.0,
                             splash_radius=1.5)
    troop = SimpleNamespace(id=0, x=10.0, y=10.0, hp=5.0, stats=SimpleNamespace(name="barbarian", hp=5.0),
                            target=None, cooldown=0.0, blocking_wall=None, alive=True)
    mortar = SimpleNamespace(id=0, x=20, y=20, hp=100.0, stats=stats_, target=troop, cooldown=5.0, alive=True)
    shell = SimpleNamespace(x=20.5, y=20.5, target_x=10.0, target_y=10.0, kind="mortar", splash=1.5)
    world = SimpleNamespace(buildings=[mortar], troops=[troop], time=0.1, destruction=0.0, stars=0, projectiles=[shell])

    rec = Recorder(world, ["barbarian"])
    rec(world)
    assert rec.frames[0]["pj"] == [[0, 20.5, 20.5, 10.0, 10.0, "mortar", 1.5]]
    assert rec.frames[0]["fd"] == [[0, 0, 10.0, 10.0]]   # the "fired this tick" event is still there
    # The same shot a tick later keeps its id; a new one gets the next id, with its start when the sim gives it.
    shell.x, shell.y, world.time, mortar.cooldown = 19.0, 19.0, 0.2, 4.9
    arrow = SimpleNamespace(x=5.0, y=5.5, target_x=10.0, target_y=10.0, kind="archer_tower", splash=0, sx=4.0, sy=5.0)
    world.projectiles = [shell, arrow]
    rec(world)
    assert rec.frames[1]["pj"] == [[0, 19.0, 19.0, 10.0, 10.0, "mortar", 1.5],
                                   [1, 5.0, 5.5, 10.0, 10.0, "archer_tower", 0.0, 4.0, 5.0]]
    # Landed: gone from the list, and an empty list leaves no key behind.
    world.projectiles, world.time = [], 0.3
    rec(world)
    assert "pj" not in rec.frames[2]
    replay = rec.replay("shots")
    assert replay["static"]["projectiles"] is True
    assert json.loads(json.dumps(replay)) == replay

    # A world without the attribute: no "pj" anywhere, and the replay does not claim to have them.
    del world.projectiles
    plain = Recorder(world, ["barbarian"])
    plain(world)
    assert "pj" not in plain.frames[0] and "projectiles" not in plain.replay("none")["static"]


def test_recorder_notes_a_stun_it_can_see():
    st = SimpleNamespace(name="cannon", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=1.0)
    cannon = SimpleNamespace(id=0, x=3, y=4, hp=100.0, stats=st, target=None, cooldown=0.0, alive=True, stun=1.26)
    world = SimpleNamespace(buildings=[cannon], troops=[], time=0.0, destruction=0.0, stars=0)
    rec = Recorder(world, [])
    rec(world)
    cannon.stun = 0.0
    rec(world)
    assert rec.frames[0]["bs"] == [[0, 1.26]] and "bs" not in rec.frames[1]


# ---------------------------------------------------------------- viewer

def test_write_viewer_embeds_the_data_and_the_shared_code(replay, tmp_path):
    out = write_viewer([replay], tmp_path / "sub" / "replay.html")
    html = out.read_text()
    assert DATA_PLACEHOLDER not in html
    assert "__INLINE" not in html and "__REPLAY_DATA__" not in html
    assert _embedded(html, "REPLAYS") == [json.loads(json.dumps(replay))]
    # The drawing code is inlined, not referenced: one file, no network.
    assert "function drawBuilding(" in html and "function genericBuilding(" in html
    assert not re.search(r"<script[^>]*\bsrc=", html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html)


def test_viewer_data_cannot_close_the_script_element(replay, tmp_path):
    nasty = dict(replay, label="</script><script>alert(1)</script>")
    html = write_viewer([nasty], tmp_path / "r.html").read_text()
    assert html.count("</script>") == 3  # shared drawing code, replay logic, the page script
    assert _embedded(html, "REPLAYS")[0]["label"] == nasty["label"]


# ---------------------------------------------------------------- editor

def _catalog_names() -> list[str]:
    return list(stats._load("buildings.toml").keys()) if hasattr(stats, "_load") else web._building_names()


def test_editor_build_contains_every_building_in_the_catalog(tmp_path):
    out = _script_module("editor").main(["--out", str(tmp_path / "editor.html"), "--no-open"])
    html = out.read_text()
    assert "__INLINE" not in html and "__EDITOR_DATA__" not in html
    data = _embedded(html, "DATA")
    by_name = {b["name"]: b for b in data["catalog"]}
    names = _catalog_names()
    assert names and set(by_name) == set(names)
    for name in names:
        st = stats.building(name)
        assert by_name[name] == {"name": name, "size": st.size, "category": st.category,
                                 "max_level": stats.max_level("building", name)}
    assert data["map_size"] == 44 and data["layout"] is None
    # Self-contained: shared drawing + logic code inlined, nothing fetched.
    assert "function drawBuilding(" in html and "function validateLayout(" in html
    assert not re.search(r"<script[^>]*\bsrc=", html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html)


def test_editor_embeds_the_layout_passed_on_the_command_line(tmp_path):
    layout = [{"name": "town_hall", "x": 20, "y": 20, "level": 3},
              {"name": "cannon", "x": 10, "y": 12, "level": 2},
              {"name": "wall", "x": 5, "y": 5}]
    src = tmp_path / "my_base.json"
    src.write_text(json.dumps(layout))
    out = _script_module("editor").main(["--layout", str(src), "--out", str(tmp_path / "e.html"), "--no-open"])
    data = _embedded(out.read_text(), "DATA")
    assert data["layout"] == [*layout[:2], {"name": "wall", "x": 5, "y": 5, "level": 1}]
    assert data["layout_name"] == "my_base.json" and data["build"]

    # A screenshot label works too: its layout is what gets embedded.
    label = tmp_path / "shot.json"
    label.write_text(json.dumps({"image": "shot.png", "corners": {}, "layout": layout[:1]}))
    out = _script_module("editor").main(["--layout", str(label), "--out", str(tmp_path / "e2.html"), "--no-open"])
    assert _embedded(out.read_text(), "DATA")["layout"] == layout[:1]


def test_editor_uses_building_caps_when_the_layouts_module_has_them(monkeypatch):
    fake = types.ModuleType("clashrl.layouts")
    fake.building_caps = lambda th: {"town_hall": 1, "cannon": th + 1}
    monkeypatch.setitem(sys.modules, "clashrl.layouts", fake)
    caps = web.editor_data()["caps"]
    assert caps["1"] == {"town_hall": 1, "cannon": 2}
    assert caps["3"]["cannon"] == 4

    broken = types.ModuleType("clashrl.layouts")  # no building_caps: the editor works without caps
    monkeypatch.setitem(sys.modules, "clashrl.layouts", broken)
    assert web.editor_data()["caps"] is None


def test_editor_data_comes_from_the_real_layouts_module():
    data = web.editor_data()
    assert data["ths"] == layouts.supported_ths()
    for th in data["ths"]:
        assert data["caps"][str(th)] == layouts.building_caps(th)
        for name in _catalog_names():
            assert data["levels"][str(th)][name] == layouts.max_building_level(name, th)
    # Traps are ordinary catalog entries: category "trap", capped per town hall,
    # with the size the sim gives them (the giant bomb is 2x2, the rest one tile).
    traps = {b["name"]: b for b in data["catalog"] if b["category"] == "trap"}
    assert set(traps) == set(stats.trap_names())
    assert all(b["size"] == stats.building(n).size for n, b in traps.items())
    assert data["caps"]["5"]["air_bomb"] == stats.trap_counts(5)["air_bomb"] and data["caps"]["2"]["bomb"] == 0
    assert not set(data["real_sizes"]) & set(_catalog_names())
    json.dumps(data)


# ---------------------------------------------------------------- the pages' JavaScript

LOGIC_CHECK = r"""
const L = require(process.argv[2]);
const assert = require("node:assert");
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, a + " vs " + b);
// The corner example from PLAN.md: tile corners (0,0), (44,0), (44,44), (0,44).
const corners = { top: [960, 80], right: [1790, 540], bottom: [960, 1000], left: [130, 540] };
const H = L.mapHomography(corners, 44), Hi = L.invertH(H);
[[0, 0, "top"], [44, 0, "right"], [44, 44, "bottom"], [0, 44, "left"]].forEach(([x, y, k]) => {
  const p = L.applyH(H, x, y); close(p[0], corners[k][0]); close(p[1], corners[k][1]);
});
let p = L.applyH(H, 22, 22); close(p[0], 960); close(p[1], 540);
p = L.applyH(Hi, 960, 540); close(p[0], 22); close(p[1], 22);
const H2 = L.mapHomography({ top: [900, 100], right: [1700, 500], bottom: [1000, 1050], left: [100, 600] }, 44);
const q = L.applyH(L.invertH(H2), ...L.applyH(H2, 7.5, 31.25)); close(q[0], 7.5); close(q[1], 31.25);
assert.strictEqual(L.mapHomography({ top: [0, 0], right: [1, 1], bottom: [2, 2], left: [3, 3] }, 44), null);

const cat = { town_hall: { size: 4, category: "town_hall", max_level: 5 }, cannon: { size: 3, category: "defense", max_level: 5 },
  bomb: { size: 1, category: "trap", max_level: 3 } };
const rules = { caps: { 3: { town_hall: 1, cannon: 2, bomb: 2, x_bow: 0 } }, levels: { 3: { cannon: 4, bomb: 2 } }, sizes: { x_bow: 3 } };
const kinds = (items, extra) => L.validateLayout(items, cat, 44, Object.assign({}, rules, extra)).issues.map((i) => i.kind).sort().join(",");
const th = { name: "town_hall", x: 20, y: 20, level: 3 };
const cannon = (x, y, level = 1) => ({ name: "cannon", x, y, level });
assert.strictEqual(kinds([th, cannon(24, 20)]), "");
assert.strictEqual(kinds([th, cannon(23, 20)]), "overlap");
assert.strictEqual(kinds([th, cannon(42, 0)]), "bounds");
assert.strictEqual(kinds([th, cannon(0, 0, 5)]), "level_th");
assert.strictEqual(kinds([th, cannon(0, 0, 6)]), "level_sim,level_th");
assert.strictEqual(kinds([th, cannon(0, 0, 0)]), "level_low");
assert.strictEqual(kinds([th, { name: "tesla", x: 0, y: 0, level: 1 }]), "unknown");
assert.strictEqual(kinds([th, { name: "x_bow", x: 19, y: 19, level: 1 }]), "cap,overlap,unknown");   // real size known: still checked
assert.strictEqual(kinds([cannon(0, 0)]), "town_hall");
assert.strictEqual(kinds([th, Object.assign({}, th, { x: 0, y: 0 })]), "town_hall");
const three = [th, cannon(0, 0), cannon(5, 0), cannon(10, 0)];
assert.strictEqual(kinds(three), "cap");
assert.strictEqual(kinds(three, { noCaps: true }), "");
assert.strictEqual(kinds(three, { caps: null }), "");
assert.strictEqual(kinds([Object.assign({}, th, { level: 4 }), cannon(0, 0)]), "th_range");
assert.strictEqual(kinds([Object.assign({}, th, { level: 4 }), cannon(0, 0)], { th: 3 }), "th_mismatch");
// Traps: one tile each; fine right next to a building, never on one or on each other.
const bomb = (x, y) => ({ name: "bomb", x, y, level: 1 });
assert.strictEqual(kinds([th, cannon(10, 10), bomb(13, 10), bomb(9, 12)]), "");
assert.strictEqual(kinds([th, cannon(10, 10), bomb(12, 12)]), "overlap");
assert.strictEqual(kinds([th, bomb(5, 5), bomb(5, 5)]), "overlap");
const flagged = L.validateLayout([th, cannon(10, 10), bomb(12, 12)], cat, 44, rules);
assert.deepStrictEqual([...flagged.bad.keys()].sort(), [1, 2]);
assert.strictEqual(flagged.th, 3);
assert.strictEqual(L.inferTownHall([cannon(0, 0)]), null);

const label = L.makeLabel("th3_001.png", corners, [th]);
assert.deepStrictEqual(JSON.parse(JSON.stringify(label)),
  { image: "th3_001.png", corners, layout: [{ name: "town_hall", x: 20, y: 20, level: 3 }] });
assert.deepStrictEqual(L.parseLayoutJSON(label), { layout: [th], image: "th3_001.png", corners });
assert.deepStrictEqual(L.lineTiles(0, 0, 2, 1).length, 4);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_editor_logic_runs_under_node(tmp_path):
    check = tmp_path / "check.cjs"
    check.write_text(LOGIC_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "logic.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# A replay exactly as the first recorder wrote it: no troop ids in the deploys,
# no troop_info, 7-number troop rows, none of the optional records.
OLD_FORMAT_REPLAY = {
    "label": "old", "seed": 1, "result": {"destruction": 0.5, "stars": 1, "th_destroyed": False, "time": 0.3},
    "static": {"map_size": 44, "tick": 0.1, "troop_types": ["barbarian", "archer"], "army": {"barbarian": 2, "archer": 1},
               "buildings": [{"id": 0, "name": "town_hall", "category": "town_hall", "x": 20, "y": 20, "size": 4,
                              "level": 1, "range": 0.0, "min_range": 0.0, "splash": 0.0},
                             {"id": 1, "name": "cannon", "category": "defense", "x": 10, "y": 10, "size": 3,
                              "level": 1, "range": 9.0, "min_range": 0.0, "splash": 0.0}]},
    "deploys": [{"frame": 1, "t": 0.0, "troop": "barbarian", "x": 5.5, "y": 5.5},
                {"frame": 1, "t": 0.0, "troop": "barbarian", "x": 5.6, "y": 6.4},
                {"frame": 2, "t": 0.1, "troop": "archer", "x": 30.5, "y": 30.5}],
    "frames": [
        {"t": 0.0, "b": [[0, 1.0], [1, 1.0]], "tr": [], "sh": [], "fd": [], "ft": [], "d": 0.0, "s": 0},
        {"t": 0.1, "b": [], "tr": [[0, 0, 5.5, 5.5, 1.0, 1, -1], [1, 0, 5.6, 6.4, 1.0, 1, -1]],
         "sh": [[1, 0]], "fd": [[1, 0, 5.5, 5.5]], "ft": [], "d": 0.0, "s": 0},
        {"t": 0.2, "b": [[1, 0.0]], "tr": [[1, 0, 5.8, 6.6, 0.5, 0, -1], [2, 1, 30.5, 30.5, 1.0, 0, -1]],
         "sh": [], "fd": [], "ft": [[1, 1, 5.8, 6.6, 0]], "d": 0.5, "s": 1},
    ],
}

VIEWER_LOGIC_CHECK = r"""
const fs = require("node:fs"), assert = require("node:assert");
const V = require(process.argv[2]);
const load = (name) => V.prepareReplay(JSON.parse(fs.readFileSync(process.argv[3] + "/" + name + ".json", "utf8")));

// ---- a replay from before any of the optional records existed
const old = load("old");
assert.strictEqual(V.prepareReplay(old), old);                     // preparing twice is harmless
assert.deepStrictEqual(old._kind, { 0: "barbarian", 1: "barbarian", 2: "archer" });   // ids = deploy order
assert.strictEqual(old._traps.length, 0); assert.strictEqual(old._trapEvents.length, 0);
assert.strictEqual(old._spells.length, 0); assert.strictEqual(old._hasProj, false);
assert.strictEqual(V.hpAt(old, 1, 1), 1); assert.strictEqual(V.hpAt(old, 2, 1), 0);
assert.strictEqual(old._destroyedAt[1], 2); assert.strictEqual(old._destroyedAt[0], -1);
assert.deepStrictEqual(Array.from(old._nDown), [0, 0, 1]);
assert.strictEqual(V.isFlying(old, old.frames[1].tr[0]), false);
assert.strictEqual(V.stunnedAt(old, 2, 1), false);
// Troop 0 is in frame 1 and not in frame 2: that is a death, worked out from the rows.
assert.deepStrictEqual(old._deaths[2].map((d) => [d.id, d.x, d.y, d.flags, d.kind, d.flying]), [[0, 5.5, 5.5, 0, "barbarian", false]]);
assert.strictEqual(old._deaths[1], undefined);
assert.deepStrictEqual(old._groups.map((g) => [g.troop, g.n, g.frame, g.spell]), [["barbarian", 2, 1, false], ["archer", 1, 2, false]]);
assert.deepStrictEqual(V.armyAt(old, 2), { barbarian: { alive: 1, deployed: 2, army: 2, spell: false }, archer: { alive: 1, deployed: 1, army: 1, spell: false } });
assert.deepStrictEqual(V.armyAt(old, 0).barbarian, { alive: 0, deployed: 0, army: 2, spell: false });

// ---- the town hall 5 attack: traps, a spell, a balloon
const r = load("th5"), F = r.frames.length;
const [BOMB, SPRING, AIR_BOMB, CANNON] = [0, 1, 2, 1];
assert.strictEqual(r._traps.length, 3);
for (const id of [BOMB, SPRING, AIR_BOMB]) assert.strictEqual(V.trapStateAt(r, 0, id), V.TRAP_ARMED);
assert.strictEqual(r._trapEvents.length, 3);
for (const e of r._trapEvents) {
  assert.ok(e.trigger > 0 && e.spent >= e.trigger && e.rearmed === -1, JSON.stringify(e));
  assert.strictEqual(V.trapStateAt(r, e.trigger - 1, e.trap), V.TRAP_ARMED);
  assert.strictEqual(V.trapStateAt(r, e.trigger, e.trap), e.spent === e.trigger ? V.TRAP_SPENT : V.TRAP_TRIGGERED);
  assert.strictEqual(V.trapStateAt(r, F - 1, e.trap), V.TRAP_SPENT);
  assert.strictEqual(V.trapEventAt(r, e.trigger, e.trap), e);
  assert.strictEqual(V.trapEventAt(r, e.trigger - 1, e.trap), null);
  assert.ok(r._trapBooms[e.spent].includes(e));
}
const air = r._trapEvents.find((e) => e.trap === AIR_BOMB), ground = r._trapEvents.find((e) => e.trap === BOMB);
assert.deepStrictEqual(V.trapPosAt(r, 0, AIR_BOMB), [35.5, 21.5]);
assert.notDeepStrictEqual(V.trapPosAt(r, air.spent, AIR_BOMB), [35.5, 21.5]);     // it flew
assert.deepStrictEqual(V.trapPosAt(r, ground.spent, BOMB), [9.5, 21.5]);          // this one did not
// The spell: a group in the log, a count in the army, a stun on the cannon.
assert.strictEqual(r._spells.length, 1);
const sp = r._spells[0];
assert.strictEqual(V.isSpell(r, "lightning_spell"), true); assert.strictEqual(V.isSpell(r, "giant"), false);
const last = r._groups[r._groups.length - 1];
assert.deepStrictEqual([last.troop, last.spell, last.frame, last.radius, last.n], ["lightning_spell", true, sp.frame, sp.radius, 1]);
assert.deepStrictEqual(V.armyAt(r, sp.frame - 1).lightning_spell, { alive: 0, deployed: 0, army: 1, spell: true });
assert.deepStrictEqual(V.armyAt(r, sp.frame).lightning_spell, { alive: 0, deployed: 1, army: 1, spell: true });
assert.strictEqual(V.stunnedAt(r, sp.frame - 1, CANNON), false);
assert.strictEqual(V.stunnedAt(r, sp.frame, CANNON), true);
assert.strictEqual(V.stunnedAt(r, sp.frame + 40, CANNON), false);
assert.strictEqual(V.stunnedAt(r, sp.frame, 0), false);                            // the town hall was not hit
assert.ok(!("undefined" in r._kind) && Object.keys(r._kind).length === 5);          // the spell took no troop id
// Flying comes from the row flags; the thrown-out troop is known as such.
const balloon = Object.keys(r._kind).find((id) => r._kind[id] === "balloon");
assert.strictEqual(r._flies[balloon], true); assert.strictEqual(r._flies[0], false);
const deaths = r._deaths.flat();
assert.strictEqual(deaths.filter((d) => d.flags & V.DEATH_EJECTED).length, 1);
assert.strictEqual(deaths.find((d) => String(d.id) === balloon).flying, true);
assert.strictEqual(deaths.find((d) => d.flags & V.DEATH_EJECTED).flying, false);

// ---- shots in flight
const p = load("shots");
assert.strictEqual(p._hasProj, true);
assert.deepStrictEqual([...p._projKinds].sort(), ["archer_tower", "mortar"]);
assert.deepStrictEqual(p._projStart.get(0), [21.5, 21.5]);    // no start recorded: the mortar it came from
assert.deepStrictEqual(p._projStart.get(1), [4, 5]);          // recorded start wins
const q0 = V.shotProgress(p, p.frames[0].pj[0]), q1 = V.shotProgress(p, p.frames[1].pj[0]);
assert.ok(q0 >= 0 && q0 < q1 && q1 < 1, q0 + " " + q1);
assert.deepStrictEqual(p._impacts[2].map((h) => [h.kind, h.x, h.y, h.splash]).sort(), [["archer_tower", 10, 10, 0], ["mortar", 10, 10, 1.5]]);
assert.strictEqual(p._impacts[1], undefined);
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_viewer_logic_reads_old_and_new_replays(th5_replay, tmp_path):
    # A replay with shots in flight, from a stand-in world (the sim has none of its own yet).
    st = SimpleNamespace(name="mortar", category="defense", size=3, hp=100.0, is_defense=True, attack_speed=5.0)
    mortar = SimpleNamespace(id=0, x=20, y=20, hp=100.0, stats=st, target=None, cooldown=0.0, alive=True)
    shell = SimpleNamespace(x=20.0, y=20.0, target_x=10.0, target_y=10.0, kind="mortar", splash=1.5)
    arrow = SimpleNamespace(x=5.0, y=5.5, target_x=10.0, target_y=10.0, kind="archer_tower", splash=0, sx=4.0, sy=5.0)
    world = SimpleNamespace(buildings=[mortar], troops=[], time=0.0, destruction=0.0, stars=0, projectiles=[shell, arrow])
    rec = Recorder(world, [])
    rec(world)
    shell.x = shell.y = 15.0
    arrow.x, arrow.y = 8.0, 8.2
    rec(world)
    world.projectiles = []
    rec(world)

    for name, data in (("old", OLD_FORMAT_REPLAY), ("th5", th5_replay), ("shots", rec.replay("shots"))):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    check = tmp_path / "check.cjs"
    check.write_text(VIEWER_LOGIC_CHECK)
    done = subprocess.run([NODE, str(check), str(web.WEB_DIR / "replay_logic.js"), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_old_format_replay_still_builds_a_viewer_page(tmp_path):
    html = write_viewer([OLD_FORMAT_REPLAY], tmp_path / "old.html").read_text()
    assert _embedded(html, "REPLAYS") == [OLD_FORMAT_REPLAY]
    assert "function prepareReplay(" in html


# ---------------------------------------------------------------- editor and validator agree

# Kind of each problem clashrl.layouts.validate_layout can report (the same
# names the page's validateLayout gives its issues).
PROBLEM_KINDS = [
    ("town_hall", r"^no town hall$|town halls \(a base has exactly one\)$"),
    ("th_range", r"is outside \d+\.\.\d+; caps not checked$"),
    ("th_mismatch", r"but the layout was checked as TH\d+$"),
    ("unknown", r"is a real building the simulator does not model yet$|^unknown building "),
    ("bounds", r" is off the \d+x\d+ map$"),
    ("overlap", r" overlaps "),
    ("cap", r"^\d+ x \w+: TH\d+ (allows \d+|has none)$"),
    ("level_low", r"\(levels start at 1\)$"),
    ("level_sim", r"the simulator only has data up to level \d+$"),
    ("level_th", r": TH\d+ allows at most level \d+$"),
]


def _problem_kind(message: str) -> str:
    kinds = [kind for kind, pattern in PROBLEM_KINDS if re.search(pattern, message)]
    assert len(kinds) == 1, f"validate_layout reported something the editor has no check for: {message!r}"
    return kinds[0]


def _agreement_cases() -> list[tuple[str, list[dict], int | None]]:
    """(name, layout, town hall level or None) for every layout both validators are run on."""
    cases = []
    for path in sorted((ROOT / "bases").glob("*.json")):
        cases.append((path.name, json.loads(path.read_text()), None))
    base = json.loads((ROOT / "bases" / "th5_compartment.json").read_text())
    taken = set()
    for d in base:
        s = stats.building(d["name"]).size
        taken |= {(d["x"] + i, d["y"] + j) for i in range(s) for j in range(s)}
    cannon = next(d for d in base if d["name"] == "cannon")
    hall = next(d for d in base if d["name"] == "town_hall")
    trap_at = {d["name"]: i for i, d in enumerate(base) if stats.building(d["name"]).is_trap}
    # A free tile touching a building's footprint, and a free 4x4 patch well away from the base.
    beside = next((d["x"] - 1, d["y"]) for d in base
                  if stats.building(d["name"]).size >= 3 and (d["x"] - 1, d["y"]) not in taken)
    assert all((x, y) not in taken for x in range(38, 42) for y in range(38, 42))

    def variant(name, change, th=None):
        layout = [dict(d) for d in base]
        change(layout)
        cases.append((name, layout, th))

    def move(layout, i, x, y):
        layout[i]["x"], layout[i]["y"] = x, y

    variant("trap beside a building", lambda L: move(L, trap_at["bomb"], *beside))
    variant("trap on a building", lambda L: move(L, trap_at["bomb"], cannon["x"] + 1, cannon["y"] + 1))
    variant("trap on a trap", lambda L: move(L, trap_at["bomb"], L[trap_at["spring_trap"]]["x"], L[trap_at["spring_trap"]]["y"]))
    variant("air bomb on a wall", lambda L: move(L, trap_at["air_bomb"], *next((d["x"], d["y"]) for d in L if d["name"] == "wall")))
    variant("trap off the map", lambda L: move(L, trap_at["spring_trap"], 44, 3))
    variant("building off the map", lambda L: move(L, L.index(cannon), 42, -1))
    variant("one cannon too many", lambda L: L.append({"name": "cannon", "x": 38, "y": 38, "level": 1}))
    variant("one bomb too many", lambda L: L.append({"name": "bomb", "x": 40, "y": 40, "level": 1}))
    variant("level above the town hall's", lambda L: L[L.index(cannon)].update(level=7))
    variant("level above the data", lambda L: L[L.index(cannon)].update(level=99))
    variant("level zero", lambda L: L[L.index(cannon)].update(level=0))
    variant("no town hall", lambda L: L.remove(hall))
    variant("two town halls", lambda L: L.append({"name": "town_hall", "x": 38, "y": 38, "level": 5}))
    variant("town hall above every table", lambda L: L[L.index(hall)].update(level=12))
    variant("unknown building", lambda L: L.append({"name": "moon_base", "x": 38, "y": 38, "level": 1}))
    variant("real building without sim data", lambda L: L.append({"name": "x_bow", "x": 38, "y": 38, "level": 1}))
    variant("unmodelled building overlapping", lambda L: L.append({"name": "x_bow", "x": cannon["x"], "y": cannon["y"], "level": 1}))
    variant("three things on one tile", lambda L: L.extend({"name": "bomb", "x": cannon["x"], "y": cannon["y"], "level": 1} for _ in range(2)))
    variant("checked as town hall 4", lambda L: None, th=4)
    variant("checked as its own level", lambda L: None, th=5)
    variant("town hall 3 building, checked as 5", lambda L: L[L.index(hall)].update(level=3), th=5)
    cases.append(("empty", [], None))
    cases.append(("only traps", [{"name": "bomb", "x": 3, "y": 3, "level": 1}, {"name": "air_bomb", "x": 4, "y": 3, "level": 1}], None))
    return cases


AGREEMENT_CHECK = r"""
const fs = require("node:fs");
const L = require(process.argv[2]);
const data = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const catalog = {};
for (const b of data.catalog) catalog[b.name] = b;
const out = cases.map(([name, layout, th]) => {
  const items = L.parseLayoutJSON(layout).layout;
  const check = L.validateLayout(items, catalog, data.map_size, { th, caps: data.caps, levels: data.levels, sizes: data.real_sizes });
  return { name, kinds: check.issues.map((i) => i.kind).sort(), th: check.th, errors: check.issues.filter((i) => i.severity === "error").length };
});
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_editor_validation_agrees_with_validate_layout(tmp_path):
    cases = _agreement_cases()
    (tmp_path / "data.json").write_text(json.dumps(web.editor_data()))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "check.cjs").write_text(AGREEMENT_CHECK)
    done = subprocess.run([NODE, str(tmp_path / "check.cjs"), str(web.WEB_DIR / "logic.js"),
                           str(tmp_path / "data.json"), str(tmp_path / "cases.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    editor = {row["name"]: row for row in json.loads(done.stdout)}

    seen = set()
    for name, layout, th in cases:
        problems = layouts.validate_layout(layout, th, max_reports=10_000)
        expected = sorted(_problem_kind(m) for m in problems)
        assert editor[name]["kinds"] == expected, f"{name}: editor {editor[name]['kinds']}, validate_layout {problems}"
        assert editor[name]["errors"] == len(problems)   # every one of them counts as an error in the editor
        seen |= set(expected)
        # What the simulator itself accepts: a World can be built exactly when nothing overlaps or leaves the map.
        if not {"unknown"} & set(expected) and layout:
            placements = [Placement(d["name"], d["x"], d["y"], max(1, d["level"])) for d in layout]
            if {"overlap", "bounds"} & set(expected):
                with pytest.raises(ValueError):
                    World(placements, {})
            else:
                World(placements, {})
    # The shipped bases are valid in both, and the cases reach every kind of problem.
    assert all(editor[p.name]["kinds"] == [] for p in (ROOT / "bases").glob("*.json"))
    assert editor["trap beside a building"]["kinds"] == [] and editor["trap on a building"]["kinds"] == ["overlap"]
    assert editor["trap on a trap"]["kinds"] == ["overlap"]
    assert seen == {kind for kind, _ in PROBLEM_KINDS}


# ---------------------------------------------------------------- scripts/replay.py

def test_replay_script_reads_the_town_hall_level_from_the_layout(tmp_path, capsys):
    out = _script_module("replay").main(["--agent", "funnel", "--layout", str(ROOT / "bases" / "th2_corner.json"),
                                         "--bases", "1", "--no-open", "--out", str(tmp_path / "r.html")])
    (replay,) = _embedded(out.read_text(), "REPLAYS")
    assert replay["label"] == "funnel · th2_corner · run 1"
    assert replay["static"]["army"] == CHALLENGE_ARMIES[2]      # the town hall 2 army, without --th
    hall = next(b for b in replay["static"]["buildings"] if b["name"] == "town_hall")
    assert hall["level"] == 2
    assert "th2_corner" in capsys.readouterr().out


def test_replay_script_explains_what_is_wrong_instead_of_crashing(tmp_path, monkeypatch):
    mod = _script_module("replay")
    out = ["--no-open", "--out", str(tmp_path / "r.html"), "--bases", "1"]

    with pytest.raises(SystemExit, match="no such file"):
        mod.main(["--agent", str(tmp_path / "missing" / "final.zip"), *out])

    # A file that is not a model at all.
    junk = tmp_path / "junk" / "final.zip"
    junk.parent.mkdir()
    junk.write_text("not a zip")

    def refuse(path, deterministic=True):
        raise ValueError("bad zip file")
    monkeypatch.setattr(mod, "ModelAgent", refuse)
    with pytest.raises(SystemExit, match=r"could not load the model \(ValueError: bad zip file\)"):
        mod.main(["--agent", str(junk), *out])

    # A model trained on an older environment: its spaces do not match.
    old_env = SimpleNamespace(observation_space="12 layers", action_space=SimpleNamespace(n=1937))
    monkeypatch.setattr(mod, "ModelAgent", lambda path, deterministic=True: SimpleNamespace(model=old_env))
    with pytest.raises(SystemExit) as stop:
        mod.main(["--agent", str(junk), *out])
    message = str(stop.value)
    assert "does not fit the current environment" in message and "1937 actions" in message and "train" in message.lower()

    notjson = tmp_path / "base.json"
    notjson.write_text("{nope")
    with pytest.raises(SystemExit, match="not a layout file"):
        mod.main(["--layout", str(notjson), *out])
    headless = tmp_path / "no_hall.json"
    headless.write_text(json.dumps([{"name": "cannon", "x": 10, "y": 10, "level": 1}]))
    with pytest.raises(SystemExit, match="pass --th"):
        mod.main(["--layout", str(headless), *out])
    stacked = tmp_path / "stacked.json"
    stacked.write_text(json.dumps([{"name": "town_hall", "x": 20, "y": 20, "level": 1},
                                   {"name": "cannon", "x": 21, "y": 21, "level": 1}]))
    with pytest.raises(SystemExit, match="cannot build this base"):
        mod.main(["--agent", "random", "--layout", str(stacked), *out])
    assert not (tmp_path / "r.html").exists()


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_built_pages_are_valid_javascript(replay, th5_replay, tmp_path):
    pages = {
        "viewer": write_viewer([replay, th5_replay, OLD_FORMAT_REPLAY], tmp_path / "v.html"),
        "editor": web.build_editor(tmp_path / "e.html", [{"name": "town_hall", "x": 20, "y": 20, "level": 1}], "x.json"),
    }
    for name, page in pages.items():
        js = tmp_path / f"{name}.js"
        js.write_text(_page_scripts(page.read_text()))
        done = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
        assert done.returncode == 0, f"{name}: {done.stderr}"
