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

from clashrl import stats, web
from clashrl.baselines import RandomAgent
from clashrl.env import ClashAttackEnv
from clashrl.replay import DATA_PLACEHOLDER, Recorder, _static, record_episode, write_viewer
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
        assert set(f) == {"t", "b", "tr", "sh", "fd", "ft", "d", "s"}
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
            tid, kind, x, y, hp, target, wall = row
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
    assert frame["tr"] == [[0, 1, 1.0, 2.0, 0.5, 0, -1]]
    assert frame["b"] == [[0, 0.4]]
    assert frame["sh"] == [[0, 0]] and frame["fd"] == [[0, 0, 1.0, 2.0]]
    assert rec.deploys[0]["troop"] == "dragon" and rec.deploys[0]["t"] == 0.1
    assert rec.troop_info["dragon"]["flying"] is True

    static = _static(world, rec.troop_types, rec.troop_info)
    assert static["army"] == {"dragon": 1}
    assert static["buildings"][0]["name"] == "tesla" and static["buildings"][0]["range"] == 0.0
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
    assert html.count("</script>") == 2  # the shared code block and the page script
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

const cat = { town_hall: { size: 4, category: "town_hall", max_level: 5 }, cannon: { size: 3, category: "defense", max_level: 5 } };
const kinds = (items, caps) => L.validateLayout(items, cat, caps || null, 44, "TH3").issues.map((i) => i.kind).sort().join(",");
const th = { name: "town_hall", x: 20, y: 20, level: 3 };
assert.strictEqual(kinds([th, { name: "cannon", x: 24, y: 20, level: 1 }]), "");
assert.strictEqual(kinds([th, { name: "cannon", x: 23, y: 20, level: 1 }]), "overlap");
assert.strictEqual(kinds([th, { name: "cannon", x: 42, y: 0, level: 1 }]), "bounds");
assert.strictEqual(kinds([th, { name: "cannon", x: 0, y: 0, level: 6 }]), "level");
assert.strictEqual(kinds([th, { name: "tesla", x: 0, y: 0, level: 1 }]), "unknown");
const two = [th, { name: "cannon", x: 0, y: 0, level: 1 }, { name: "cannon", x: 5, y: 0, level: 1 }];
assert.strictEqual(kinds(two, { town_hall: 1, cannon: 2 }), "");
assert.strictEqual(kinds(two, { town_hall: 1, cannon: 1 }), "cap");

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


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_built_pages_are_valid_javascript(replay, tmp_path):
    pages = {
        "viewer": write_viewer([replay], tmp_path / "v.html"),
        "editor": web.build_editor(tmp_path / "e.html", [{"name": "town_hall", "x": 20, "y": 20, "level": 1}], "x.json"),
    }
    for name, page in pages.items():
        js = tmp_path / f"{name}.js"
        js.write_text(_page_scripts(page.read_text()))
        done = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
        assert done.returncode == 0, f"{name}: {done.stderr}"
