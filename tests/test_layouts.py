import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clashrl import layouts as L
from clashrl.basegen import load_layout
from clashrl.world import MAP_SIZE, Placement, World

BASES = Path(__file__).resolve().parents[1] / "bases"
FIXTURES = sorted(BASES.glob("*.json"))


def count(layout, name):
    return sum(1 for p in layout if p.name == name)


# ------------------------------------------------------------------- caps

def test_caps_cover_every_town_hall():
    for th in range(1, L.MAX_TH + 1):
        caps = L.building_caps(th)
        assert caps["town_hall"] == 1
        assert all(isinstance(v, int) and v >= 0 for v in caps.values())
        assert set(caps) == set(L.building_caps(1))   # same names at every level


def test_caps_known_values():
    assert [L.building_caps(th)["wall"] for th in range(1, 12)] == \
        [0, 25, 50, 75, 100, 125, 175, 225, 250, 275, 300]
    assert [L.building_caps(th)["cannon"] for th in range(1, 12)] == [1, 2, 2, 2, 3, 3, 5, 5, 5, 6, 7]
    th4 = L.building_caps(4)
    assert (th4["cannon"], th4["archer_tower"], th4["mortar"], th4["air_defense"]) == (2, 2, 1, 1)
    assert (th4["bomb"], th4["spring_trap"], th4["wizard_tower"]) == (2, 2, 0)
    th10 = L.building_caps(10)
    assert (th10["inferno_tower"], th10["x_bow"], th10["hidden_tesla"]) == (2, 3, 4)
    assert (th4["hero_hall"], L.building_caps(3)["hero_hall"], th4["barracks"]) == (1, 0, 1)
    th11 = L.building_caps(11)
    assert (th11["eagle_artillery"], th11["crafting_station"], th11["tornado_trap"], th11["x_bow"],
            th11["archer_tower"], th11["wizard_tower"]) == (1, 1, 1, 4, 8, 5)
    assert (L.building_caps(10)["eagle_artillery"], L.max_building_level("eagle_artillery", 11)) == (0, 2)
    th12 = L.building_caps(12)
    assert (th12["workshop"], th12["hidden_tesla"], th12["inferno_tower"], th12["spring_trap"], th12["air_bomb"],
            th12["giant_bomb"], th12["seeking_air_mine"], th12["wall"], th12["hero_banner"]) == (1, 5, 3, 8, 6, 6, 6, 300, 3)
    assert L.building_caps(11)["workshop"] == 0
    assert [L.max_building_level(n, 12) for n in ("town_hall", "cannon", "workshop", "clan_castle", "wall")] == \
        [12, 17, 3, 8, 13]
    th13 = L.building_caps(13)
    assert (th13["scattershot"], th13["bomb"], th13["spring_trap"], th13["seeking_air_mine"], th13["wall"],
            th13["hero_banner"]) == (2, 7, 9, 7, 300, 4)
    assert L.building_caps(12)["scattershot"] == 0
    assert [L.max_building_level(n, 13) for n in ("town_hall", "scattershot", "cannon", "workshop", "inferno_tower")] == \
        [13, 2, 19, 5, 7]
    th14 = L.building_caps(14)
    assert (th14["pet_house"], th14["bomb"], th14["air_bomb"], th14["giant_bomb"], th14["seeking_air_mine"],
            th14["skeleton_trap"], th14["wall"], th14["hero_banner"], th14["builder_hut"]) == (1, 8, 7, 7, 8, 4, 325, 4, 5)
    assert L.building_caps(13)["pet_house"] == 0
    assert [L.max_building_level(n, 14) for n in ("town_hall", "pet_house", "builder_hut", "cannon", "inferno_tower",
                                                  "scattershot", "wall")] == [14, 4, 4, 20, 8, 3, 15]
    th15 = L.building_caps(15)
    assert (th15["spell_tower"], th15["monolith"], th15["wall"], th15["hero_banner"], th15["pet_house"],
            th15["builder_hut"]) == (2, 1, 325, 4, 1, 5)
    assert (L.building_caps(14)["spell_tower"], L.building_caps(14)["monolith"]) == (0, 0)
    assert [L.max_building_level(n, 15) for n in ("town_hall", "spell_tower", "monolith", "pet_house", "builder_hut",
                                                  "cannon", "inferno_tower", "scattershot", "wall")] == \
        [15, 3, 2, 8, 5, 21, 9, 4, 16]
    # Town hall 16: two ricochet cannons and two multi-archer towers, each
    # merged from two level 21 cannons or archer towers (7 - 4 = 3, 8 - 4 = 4).
    th16 = L.building_caps(16)
    assert (th16["ricochet_cannon"], th16["multi_archer_tower"], th16["cannon"], th16["archer_tower"],
            th16["wall"], th16["spell_tower"], th16["monolith"], th16["hero_banner"]) == (2, 2, 3, 4, 325, 2, 1, 4)
    assert (th15["ricochet_cannon"], th15["multi_archer_tower"]) == (0, 0)
    assert [L.max_building_level(n, 16) for n in ("town_hall", "ricochet_cannon", "multi_archer_tower", "cannon",
                                                  "archer_tower", "pet_house", "builder_hut", "monolith", "wall")] == \
        [16, 2, 2, 21, 21, 10, 6, 3, 17]
    # Town hall 17: one multi-gear tower (merged from the last cannon and an
    # archer tower), two firespitters, a third ricochet cannon and
    # multi-archer tower (two more cannons and archer towers merged), one
    # giga bomb; the eagle artillery went into the town hall's Inferno
    # Artillery.
    th17 = L.building_caps(17)
    assert (th17["multi_gear_tower"], th17["firespitter"], th17["ricochet_cannon"], th17["multi_archer_tower"],
            th17["cannon"], th17["archer_tower"], th17["eagle_artillery"], th17["giga_bomb"], th17["giant_bomb"],
            th17["seeking_air_mine"], th17["wall"], th17["hero_banner"]) == (1, 2, 3, 3, 0, 2, 0, 1, 8, 9, 325, 4)
    assert (th16["multi_gear_tower"], th16["firespitter"], th16["giga_bomb"]) == (0, 0, 0)
    assert [L.max_building_level(n, 17) for n in ("town_hall", "multi_gear_tower", "firespitter", "giga_bomb",
                                                  "ricochet_cannon", "multi_archer_tower", "cannon", "eagle_artillery",
                                                  "pet_house", "builder_hut", "wall")] == \
        [17, 2, 2, 3, 3, 3, 0, 0, 11, 7, 18]
    # Town hall 18: the revenge tower and two super wizard towers, each merged
    # from two level 17 wizard towers (6 - 4 = 2 left), an eighth air bomb;
    # the town hall has a guardian instead of a weapon.
    th18 = L.building_caps(18)
    assert (th18["revenge_tower"], th18["super_wizard_tower"], th18["wizard_tower"], th18["air_bomb"],
            th18["wall"], th18["hero_banner"], th18["cannon"], th18["archer_tower"]) == (1, 2, 2, 8, 325, 4, 0, 2)
    assert (th17["revenge_tower"], th17["super_wizard_tower"]) == (0, 0)
    assert [L.max_building_level(n, 18) for n in ("town_hall", "revenge_tower", "super_wizard_tower", "wizard_tower",
                                                  "multi_gear_tower", "pet_house", "builder_hut", "wall",
                                                  "giga_bomb")] == \
        [18, 2, 2, 17, 3, 12, 8, 19, 4]
    # Town hall 19: two spiky towers, two firecracker towers (each a level 21
    # archer tower and a level 7 scattershot merged: none of either left),
    # the guardian shrine, a fifth air defense, a tenth spring trap, 350 walls.
    th19 = L.building_caps(19)
    assert (th19["spiky_tower"], th19["firecracker_tower"], th19["guardian_shrine"], th19["archer_tower"],
            th19["scattershot"], th19["air_defense"], th19["spring_trap"], th19["wall"], th19["revenge_tower"],
            th19["hero_banner"]) == (2, 2, 1, 0, 0, 5, 10, 350, 1, 4)
    assert (th18["spiky_tower"], th18["firecracker_tower"], th18["guardian_shrine"]) == (0, 0, 0)
    assert [L.max_building_level(n, 19) for n in ("town_hall", "spiky_tower", "firecracker_tower", "guardian_shrine",
                                                  "archer_tower", "scattershot", "air_defense", "wall")] == \
        [19, 2, 2, 1, 0, 0, 17, 20]


def test_caps_never_shrink_with_town_hall_level():
    """Except where buildings are merged into new ones: at town hall 16 four
    cannons become two ricochet cannons and four archer towers two
    multi-archer towers; at town hall 17 two more of each make a third, the
    last cannon and an archer tower the multi-gear tower, and the eagle
    artillery goes into the town hall; at town hall 18 four wizard towers make
    the two super wizard towers; at town hall 19 the last two archer towers
    and both scattershots make the two firecracker towers."""
    merged = {("cannon", 16): 4, ("archer_tower", 16): 4, ("cannon", 17): 7, ("archer_tower", 17): 6,
              ("eagle_artillery", 17): 1, ("wizard_tower", 18): 4, ("archer_tower", 19): 8, ("scattershot", 19): 2}
    for name in L.building_caps(1):
        # A merge holds at the town halls above it too (the latest count merged).
        counts = [L.building_caps(th)[name] + max([n for (m, t), n in merged.items() if m == name and t <= th],
                                                   default=0) for th in range(1, L.MAX_TH + 1)]
        assert counts == sorted(counts), name


@pytest.mark.parametrize("th", [0, L.MAX_TH + 1, -1, 2.5, "3", True])
def test_caps_reject_bad_town_hall_levels(th):
    with pytest.raises(ValueError):
        L.building_caps(th)


def test_every_capped_building_has_levels_and_a_size():
    for name in L.building_caps(1):
        assert L._REAL_SIZES[name] >= 1
        for th in range(1, L.MAX_TH + 1):
            level = L.max_building_level(name, th)
            # Available <=> it has a level.
            assert (level > 0) == (L.building_caps(th)[name] > 0), (name, th)


def test_max_building_level():
    assert L.max_building_level("town_hall", 7) == 7
    assert L.max_building_level("cannon", 4) == 5
    assert L.max_building_level("mortar", 2) == 0
    assert L.max_building_level("mortar", 3) == 1
    assert L.max_building_level("no_such_thing", 3) is None


def test_caps_follow_the_reference_table_when_it_is_present(tmp_path, monkeypatch):
    def entry(th, cannons):
        return {"counts": {"buildings": {"town_hall": 1, "cannon": cannons, "moon_base": 1},
                           "walls": 25 * (th - 1), "traps": {"bomb": 9}},
                "max_levels": {"buildings": {"town_hall": th, "cannon": th + 1}, "traps": {"bomb": 2}}}
    ref = tmp_path / "town_halls.json"
    ref.write_text(json.dumps({"schema_version": 1, "entries": {str(th): entry(th, 7) for th in range(1, L.MAX_TH + 1)}}))
    monkeypatch.setattr(L, "REFERENCE_FILE", ref)
    assert L.caps_source() == str(ref)
    caps = L.building_caps(3)
    assert (caps["cannon"], caps["moon_base"], caps["bomb"], caps["wall"]) == (7, 1, 9, 50)
    assert L.max_building_level("cannon", 3) == 4
    assert L.max_building_level("moon_base", 3) == 1          # listed without a level
    assert caps["archer_tower"] == 1                           # not in the file: built-in number
    assert caps["clan_castle"] == 1                            # the ruin

    # A file we cannot use falls back to the built-in table.
    for text in ("{broken", json.dumps({"schema_version": 2, "entries": {}}), json.dumps({"schema_version": 1})):
        ref.write_text(text)
        assert L.caps_source() == "built-in table"
        assert L.building_caps(3)["cannon"] == 2
    monkeypatch.setattr(L, "REFERENCE_FILE", tmp_path / "missing.json")
    assert L.caps_source() == "built-in table"


def test_built_in_table_matches_the_reference_table():
    """One source of truth: if the reference table is in the repo, the
    built-in fallback must say the same thing."""
    if not L.REFERENCE_FILE.exists():
        pytest.skip("reference/stats/town_halls.json is not in this checkout")
    caps, levels = L._read_reference(L.REFERENCE_FILE)
    assert caps == L._CAPS
    assert levels == L._MAX_LEVELS


def test_clan_castle_ruin_is_allowed_below_th3():
    for th in (1, 2):
        assert L.building_caps(th)["clan_castle"] == 1
        layout = [Placement("town_hall", 20, 20, th), Placement("clan_castle", 30, 30, 1)]
        assert L.validate_layout(layout) == []
        assert all(p.name != "clan_castle" for p in L.make_base(th, "turtle", np.random.default_rng(0)))


def test_caps_cover_every_simulated_building():
    caps = L.building_caps(10)
    missing = [n for n in L.sim_buildings() if n not in caps]
    assert not missing, f"simulator buildings without a cap: {missing}"


# --------------------------------------------------------------- fixtures

def test_fixture_set_is_complete():
    names = {p.name for p in FIXTURES}
    for th, style in L.fixture_plan():
        assert f"th{th}_{style}.json" in names
    for th in L.FIXTURE_THS:
        assert sum(1 for n in names if n.startswith(f"th{th}_")) >= 4
    readme = (BASES / "README.md").read_text()
    assert all(n in readme for n in names)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture_is_valid(path):
    raw = json.loads(path.read_text())
    # PLAN.md format; a skeleton trap, an X-Bow, an inferno tower and a spell
    # tower also say which mode they are set to.
    modes = {"skeleton_trap": ("ground", "air"), "x_bow": ("ground", "ground_and_air"),
             "inferno_tower": ("single", "multi"), "spell_tower": ("rage", "poison", "invisibility")}
    assert all(set(e) == {"name", "x", "y", "level"} or (e["name"] in modes and
               set(e) == {"name", "x", "y", "level", "mode"} and e["mode"] in modes[e["name"]]) for e in raw)
    th = int(path.stem[2:path.stem.index("_")])
    assert L.validate_layout(raw) == []
    assert L.validate_layout(raw, th) == []
    assert L.infer_th(raw) == th

    layout = load_layout(path)
    world = World(layout, {})                       # raises on overlap / off map
    assert sum(b.stats.category == "town_hall" for b in world.buildings) == 1
    assert count(layout, "wall") == L.building_caps(th)["wall"]
    assert not [w for w in L.lint_layout(layout) if "sealed" in w or "walls" in w]


def test_fixtures_differ_from_each_other():
    seen = {path.read_text() for path in FIXTURES}
    assert len(seen) == len(FIXTURES)


# ------------------------------------------------------------- generators

def expected_inventory(th):
    """What a generated base must contain: every simulated building at its
    cap, except huts (typical count) and the clan castle ruin below TH3."""
    caps = L.building_caps(th)
    want = {}
    for name in L.sim_buildings():
        n = caps.get(name, 0)
        if name in L._TYPICAL:
            n = min(n, L._TYPICAL[name][th - 1])
        if name == "clan_castle" and th < 3:
            n = 0
        if name in L._BANNERS and th < L.BANNERS_FROM_TH:
            n = 0   # allowed in a layout, but the generators leave them out below BANNERS_FROM_TH
        if n:
            want[name] = n
    return want


def inventory(layout):
    got = {}
    for p in layout:
        got[p.name] = got.get(p.name, 0) + 1
    return got


@pytest.mark.parametrize("style", list(L.STYLES))
def test_generators_give_valid_bases(style):
    for th in L.supported_ths():
        for seed in range(6):
            layout = L.make_base(th, style, np.random.default_rng(seed))
            assert L.validate_layout(layout, th) == [], (th, seed)
            World(layout, {})
            assert inventory(layout) == expected_inventory(th), (th, seed)
            assert not [w for w in L.lint_layout(layout) if "sealed" in w], (th, seed)
            for p in layout:
                assert 1 <= p.level <= L.max_building_level(p.name, th)
                assert type(p.x) is int and type(p.y) is int and type(p.level) is int


def test_generators_cover_the_levels_the_sim_supports():
    assert L.supported_ths()[:4] == [1, 2, 3, 4]
    assert set(L.FIXTURE_THS) <= set(L.supported_ths())


def test_generation_is_deterministic_and_seed_dependent():
    for style in L.STYLES:
        a = L.make_base(3, style, np.random.default_rng(5))
        b = L.make_base(3, style, np.random.default_rng(5))
        c = L.make_base(3, style, np.random.default_rng(6))
        assert a == b
        assert a != c


def test_styles_are_structurally_different():
    def th_center_dist(layout):
        th = next(p for p in layout if p.name == "town_hall")
        others = [(p.x, p.y) for p in layout if p.name not in ("town_hall", "wall", "builder_hut")]
        cx, cy = np.mean(others, axis=0)
        return float(np.hypot(th.x + 2 - cx, th.y + 2 - cy))

    def spread_of(layout):
        pts = np.array([(p.x, p.y) for p in layout if p.name not in ("wall", "builder_hut")])
        return float(pts.std(axis=0).mean())

    for seed in range(4):
        bases = {s: L.make_base(4, s, np.random.default_rng(seed)) for s in L.STYLES}
        # Farming leaves the town hall far outside, turtle keeps it in the middle.
        assert th_center_dist(bases["farming"]) > th_center_dist(bases["turtle"]) + 6
        # Spread covers more ground than the compact styles.
        assert spread_of(bases["spread"]) > spread_of(bases["turtle"]) + 1
        # Corner sits in a corner of the map.
        xs = [p.x for p in bases["corner"]]
        ys = [p.y for p in bases["corner"]]
        mid = MAP_SIZE / 2
        assert abs(np.mean(xs) - mid) > 4 and abs(np.mean(ys) - mid) > 4
        # Funnel has doors: troops can walk up to defenses inside its ring
        # without breaking a wall. Turtle houses every TH4 defense behind walls.
        assert defenses_reachable_without_breaking_walls(bases["funnel"]) >= 2
        assert defenses_reachable_without_breaking_walls(bases["turtle"]) == 0


def defenses_reachable_without_breaking_walls(layout):
    """How many defenses can be walked up to from the map border over free ground."""
    world = World(layout, {})
    blocked = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    for b in world.buildings:
        blocked[b.x:b.x + b.size, b.y:b.y + b.size] = True
    free = L._flood_from_border(~blocked)
    return sum(1 for b in world.buildings if b.stats.is_defense
               and free[max(b.x - 1, 0):b.x + b.size + 1, max(b.y - 1, 0):b.y + b.size + 1].any())


def test_make_base_rejects_bad_arguments():
    with pytest.raises(ValueError):
        L.make_base(3, "castle_in_the_sky")
    with pytest.raises(ValueError):
        L.make_base(0, "turtle")
    with pytest.raises(ValueError):
        L.make_base(L.MAX_TH + 1, "turtle")


# A made-up catalog with every real TH1-10 building, standing in for what the
# simulator will know once air defenses, traps, teslas etc. are added.
_FAKE_DEFENSES = {   # name: (splash radius, range, hits air, hits ground)
    "cannon": (0, 9, False, True), "archer_tower": (0, 10, True, True),
    "mortar": (1.5, 11, False, True), "air_defense": (0, 10, True, False),
    "wizard_tower": (1, 7, True, True), "air_sweeper": (0, 15, True, False),
    "hidden_tesla": (0, 7, True, True), "bomb_tower": (1.5, 6, False, True),
    "x_bow": (0, 14, False, True), "inferno_tower": (0, 9, True, True),
}


def _fake_stats(name):
    if name in _FAKE_DEFENSES:
        splash, reach, air, ground = _FAKE_DEFENSES[name]
        return SimpleNamespace(size=L._REAL_SIZES[name], category="defense", splash_radius=splash,
                               range=reach, hits_air=air, hits_ground=ground)
    if name == "town_hall":
        cat = "town_hall"
    elif name == "wall":
        cat = "wall"
    elif name in L._TRAPS:
        cat = "trap"
    elif any(k in name for k in ("mine", "collector", "drill", "storage")):
        cat = "resource"
    else:
        cat = "other"
    return SimpleNamespace(size=L._REAL_SIZES[name], category=cat)


@pytest.fixture
def full_catalog(monkeypatch):
    monkeypatch.setattr(L, "sim_buildings", lambda: list(L.building_caps(1)))
    monkeypatch.setattr(L, "_sim_stats", _fake_stats)
    monkeypatch.setattr(L, "_sim_levels", lambda name: 20)


@pytest.mark.parametrize("th", range(1, L.MAX_TH + 1))
def test_generators_pick_up_new_buildings(full_catalog, th):
    """With the whole real catalog (traps, 2x2 and 4x4 buildings, up to 114
    buildings and 275 walls) every style still builds a valid, complete base."""
    assert L.supported_ths() == list(range(1, L.MAX_TH + 1))
    for style in L.STYLES:
        layout = L.make_base(th, style, np.random.default_rng(th))
        assert L.validate_layout(layout, th) == [], style
        assert inventory(layout) == expected_inventory(th), style
        assert not [w for w in L.lint_layout(layout) if "sealed" in w], style


# -------------------------------------------------------------- validation

def good():
    return [Placement("town_hall", 20, 20, 3), Placement("cannon", 26, 20, 3),
            Placement("wall", 10, 10, 1)]


def test_valid_layout_has_no_problems():
    assert L.validate_layout(good()) == []
    assert L.validate_layout(good(), 3) == []
    assert L.validate_layout([p.__dict__ for p in good()]) == []   # plain dicts work too


def has(problems, *words):
    return any(all(w in p for w in words) for p in problems)


def test_validate_unknown_building():
    problems = L.validate_layout(good() + [Placement("death_star", 1, 1, 1)])
    assert has(problems, "unknown building", "death_star")


def test_validate_real_building_the_sim_does_not_model(monkeypatch):
    monkeypatch.setattr(L, "sim_buildings", lambda: ["town_hall", "cannon", "wall"])
    layout = [Placement("town_hall", 20, 20, 10), Placement("inferno_tower", 30, 30, 1),
              Placement("inferno_tower", 31, 31, 1)]
    problems = L.validate_layout(layout)
    assert has(problems, "inferno_tower", "does not model")
    assert has(problems, "inferno_tower", "overlaps")        # real 2x2 footprint still checked
    assert not has(problems, "unknown building")


def test_validate_out_of_bounds():
    for x, y in [(-1, 5), (5, -1), (MAP_SIZE - 2, 5), (5, MAP_SIZE - 2)]:
        problems = L.validate_layout(good() + [Placement("cannon", x, y, 1)])
        assert has(problems, "cannon", "off the"), (x, y)
    assert L.validate_layout([Placement("town_hall", MAP_SIZE - 4, MAP_SIZE - 4, 1)]) == []


def test_validate_overlap():
    problems = L.validate_layout(good() + [Placement("wall", 22, 22, 1)])
    assert has(problems, "wall at (22, 22)", "overlaps town_hall at (20, 20)")
    touching = good() + [Placement("builder_hut", 24, 20, 1)]   # edge to edge is fine
    assert L.validate_layout(touching) == []


def test_validate_many_overlaps_are_summarized():
    layout = good() + [Placement("wall", 20, 20, 1)] * 50
    problems = L.validate_layout(layout)
    assert has(problems, "more overlaps")
    assert len(problems) < 40


def test_validate_caps():
    layout = good() + [Placement("cannon", 5, 5, 1), Placement("cannon", 5, 30, 1)]
    assert has(L.validate_layout(layout), "3 x cannon", "TH3 allows 2")
    assert has(L.validate_layout([Placement("town_hall", 20, 20, 2), Placement("mortar", 5, 5, 1)]),
               "mortar", "TH2 has none")
    walls = [Placement("wall", x, 2, 1) for x in range(26)]
    assert has(L.validate_layout([Placement("town_hall", 20, 20, 2)] + walls), "26 x wall", "allows 25")
    assert L.validate_layout([Placement("town_hall", 20, 20, 2)] + walls[:25]) == []
    # The same layout judged as a different town hall level.
    assert has(L.validate_layout(good(), 5), "town hall is level 3", "TH5")


def test_validate_town_hall_count():
    assert has(L.validate_layout([Placement("cannon", 5, 5, 1)]), "no town hall")
    two = good() + [Placement("town_hall", 30, 30, 3)]
    assert has(L.validate_layout(two), "2 town halls")
    assert L.validate_layout([]) == ["no town hall"]


def test_validate_levels():
    too_high = L._sim_levels("cannon") + 1
    problems = L.validate_layout([Placement("town_hall", 20, 20, 3), Placement("cannon", 5, 5, too_high)])
    assert has(problems, "cannon level", "simulator only has data")
    assert has(problems, "cannon level", "TH3 allows at most level 4")
    assert has(L.validate_layout(good() + [Placement("mortar", 5, 5, 2)]), "mortar level 2", "at most level 1")
    assert has(L.validate_layout(good() + [Placement("wall", 5, 5, 0)]), "level 0")


@pytest.mark.parametrize("layout", [
    None, 5, "town_hall", {"name": "town_hall"},
    [5], [None], [{"name": "town_hall"}], [{"name": "town_hall", "x": "a", "y": 1}],
    [{"name": 7, "x": 1, "y": 1}], [{"name": "town_hall", "x": 1.5, "y": 1, "level": 1}],
    [{"name": "town_hall", "x": 1, "y": 1, "level": None}],
])
def test_validate_reports_garbage_instead_of_crashing(layout):
    problems = L.validate_layout(layout)
    assert problems and all(isinstance(p, str) for p in problems)


def test_validate_accepts_whole_floats_and_missing_level():
    assert L.validate_layout([{"name": "town_hall", "x": 20.0, "y": 20, "level": 1}]) == []
    assert L.validate_layout([{"name": "town_hall", "x": 20, "y": 20}]) == []


def test_infer_th():
    assert L.infer_th(good()) == 3
    assert L.infer_th([{"name": "town_hall", "x": 1, "y": 1, "level": 7}]) == 7
    with pytest.raises(ValueError):
        L.infer_th([Placement("cannon", 5, 5, 1)])
    with pytest.raises(ValueError):
        L.infer_th(good() + [Placement("town_hall", 30, 30, 3)])


def test_basegen_layouts_only_break_caps_and_level_limits():
    """The random generator predates the real caps (two barracks and 60+
    walls at TH3, a level 3 mortar at TH3); nothing else about its bases
    is wrong, and nothing in them crashes the validator."""
    from clashrl.basegen import generate_base
    for th in (1, 2, 3, 4):
        for seed in range(3):
            problems = L.validate_layout(generate_base(th, np.random.default_rng(seed)))
            assert all(" x " in p or " level " in p for p in problems), problems


# -------------------------------------------------------------------- lint

def test_lint_finds_a_building_sealed_in_by_buildings():
    ring = [Placement("gold_mine", 19 + 3 * i, 19 + 3 * j, 1)
            for i in range(3) for j in range(3) if (i, j) != (1, 1)]
    layout = [Placement("town_hall", 5, 5, 3), Placement("builder_hut", 22, 22, 1)] + ring
    warnings = L.lint_layout(layout)
    assert has(warnings, "builder_hut at (22, 22)", "sealed")
    assert not has(warnings, "gold_mine", "sealed")
    # Behind walls is fine: troops break walls.
    walled = [Placement("town_hall", 5, 5, 3), Placement("builder_hut", 22, 22, 1)] + \
             [Placement("wall", x, y, 1) for x, y in L._Canvas.ring(22, 22, 2, 2)]
    assert not has(L.lint_layout(walled), "sealed")


def test_lint_finds_deployable_ground_inside_the_base():
    ring = [Placement("wall", x, y, 1) for x, y in L._Canvas.ring(15, 15, 8, 8)]
    warnings = L.lint_layout([Placement("town_hall", 2, 2, 3)] + ring)
    assert has(warnings, "deployable tiles are enclosed")
    assert has(warnings, "of the 50 walls")
    assert not has(L.lint_layout(good()), "enclosed")


# --------------------------------------------------------------------- CLI

def test_cli_check(tmp_path, capsys):
    assert L.main(["check", str(FIXTURES[0])]) == 0
    assert "ok" in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"name": "cannon", "x": 1, "y": 1, "level": 1},
                               {"name": "dragon_nest", "x": 9, "y": 9, "level": 1}]))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert L.main(["check", str(bad), str(broken), str(tmp_path / "missing.json")]) == 1
    out = capsys.readouterr().out
    assert "no town hall" in out and "dragon_nest" in out and "cannot read" in out


def test_cli_export_writes_the_fixture_set(tmp_path, capsys):
    assert L.main(["export", "--out", str(tmp_path), "--th", "2", "3"]) == 0
    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == sorted(f"th{th}_{s}.json" for th in (2, 3) for s in L.STYLES)
    for path in tmp_path.glob("*.json"):
        assert L.validate_layout(load_layout(path)) == []
    assert "th3_funnel.json" in (tmp_path / "README.md").read_text()
    again = tmp_path / "again"
    L.export(again, [2, 3])
    assert all((again / f).read_text() == (tmp_path / f).read_text() for f in files)


def test_each_base_draws_a_trap_style():
    """Traps are kept tight in the core or spread out, per base (exponent
    from TRAP_TIGHTNESS, drawn from the base's own seed)."""
    seen = set()
    for th, style in L.fixture_plan(range(3, 15)):
        info: dict = {}
        L.fixture_base(th, style, info)
        assert info["trap_tightness"] in L.TRAP_TIGHTNESS
        seen.add(info["trap_tightness"])
    assert seen == set(L.TRAP_TIGHTNESS)
    info = {}
    L.fixture_base(2, "turtle", info)
    assert info["trap_tightness"] is None                      # no traps at town hall 2

    def depth(layout):
        pts = np.array([(p.x, p.y) for p in layout if p.name not in ("wall",) and not L._is_trap(p.name)], float)
        mid, reach = pts.mean(0), np.hypot(*(pts - pts.mean(0)).T).max()
        traps = np.array([(p.x, p.y) for p in layout if L._is_trap(p.name)], float)
        return np.hypot(*(traps - mid).T).mean() / reach
    keep = L.TRAP_TIGHTNESS
    try:
        got = {}
        for k in (1, 8):
            L.TRAP_TIGHTNESS = (k,)
            got[k] = np.mean([depth(L.fixture_base(5, s)) for s in ("turtle", "funnel", "compartment")])
    finally:
        L.TRAP_TIGHTNESS = keep
    assert got[8] < got[1] - 0.1


@pytest.mark.parametrize("name,level,mode,ok", [
    ("spell_tower", 1, None, True),
    ("spell_tower", 1, "rage", True),
    ("spell_tower", 1, "poison", False),           # poison from level 2
    ("spell_tower", 2, "poison", True),
    ("spell_tower", 2, "invisibility", False),     # invisibility from level 3
    ("spell_tower", 3, "invisibility", True),
    ("spell_tower", 3, "bogus", False),
    ("x_bow", 4, "ground_and_air", True),
    ("x_bow", 4, "air", False),
    ("cannon", 1, "air", False),                   # no modes at all
    ("skeleton_trap", 1, "air", True),
    ("skeleton_trap", 1, "sea", False),
    ("bomb", 1, "air", False),
])
def test_validator_checks_modes_as_the_simulator_does(name, level, mode, ok):
    layout = [Placement("town_hall", 1, 1, 15), Placement(name, 20, 20, level, mode=mode)]
    problems = L.validate_layout(layout, th=15)
    assert (problems == []) == ok, problems
    as_dicts = [{"name": p.name, "x": p.x, "y": p.y, "level": p.level, **({"mode": p.mode} if p.mode else {})}
                for p in layout]
    assert (L.validate_layout(as_dicts, th=15) == []) == ok
    if ok:
        World(layout, {})
    else:
        assert any(f"{name} at (20, 20)" in p for p in problems)
        with pytest.raises(ValueError):
            World(layout, {})


@pytest.mark.parametrize("level,mode,ok", [
    (18, None, True), (18, "longshot", True), (18, "smasher", True), (18, "logger", True),
    (18, "bogus", False), (17, "smasher", False),   # no guardian before town hall 18
    (19, None, True), (19, "archer", True), (19, "wizard", True),   # DEF-39: its troops at 19
    (19, "smasher", False), (19, "pekka", False),
])
def test_validator_checks_the_town_hall_guardian(level, mode, ok):
    """DEF-36: a town hall's mode names its guardian at level 18; DEF-39: the
    troops it holds from 19 (the guardian is on the shrine then)."""
    layout = [Placement("town_hall", 1, 1, level, mode=mode)]
    problems = L.validate_layout(layout, th=level)
    assert (problems == []) == ok, problems
    if ok:
        w = World(layout, {})
        assert [d.stats.name for d in w.defenders] == ([mode or "longshot"] if level == 18 else [])
        if level == 19:
            assert {u.name for u in w._hall.garrison} == {mode or "barbarian"}
    else:
        with pytest.raises(ValueError):
            World(layout, {})


@pytest.mark.parametrize("mode,ok", [(None, True), ("logger", True), ("bogus", False)])
def test_validator_checks_the_guardian_shrine(mode, ok):
    layout = [Placement("town_hall", 1, 1, 19), Placement("guardian_shrine", 20, 20, 1, mode=mode)]
    assert (L.validate_layout(layout, th=19) == []) == ok
    if ok:
        assert [d.stats.name for d in World(layout, {}).defenders] == [mode or "longshot"]
    else:
        with pytest.raises(ValueError):
            World(layout, {})


def test_validator_refuses_a_revenge_tower_stage():
    layout = [Placement("town_hall", 1, 1, 18), Placement("revenge_tower", 20, 20, 1, mode="stage_3")]
    assert any("revenge_tower at (20, 20)" in p for p in L.validate_layout(layout, th=18))
    with pytest.raises(ValueError):
        World(layout, {})


def test_sample_traps_draws_the_traps_the_generators_would():
    # The generator's own rule, read from a finished layout: every trap the
    # town hall has, next to buildings, legal, the same draw for the same
    # generator state; and better at explaining the fixtures' real traps
    # than a draw that ignores where the base was built around.
    for th, style in ((5, "funnel"), (10, "turtle"), (14, "corner")):
        layout = load_layout(L.BASES_DIR / f"th{th}_{style}.json")
        real = [p for p in layout if L._is_trap(p.name)]
        drawn = L.sample_traps(layout, th, np.random.default_rng(1))
        traps = [p for p in drawn if L._is_trap(p.name)]
        assert sorted(p.name for p in traps) == sorted(p.name for p in real)
        assert L.validate_layout(drawn, th) == []
        assert drawn == L.sample_traps(layout, th, np.random.default_rng(1))
        assert [p for p in drawn if not L._is_trap(p.name)] == [p for p in layout if not L._is_trap(p.name)]
    # Without traps to place it gives the layout back without traps.
    th1 = load_layout(L.BASES_DIR / "th1_spread.json")
    assert all(not L._is_trap(p.name) for p in L.sample_traps(th1, 1, np.random.default_rng(0)))


def test_sample_hidden_draws_the_teslas_the_generators_would():
    # Every hidden tesla a generated base has, at its level, legal, on no
    # trap, the same draw for the same generator state, the rest of the
    # layout untouched; the walled-in empty 2x2 rooms the generators build
    # for teslas are filled first; and a generated base's real teslas are
    # far likelier under it than under a uniform draw over free spots.
    for th, style in ((8, "turtle"), (13, "corner"), (16, "funnel")):
        layout = load_layout(L.BASES_DIR / f"th{th}_{style}.json")
        hidden = lambda ps: [p for p in ps if p.name == "hidden_tesla"]
        real = hidden(layout)
        drawn = L.sample_hidden(layout, th, np.random.default_rng(1))
        assert len(hidden(drawn)) == len(real) and {p.level for p in hidden(drawn)} == {p.level for p in real}
        assert L.validate_layout(drawn, th) == []
        assert drawn == L.sample_hidden(layout, th, np.random.default_rng(1))
        assert [p for p in drawn if p.name != "hidden_tesla"] == [p for p in layout if p.name != "hidden_tesla"]
    # th13_corner walls three of its five teslas in: every draw finds them.
    layout = load_layout(L.BASES_DIR / "th13_corner.json")
    rooms = {(12, 19), (23, 35), (23, 38)}
    assert rooms <= {(p.x, p.y) for p in layout if p.name == "hidden_tesla"}
    for k in range(5):
        spots = {(p.x, p.y) for p in L.sample_hidden(layout, 13, np.random.default_rng(k))
                 if p.name == "hidden_tesla"}
        assert rooms <= spots
    # Nothing to place below the town hall that has teslas.
    th6 = load_layout(L.BASES_DIR / "th6_turtle.json")
    assert L.sample_hidden(th6, 6, np.random.default_rng(0)) == th6


def test_sample_hidden_explains_generated_teslas():
    # On bases the fixtures were not made from, the real teslas' spots get
    # far more weight than a uniform guess over the free 2x2 spots gives.
    rng = np.random.default_rng(3)
    gain = []
    for style in ("turtle", "farming", "spread"):
        layout = L.make_base(15, style, np.random.default_rng([15, 99, len(style)]))
        seen = [p for p in layout if p.name != "hidden_tesla"]
        first = next(p for p in layout if p.name == "hidden_tesla")
        hits = sum((p.x, p.y) == (first.x, first.y)
                   for _ in range(60) for p in L.sample_hidden(seen, 15, rng)
                   if p.name == "hidden_tesla")
        free = 0
        taken = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
        for p in seen:
            s = int(L._sim_stats(p.name).size)
            taken[p.x:p.x + s, p.y:p.y + s] = True
        free = int((L._box_sum(taken, 2, 2, 0) == 0).sum())
        gain.append((hits / 60) / (5 / free))
    assert min(gain) > 2.0, gain


def test_load_layout_reads_a_plain_list_and_a_label_file(tmp_path):
    pieces = [{"name": "cannon", "x": 3, "y": 4, "level": 2}]
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(pieces))
    label = tmp_path / "label.json"
    label.write_text(json.dumps({"image": "x.jpg", "corners": {}, "layout": pieces}))
    for path in (plain, label):
        (p,) = load_layout(path)
        assert (p.name, p.x, p.y, p.level) == ("cannon", 3, 4, 2)
