"""The picture's edges: the shading along its top and bottom, what a wide
screenshot cuts off the map, buildings it leaves only part of, and pieces a
match alone does not prove (bare ground that looks like a template, a gap in
a wall that nothing hides)."""

import json

import numpy as np
import torch

from clashrl.basegen import generate_base
from clashrl.vision import synth
from clashrl.vision.catalog import building_catalog
from clashrl.vision.exemplar import MIN_IN_VIEW, Candidate, ExemplarLibrary, MatchMaps
from clashrl.vision.geometry import IsoFrame, MapGeometry, tiles_in_view
from clashrl.vision.pipeline import ParseResult, parse_image
from clashrl.vision.shading import USUAL, edge_shading, fit_ramp, ramp, row_gain, unshaded
from clashrl.vision.rules import (HIDDEN_BEHIND, HIDDEN_FAINT, ON_GROUND, ON_GROUND_OVER, ON_GROUND_WALL, PART_MISSING, PART_SCORE, STANDS_OUT, TRAP_BEHIND,
                                  WALL_GROUND_LEVEL, WALL_GROUND_MOST,
                                  TownHallRules, decode_seen, decode_with_rules, judge_levels, not_seen)
from clashrl.world import MAP_SIZE, Placement

N = MAP_SIZE
THR = {1: 0.5, 2: 0.5, 3: 0.45, 4: 0.45}
# a 1280 x 720 picture of a map whose diamond is taller than it: the top and bottom corners are cut off
CUT = np.array([[640.0, -60.0], [1240.0, 390.0], [640.0, 840.0], [40.0, 390.0]])    # top, right, bottom, left


def _maps(walls=(), others=(), halls=()):
    """Match maps built by hand: (x, y, level, score) per wall piece and town
    hall, (name, size, x, y, level, score) for anything else."""
    maps = MatchMaps()
    entries = [("wall", 1, *w) for w in walls] + [("town_hall", 4, *h) for h in halls] + list(others)
    for size in sorted({e[1] for e in entries}):
        groups = sorted({(e[0], e[4]) for e in entries if e[1] == size})
        score = np.full((N, N, len(groups)), -1.0, dtype=np.float32)
        for name, sz, x, y, level, value in entries:
            if sz == size:
                score[x, y, groups.index((name, level))] = value
        maps.groups[size], maps.scores[size] = groups, score
    return maps


class _Library:
    """Stands in for a library where only the evidence matters: `shares`
    gives (on ground, behind) per (name, x, y); anything else is plainly there."""

    def __init__(self, shares):
        self.shares, self.grounds = shares, 0
        self.sizes = {"wall": 1, "bomb": 1, "cannon": 3, "archer_tower": 3, "town_hall": 4}

    def bare_ground(self, maps, layout, catalog=None):
        self.grounds += 1
        return torch.zeros(1, 1, 1)

    def evidence(self, maps, layout, catalog=None, sprites=None, known=None):
        return {i: self.shares.get((p.name, p.x, p.y), (0.1, 0.0)) for i, p in enumerate(layout)}


def _scene(extra=()):
    """A small village (as `generate_base` builds a Town Hall 3) with `extra`
    pieces, the camera it is seen by, and a library that knows that picture."""
    catalog = building_catalog()
    layout = generate_base(3, np.random.default_rng(4)) + list(extra)
    size, corners = synth.random_camera(np.random.default_rng(1), (1280, 720))
    library = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))          # small and fast
    picture = synth.render(layout, corners, size, np.random.default_rng(7), catalog, game_ground=True)
    library.add(picture, corners, layout, catalog, source="seen.png")
    return catalog, layout, size, corners, library, picture


def _shaded(picture, top=USUAL, bottom=USUAL):
    """The picture with its top and bottom edges darkened the way the game darkens a layout screenshot."""
    from PIL import Image
    pixels = np.asarray(picture, dtype=np.float32)
    y = (np.arange(pixels.shape[0]) + 0.5) / pixels.shape[0]
    gain = ramp(y, *top) * ramp(1.0 - y, *bottom)
    return Image.fromarray((pixels * gain[:, None, None]).round().astype(np.uint8))


def _lawn_to_the_edges(seed=5, extra=()):
    """A synthetic village (with `extra` pieces) seen so close that its lawn runs past the picture's top and bottom edges."""
    catalog = building_catalog()
    layout = generate_base(4, np.random.default_rng(seed)) + list(extra)
    size = (1280, 720)
    corners = np.array([[640.0, -150.0], [1500.0, 360.0], [640.0, 870.0], [-220.0, 360.0]])
    return catalog, layout, size, corners, synth.render(layout, corners, size, np.random.default_rng(7), catalog, game_ground=True)


# ------------------------------------- the shading along the top and bottom

def test_the_shading_of_the_top_and_bottom_edges_is_read_from_the_lawn_and_taken_out():
    _, _, _, _, picture = _lawn_to_the_edges()
    assert edge_shading(picture) == ((0.0, 0.0), (0.0, 0.0)) and row_gain(picture) is None      # as rendered: none
    plain = np.asarray(picture, dtype=np.float32) / 255.0
    assert torch.equal(unshaded(picture), torch.from_numpy(plain).permute(2, 0, 1))
    dark = _shaded(picture)
    assert edge_shading(dark) == (USUAL, USUAL)
    gain = row_gain(dark)
    assert gain.shape == (720,) and abs(gain[0] - (1 - USUAL[0])) < 0.01 and gain[360] == 1.0
    assert abs(gain[-1] - gain[0]) < 1e-9 and (np.diff(gain[:200]) >= 0).all() and (gain[int(720 * USUAL[1]) + 1:360] == 1.0).all()
    before = np.abs(np.asarray(dark, dtype=np.float32) / 255.0 - plain).mean(axis=(1, 2))
    after = np.abs(unshaded(dark).permute(1, 2, 0).numpy() - plain).mean(axis=(1, 2))
    assert before[:40].mean() > 0.05 and after[:40].mean() < 0.005 and after[-40:].mean() < 0.005
    assert after[300:420].max() < 1e-6                                   # the middle is not touched
    assert unshaded(dark) is unshaded(dark)                              # kept for the picture last asked for
    # a shading unlike the usual one is the picture's own; one edge alone is found alone
    own = edge_shading(_shaded(picture, (0.45, 0.25), (0.45, 0.25)))
    assert all(abs(depth - 0.45) <= 0.03 and abs(reach - 0.25) <= 0.03 for depth, reach in own)
    assert edge_shading(_shaded(picture, USUAL, (0.0, 1.0))) == (USUAL, (0.0, 0.0))


def test_an_edge_without_lawn_is_shaded_like_the_other_and_a_picture_without_any_is_left_alone():
    distance = (np.arange(24) + 0.5) / 48
    seen = np.full(24, 1000.0)
    assert fit_ramp(distance, ramp(distance, *USUAL), seen) == USUAL
    assert fit_ramp(distance, np.ones(24), seen) == (0.0, 0.0)
    far = np.where(distance < 0.2, 0.0, seen)                            # no lawn within reach of the edge
    assert fit_ramp(distance, ramp(distance, *USUAL), far) is None
    nan = np.where(distance < 0.2, np.nan, 1.0)
    assert fit_ramp(distance, nan, seen) is None
    # the lawn reaches the top edge only: the bottom is taken to be shaded like the top
    from PIL import Image
    _, _, _, _, close = _lawn_to_the_edges()
    pixels = np.asarray(_shaded(close)).copy()
    pixels[int(720 * 0.7):] = (40, 60, 120)                             # water along the bottom
    assert edge_shading(Image.fromarray(pixels)) == (USUAL, USUAL)
    # ... and a picture whose lawn stops short of both edges (scenery all around the map) is left as it is
    pixels[:int(720 * 0.3)] = (40, 60, 120)
    assert edge_shading(Image.fromarray(pixels)) == ((0.0, 0.0), (0.0, 0.0)) and row_gain(Image.fromarray(pixels)) is None
    assert edge_shading(np.zeros((20, 30, 3), dtype=np.uint8)) == ((0.0, 0.0), (0.0, 0.0))     # too small to judge


def test_a_floor_lighter_under_the_base_than_around_it_still_tells_the_shading():
    """th19_defence_23 and _21: a wooden floor, yellow-orange in the middle of the picture and a plainer orange around
    it. The colour of the middle shows near neither edge, so the picture was left dark along both."""
    from PIL import Image
    pixels = np.empty((720, 1280, 3), dtype=np.uint8)
    pixels[:] = (251, 131, 67)                                          # the floor around the base ...
    y, x = np.mgrid[0:720, 0:1280]
    pixels[np.abs(x - 640) / 560 + np.abs(y - 360) / 230 < 1] = (254, 172, 83)      # ... and under it
    floor = Image.fromarray(pixels)
    assert edge_shading(floor) == ((0.0, 0.0), (0.0, 0.0))
    assert edge_shading(_shaded(floor)) == (USUAL, USUAL)
    # that floor says whether the usual shading is there, never a shading of its own
    assert edge_shading(_shaded(floor, (0.2, 0.12), (0.2, 0.12))) == (USUAL, USUAL)
    distance = (np.arange(24) + 0.5) / 48
    odd = ramp(distance, 0.45, 0.25)
    assert fit_ramp(distance, odd, np.full(24, 1000.0)) != USUAL == fit_ramp(distance, odd, np.full(24, 1000.0), own=False)


def test_a_building_in_the_shaded_band_matches_as_well_as_one_in_the_middle():
    near_top, near_bottom = Placement("gold_mine", 4, 8, 6), Placement("gold_mine", 36, 34, 6)
    catalog, layout, size, corners, picture = _lawn_to_the_edges(extra=[near_top, near_bottom])
    occ = np.zeros((N, N), dtype=int)
    for p in layout:
        occ[p.x:p.x + catalog.size(p.name), p.y:p.y + catalog.size(p.name)] += 1
    assert occ.max() == 1
    library = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    library.add(picture, corners, layout, catalog, source="seen.png")
    dark = _shaded(picture)
    geometry = MapGeometry(corners)
    big = [p for p in layout if catalog.size(p.name) >= 2 and p.name != "town_hall"]
    y = geometry.tile_to_pixel(np.array([[p.x + catalog.size(p.name) / 2, p.y + catalog.size(p.name) / 2] for p in big]))[:, 1] / 720
    band = [p for p, at in zip(big, y) if at < 0.08 or at > 0.92]
    assert near_top in band and near_bottom in band

    def scores(maps):
        out = []
        for p in band:
            size_ = catalog.size(p.name)
            out.append(float(maps.scores[size_][p.x, p.y, maps.groups[size_].index((p.name, p.level))]))
        return np.array(out)

    clean, fixed = scores(library.match_groups(picture, corners)), scores(library.match_groups(dark, corners))
    assert clean.min() > 0.8 and np.abs(fixed - clean).max() < 0.05
    import clashrl.vision.exemplar as exemplar
    from clashrl.vision.geometry import to_tensor
    original = exemplar.unshaded
    exemplar.unshaded = to_tensor                                        # the picture as it is: what the shading costs
    try:
        raw = scores(library.match_groups(dark, corners))
    finally:
        exemplar.unshaded = original
    assert (clean - raw).max() > 0.15


# ------------------------------------------------- what the picture cuts off

def test_tiles_outside_the_picture_are_counted_per_tile():
    share = tiles_in_view(CUT, 1280, 720)
    assert share.shape == (N, N) and share[20, 20] == 1.0
    assert share[0, 0] == 0.0 and share[N - 1, N - 1] == 0.0            # the map's top and bottom corners
    assert share[N - 1, 0] == 1.0 and share[0, N - 1] == 1.0            # its right and left corners are in the picture
    # the picture's top edge runs along x + y = const: 60 px above it, 900 px for 88 half tiles
    assert all((share[x, y] == 0.0) for x in range(N) for y in range(N) if x + y + 2 <= 5)
    assert all((share[x, y] == 1.0) for x in range(N) for y in range(N) if 6 <= x + y and x + y + 2 <= 76)
    assert 0.0 < share[3, 2] < 1.0                                       # the edge runs through this tile
    whole = tiles_in_view(np.array([[640.0, 40.0], [1200.0, 380.0], [640.0, 720.0], [80.0, 380.0]]), 1280, 720)
    assert (whole[:N - 1, :N - 1] == 1.0).all()


def test_a_parse_says_which_tiles_the_picture_does_not_show():
    result = ParseResult([Placement("town_hall", 20, 20, 4)], [0.9], CUT, None, th=4,
                         in_view=tiles_in_view(CUT, 1280, 720))
    out = set(result.out_of_view)
    assert (0, 0) in out and (N - 1, N - 1) in out and (20, 20) not in out and (N - 1, 0) not in out
    assert all(x + y <= 5 or x + y >= 76 for x, y in out)
    assert not set(result.partly_in_view) & out and all(0 < result.in_view[x, y] < 1 for x, y in result.partly_in_view)
    warning = next(w for w in result.warnings() if "outside the picture" in w)
    assert f"{len(out)} of the map's {N * N} tiles" in warning and "top corner (0, 0)" in warning
    assert "bottom corner (43, 43)" in warning
    report = json.loads(json.dumps(result.report()))
    assert sorted(map(tuple, report["out_of_view"]["tiles"])) == sorted(out)
    assert sorted(map(tuple, report["out_of_view"]["partly"])) == sorted(result.partly_in_view)
    # a picture that shows the whole map says nothing; a result without a picture's size knows nothing
    whole = np.array([[640.0, 40.0], [1200.0, 380.0], [640.0, 700.0], [80.0, 380.0]])
    shown = ParseResult([Placement("town_hall", 20, 20, 4)], [0.9], whole, None, th=4, in_view=tiles_in_view(whole, 1280, 720))
    assert shown.out_of_view == [] and not any("outside the picture" in w for w in shown.warnings())
    bare = ParseResult([Placement("town_hall", 20, 20, 4)], [0.9], CUT, None, th=4)
    assert bare.out_of_view == [] and bare.report()["out_of_view"] == {"tiles": [], "partly": []}


def test_parse_image_fills_in_the_tiles_out_of_view():
    catalog, layout, size, corners, library, _ = _scene()
    tile_h = (corners[2, 1] - corners[0, 1]) / N
    moved = corners - np.array([0.0, corners[0, 1] + 2.0 * tile_h])       # the map's top corner two tiles above the picture
    picture = synth.render(layout, moved, size, np.random.default_rng(7), catalog, game_ground=True)
    result = parse_image(picture, library, moved, th=3)
    assert (0, 0) in result.out_of_view and (1, 1) in result.out_of_view and (10, 10) not in result.out_of_view
    assert any("outside the picture" in w for w in result.warnings())


# ---------------------------------- buildings the edge leaves only part of

def test_a_building_with_a_third_in_view_is_found_by_what_shows_and_a_sliver_proves_nothing():
    mine = Placement("gold_mine", 1, 1, 6)
    catalog, layout, size, corners, library, _ = _scene([mine])
    tile_h = (corners[2, 1] - corners[0, 1]) / N
    moved = corners - np.array([0.0, corners[0, 1] + 2.0 * tile_h])       # the picture's top edge cuts the mine
    picture = synth.render(layout, moved, size, np.random.default_rng(7), catalog, game_ground=True)
    maps = library.match_groups(picture, moved)
    g = maps.groups[3].index(("gold_mine", 6))
    assert maps.part[3][1, 1, g] < MIN_IN_VIEW and maps.scores[3][1, 1, g] > 0.9      # a third of it, matching well
    assert (maps.part[3][20:30, 20:30] == 1.0).all()                                  # nothing is cut in the middle
    little = [c for c in maps.candidates(0.4) if c.part < MIN_IN_VIEW]
    assert [(c.name, c.x, c.y) for c in little if c.score >= PART_SCORE] == [("gold_mine", 1, 1)]
    assert len(little) > 1                                    # look-alikes on what little shows, all below PART_SCORE
    result = parse_image(picture, library, moved, th=3)
    assert mine in result.layout
    corner = [p for p in result.layout if p.x + p.y < 8]
    assert corner == [mine]


def test_a_match_on_little_of_a_building_must_be_very_good():
    rules = TownHallRules.for_level(9)
    base = [Candidate(0.9, "town_hall", 9, 20, 20, 4)]
    cut = [Candidate(0.9, "gold_mine", 12, 2, 4, 3, part=0.4),           # a third in view, and what shows fits
           Candidate(PART_MISSING - 0.01, "gold_mine", 12, 8, 2, 3, part=0.4),   # ... fits like many things would
           Candidate(0.7, "gold_mine", 12, 2, 12, 3, part=0.8),          # most of it in view: an ordinary match
           Candidate(0.7, "gold_mine", 12, 12, 2, 3)]
    assert 0.7 < PART_SCORE <= 0.9
    dec = decode_with_rules(base + cut, rules, THR)
    assert sorted((p.x, p.y) for p in dec.layout if p.name == "gold_mine") == [(2, 4), (2, 12), (12, 2)]
    # a mine the base is short of is believed a little below that; one it has no need of is not
    short = Candidate(0.7, "gold_mine", 12, 8, 2, 3, part=0.4)
    near = [*base, Candidate(0.8, "cannon", 7, 8, 5, 3)]
    mines = lambda *more: [(p.x, p.y) for p in decode_with_rules(near + list(more), rules, THR).layout if p.name == "gold_mine"]
    assert PART_MISSING < 0.7 < PART_SCORE and mines(short) == [(8, 2)]
    full = [Candidate(0.6, "gold_mine", 12, 30, 5 * i, 3) for i in range(rules.cap("gold_mine"))]
    assert (8, 2) not in mines(short, *full)


def test_a_squad_barracks_is_not_looked_for_as_if_every_base_had_one():
    # few layouts show one: a faint look-alike is not taken for it, a real one is, and none is no shortfall
    rules = TownHallRules.for_level(12)
    assert rules.cap("squad_barracks") == 1 and rules.expected("squad_barracks") == 0
    base = [Candidate(0.9, "town_hall", 12, 20, 20, 4)]
    faint = decode_with_rules(base + [Candidate(0.43, "squad_barracks", 5, 23, 17, 3)], rules, THR)
    assert not faint.count("squad_barracks") and "squad_barracks" not in faint.shortfalls
    seen = decode_with_rules(base + [Candidate(0.7, "squad_barracks", 5, 23, 17, 3)], rules, THR)
    assert seen.count("squad_barracks") == 1
    # a laboratory, which every base has, is still taken on a weak match and missed when there is none
    weak = decode_with_rules(base + [Candidate(0.43, "laboratory", 10, 23, 17, 3)], rules, THR)
    assert weak.count("laboratory") == 1 and faint.shortfalls["laboratory"] == (0, 1)


# ------------------------------------------------- levels that are not read

def test_a_level_that_cannot_be_read_is_the_highest_the_librarys_pictures_of_that_town_hall_show():
    catalog = building_catalog()
    # a Town Hall 4 picture whose mortar is level 1 (the town hall allows 2), and a Town Hall 3 picture
    seen = [Placement("town_hall", 20, 20, 4), Placement("mortar", 10, 10, 1), Placement("cannon", 30, 10, 5),
            Placement("cannon", 30, 20, 4)]
    lower = [Placement("town_hall", 20, 20, 3), Placement("mortar", 10, 10, 1), Placement("cannon", 30, 10, 2)]
    size, corners = synth.random_camera(np.random.default_rng(1), (1280, 720))
    library = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    for name, layout in (("th4.png", seen), ("th3.png", lower)):
        library.add(synth.render(layout, corners, size, np.random.default_rng(7), catalog), corners, layout, catalog, source=name)
    assert library.levels_shown(4) == {"town_hall": {4}, "mortar": {1}, "cannon": {4, 5}}
    assert library.levels_shown(3)["cannon"] == {2} and library.levels_shown(9) == {} and library.levels_shown(None) == {}
    assert library.without("th4.png").levels_shown(4) == {}

    maps = _maps(halls=[(20, 20, 4, 0.9)],
                 others=[("mortar", 3, 28, 12, 1, 0.71), ("mortar", 3, 28, 12, 2, 0.70),     # levels look alike
                         ("cannon", 3, 10, 12, 5, 0.80), ("cannon", 3, 10, 12, 4, 0.50),     # clearly level 5
                         ("laboratory", 4, 30, 30, 1, 0.8)])                                 # in no picture of the library
    rules = TownHallRules.for_level(4)
    sizes = {"wall": 1, "cannon": 3, "mortar": 3, "laboratory": 4, "town_hall": 4}

    def levels(lib):
        dec = decode_with_rules(maps.candidates(0.3, rules.allows), rules, THR)
        judge_levels(dec, maps, sizes, library=lib)
        return {p.name: p.level for p in dec.layout}, dec

    by, dec = levels(library)
    assert by["mortar"] == 1 and "look alike" in dec.level_flags[("mortar", 28, 12)]       # not the maximum, 2
    assert by["cannon"] == 5 and ("cannon", 10, 12) not in dec.level_flags                 # a clear reading stands
    assert by["laboratory"] == rules.max_level("laboratory") == 2                          # nothing shown: the maximum
    assert any("highest level the labelled pictures of this town hall show" in note for note in dec.notes)
    assert levels(None)[0]["mortar"] == 2                                                  # without a library, as before
    assert levels(library.without("th4.png"))[0]["mortar"] == 2                            # no picture of this town hall


# ------------------------------------- matches that the picture does not bear out

def test_the_synthetic_picture_tells_ground_and_what_stands_behind_a_building():
    catalog, layout, size, corners, library, picture = _scene()
    maps = library.match_groups(picture, corners)
    assert maps.inside is not None and library.bare_ground(maps, layout).shape[1:] == maps.frame_img.shape[1:]
    occ = np.zeros((N, N), dtype=bool)
    for p in layout:
        s = catalog.size(p.name)
        occ[p.x:p.x + s, p.y:p.y + s] = True
    wall = next(p for p in layout if p.name == "wall")
    mine = next(p for p in layout if p.name == "gold_mine")
    x, y = next((x, y) for x in range(5, 30) for y in range(5, 30) if not occ[x - 1:x + 9, y - 1:y + 4].any())
    on_grass = [Placement("wall", x, y, wall.level), Placement("gold_mine", x + 4, y, mine.level)]
    big = [p for p in layout if catalog.size(p.name) >= 3]
    hidden = [Placement("wall", p.x - 1, p.y - 1, wall.level) for p in big if not occ[p.x - 1, p.y - 1]]
    assert len(hidden) >= 5
    pieces = layout + on_grass + hidden
    shares = library.evidence(maps, pieces)
    real = [shares[i] for i in range(len(layout)) if layout[i].name != "bomb"]
    assert max(ground for ground, _ in real) < 0.3 and max(behind for _, behind in real) < HIDDEN_BEHIND
    for i in range(len(layout), len(layout) + 2):                        # a template "seen" on the lawn
        assert shares[i][0] > ON_GROUND > ON_GROUND_WALL and shares[i][1] == 0.0
    behind = [shares[i][1] for i in range(len(layout) + 2, len(pieces))]  # tiles just behind a building's sprite
    assert min(behind) > HIDDEN_BEHIND and float(np.median(behind)) > 0.8 > TRAP_BEHIND
    # pieces judged once are not matched again, and the answer is the same
    known = {}
    first = library.evidence(maps, pieces, known=known)
    assert len(known) == len(pieces) and library.evidence(maps, pieces, known=known) == first == shares
    assert library.evidence(MatchMaps(), pieces) == {}                   # no picture: nothing to judge by


def test_a_match_that_is_bare_ground_is_left_out_and_the_next_best_reading_gets_its_place():
    rules = TownHallRules.for_level(4)                                   # two cannons
    walls = [(x, 26, 4, 0.8) for x in range(13, 25)]
    maps = _maps(walls + [(5, 26, 4, 0.75)], halls=[(30, 30, 4, 0.9)],
                 others=[("cannon", 3, 10, 20, 5, 0.80), ("cannon", 3, 2, 30, 5, 0.60), ("cannon", 3, 20, 20, 5, 0.55),
                         ("bomb", 1, 18, 25, 2, 0.70)])
    plain = decode_seen(_Library({}), maps, rules, THR, 0.405)
    assert sorted((p.x, p.y) for p in plain.layout if p.name == "cannon") == [(2, 30), (10, 20)]
    assert Placement("wall", 5, 26, 4) in plain.layout and Placement("bomb", 18, 25, 2) in plain.layout
    assert not any("left out" in n for n in plain.notes)
    library = _Library({("cannon", 2, 30): (0.95, 0.0),                  # a sandy template on dry grass
                        ("cannon", 10, 20): (0.85, 0.0),                 # much ground in its match, like many real ones
                        ("wall", 5, 26): (0.7, 0.0),                     # a wall template on a dark patch
                        ("wall", 14, 26): (0.5, 0.0),
                        ("bomb", 18, 25): (0.1, 0.7)})                   # "seen" on the building in front of it
    dec = decode_seen(library, maps, rules, THR, 0.405)
    assert sorted((p.x, p.y) for p in dec.layout if p.name == "cannon") == [(10, 20), (20, 20)]
    assert Placement("wall", 5, 26, 4) not in dec.layout and Placement("wall", 14, 26, 4) in dec.layout
    assert not any(p.name == "bomb" for p in dec.layout)
    assert any(n.startswith("cannon at (2, 30): matched, but left out: 95% of its match is bare ground") for n in dec.notes)
    assert any(n.startswith("bomb at (18, 25): matched, but left out: 70%") for n in dec.notes)
    assert any(n.startswith("1 wall pieces left out") and n.endswith("5,26") for n in dec.notes)
    assert library.grounds == 1                       # the ground is judged once: what is left out does not become ground
    assert set(not_seen(plain, library, maps)) == {("cannon", 2, 30), ("wall", 5, 26), ("bomb", 18, 25)}


def test_where_the_ground_has_the_walls_colour_no_wall_is_left_out_for_lying_on_it():
    """th18_war_213: dark walls on the dark earth of a war base. The check took 118 wall pieces for bare ground, 85
    of them labelled walls in plain view, and let 80 pieces pass that the label does not have."""
    rules = TownHallRules.for_level(4)
    maps = _maps([(x, 26, 4, 0.8) for x in range(10, 30)], halls=[(30, 30, 4, 0.9)], others=[("cannon", 3, 10, 20, 5, 0.80)])
    on_ground = lambda xs: _Library({("wall", x, 26): (0.9, 0.0) for x in xs})
    dec = decode_seen(on_ground(range(10, 14)), maps, rules, THR, 0.405)            # four of twenty: a fifth
    assert sum(p.name == "wall" for p in dec.layout) == 16 and len(dec.left_out) == 4
    dec = decode_seen(on_ground(range(10, 15)), maps, rules, THR, 0.405)            # five: more than a fifth
    assert sum(p.name == "wall" for p in dec.layout) == 20 and dec.left_out == {}
    assert any(n.startswith("walls: 5 of the 20 wall pieces seen match what this picture's ground looks like") for n in dec.notes)
    assert WALL_GROUND_MOST == 0.2


def test_a_trap_that_stands_out_from_the_free_tiles_is_not_taken_for_ground():
    """th18_defence_103: seven spring traps, wooden boards on a cream chequered ground, were "bare ground" to the
    ground's colours and matched at 0.70-0.96 where 99% of the free tiles gave 0.50 or less; in th18_war_214 sixteen
    "spring traps" of 0.78-0.81 lay on bare sand that the free tiles matched just as well."""
    rules = TownHallRules.for_level(4)                                   # two bombs
    pair, cannon = [("bomb", 1, 20, 20, 2, 0.85), ("bomb", 1, 25, 20, 2, 0.82)], [("cannon", 3, 30, 10, 5, 0.80)]
    library = _Library({("bomb", 20, 20): (0.95, 0.0), ("bomb", 25, 20): (0.95, 0.0)})
    for ground, there in ((0.30, True), (0.78, False)):                  # what the picture's free tiles give a bomb
        free = [("bomb", 1, x, y, 2, ground) for x in range(12) for y in range(12)]
        dec = decode_seen(library, _maps(halls=[(30, 30, 4, 0.9)], others=free + pair + cannon), rules, THR, 0.405)
        assert ({(20, 20), (25, 20)} <= {(p.x, p.y) for p in dec.layout if p.name == "bomb"}) == there
        assert any("bomb at (20, 20): matched, but left out: 95% of its match is bare ground" in n for n in dec.notes) != there
    assert 0.82 >= 0.30 + STANDS_OUT and 0.85 < 0.78 + STANDS_OUT
    # too few free tiles to say what the ground gives: bare ground is bare ground
    dec = decode_seen(library, _maps(halls=[(30, 30, 4, 0.9)], others=pair + cannon), rules, THR, 0.405)
    assert not any(p.name == "bomb" for p in dec.layout)


def test_walls_that_have_a_colour_of_the_ground_are_not_all_taken_for_ground():
    rules = TownHallRules.for_level(4)
    walls = [(x, 26, 4, 0.8) for x in range(13, 25)] + [(5, 26, 4, 0.75)]
    maps = _maps(walls, halls=[(30, 30, 4, 0.9)], others=[("cannon", 3, 10, 20, 5, 0.80), ("cannon", 3, 2, 30, 5, 0.60)])
    plain = decode_with_rules(maps.candidates(0.405, rules.allows), rules, THR)
    assert sum(p.name == "wall" for p in plain.layout) == 13
    # green walls on a lawn: a third of each piece lies "on ground"; two thirds says nothing, all of it does
    dark = {("wall", x, 26): (0.4, 0.0) for x in range(13, 25)}
    library = _Library({**dark, ("wall", 14, 26): (0.65, 0.0), ("wall", 5, 26): (0.8, 0.0)})
    assert ON_GROUND_WALL <= 0.65 < 0.4 + ON_GROUND_OVER <= 0.8
    assert set(not_seen(plain, library, maps)) == {("wall", 5, 26)}
    # ... where the picture's walls stand clear of its ground, two thirds on ground is ground
    library = _Library({("wall", 14, 26): (0.65, 0.0), ("wall", 5, 26): (0.8, 0.0)})
    assert set(not_seen(plain, library, maps)) == {("wall", 5, 26), ("wall", 14, 26)}


def test_the_walls_of_one_level_may_have_the_grounds_colour_and_the_others_not():
    rules = TownHallRules.for_level(4)
    olive = [(x, 26, 4, 0.8) for x in range(13, 13 + WALL_GROUND_LEVEL)]
    purple = [(x, 20, 3, 0.8) for x in range(13, 28)]
    maps = _maps(olive + purple, halls=[(30, 30, 4, 0.9)], others=[("cannon", 3, 14, 22, 5, 0.80)])
    dec = decode_with_rules(maps.candidates(0.405, rules.allows), rules, THR)
    assert sum(p.name == "wall" for p in dec.layout) == len(olive) + len(purple)
    # half of every piece of level 4 has the ground's colour: 0.7 of one says nothing there, but does among the level 3
    half = {("wall", x, 26): (0.5, 0.0) for x, *_ in olive}
    library = _Library({**half, ("wall", 14, 26): (0.7, 0.0), ("wall", 14, 20): (0.7, 0.0)})
    assert set(not_seen(dec, library, maps)) == {("wall", 14, 20)}


def test_a_wall_is_assumed_in_a_gap_only_where_a_sprite_hides_it_or_a_wall_shows_faintly():
    rules = TownHallRules.for_level(4)
    gaps = (15, 20)
    walls = [(x, 10, 4, 0.8) for x in range(13, 26) if x not in gaps]
    others = [("archer_tower", 3, 16, 11, 4, 0.8), ("archer_tower", 3, 21, 11, 4, 0.8)]     # each in front of a gap

    def assumed(shares, faint=()):
        maps = _maps(walls + list(faint), halls=[(30, 30, 4, 0.9)], others=others)
        dec = decode_seen(_Library(shares), maps, rules, THR, 0.405)
        assert {(p.x, p.y) for p in dec.assumed} <= {(p.x, p.y) for p in dec.layout if p.name == "wall"}
        return sorted((p.x, p.y) for p in dec.assumed), dec

    hidden, open_ = (0.1, HIDDEN_BEHIND + 0.1), (0.1, HIDDEN_BEHIND - 0.1)
    assert assumed({("wall", 15, 10): hidden, ("wall", 20, 10): hidden})[0] == [(15, 10), (20, 10)]
    got, dec = assumed({("wall", 15, 10): hidden, ("wall", 20, 10): open_})
    assert got == [(15, 10)]                                             # the tower's sprite does not reach the other gap
    assert Placement("wall", 20, 10, 4) not in dec.layout
    assert any("1 wall pieces left out" in n and "20,10" in n for n in dec.notes)
    # ... unless something like a wall shows there, too faint to be placed on its own
    faint = [(20, 10, 4, HIDDEN_FAINT + 0.02)]
    assert HIDDEN_FAINT + 0.02 < 0.405
    assert assumed({("wall", 15, 10): hidden, ("wall", 20, 10): open_}, faint)[0] == [(15, 10), (20, 10)]
    assert assumed({("wall", 15, 10): hidden, ("wall", 20, 10): open_}, [(20, 10, 4, HIDDEN_FAINT - 0.05)])[0] == [(15, 10)]
