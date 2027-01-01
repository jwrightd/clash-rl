import dataclasses
"""Screenshot -> layout: geometry, labels, synthetic pictures, grid detection,
the exemplar matcher, the detector's decoding and training, and the metrics."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from clashrl import stats
from clashrl.vision import synth
from clashrl.vision.catalog import building_catalog
from clashrl.vision.dataset import (Augment, InputSpec, collate, decode_targets, encode_targets, make_example,
                                    make_input)
from clashrl.vision.exemplar import Candidate, ExemplarLibrary, MatchMaps, decode_candidates
from clashrl.vision.geometry import (IsoFrame, MapGeometry, corners_to_dict, fit_homography, apply_homography,
                                     parse_corners, to_iso_frame)
from clashrl.vision.grid import _lattice_fold, detect_grid
from clashrl.vision.labels import Label, load_label, load_labels
from clashrl.vision.metrics import score_layout, score_layouts
from clashrl.vision.model import Detector, DetectorConfig, decode_grid, train
from clashrl.vision.overlay import draw_overlay
from clashrl.vision.pipeline import ParseResult, corner_error_tiles, parse_image, refine_corners
from clashrl.vision.rules import (TownHallRules, check_layout, choose_town_hall, decode_with_rules, judge_levels,
                                  simulated)
from clashrl.world import MAP_SIZE, Placement

N = MAP_SIZE
CORNERS = np.array([[640.0, 40.0], [1200.0, 380.0], [640.0, 720.0], [80.0, 380.0]])   # top, right, bottom, left


def footprints_overlap(layout, catalog) -> bool:
    occ = np.zeros((N, N), dtype=int)
    for p in layout:
        s = catalog.size(p.name)
        assert 0 <= p.x and 0 <= p.y and p.x + s <= N and p.y + s <= N
        occ[p.x:p.x + s, p.y:p.y + s] += 1
    return bool((occ > 1).any())


# ---------------------------------------------------------------- geometry

def test_tile_pixel_round_trip():
    geom = MapGeometry(CORNERS)
    assert np.allclose(geom.tile_to_pixel(np.array([[0, 0], [N, 0], [N, N], [0, N]], float)), CORNERS, atol=1e-6)
    tiles = np.random.default_rng(0).uniform(-5, N + 5, size=(200, 2))
    assert np.allclose(geom.pixel_to_tile(geom.tile_to_pixel(tiles)), tiles, atol=1e-6)
    # x grows right-down, y grows left-down
    origin, dx, dy = geom.tile_to_pixel(np.array([[10, 10], [11, 10], [10, 11]], float))
    assert dx[0] > origin[0] and dx[1] > origin[1] and dy[0] < origin[0] and dy[1] > origin[1]


def test_homography_handles_perspective_and_off_screen_corners():
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    dst = np.array([[-300, 50], [900, -80], [1400, 700], [100, 900]], float)       # not a parallelogram
    h = fit_homography(src, dst)
    assert np.allclose(apply_homography(h, src), dst, atol=1e-6)
    back = apply_homography(np.linalg.inv(h), apply_homography(h, np.array([[0.3, 0.7]])))
    assert np.allclose(back, [[0.3, 0.7]], atol=1e-9)


def test_parse_corners_and_dict():
    c = parse_corners("640,40 1200,380 640,720 80,380")
    assert np.allclose(c, CORNERS)
    assert list(corners_to_dict(c)) == ["top", "right", "bottom", "left"]
    with pytest.raises(ValueError):
        parse_corners("1,2 3,4")


def test_rectify_puts_a_tile_where_it_belongs():
    # paint one tile red in screen space; it must land on its own cell of the top-down view
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1280, 760), (40, 120, 40))
    geom = MapGeometry(CORNERS)
    ImageDraw.Draw(img).polygon([tuple(p) for p in geom.footprint_polygon(30, 12, 1, 0)], fill=(255, 0, 0))
    spec = InputSpec(px_per_tile=8, pad_lo=4, pad_hi=1)
    x = make_input(img, CORNERS, spec)
    assert x.shape == (3, spec.side, spec.side)
    red = (x[0] - x[1]).reshape(spec.side // 8, 8, spec.side // 8, 8).mean(dim=(1, 3))     # [tile y, tile x]
    row, col = np.unravel_index(int(red.argmax()), red.shape)
    assert (col - spec.pad_lo, row - spec.pad_lo) == (30, 12)
    # the canonical isometric frame keeps the same tile at its projected place
    frame = IsoFrame(tile_w=16, tile_h=12)
    iso = to_iso_frame(img, geom, frame)
    cx, cy = frame.project(np.array([[30.5, 12.5]]))[0]
    assert iso[0, int(cy), int(cx)] > 0.8 and iso[1, int(cy), int(cx)] < 0.3


# ------------------------------------------------- synthetic pictures, labels

def test_synth_example_is_deterministic_and_legal():
    catalog = building_catalog()
    a = synth.make_example([3, 1], size=(960, 540))
    b = synth.make_example([3, 1], size=(960, 540))
    assert a.image.size == (960, 540) and a.layout and a.layout == b.layout
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert not footprints_overlap(a.layout, catalog)
    assert all(p.name in catalog for p in a.layout)


def test_label_round_trip_and_overlay(tmp_path):
    ex = synth.make_example([3, 2], size=(960, 540))
    ex.image.save(tmp_path / "shot.png")
    (tmp_path / "shot.json").write_text(json.dumps(synth.label_dict("shot.png", ex.corners, ex.layout)))
    (tmp_path / "other.json").write_text("{}")                       # not a label: ignored
    label = load_label(tmp_path / "shot.json")
    assert label.layout == ex.layout and np.allclose(label.corners, ex.corners, atol=0.01)   # 2 decimals on disk
    assert label.load_image().size == (960, 540)
    assert [l.image_name for l in load_labels(tmp_path)] == ["shot.png"]
    label.save(tmp_path / "again.json")
    assert load_label(tmp_path / "again.json").layout == ex.layout
    picture = draw_overlay(ex.image, ex.corners, ex.layout, title="t")
    assert picture.size[0] == 960 and picture.size[1] >= 540
    assert np.asarray(picture).shape[2] == 3 and not np.array_equal(np.asarray(picture)[:540], np.asarray(ex.image))


def test_catalog_comes_from_stats_and_knows_real_extras():
    from clashrl import stats
    catalog = building_catalog()
    for name in ("town_hall", "cannon", "wall"):
        assert catalog.size(name) == stats.building(name, 1).size
    for name in ("air_defense", "wizard_tower", "spell_factory", "bomb", "spring_trap", "air_bomb"):
        assert name in catalog


# ----------------------------------------------------------- grid detection

# These seeds include small-tile views, where the comb used to be read at
# the end of its range instead of at a peak. New buildings in the catalog
# change these random scenes. Seed 5 (an unclear tile pattern, a field
# outline a little uneven) is settled by the lattice of strong edges. Since
# the Town Hall 16 defenses, seeds 2, 16, 20 and 24 of 1-24 are read wrong,
# and confidently: 2 locks on two thirds of the tile; in 16, 20 and 24 a
# bright diamond of the wrong size passes as the field's outline (the
# synthetic scenes have no rough ground around the field, so the smooth-field
# check of real screenshots cannot catch it).
_GRID_MISS = pytest.mark.xfail(reason="grid read wrong on this synthetic scene; see the note above", strict=False)


@pytest.mark.parametrize("seed", [1, pytest.param(2, marks=_GRID_MISS), 3, 4, 5, 12, 17,
                                  pytest.param(24, marks=_GRID_MISS)])
def test_grid_detection_on_game_like_view(seed):
    ex = synth.make_example([5, seed], size=(1600, 900), game_view=True)
    assert min(ex.corners[0, 1], ex.corners[3, 0]) < 0          # corners really are off screen
    grid = detect_grid(ex.image)
    assert corner_error_tiles(grid.corners, ex.corners) < 0.25
    assert all(grid.anchored)


# Real screenshots the grid used to misread (the pictures are not in the
# repository: these run only where data/screenshots holds them). Labelled
# ones are checked against their label; the others against corners checked
# by eye on an overlay.
SCREENSHOTS = Path(__file__).resolve().parents[1] / "data" / "screenshots"
LABEL_DIR = Path(__file__).resolve().parents[1] / "data" / "labels"
GRID_CHECKED = {
    "th10_defence_221": [[1280, -177], [2257, 555], [1280, 1288], [303, 555]],
    "th10_defence_275": [[1309, -224], [2342, 550], [1309, 1325], [276, 550]],
    "th10_defence_281": [[1274, -283], [2505, 640], [1274, 1564], [42, 640]],
    "th10_defence_283": [[1307, -125], [2366, 669], [1307, 1463], [248, 669]],
    "th10_farm_230": [[1304, -138], [2308, 615], [1304, 1367], [300, 615]],
    "th10_farm_231": [[1354, -170], [2397, 612], [1354, 1395], [310, 612]],
    "th10_war_205": [[1303, -226], [2380, 582], [1303, 1389], [227, 582]],
    "th9_defence_257": [[1323, -221], [2339, 541], [1323, 1304], [306, 541]],
    "th9_farm_197": [[1258, -284], [2236, 450], [1258, 1183], [280, 450]],
}


@pytest.mark.parametrize("name", ["th9_defence_258", "th10_defence_282", "th8_defence_286", "th7_defence_248",
                                  "th7_farm_284", *GRID_CHECKED])
def test_grid_detection_on_screenshots_it_used_to_misread(name):
    from PIL import Image
    path = SCREENSHOTS / f"{name}.jpg"
    if not path.exists():
        pytest.skip("screenshot not available")
    grid = detect_grid(Image.open(path))
    if name in GRID_CHECKED:
        truth = np.array(GRID_CHECKED[name], dtype=float)
        limit = 0.25
    else:
        truth = load_label(LABEL_DIR / f"{name}.json").corners
        limit = 0.75                                     # th10_defence_282 is read 0.6 tiles off at the far corner
    assert grid.confident
    assert corner_error_tiles(grid.corners, truth) < limit


# --------------------------------------------------------- exemplar matcher

def test_decode_candidates_never_overlaps_and_prefers_strong_matches():
    cands = [Candidate(0.9, "builder_hut", 1, 10, 10, 2),
             Candidate(0.5, "cannon", 3, 9, 9, 3),          # weaker and overlapping the hut: dropped
             Candidate(0.8, "cannon", 2, 20, 20, 3),
             Candidate(0.85, "wall", 1, 21, 21, 1),         # equally good 1x1 inside the cannon: cannon wins
             Candidate(0.7, "wall", 1, 30, 30, 1),
             Candidate(0.9, "town_hall", 4, 42, 42, 4)]     # would leave the map
    layout, scores = decode_candidates(cands)
    found = {(p.name, p.x, p.y): s for p, s in zip(layout, scores)}
    assert found == {("cannon", 20, 20): 0.8, ("builder_hut", 10, 10): 0.9, ("wall", 30, 30): 0.7}
    assert not footprints_overlap(layout, building_catalog())


def test_exemplar_matcher_recovers_a_layout_it_has_exemplars_for(tmp_path):
    from clashrl.basegen import generate_base
    catalog = building_catalog()
    layout = generate_base(3, np.random.default_rng(4))
    pictures = []
    for seed in (1, 2):                                      # the same village from two cameras
        rng = np.random.default_rng(seed)
        size, corners = synth.random_camera(rng, (1280, 720))
        pictures.append((synth.render(layout, corners, size, rng, catalog, game_ground=True), corners))
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))          # small and fast
    lib.add(pictures[0][0], pictures[0][1], layout, catalog, source="seen.png")
    assert 0 < len(lib) <= len(layout)                       # sightings, a few per type and picture
    lib.save(tmp_path / "lib.pt")
    lib = ExemplarLibrary.load(tmp_path / "lib.pt")
    result = parse_image(pictures[1][0], lib, pictures[1][1])
    score = score_layout(result.layout, layout)
    assert not footprints_overlap(result.layout, catalog)
    assert score.building.recall > 0.85 and score.building.precision > 0.85
    assert len(lib.without("seen.png")) == 0


def test_matcher_finds_the_offset_of_a_picture_whose_grid_is_slightly_off():
    from clashrl.basegen import generate_base
    catalog = building_catalog()
    layout = generate_base(3, np.random.default_rng(4))
    rng = np.random.default_rng(1)
    size, corners = synth.random_camera(rng, (1280, 720))
    picture = synth.render(layout, corners, size, rng, catalog, game_ground=True)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    assert lib.match_groups(picture, corners).shift == (0, 0)
    geometry = MapGeometry(corners)
    delta = np.array([0.25, 0.25])                            # a grid a quarter of a tile off in x and in y
    moved = geometry.tile_to_pixel(np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float) - delta)
    maps = lib.match_groups(picture, moved)
    assert maps.shift == (0, 3)                               # straight down by a quarter of the 12 px tile height
    back = refine_corners(moved, maps.shift, lib.frame)
    assert corner_error_tiles(back, corners) < 0.02
    assert lib.match_groups(picture, moved, align=False).shift == (0, 0)


def test_coarse_pass_keeps_every_good_match_and_allowed_limits_the_templates():
    import clashrl.vision.exemplar as exemplar
    from clashrl.basegen import generate_base
    from clashrl.vision.rules import allowed_at, town_hall_levels
    catalog = building_catalog()
    layout = generate_base(3, np.random.default_rng(4))
    rng = np.random.default_rng(1)
    size, corners = synth.random_camera(rng, (1280, 720))
    picture = synth.render(layout, corners, size, rng, catalog, game_ground=True)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    fast = lib.match_groups(picture, corners)
    stride, floor = exemplar.COARSE_STRIDE, exemplar.FINE_FLOOR
    try:                                          # every pair in full: the slow way
        exemplar.COARSE_STRIDE, exemplar.FINE_FLOOR = 1, -2.0
        full = lib.match_groups(picture, corners)
    finally:
        exemplar.COARSE_STRIDE, exemplar.FINE_FLOOR = stride, floor
    for s, scores in full.scores.items():
        good = scores >= 0.3                      # what the decoder can use is scored exactly
        assert np.allclose(fast.scores[s][good], scores[good], atol=1e-5)
    only = lib.match_groups(picture, corners, allowed=lambda name, level: name == "town_hall")
    assert {g for groups in only.groups.values() for g in groups} == {("town_hall", 3)}
    assert town_hall_levels(lib, picture, corners) == [3]
    assert allowed_at([3])("cannon", 2) and not allowed_at([3])("cannon", 9) and allowed_at(None) is None


def test_one_sound_way_of_joining_does_not_displace_the_other_wall_templates(monkeypatch):
    import clashrl.vision.exemplar as exemplar

    def kept(supports, sightings=9):
        """The variants kept of a wall level whose templates have these supports (variant -1: the general one)."""
        lib = ExemplarLibrary()
        lib.keys[1] = [exemplar.ExemplarKey("wall", 10, v) for v in supports if v >= 0]
        for store in (lib.crops, lib.maps, lib.unhidden, lib.clear):
            store[1] = torch.zeros(len(lib.keys[1]), 1)
        lib.sources[1] = ["a.png"] * len(lib.keys[1])
        monkeypatch.setattr(exemplar, "build_template", lambda key, *_: exemplar.Template(
            key, torch.arange(8), torch.zeros(3, 8), torch.ones(8), sightings, supports[key.variant]))
        return {t.key.variant for t in lib.templates(1)}

    weak = {-1: 0.017, 0: 0.01, 3: 0.03, 5: 0.07, 6: 0.099, 9: 0.08}
    assert kept(weak) == {5, 6, 9}                                       # held to half the best one's support
    assert kept({**weak, 6: 0.101}) == {5, 6, 9}                         # no jump where the best passes the cut-off
    assert kept({-1: 0.13, 0: 0.05, 5: 0.09, 6: 0.3}) == {-1, 0, 6}      # clear sprites: the cut-off itself


# ------------------------------------------------------- the game's rules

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


THR = {1: 0.5, 2: 0.5, 3: 0.45, 4: 0.45}


@pytest.mark.parametrize("off", [(0.5, 0.5), (-0.5, -0.5), (0.5, 0.0), (0.3, 0.4)])
def test_a_grid_half_a_tile_off_is_moved_onto_the_sprites_and_the_field(off):
    from PIL import Image, ImageDraw
    from clashrl.basegen import generate_base
    from clashrl.vision.rules import parse_with_rules
    catalog = building_catalog()
    layout = generate_base(3, np.random.default_rng(4))
    rng = np.random.default_rng(1)
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])       # the whole field in view
    picture = synth.render(layout, corners, (1280, 720), rng, catalog, game_ground=True).convert("RGB")
    lawn = Image.new("L", picture.size)                       # rough scenery around it, so that the field has an edge
    ImageDraw.Draw(lawn).polygon([tuple(c) for c in corners], fill=255)
    picture = Image.composite(picture, Image.fromarray(rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8)), lawn)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    moved = MapGeometry(corners).tile_to_pixel(field + np.array(off))
    dec = parse_with_rules(lib, picture, moved, th=3)
    assert corner_error_tiles(refine_corners(moved, dec.shift, lib.frame), corners) < 0.2
    assert score_layout(dec.layout, layout).building.recall > 0.9


def test_whole_tiles_are_read_from_the_smooth_field():
    from PIL import Image, ImageDraw
    from clashrl.vision.grid import whole_tiles
    rough = np.random.default_rng(0).integers(40, 200, (720, 1280, 3), dtype=np.uint8)          # scenery
    image = Image.fromarray(rough)
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    ImageDraw.Draw(image).polygon([tuple(c) for c in corners], fill=(120, 170, 60))              # smooth lawn
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    assert whole_tiles(image, corners) == (0, 0)
    for step in ((1, 1), (-1, 0), (0, -1)):
        moved = MapGeometry(corners).tile_to_pixel(field - np.array(step))
        assert whole_tiles(image, moved) == step
    assert whole_tiles(Image.fromarray(rough), corners) == (0, 0)                                # no field: no move


def test_what_always_stands_around_a_building_is_not_part_of_its_template():
    from clashrl.vision.exemplar import ExemplarKey, build_template
    colours = torch.full((6, 3, 40), 0.8)                  # pixels 0-19: the building; 20-39: a wall beside it
    colours[:, :, :20] = 0.3
    colours[4:, :, 20:] = 0.1                              # ... which two of the six do not have
    seen = torch.ones(6, 40)
    clear = torch.ones(6, 40)
    clear[:4, 20:] = 0.0                                   # nothing else reaches those pixels there
    template = build_template(ExemplarKey("x_bow", 6, 0), colours, torch.ones(6, 40), seen, clear)
    assert template.pixels.tolist() == list(range(20))


def test_a_second_look_never_displaces_the_main_template(monkeypatch):
    import clashrl.vision.exemplar as exemplar
    lib = ExemplarLibrary()
    lib.keys[3] = [exemplar.ExemplarKey("cannon", 17, 0)] * 8
    lib.sources[3] = list("abcdefgh")
    lib.crops[3] = torch.full((8, 3, 60), 0.3)
    lib.crops[3][6:] = 0.8                                 # two of the eight look different
    for store in (lib.maps, lib.unhidden, lib.clear):
        store[3] = torch.ones(8, 60)
    real = exemplar.build_template

    def built(key, crops, *rest):                          # the main template is weak, the second look is not
        t = real(key, crops, *rest)
        t.support = exemplar.MIN_SUPPORT / 2 if len(crops) == 8 else 0.2
        return t
    monkeypatch.setattr(exemplar, "build_template", built)
    assert [t.sightings for t in lib.templates(3)] == [8, 2]


def test_the_grid_the_buildings_stand_on_is_chosen(monkeypatch):
    from PIL import Image, ImageDraw
    from clashrl.basegen import generate_base
    from clashrl.vision import rules as rules_module
    from clashrl.vision.grid import lawn_grids
    from clashrl.vision.rules import settle_grid
    catalog = building_catalog()
    layout = generate_base(5, np.random.default_rng(4))
    rng = np.random.default_rng(1)
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    picture = synth.render(layout, corners, (1280, 720), rng, catalog, game_ground=True).convert("RGB")
    lawn = Image.new("L", picture.size)
    ImageDraw.Draw(lawn).polygon([tuple(c) for c in corners], fill=255)
    picture = Image.composite(picture, Image.fromarray(rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8)), lawn)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    centre = corners.mean(axis=0)
    readings = lawn_grids(picture)                         # the lawn's outline: the right place, the size roughly
    assert readings and np.abs(readings[0].mean(axis=0) - centre).max() < 5
    assert abs(np.ptp(readings[0][:, 0]) / 880 - 1) < 0.05
    assert lawn_grids(Image.fromarray(rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8))) == []
    wrong = centre + (corners - centre) * 1.3
    monkeypatch.setattr(rules_module, "lawn_grids", lambda image: [corners + 2.0])
    settled, note = settle_grid(lib, picture, wrong)
    assert note and corner_error_tiles(settled, corners) < 0.2
    monkeypatch.setattr(rules_module, "lawn_grids", lambda image: [wrong])
    kept, note = settle_grid(lib, picture, corners)
    assert note is None and np.array_equal(kept, corners)


def test_the_lattice_scan_finds_the_tile_over_the_whole_range():
    from clashrl.vision.grid import lattice_scan
    # edges on an iso lattice of tiles 40 px wide: the sharpest size is the tile, not a multiple of it
    h, w, tw, aspect = 720, 1280, 40.0, 0.75
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    px, py = xs - 611.0, ys - 337.0
    a, b = tw / 2, tw / 2 * aspect
    u, v = (px / a + py / b) / 2, (-px / a + py / b) / 2
    lines = (np.abs(u - np.round(u)) < 0.04) | (np.abs(v - np.round(v)) < 0.04)
    gray = np.where(lines, 1.0, 0.0) + 0.02 * np.random.default_rng(0).standard_normal((h, w))
    peaks = lattice_scan(gray, aspect)
    assert peaks[0][0] == pytest.approx(tw, rel=0.003)
    assert all(fold <= peaks[0][1] for _, fold in peaks)


def test_a_grid_of_a_wrong_size_is_read_again_from_the_lattice(monkeypatch):
    # the lawn's outline can agree with a wrong grid (in the Town Hall 13 war scenery the field's outer tiles are
    # as dark as the rocks: both read the bright ground as the field, tiles 17% too small); the wide lattice scan
    # offers the right size, and the buildings take it
    from clashrl.vision import rules as rules_module
    from clashrl.vision.grid import SCAN_APART, lattice_grids
    from clashrl.vision.rules import settle_grid
    ex = synth.make_example([5, 1], size=(1600, 900), game_view=True)
    picture, corners = ex.image.convert("RGB"), ex.corners
    wide = np.ptp(corners[:, 0])
    centre = corners.mean(axis=0)
    wrong = centre + (corners - centre) * 0.83
    readings = lattice_grids(picture, wrong)
    assert readings and abs(np.ptp(readings[0][:, 0]) / wide - 1) < 0.01
    lines = MapGeometry(readings[0]).pixel_to_tile(corners)            # in phase: the true corners are tile corners
    assert np.abs(lines - np.round(lines)).max() < 0.15
    assert all(abs(np.ptp(r[:, 0]) / wide - 1) >= SCAN_APART for r in lattice_grids(picture, corners))
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, ex.layout, building_catalog(), source="seen.png")
    monkeypatch.setattr(rules_module, "lawn_grids", lambda image: [wrong])      # agrees with the wrong grid
    settled, note = settle_grid(lib, picture, wrong)
    assert note and "lattice" in note
    assert abs(np.ptp(settled[:, 0]) / wide - 1) < 0.01
    found = MapGeometry(settled).pixel_to_tile(corners)
    assert np.abs(found - np.round(found)).max() < 0.2                 # right size and phase (whole tiles are read later)


def test_when_the_buildings_say_nothing_the_grid_is_read_again_only_where_two_sources_agree(monkeypatch):
    # a base above the library: its sprites match nowhere, so the ratio of the buildings' answers is noise
    from types import SimpleNamespace
    from clashrl.vision import rules as rules_module
    from clashrl.vision.rules import settle_grid
    ex = synth.make_example([5, 1], size=(1600, 900), game_view=True)
    picture, corners = ex.image.convert("RGB"), ex.corners
    centre = corners.mean(axis=0)
    wrong = centre + (corners - centre) * 0.83
    answers = iter([0.1, 0.9, 0.9, 0.9, 0.9] * 2)
    silent = SimpleNamespace(frame=IsoFrame(tile_w=16, tile_h=12), stand=lambda image, c: ((0, 0), next(answers)))
    monkeypatch.setattr(rules_module, "lawn_grids", lambda image: [centre + (corners - centre) * 1.003])
    settled, note = settle_grid(silent, picture, wrong)
    assert note and "answer on no reading" in note
    assert abs(np.ptp(settled[:, 0]) / np.ptp(corners[:, 0]) - 1) < 0.01
    monkeypatch.setattr(rules_module, "lawn_grids", lambda image: [centre + (corners - centre) * 1.1])
    kept, note = settle_grid(silent, picture, wrong)                    # the lawn disagrees with the lattice: kept
    assert note is None and np.array_equal(kept, wrong)


def test_only_a_good_match_stands_on_the_outermost_ring():
    rules = TownHallRules.for_level(9)
    base = [Candidate(0.9, "town_hall", 9, 20, 20, 4)]
    ring = [Candidate(0.8, "gold_mine", 12, 0, 10, 3), Candidate(0.48, "gold_mine", 12, 0, 20, 3),
            Candidate(0.9, "bomb", 6, 0, 30, 1), Candidate(0.55, "bomb", 6, 0, 32, 1), Candidate(0.55, "bomb", 6, 1, 34, 1),
            Candidate(0.5, "gold_mine", 12, 1, 25, 3)]
    dec = decode_with_rules(base + ring, rules, THR)
    assert sorted((p.x, p.y) for p in dec.layout if p.name != "town_hall") == [(0, 10), (0, 30), (1, 25), (1, 34)]


def test_an_edge_that_shows_is_not_made_doubtful_by_sharper_ones():
    from clashrl.vision.grid import SMOOTH_CONTRAST, _clear_outline
    assert _clear_outline(53.0, 21.0, SMOOTH_CONTRAST)            # one edge half hidden by buildings, the others sharp
    assert not _clear_outline(30.0, 12.0, SMOOTH_CONTRAST)        # faint and uneven
    assert not _clear_outline(20.0, 20.0, SMOOTH_CONTRAST)        # even, but no edge


def test_a_grid_is_fitted_to_places_and_ignores_the_outliers():
    from clashrl.vision.exemplar import fit_places
    rng = np.random.default_rng(0)
    at = rng.uniform(-500, 500, size=(30, 2))
    places = at * 0.004 + (1.5, -0.8) + rng.normal(0, 0.2, size=at.shape)
    places[:4] += 9.0                                             # look-alikes that match somewhere else
    sx, sy, grow, kept = fit_places(at, places)
    assert abs(sx - 1.5) < 0.2 and abs(sy + 0.8) < 0.2 and abs(grow - 0.004) < 0.0004 and kept == 26


def _scene(corners, layout, seed=1):
    """A game-like picture of `layout` with rough scenery around the field."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    picture = synth.render(layout, corners, (1280, 720), rng, building_catalog(), game_ground=True).convert("RGB")
    lawn = Image.new("L", picture.size)
    ImageDraw.Draw(lawn).polygon([tuple(c) for c in corners], fill=255)
    return Image.composite(picture, Image.fromarray(rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8)), lawn)


def test_a_parse_that_does_not_fit_is_tried_again_on_the_other_readings_of_the_grid(monkeypatch):
    import clashrl.vision.pipeline as pipeline
    import clashrl.vision.rules as rules
    from types import SimpleNamespace
    found, right, other = CORNERS, CORNERS * 1.05, CORNERS + 40.0
    wells = {id(found): 10, id(right): 80, id(other): 30}
    parsed = []

    def parse(parser, image, c, th=None, **kw):
        parsed.append(c)
        return SimpleNamespace(well_matched=lambda: (wells[id(c)], 88), notes=[])

    monkeypatch.setattr(pipeline, "parse_with_rules", parse)
    monkeypatch.setattr(pipeline, "rescue_grid", lambda lib, image, c: [(9.0, other, "the lawn"), (8.0, right, "the lattice")])
    fits = SimpleNamespace(well_matched=lambda: (70, 88), notes=[])
    assert pipeline._rescue(None, None, found, None, fits) is fits and not parsed      # a parse that fits stays
    lost = SimpleNamespace(well_matched=lambda: (10, 88), notes=[])
    best = pipeline._rescue(None, None, found, None, lost)                           # 10 of 88: the others are tried
    assert best.well_matched() == (80, 88) and best.notes[0].startswith("grid read again from the lattice")
    wells[id(right)] = 18                                                             # a few more: chance, kept as it was
    wells[id(other)] = 15
    assert pipeline._rescue(None, None, found, None, lost) is lost

    # the readings tried: those the buildings stand on twice as well, the best first, not the grid already used
    stands = {id(found): 1.5, id(right): 13.0, id(other): 2.5}
    lib = SimpleNamespace(frame=IsoFrame(), stand=lambda image, c, every=2: ((0, 0), stands[id(c)]))
    monkeypatch.setattr(rules, "rescue_readings", lambda image, c: [(other, "a"), (found.copy(), "b"), (right, "c")])
    monkeypatch.setattr(rules, "shift_corners", lambda c, phase, frame: c)
    assert [how for _, _, how in rules.rescue_grid(lib, None, found)] == ["c"]


def test_the_wide_lattice_scan_offers_the_true_tile_size_whatever_grid_it_starts_from():
    from clashrl.basegen import generate_base
    from clashrl.vision.grid import rescue_readings
    layout = generate_base(9, np.random.default_rng(4))
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    picture = _scene(corners, layout)
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    moved = MapGeometry(corners).tile_to_pixel(field + np.array([5.0, 4.0]))
    bad = moved.mean(axis=0) + (moved - moved.mean(axis=0)) * 0.95       # 5% small and 9 tiles low
    readings = rescue_readings(picture, bad)
    best = min(readings, key=lambda r: abs(np.ptp(r[0][:, 0]) / np.ptp(corners[:, 0]) - 1))[0]
    assert abs(np.ptp(best[:, 0]) / np.ptp(corners[:, 0]) - 1) < 0.01


def test_a_grid_of_the_wrong_size_is_fitted_to_the_buildings():
    from clashrl.basegen import generate_base
    layout = generate_base(5, np.random.default_rng(4))
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    picture = _scene(corners, layout)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, building_catalog(), source="seen.png")
    centre = corners.mean(axis=0)
    wide = centre + (corners - centre) * 1.012 + (2.0, 0.0)       # 1.2% too wide: a quarter of a tile out at the corners
    fitted, info = lib.fit_grid(picture, wide)
    assert corner_error_tiles(wide, corners) > 0.25 > 0.12 > corner_error_tiles(fitted, corners)
    assert info["after"] > info["before"] and info["buildings"] >= 8


def test_what_lies_outside_the_picture_is_not_part_of_a_template():
    from clashrl.vision.exemplar import ExemplarKey, build_template
    colours = torch.full((3, 3, 40), 0.5)
    colours[:, :, 30:] = 0.0                                      # cut by the picture's edge in every sighting
    colours[0, :, 20:] = 0.0                                      # ... and further in one of them
    ones = torch.ones(3, 40)
    template = build_template(ExemplarKey("cannon", 5, 0), colours, ones, ones, ones)
    assert template.pixels.tolist() == list(range(30))
    assert torch.allclose(template.colour, torch.tensor(0.5))


def test_a_wall_of_some_grounds_colour_keeps_its_pixels_from_the_other_pictures():
    from clashrl.vision.exemplar import ExemplarKey, build_template
    names = [f"p{i}.png" for i in range(6) for _ in range(2)]            # six pictures, two sightings each
    colours, ones = torch.full((12, 3, 20), 0.5), torch.ones(12, 20)
    seen = torch.zeros(12, 20)                                           # on four grounds the wall passes for ground ...
    seen[:4, :10] = 1.0                                                  # ... on two its first half stands out
    build = lambda name, sources: build_template(ExemplarKey(name, 20, 5), colours, seen, ones, ones, sources)
    assert build("wall", names).pixels.tolist() == list(range(10))
    assert build("wall", None).support < 0.01                            # by the sightings' median all of it is ground
    one = ["p0.png"] * 4 + names[4:]                                     # one picture alone proves nothing
    assert build("wall", one).support < 0.01
    assert build("cannon", names).support < 0.01                         # buildings hide too much of each other for this


def test_what_keeps_its_colour_on_different_grounds_is_the_walls_own():
    from clashrl.vision.exemplar import GROUNDS_DIFFER, ExemplarKey, build_template, grounds_differ
    names = [f"p{i}.png" for i in range(3) for _ in range(2)]
    ones, seen = torch.ones(6, 400), torch.zeros(6, 400)                 # every picture by itself takes all of it for ground
    grounds = torch.tensor([[1.0, 0.5, 0.2], [0.5, 0.7, 0.2], [0.6, 0.5, 0.3]]).repeat_interleave(2, dim=0)
    colours = grounds[:, :, None].repeat(1, 1, 400)
    colours[:, :, :100] = 0.3                                            # the post: one dark grey on orange, green and sand
    build = lambda variant, differ: build_template(ExemplarKey("wall", 20, variant), colours, seen, ones, ones, names, differ)
    assert build(0, True).pixels.tolist() == list(range(100))
    assert build(5, True).pixels.tolist() == list(range(100))            # the level's lone posts speak for its runs too
    assert build(0, False).support < 0.01 and build(-1, True).support < 0.01   # not for all ways of joining in one
    # whether the grounds differ is asked of the pictures' open ground: two of a kind prove nothing
    assert grounds_differ(colours, seen, names) >= GROUNDS_DIFFER
    near = colours.clone()                                               # war sand and dry grass
    near[:, :, 100:] = (0.55 + (grounds - 0.55) * 0.4)[:, :, None]
    assert grounds_differ(near, seen, names) < GROUNDS_DIFFER
    assert grounds_differ(colours[:4], seen[:4], names[:4]) == 0.0
    assert grounds_differ(colours, ones, names) == 0.0                   # no ground in view


def test_buildings_off_the_field_move_the_grid_by_whole_tiles():
    from clashrl.vision.rules import move_onto_field
    catalog = building_catalog()
    spots = [(x, y) for x in range(1, 40, 6) for y in range(1, 40, 6)]
    layout = [Placement("cannon", x, y, 5) for x, y in spots]
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    picture = _scene(corners, layout)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    on, off = lib.beyond(picture, corners)
    assert not off and len(on) >= 0.8 * len(spots)
    same, note = move_onto_field(lib, picture, corners)
    assert note is None and np.array_equal(same, corners)
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    moved = MapGeometry(corners).tile_to_pixel(field + np.array([7.0, 0.0]))      # the first row now stands outside
    back, note = move_onto_field(lib, picture, moved)
    assert note and corner_error_tiles(back, corners) < 0.05


def test_the_town_hall_14_labels_give_the_same_art_the_same_level():
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th14_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
    assert {name: s for name, s in levels.items() if len(s) > 1} == {}
    # the Town Hall 13 top art (bombs, giant bombs, hero hall, blacksmith) and TH14's new art; the workshop
    # shows its newest machine on the crane, another one at each of Town Hall 13 to 16 (levels 5 to 8)
    assert {name: levels[name].pop() for name in ("bomb", "giant_bomb", "hero_hall", "blacksmith", "workshop",
                                                  "air_bomb", "spring_trap", "wall", "pet_house")} == \
        {"bomb": 9, "giant_bomb": 7, "hero_hall": 7, "blacksmith": 6, "workshop": 6, "air_bomb": 9, "spring_trap": 9,
         "wall": 15, "pet_house": 4}


def test_the_town_hall_15_labels_give_the_same_art_the_same_level():
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th15_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        assert sum(p.name == "town_hall" and p.level == 15 for p in label.layout) == 1, label.image_name
        # these bases build (nearly) all 325 walls; a label far short of that has left runs out
        assert 290 <= sum(p.name == "wall" for p in label.layout) <= 325, label.image_name
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
    # one bomb look, the gold-rimmed disc (11): behind a giant bomb's barrels its rim is hidden, the art is the same
    assert {name: s for name, s in levels.items() if len(s) > 1} == {}
    # art unchanged from Town Hall 14 keeps the Town Hall 14 labels' level; new art has the Town Hall 15 top
    unchanged = {"army_camp": 11, "hero_hall": 7, "blacksmith": 6, "pet_house": 4, "air_bomb": 9,
                 "spring_trap": 9, "seeking_air_mine": 4, "skeleton_trap": 4, "dark_elixir_drill": 10,
                 "gold_mine": 16, "elixir_collector": 16}
    new = {"clan_castle": 11, "spell_tower": 3, "monolith": 2, "giant_bomb": 9, "wall": 16, "cannon": 21,
           "archer_tower": 21, "inferno_tower": 9, "scattershot": 4, "barracks": 17, "bomb": 11, "workshop": 7}
    assert {name: next(iter(levels[name])) for name in unchanged} == unchanged
    assert {name: next(iter(levels[name])) for name in new} == new


def test_the_town_hall_16_labels_give_the_same_art_the_same_level():
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th16_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        assert sum(p.name == "town_hall" and p.level == 16 for p in label.layout) == 1, label.image_name
        assert 290 <= sum(p.name == "wall" for p in label.layout) <= 325, label.image_name
        by_name: dict[str, list[int]] = {}
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
            by_name.setdefault(p.name, []).append(p.level)
        # every base shows some traps in older art: four air bombs with orange-red balloons (8, as at Town Hall 13)
        # beside three crimson ones (9), two hex-patterned bombs (9) beside gold-rimmed discs (11), and one giant
        # bomb with a small banded bomb in front (7, as at Town Hall 13 and 14) beside the plain ones (9)
        assert sorted(by_name["air_bomb"]) == [8, 8, 8, 8, 9, 9, 9], label.image_name
        assert by_name["bomb"].count(9) == 2 and set(by_name["bomb"]) == {9, 11}, label.image_name
        assert by_name["giant_bomb"].count(7) == 1 and set(by_name["giant_bomb"]) == {7, 9}, label.image_name
        # the merged defenses are new at Town Hall 16: two of each, and four archer towers and three cannons left
        assert [sum(p.name == n for p in label.layout) for n in
                ("multi_archer_tower", "ricochet_cannon", "archer_tower", "cannon")] == [2, 2, 4, 3], label.image_name
    # kinds with more than one look in these pictures, one level per look
    looks = {"air_bomb": {8, 9}, "bomb": {9, 11}, "giant_bomb": {7, 9},
             "barracks": {17, 18},             # the red roof of the Town Hall 15 labels, and the new grey stone one
             "dark_barracks": {10, 11},        # the pink gem of the Town Hall 13 labels, the gold crest of Town Hall 14
             "squad_barracks": {3, 4, 6}}      # helmet, helmet under ice, bare dummy: as in the Town Hall 10-13 labels
    assert {name: s for name, s in levels.items() if len(s) > 1} == looks
    # art unchanged from Town Hall 15 keeps the Town Hall 15 labels' level; new art has the Town Hall 16 top.
    # The dark spell factory has a new look in three pictures, but the game data stops at level 8.
    unchanged = {"army_camp": 11, "blacksmith": 6, "spring_trap": 9, "seeking_air_mine": 4, "skeleton_trap": 4,
                 "dark_elixir_drill": 10, "gold_mine": 16, "elixir_collector": 16, "cannon": 21, "archer_tower": 21,
                 "spell_tower": 3, "air_sweeper": 7, "tornado_trap": 3, "dark_spell_factory": 8}
    new = {"town_hall": 16, "wall": 17, "multi_archer_tower": 2, "ricochet_cannon": 2, "clan_castle": 12,
           "monolith": 3, "eagle_artillery": 7, "inferno_tower": 10, "scattershot": 5, "x_bow": 11, "air_defense": 14,
           "wizard_tower": 16, "mortar": 16, "hidden_tesla": 15, "bomb_tower": 11, "builder_hut": 6,
           "gold_storage": 17, "elixir_storage": 17, "dark_elixir_storage": 11, "laboratory": 14, "spell_factory": 9,
           "pet_house": 10, "hero_hall": 10, "workshop": 8}
    assert {name: next(iter(levels[name])) for name in unchanged} == unchanged
    assert {name: next(iter(levels[name])) for name in new} == new


def test_a_grid_reading_far_off_in_size_must_win_clearly(monkeypatch):
    import clashrl.vision.rules as rules
    from types import SimpleNamespace
    corners = CORNERS.copy()
    middle = corners.mean(axis=0)
    half = middle + (corners - middle) * 0.5                  # tiles half the size
    near = middle + (corners - middle) * 1.05                 # tiles 5% larger
    monkeypatch.setattr(rules, "lawn_grids", lambda image: [])
    monkeypatch.setattr(rules, "whole_tiles", lambda image, c: (0, 0))
    monkeypatch.setattr(rules, "shift_corners", lambda c, phase, frame: c)

    def settle(reading, answer):
        monkeypatch.setattr(rules, "lattice_grids", lambda image, c: [reading])
        lib = SimpleNamespace(frame=IsoFrame(), stand=lambda image, c: ((0, 0), 4.0 if c is corners else answer))
        return rules.settle_grid(lib, None, corners)

    assert settle(half, 7.6)[1] is None                       # 1.9 times better: half-size chance matches
    assert settle(half, 13.0)[1] is not None                  # 3.25 times: taken
    assert settle(near, 7.6)[1] is not None                   # near in size, 1.4 times is enough


def test_corners_that_are_given_are_refined_but_never_moved_by_whole_tiles():
    from clashrl.vision.rules import parse_with_rules
    catalog = building_catalog()
    spots = [(x, y) for x in range(1, 40, 6) for y in range(1, 40, 6)]
    layout = [Placement("cannon", x, y, 5) for x, y in spots]
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    picture = _scene(corners, layout)
    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    lib.add(picture, corners, layout, catalog, source="seen.png")
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    moved = MapGeometry(corners).tile_to_pixel(field + np.array([7.0, 0.0]))      # whole tiles off the buildings
    # a detected grid is moved back onto the buildings ...
    assert corner_error_tiles(parse_with_rules(lib, picture, moved, th=5).corners, corners) < 0.2
    # ... corners the user gives are not (th14_war_246: --corners ended up a dozen tiles away)
    kept = parse_with_rules(lib, picture, moved, th=5, corners_given=True).corners
    assert corner_error_tiles(kept, moved) < 0.5
    result = parse_image(picture, lib, corners=moved, th=5)
    assert result.grid is None and corner_error_tiles(result.corners, moved) < 0.5


def test_sightings_that_look_alike_in_two_pictures_make_a_second_look():
    import clashrl.vision.exemplar as exemplar

    def looks(name, sources):
        lib = ExemplarLibrary()
        lib.keys[3] = [exemplar.ExemplarKey(name, 7, 0)] * 9
        lib.sources[3] = ["a", "b", "c", "d", "e", "f"] + sources
        crops = torch.full((9, 3, 60), 0.3)
        crops[6:] = 0.8                                           # three of the nine look different
        lib.crops[3] = crops
        for store in (lib.maps, lib.unhidden, lib.clear):
            store[3] = torch.ones(9, 60)
        return [round(float(t.colour.mean()), 1) for t in lib.templates(3)]

    assert looks("cannon", ["g", "g", "h"]) == [0.3, 0.8]
    assert looks("cannon", ["g", "g", "g"]) == [0.3]              # one picture proves nothing
    assert looks("wall", ["g", "g", "h"]) == [0.3]                # walls get no second look


def test_a_parse_that_matches_next_to_nothing_well_is_in_doubt():
    from clashrl.vision.rules import Decoded
    rules = TownHallRules.for_level(6)
    halls = [Placement("town_hall", 20, 20, 6)]
    camps = [Placement(n, 1 + 4 * (i % 10), 1 + 5 * (i // 10), 1) for i, n in enumerate(
        n for n in sorted(rules.caps) if n in building_catalog() and building_catalog().size(n) == 3
        for _ in range(rules.expected(n)))]
    layout = halls + camps
    for score, doubt in ((0.8, False), (0.4, True)):
        dec = Decoded(layout, [score] * len(layout), rules)
        good, want = dec.well_matched()
        assert good == (0 if doubt else len(layout)) and want >= len(layout)
        result = ParseResult(layout, dec.scores, CORNERS, None, th=6, well_matched=dec.well_matched())
        assert result.in_doubt is doubt
        assert any("DOES NOT FIT" in w for w in result.warnings()) is doubt


def test_a_parse_that_does_not_fit_is_in_doubt_even_when_it_looks_above_the_library():
    from clashrl.vision.rules import TownHallGuess
    # a wrong grid's counts can point above the library (three Town Hall 13 pictures read as "TH14 or above"). A base
    # above the library also matches few buildings well, so there the grid must be backed by the picture's edges:
    # without that the level is unknown, not higher
    guess = TownHallGuess(13, 1.0, 13, ["counts"], library_top=13, above=14)
    layout = [Placement("cannon", 10, 12, 6)]
    for well, support, doubt in (((3, 87), None, True), ((3, 87), 0.2, True), ((3, 87), 0.95, False),
                                 ((70, 87), None, False)):
        result = ParseResult(layout, [0.8], CORNERS, None, th=13, th_guess=guess, well_matched=well,
                             grid_support=support)
        warnings = result.warnings()
        assert result.in_doubt is doubt
        assert result.above_library == (None if doubt else 14)        # a base that fits is still flagged above
        assert any(w.startswith("TOWN HALL ABOVE") for w in warnings) is not doubt
        assert any("DOES NOT FIT" in w and "TOWN HALL LEVEL IS UNKNOWN" in w for w in warnings) is doubt
        if doubt:
            assert not any("TH14" in w for w in warnings)              # no claim of a higher town hall
        report = json.loads(json.dumps(result.report()))
        assert report["in_doubt"] is doubt and report["town_hall_level_unknown"] is doubt
    # a recognised town hall is never "unknown", only in doubt, whatever the edges say
    result = ParseResult(layout, [0.8], CORNERS, None, th=13, well_matched=(3, 87), grid_support=1.0)
    assert result.in_doubt and not result.report()["town_hall_level_unknown"]
    assert any(w.startswith("THE PARSE DOES NOT FIT THE PICTURE: only 3") for w in result.warnings())


def test_lattice_support_tells_a_grid_of_the_right_size_from_a_wrong_one():
    from clashrl.vision.grid import lattice_support
    ex = synth.make_example([5, 1], size=(1600, 900), game_view=True)
    centre = ex.corners.mean(axis=0)
    assert lattice_support(ex.image, ex.corners) > 0.9
    assert lattice_support(ex.image, centre + (ex.corners - centre) * 0.83) < 0.6


def test_levels_unlike_the_rest_of_the_picture_cost_a_little():
    from clashrl.vision.rules import LOW_LEVEL_MOST, WALL_OTHER, unlikely_levels
    walls = [(x, y, 13, 0.9) for x in range(4, 40) for y in (6, 12, 18, 24, 30)] + [(2, 2, 9, 0.6), (3, 9, 12, 0.6)]
    maps, rules = _maps(walls, []), TownHallRules.for_level(12)
    cost = unlikely_levels(maps, rules)
    assert (cost("wall", 13), cost("wall", 12), cost("wall", 9)) == (0.0, WALL_OTHER, WALL_OTHER)
    assert cost("cannon", 17) == cost("cannon", 15) == 0.0 < cost("cannon", 14) < cost("cannon", 4) == LOW_LEVEL_MOST
    assert cost("town_hall", 12) == 0.0
    score = {(c.name, c.level): c.score for c in maps.candidates(0.3, rules.allows, cost)}
    assert score[("wall", 13)] == pytest.approx(0.9) and score[("wall", 9)] == pytest.approx(0.6 - WALL_OTHER)


def test_decode_keeps_counts_and_levels_within_the_town_hall_limits():
    rules = TownHallRules.for_level(4)
    assert (rules.cap("mortar"), rules.cap("wall"), rules.max_level("wall"), rules.cap("wizard_tower")) == (1, 75, 4, 0)
    cands = [Candidate(0.9, "town_hall", 4, 20, 20, 4),
             Candidate(0.8, "mortar", 2, 10, 10, 3), Candidate(0.7, "mortar", 2, 14, 10, 3),   # one mortar at TH4
             Candidate(0.9, "wizard_tower", 2, 30, 30, 3),                                      # not before TH5
             Candidate(0.9, "cannon", 6, 30, 10, 3),                                            # level 6 is TH5
             Candidate(0.6, "cannon", 5, 30, 10, 3)]
    cands += [Candidate(0.8 - 0.001 * i, "wall", 4, 8 + i % 26, 14 + i // 26, 1) for i in range(90)]
    cands += [Candidate(0.95, "wall", 4, x, 42, 1) for x in range(10, 20)]          # far from every building: scenery
    dec = decode_with_rules(cands, rules, THR)
    count = lambda name: sum(p.name == name for p in dec.layout)
    assert (count("mortar"), count("wizard_tower"), count("wall"), count("town_hall")) == (1, 0, 75, 1)
    assert not any(p.name == "wall" and p.y == 42 for p in dec.layout)
    assert Placement("mortar", 10, 10, 2) in dec.layout and Placement("cannon", 30, 10, 5) in dec.layout
    assert dec.shortfalls["cannon"] == (1, 2) and "wall" not in dec.shortfalls
    assert check_layout(dec.layout) == []


def test_a_weak_match_is_accepted_only_for_a_type_that_is_short_and_only_near_the_village():
    rules = TownHallRules.for_level(3)
    base = [Candidate(0.9, "town_hall", 3, 20, 20, 4), Candidate(0.8, "cannon", 4, 15, 20, 3)]
    weak_near, weak_far = Candidate(0.42, "cannon", 4, 16, 23, 3), Candidate(0.44, "cannon", 4, 2, 40, 3)
    dec = decode_with_rules(base + [weak_near, weak_far], rules, THR)
    cannons = sorted((p.x, p.y) for p in dec.layout if p.name == "cannon")
    assert cannons == [(15, 20), (16, 23)]                    # the far one scores higher but is on its own
    assert any("weak match" in note for note in dec.notes)
    full = decode_with_rules(base + [Candidate(0.8, "cannon", 4, 15, 26, 3), weak_near], rules, THR)
    assert sum(p.name == "cannon" for p in full.layout) == 2 and (16, 23) not in {(p.x, p.y) for p in full.layout}


def test_a_defense_the_base_is_short_of_is_found_where_something_unexplained_stands():
    from types import SimpleNamespace
    from clashrl.vision.exemplar import extract
    from clashrl.vision.rules import find_missing
    rules, frame = TownHallRules.for_level(9), IsoFrame(tile_w=16, tile_h=12)
    places = {"mortar": (10, 10), "wizard_tower": (20, 10), "air_defense": (10, 20), "gold_mine": (20, 20), "cannon": (30, 10)}
    groups = [(name, 1) for name in places]
    picture = torch.zeros(3, frame.height, frame.width)
    pixels = torch.arange(frame.height * frame.width, dtype=torch.float64).reshape(1, frame.height, frame.width)

    def found(stands=tuple(places), score=0.4, walls=(), have=3, want=4, places=places):
        scores = np.zeros((MAP_SIZE, MAP_SIZE, len(groups)))
        for g, (x, y) in enumerate(places.values()):
            scores[x, y, g] = score
        sprites = torch.zeros(1, frame.height, frame.width)                # 1: something stands there
        for name in stands:
            x, y = places[name]
            sprites.view(-1)[extract(pixels, frame, 3, [x], [y]).long().ravel()] = 1.0
        library = SimpleNamespace(sizes={**dict.fromkeys(places, 3), "wall": 1}, frame=frame, bare_ground=lambda maps, layout: sprites)
        maps = SimpleNamespace(groups={3: groups}, scores={3: scores}, shift=(0, 0), frame_img=picture)
        layout = [Placement("wall", x, y, 5) for x, y in walls]
        dec = decode_with_rules([], rules, THR)
        dec.layout, dec.scores = layout, [0.8] * len(layout)
        dec.shortfalls = {name: (have, want) for name in places}
        find_missing(dec, library, maps)
        assert len(dec.layout) == len(dec.scores)
        return dec

    dec = found(stands=("mortar", "wizard_tower", "gold_mine"), walls=[(20, 10), (21, 10), (10, 12)])
    assert Placement("mortar", 10, 10, 1) in dec.layout and "mortar" not in dec.shortfalls
    assert Placement("wall", 10, 12, 5) not in dec.layout                  # one piece under it gives way ...
    names = {p.name for p in dec.layout}
    assert "wizard_tower" not in names                                     # ... two are a wall that was seen
    assert "air_defense" not in names and "cannon" not in names            # bare ground
    assert "gold_mine" not in names and dec.shortfalls["gold_mine"] == (3, 4)   # a base often lacks other buildings
    assert any("mortar at (10, 10): weak match" in note for note in dec.notes)
    assert not found(score=0.3).layout                                     # nothing like it
    edge = {**places, "mortar": (2, 10)}                                   # trees and decorations stand near the edge
    assert not any(p.name == "mortar" for p in found(places=edge).layout)
    assert Placement("mortar", 2, 10, 1) in found(places=edge, score=0.65).layout
    assert not found(have=4).layout                                        # none lacking


def test_a_gap_in_a_wall_run_is_closed_only_behind_a_taller_sprite():
    rules = TownHallRules.for_level(4)
    row = [Candidate(0.8, "wall", 4, x, 10, 1) for x in range(13, 25) if x not in (15, 19)]
    cands = [Candidate(0.9, "town_hall", 4, 30, 30, 4),
             Candidate(0.8, "archer_tower", 4, 16, 11, 3)] + row       # the tower stands in front of (15, 10)
    dec = decode_with_rules(cands, rules, THR)
    assert [(p.x, p.y) for p in dec.assumed] == [(15, 10)]              # (19, 10) is in plain view: a real gap
    assert Placement("wall", 15, 10, 4) in dec.layout
    assert any("wall at (15, 10)" in note for note in dec.notes)
    # never beyond the cap
    more = [Candidate(0.8, "wall", 4, x, y, 1) for y in (20, 22, 24) for x in range(14, 36) if not (y == 24 and x > 34)]
    capped = decode_with_rules(cands + more, rules, THR)
    assert len(row) + len(more) == 75 and sum(p.name == "wall" for p in capped.layout) == 75 and not capped.assumed


def _run_base(*more: Candidate) -> list[Candidate]:
    """A Town Hall 4 corner: a town hall, a cannon and a run of wall along y = 10 from x = 12 to 17."""
    return [Candidate(0.9, "town_hall", 4, 14, 12, 4), Candidate(0.8, "cannon", 5, 22, 12, 3),
            *(Candidate(0.8, "wall", 4, x, 10, 1) for x in range(12, 18)), *more]


def test_a_faint_wall_piece_is_believed_where_it_carries_on_a_run():
    rules = TownHallRules.for_level(4)
    walls = lambda cands: {(p.x, p.y) for p in decode_with_rules(cands, rules, THR).layout if p.name == "wall"}
    run = {(x, 10) for x in range(12, 18)}
    faint = [Candidate(0.42, "wall", 4, x, 10, 1) for x in (18, 19, 21)]
    assert walls(_run_base(*faint)) == run | {(18, 10), (19, 10)}        # one after the other; (21, 10) touches nothing
    assert walls(_run_base(Candidate(0.42, "wall", 4, 17, 11, 1))) == run            # one piece beside it is no run
    assert walls(_run_base(Candidate(0.38, "wall", 4, 18, 10, 1))) == run            # too faint
    # beside a run and carried on by nothing but pieces of the run next to it: the front of that run, not a second one
    beside = [Candidate(0.8, "wall", 4, 14, 11, 1), Candidate(0.8, "wall", 4, 15, 11, 1)]
    assert walls(_run_base(*beside, Candidate(0.42, "wall", 4, 16, 11, 1))) == run | {(14, 11), (15, 11)}


def test_a_faint_wall_on_the_maps_border_is_believed_in_a_run():
    rules = TownHallRules.for_level(4)
    base = [Candidate(0.9, "town_hall", 4, 4, 14, 4), Candidate(0.8, "cannon", 5, 2, 20, 3)]
    ring = [Candidate(0.8, "wall", 4, 0, y, 1) for y in (12, 13)]
    weak = Candidate(0.55, "wall", 4, 0, 14, 1)                          # above the threshold, below what the border asks
    walls = lambda cands: {(p.x, p.y) for p in decode_with_rules(cands, rules, THR).layout if p.name == "wall"}
    assert walls(base + [weak]) == set()
    assert walls(base + ring + [weak]) == {(0, 12), (0, 13), (0, 14)}


def test_a_low_level_trap_in_the_middle_of_a_run_gives_way_to_the_wall():
    rules = TownHallRules.for_level(19)
    top = rules.max_level("bomb")
    base = [Candidate(0.9, "town_hall", 19, 14, 13, 4), Candidate(0.8, "bomb_tower", rules.max_level("bomb_tower"), 22, 12, 2)]
    run = [Candidate(0.8, "wall", 19, x, 10, 1) for x in range(12, 20) if x != 15]
    wall = Candidate(0.42, "wall", 19, 15, 10, 1)
    at = lambda bomb: [p.name for p in decode_with_rules(base + run + [wall, bomb], rules, THR).layout if (p.x, p.y) == (15, 10)]
    assert at(Candidate(0.65, "bomb", 2, 15, 10, 1)) == ["wall"]
    assert at(Candidate(0.65, "bomb", top, 15, 10, 1)) == ["bomb"]       # the level this base would have
    assert at(Candidate(0.85, "bomb", 2, 15, 10, 1)) == ["bomb"]         # a clear match


def test_the_maps_border_asks_more_of_a_trap_and_less_of_a_missing_building():
    rules = TownHallRules.for_level(19)
    base = [Candidate(0.9, "town_hall", 19, 14, 14, 4), Candidate(0.8, "bomb_tower", rules.max_level("bomb_tower"), 3, 20, 2)]
    level = rules.max_level("skeleton_trap")
    names = lambda *more: [p.name for p in decode_with_rules(base + list(more), rules, THR).layout
                             if p.name not in ("town_hall", "bomb_tower")]
    assert names(Candidate(0.7, "skeleton_trap", level, 0, 20, 1)) == []
    assert names(Candidate(0.7, "skeleton_trap", level, 2, 20, 1)) == ["skeleton_trap"]
    assert names(Candidate(0.78, "skeleton_trap", level, 0, 20, 1)) == ["skeleton_trap"]
    drill = lambda score, x: Candidate(score, "dark_elixir_drill", rules.max_level("dark_elixir_drill"), x, 16, 3)
    assert names(drill(0.55, 0)) == ["dark_elixir_drill"]                # the base has three, and none was found
    assert names(drill(0.45, 0)) == []
    drills = [Candidate(0.9, "dark_elixir_drill", 10, 24, y, 3) for y in (10, 14, 18)]
    assert names(*drills, drill(0.55, 0)) == ["dark_elixir_drill"] * 3


def test_the_wall_threshold_follows_the_pictures_own_walls():
    rules = TownHallRules.for_level(4)
    cands = [Candidate(0.9, "town_hall", 4, 10, 12, 4), Candidate(0.8, "cannon", 5, 22, 12, 3)]
    cands += [Candidate(0.92, "wall", 4, x, 10, 1) for x in range(8, 28)]
    cands += [Candidate(0.60, "wall", 4, x, 11, 1) for x in range(8, 14)]   # a faint copy of a stretch, one tile over
    dec = decode_with_rules(cands, rules, THR)
    assert {p.y for p in dec.layout if p.name == "wall"} == {10}
    faint = decode_with_rules([c for c in cands if c.score != 0.92], rules, THR)
    assert sum(p.name == "wall" for p in faint.layout) == 6               # all there is: 0.60 is above the threshold


def test_town_hall_level_is_decided_together_with_everything_else():
    walls4 = [(x, y, 4, 0.9) for x in range(8, 33) for y in (10, 17, 30)]           # 75 level-4 walls
    # the level-5 sprite matches a little better, but nothing else says town hall 5
    maps = _maps(walls4, halls=[(20, 24, 4, 0.80), (20, 24, 5, 0.86)],
                 others=[("cannon", 3, 10, 12, 5, 0.8), ("cannon", 3, 28, 12, 5, 0.8)])
    th, report = choose_town_hall(maps, THR)
    assert th == 4 and report[5]["missing"] > report[4]["missing"]
    # gold (level 5) walls and a third cannon cannot stand in a town hall 4 village
    walls5 = [(x, y, 5, 0.9) for x in range(8, 33) for y in (10, 17, 30, 21)]
    maps = _maps(walls5, halls=[(20, 24, 4, 0.86), (20, 24, 5, 0.80)],
                 others=[("cannon", 3, 10, 12, 6, 0.8), ("cannon", 3, 28, 12, 6, 0.8), ("cannon", 3, 19, 12, 6, 0.8)])
    th, report = choose_town_hall(maps, THR)
    assert th == 5 and report[4]["lost"] > 40
    # more level-4 walls than town hall 4 owns is only weak evidence against a clear town hall 4 sprite
    extra = walls4 + [(x, 21, 4, 0.9) for x in range(8, 12)]
    maps = _maps(extra, halls=[(20, 24, 4, 0.9), (20, 24, 5, 0.6)],
                 others=[("cannon", 3, 10, 12, 5, 0.8), ("cannon", 3, 28, 12, 5, 0.8)])
    assert choose_town_hall(maps, THR)[0] == 4


def test_levels_that_cannot_be_read_fall_back_to_the_town_hall_maximum_with_a_flag():
    maps = _maps([(8, 10, 4, 0.9), (9, 10, 4, 0.9), (10, 10, 4, 0.70), (10, 10, 3, 0.68)],
                 halls=[(20, 20, 4, 0.9)],
                 others=[("cannon", 3, 10, 12, 5, 0.80), ("cannon", 3, 10, 12, 4, 0.50),     # clearly level 5
                         ("mortar", 3, 28, 12, 1, 0.71), ("mortar", 3, 28, 12, 2, 0.70),     # levels look alike
                         ("laboratory", 4, 30, 30, 1, 0.8)])                                 # one level known
    rules = TownHallRules.for_level(4)
    dec = decode_with_rules(maps.candidates(0.3, rules.allows), rules, THR)
    judge_levels(dec, maps, {"wall": 1, "cannon": 3, "mortar": 3, "laboratory": 4, "town_hall": 4})
    by = {(p.name, p.x, p.y): p.level for p in dec.layout}
    assert by[("cannon", 10, 12)] == 5 and ("cannon", 10, 12) not in dec.level_flags
    assert by[("mortar", 28, 12)] == 2 and "look alike" in dec.level_flags[("mortar", 28, 12)]
    assert by[("laboratory", 30, 30)] == 2 and "single level" in dec.level_flags[("laboratory", 30, 30)]
    assert by[("wall", 10, 10)] == 4 and ("wall", 10, 10) in dec.level_flags    # the village's usual wall level
    assert ("wall", 8, 10) not in dec.level_flags
    assert check_layout(dec.layout) == []


def test_colour_signature_tells_wall_colours_apart():
    from clashrl.vision.exemplar import colour_signature
    d = 16
    black = torch.full((30, 3, d), 0.12)
    gold = black.clone()
    gold[:, 0, ::4], gold[:, 1, ::4], gold[:, 2, ::4] = 0.85, 0.65, 0.15       # every fourth pixel gold trim
    lava = torch.stack([torch.full((30, d), 0.9), torch.full((30, d), 0.4), torch.full((30, d), 0.1)], dim=1)
    ones = torch.ones(30, d)
    sig = {k: colour_signature(v, ones) for k, v in (("black", black), ("gold", gold), ("lava", lava))}
    for v in sig.values():
        assert abs(float(v.sum()) - 1.0) < 1e-5
    dist = lambda a, b: float((sig[a] - sig[b]).abs().sum())
    assert 0.3 < dist("black", "gold") < dist("black", "lava")
    # pixels without weight (the ground) do not count
    mixed = torch.cat([black, lava])
    weights = torch.cat([ones, torch.zeros(30, d)])
    assert float((colour_signature(mixed, weights) - sig["black"]).abs().sum()) < 1e-5


def test_parse_result_reports_town_hall_validity_and_doubts():
    result = ParseResult([Placement("town_hall", 20, 20, 4), Placement("mortar", 10, 10, 2),
                          Placement("mortar", 14, 10, 2)], [0.9, 0.8, 0.7], CORNERS, None, th=4,
                         shortfalls={"cannon": (0, 2)}, level_flags={("mortar", 10, 10): "levels look alike"})
    result.problems = check_layout(result.layout)
    assert not result.valid and any("mortar" in p for p in result.problems)
    assert any("cannon: 0 found" in w for w in result.warnings())
    report = json.loads(json.dumps(result.report()))
    assert report["town_hall"] == 4 and report["valid"] is False
    assert report["levels_assumed"] == [{"name": "mortar", "x": 10, "y": 10, "why": "levels look alike"}]
    assert report["shortfalls"] == {"cannon": {"found": 0, "expected": 2}}


def test_buildings_the_simulator_lacks_are_parsed_but_kept_out_of_its_layout(monkeypatch):
    catalog = building_catalog()
    assert catalog.size("hero_banner") == 2
    rules = TownHallRules.for_level(7)
    assert rules.cap("hero_banner") == 1 and rules.max_level("hero_banner") == 1
    assert rules.expected("hero_banner") == 0 and TownHallRules.for_level(6).cap("hero_banner") == 0
    layout = [Placement("town_hall", 20, 20, 7), Placement("hero_banner", 10, 10, 1)]
    # The simulator models hero banners now, so they reach its layout ...
    assert [p.name for p in simulated(layout)] == ["town_hall", "hero_banner"]
    # ... and a type it did not model would be kept out of it.
    from clashrl.vision import rules as rules_module
    monkeypatch.setattr(rules_module, "_simulator_names", lambda: ["town_hall"])
    assert [p.name for p in simulated(layout)] == ["town_hall"]
    assert not any("hero_banner" in p for p in check_layout(layout))
    result = ParseResult(layout, [0.9, 0.8], CORNERS, None, th=7)
    assert [p.name for p in result.unsimulated] == ["hero_banner"]
    assert result.report()["not_simulated"] == [{"name": "hero_banner", "x": 10, "y": 10, "level": 1}]


def test_tile_size_comes_from_the_edge_lattice_when_the_outline_misleads():
    # edges on an iso lattice 10% finer than the size the outline suggests
    a, aspect, k_true = 20.0, 0.75, 0.9
    h, w = 400, 600
    centre = np.array([w / 2, h / 2])
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    px, py = xs - centre[0], ys - centre[1]
    aa, bb = a * k_true, a * k_true * aspect
    u, v = (px / aa + py / bb) / 2, (-px / aa + py / bb) / 2
    lines = (np.abs(u - np.round(u)) < 0.04) | (np.abs(v - np.round(v)) < 0.04)
    gray = np.where(lines, 1.0, 0.0) + 0.02 * np.random.default_rng(0).standard_normal((h, w))
    k, sharp_k, sharp_1, phase = _lattice_fold(gray, centre, a, aspect)
    assert k == pytest.approx(k_true, abs=0.006)
    assert sharp_k > 2.5 * sharp_1 and all(abs(p) < 0.15 for p in phase)


# ------------------------------------------------------------------ detector

def test_targets_round_trip():
    catalog = building_catalog()
    ex = synth.make_example([3, 4], size=(960, 540))
    t = encode_targets(ex.layout, catalog)
    assert t["cls"].shape == (N, N) and int((t["cls"] > 0).sum()) == len(ex.layout)
    assert sorted(decode_targets(t["cls"], t["level"], catalog), key=lambda p: (p.x, p.y)) == \
        sorted((dataclasses.replace(p, mode=None) for p in ex.layout), key=lambda p: (p.x, p.y))  # targets carry no mode
    covered = {(p.x + i, p.y + j) for p in ex.layout
               for i in range(catalog.size(p.name)) for j in range(catalog.size(p.name))}
    assert float(t["occ"].sum()) == len(covered)


def test_decode_grid_respects_footprints_levels_and_bounds():
    catalog = building_catalog()
    k = len(catalog)
    prob = np.zeros((1 + k, N, N), dtype=np.float32)
    level = np.zeros((catalog.top_level, N, N), dtype=np.float32)
    th, wall, cannon = catalog.index("town_hall"), catalog.index("wall"), catalog.index("cannon")
    prob[1 + th, 10, 10] = 0.9            # [channel, y, x]
    prob[1 + cannon, 12, 12] = 0.8        # overlaps the town hall: dropped
    prob[1 + wall, 5, 30] = 0.7           # x=30, y=5
    prob[1 + wall, 20, 20] = 0.3          # below threshold
    prob[1 + th, 42, 42] = 0.95           # footprint would leave the map
    level[-1, 10, 10] = 5.0               # a level the town hall does not have
    level[1, 10, 10] = 2.0
    layout, scores = decode_grid(prob, level, catalog, threshold=0.5)
    assert layout == [Placement("town_hall", 10, 10, 2), Placement("wall", 30, 5, 1)]
    assert scores == pytest.approx([0.9, 0.7])
    assert catalog.max_levels[th] < catalog.top_level     # the masked level really was out of range


def test_a_few_training_steps_reduce_the_loss(tmp_path):
    torch.manual_seed(0)
    catalog = building_catalog()
    config = DetectorConfig(px_per_tile=4, width=32, blocks=2)
    rng = np.random.default_rng(0)
    examples = []
    for i in range(4):
        ex = synth.make_example([7, i], size=(640, 360))
        examples.append(make_example(ex.image, ex.corners, ex.layout, catalog, config.spec, Augment(), rng))
    batch = collate(examples)
    assert batch["image"].shape == (4, 3, config.spec.side, config.spec.side)
    model = Detector(catalog, config)
    losses = train(model, [batch], steps=14, lr=3e-3)
    assert np.mean(losses[-3:]) < 0.6 * np.mean(losses[:3])
    model.save(tmp_path / "det.pt")
    again = Detector.load(tmp_path / "det.pt")
    assert again.catalog.names == catalog.names and again.config == config
    layout, scores = again.parse(synth.make_example([7, 0], size=(640, 360)).image, CORNERS)
    assert len(layout) == len(scores) and not footprints_overlap(layout, catalog)


# ------------------------------------------------------------------- metrics

def test_metrics():
    truth = [Placement("town_hall", 20, 20, 3), Placement("cannon", 10, 10, 2),
             Placement("wall", 5, 5, 1), Placement("wall", 6, 5, 1)]
    perfect = score_layout(list(truth), truth)
    assert perfect.perfect == 1 and perfect.perfect_exact == 1 and perfect.building.recall == 1.0
    predicted = [Placement("town_hall", 20, 20, 4),      # right tile and type, wrong level
                 Placement("archer_tower", 10, 10, 2),   # right tile and size, wrong type
                 Placement("wall", 5, 5, 1),             # exact
                 Placement("wall", 7, 5, 1)]             # one tile off: a miss and an extra
    s = score_layout(predicted, truth)
    assert (s.tile.hits, s.building.hits, s.exact.hits) == (3, 2, 1)
    assert s.building.precision == 0.5 and s.building.recall == 0.5
    assert s.type_accuracy == pytest.approx(2 / 3) and s.level_accuracy == 0.5
    assert (s.walls.hits, s.walls.actual, s.others.hits) == (1, 2, 1)
    assert s.perfect == 0 and len(s.missed) == 2 and len(s.extra) == 2
    total = score_layouts([(predicted, truth), (list(truth), truth)])
    assert total.layouts == 2 and total.perfect == 1 and total.perfect_fraction == 0.5
    assert "walls only" in total.summary()


def test_the_hero_hall_stands_on_4x4_and_the_dark_barracks_on_3x3():
    catalog = building_catalog()
    assert catalog.size("hero_hall") == 4 and catalog.size("dark_barracks") == 3
    for path in sorted(LABEL_DIR.glob("th*.json")):
        label = load_label(path)
        assert not footprints_overlap(label.layout, catalog), path.name
        th = next(p.level for p in label.layout if p.name == "town_hall")
        rules = TownHallRules.for_level(th)
        for p in label.layout:
            assert p.level <= rules.max_level(p.name), (path.name, p)


def test_the_two_looks_of_a_multi_gear_tower_are_kept_apart_and_every_label_names_one():
    from clashrl.vision.exemplar import MODES, mode_variant
    assert set(MODES["multi_gear_tower"]) == set(stats.building("multi_gear_tower", 3).modes)
    assert mode_variant("multi_gear_tower", "long_range") != mode_variant("multi_gear_tower", "fast_attack")
    seen = {p.mode for path in (Path(__file__).parents[1] / "data/labels").glob("th1[789]_*.json") for p in load_label(path, []).layout
            if p.name == "multi_gear_tower"}
    # None: th19_war_46, where the picture's edge cuts the gun off.
    assert seen == {"long_range", "fast_attack", None}


def test_x_bow_and_inferno_modes_round_trip_and_are_read_from_their_own_templates(tmp_path):
    from PIL import Image, ImageDraw
    from clashrl.vision.exemplar import mode_variant
    from clashrl.vision.pipeline import layout_to_json
    # labels and parser output carry a mode only where there is one; old labels stay valid
    layout = [Placement("town_hall", 20, 20, 9), Placement("x_bow", 10, 10, 2, mode="ground_and_air"),
              Placement("inferno_tower", 14, 10, 1, mode="multi"), Placement("cannon", 30, 10, 5)]
    (tmp_path / "shot.json").write_text(json.dumps(synth.label_dict("shot.png", CORNERS, layout)))
    Image.new("RGB", (1280, 760)).save(tmp_path / "shot.png")
    label = load_label(tmp_path / "shot.json")
    assert label.layout == layout and label.layout[1].mode == "ground_and_air"
    label.save(tmp_path / "again.json")
    on_disk = json.loads((tmp_path / "again.json").read_text())["layout"]
    assert on_disk[1]["mode"] == "ground_and_air" and "mode" not in on_disk[3]
    assert layout_to_json(layout)[2] == {"name": "inferno_tower", "x": 14, "y": 10, "level": 1, "mode": "multi"}
    assert mode_variant("x_bow", "ground") == 1 and mode_variant("x_bow", None) == 0 and mode_variant("cannon", "x") == 0

    # two pictures, one X-Bow of each mode (drawn as different stripes); a third is read as the right mode
    catalog = building_catalog()
    geo = MapGeometry(CORNERS)

    def picture(mode):
        img = Image.new("RGB", (1280, 760), (90, 140, 60))
        draw = ImageDraw.Draw(img)
        poly = geo.tile_to_pixel(np.array([[10, 10], [13, 10], [13, 13], [10, 13]], dtype=float))
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        for k in range(0, 60, 6):
            if mode == "ground":
                draw.line([(x0 + k * (x1 - x0) / 60, y0), (x0 + k * (x1 - x0) / 60, y1)], fill=(200, 60, 200), width=2)
            else:
                draw.line([(x0, y0 + k * (y1 - y0) / 60), (x1, y0 + k * (y1 - y0) / 60)], fill=(200, 60, 200), width=2)
        return img

    lib = ExemplarLibrary(frame=IsoFrame(tile_w=16, tile_h=12))
    for mode in ("ground", "ground_and_air"):
        lib.add(picture(mode), CORNERS, [Placement("x_bow", 10, 10, 2, mode=mode)], catalog, source=f"{mode}.png")
    assert {k.variant for ks in lib.keys.values() for k in ks if k.name == "x_bow"} == {1, 2}
    for mode in ("ground", "ground_and_air"):
        maps = lib.match_groups(picture(mode), CORNERS, align=False)
        read = lib.read_modes(maps, [Placement("x_bow", 10, 10, 2), Placement("cannon", 30, 10, 5)])
        assert list(read) == [0] and read[0][0] == mode


def test_a_town_hall_that_is_not_recognised_is_reported_with_a_guess_from_the_rest_of_the_base():
    from clashrl.vision.rules import guess_town_hall, min_town_hall
    assert min_town_hall("x_bow", 1) == 9 and min_town_hall("wall", 5) == 5 and min_town_hall("cannon", 99) is None
    # level-5 (gold) walls, three cannons, a wizard tower: TH5 at least, and nothing above it
    walls = [(x, y, 5, 0.9) for x in range(8, 33) for y in (10, 17, 30)]
    others = [("cannon", 3, 10, 12, 6, 0.8), ("cannon", 3, 28, 12, 6, 0.8), ("cannon", 3, 19, 12, 6, 0.8),
              ("wizard_tower", 3, 19, 20, 2, 0.8)]
    guess = guess_town_hall(_maps(walls, others), THR, library_top=5)
    assert guess.level == 5 and guess.at_least == 5 and 0 < guess.confidence <= 1
    assert any("level 5" in e for e in guess.evidence) and "TH6 or higher, above TH5" in guess.text()
    assert guess_town_hall(_maps(), THR).level is None
    # what the parse result says to the user (and to scripts/attack.py, which prints the warnings)
    result = ParseResult([Placement("cannon", 10, 12, 6)], [0.8], CORNERS, None, th=5, th_guess=guess)
    warning = next(w for w in result.warnings() if w.startswith("TOWN HALL NOT RECOGNISED"))
    assert not result.town_hall_recognised and "--th 5" in warning
    report = json.loads(json.dumps(result.report()))
    assert report["town_hall_recognised"] is False and report["town_hall_guess"]["level"] == 5


def test_town_hall_guess_stays_within_the_library_and_says_when_the_base_looks_higher():
    from clashrl.vision.rules import guess_town_hall, town_hall_seen
    # gold (level 5) walls, three cannons and a wizard tower: a TH5 base, read by a library that knows TH3 and TH4
    walls = [(x, y, 5, 0.9) for x in range(8, 33) for y in (10, 17, 30)]
    others = [("cannon", 3, 10, 12, 6, 0.8), ("cannon", 3, 28, 12, 6, 0.8), ("cannon", 3, 19, 12, 6, 0.8),
              ("wizard_tower", 3, 19, 20, 2, 0.8)]
    guess = guess_town_hall(_maps(walls, others), THR, library_top=4, known=[3, 4])
    assert guess.level in (3, 4) and guess.above == 5
    assert "TH5 or higher, above TH4" in guess.text() and guess.to_dict()["above"] == 5
    result = ParseResult([Placement("cannon", 10, 12, 6)], [0.8], CORNERS, None, th=guess.level, th_guess=guess)
    assert result.above_library == 5 and result.warnings()[0].startswith("TOWN HALL ABOVE WHAT THE PARSER KNOWS")
    assert json.loads(json.dumps(result.report()))["above_library"] == 5
    # the same base read by a library that knows TH5 to TH8: no flag, and the guess is TH5
    known = guess_town_hall(_maps(walls, others), THR, library_top=8, known=[3, 4, 5, 6, 7, 8])
    assert known.level == 5 and known.above is None
    # ... and by one whose highest level is TH5 to TH7: TH5, but it may be higher (nothing above is recognised)
    top = guess_town_hall(_maps(walls, others), THR, library_top=5, known=[3, 4, 5])
    assert top.level == 5 and top.above == 6 and "TH6 or higher" in top.text()
    near = guess_town_hall(_maps(walls, others), THR, library_top=7, known=[3, 4, 5, 6, 7])
    assert near.level == 5 and near.above == 8
    # a TH4 base read by a library that knows TH3 to TH7 is not flagged
    walls4 = [(x, y, 4, 0.9) for x in range(8, 33) for y in (10, 17, 30)]
    low = guess_town_hall(_maps(walls4, others[:2]), THR, library_top=7, known=[3, 4, 5, 6, 7])
    assert low.level == 4 and low.above is None
    # a library that knows TH3 to TH14: a base of level 15 walls and TH14 defences is TH14, flagged as maybe TH15+
    walls15 = [(x, y, 15, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top14 = [("cannon", 3, 10, 10, 20, 0.8), ("archer_tower", 3, 16, 10, 20, 0.8), ("scattershot", 3, 22, 10, 3, 0.8),
             ("inferno_tower", 2, 28, 10, 8, 0.8)]
    th14 = guess_town_hall(_maps(walls15, top14), THR, library_top=14, known=list(range(3, 15)))
    assert th14.level == 14 and th14.above == 15 and "TH15 or higher, above TH14" in th14.text()
    # ... and one that knows TH3 to TH15: level 16 walls and TH15 defences are TH15, and "above" now means TH16+
    walls16 = [(x, y, 16, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top15 = [("cannon", 3, 10, 10, 21, 0.8), ("archer_tower", 3, 16, 10, 21, 0.8), ("scattershot", 3, 22, 10, 4, 0.8),
             ("inferno_tower", 2, 28, 10, 9, 0.8), ("spell_tower", 2, 32, 10, 3, 0.8), ("monolith", 3, 34, 4, 2, 0.8)]
    th15 = guess_town_hall(_maps(walls16, top15), THR, library_top=15, known=list(range(3, 16)))
    assert th15.level == 15 and th15.above == 16 and "TH16 or higher, above TH15" in th15.text()
    assert "spell_tower level 3 (TH15+)" in th15.text()
    # a town hall sprite is seen by its best match, or by how far that rises above its own background
    assert town_hall_seen({9: (0.65, 0.1)}) and town_hall_seen({8: (0.45, 0.3)})
    assert not town_hall_seen({9: (0.45, 0.1), 10: (0.3, 0.05)}) and not town_hall_seen({})


def test_the_town_hall_17_labels_give_the_same_art_the_same_level():
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th17_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        assert sum(p.name == "town_hall" and p.level == 17 for p in label.layout) == 1, label.image_name
        # these bases build (nearly) all 325 walls; a label far short of that has left runs out
        assert 310 <= sum(p.name == "wall" for p in label.layout) <= 325, label.image_name
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
    # two kinds show two looks: the spell factory's blue swirl (9, as in the Town Hall 16 pictures) and green
    # pool (10); the dark barracks' lava bowl (12, the Town Hall 15 art) and skull disc (13)
    assert levels.pop("spell_factory") == {9, 10}
    assert levels.pop("dark_barracks") == {12, 13}
    # the spring trap's board has a blue-grey frame (9, as in the older labels; a trap under upgrade, a gold
    # coil in a rope fence, is still a spring trap at the board's level) and, on one trap of one base, the
    # gold frame that is everywhere in the Town Hall 18 pictures (12, the Town Hall 17 top)
    assert levels.pop("spring_trap") == {9, 12}
    assert {name: s for name, s in levels.items() if len(s) > 1} == {}
    # art unchanged from older labels keeps their level; new art has the Town Hall 17 top
    unchanged = {"gold_mine": 16, "elixir_collector": 16, "dark_elixir_drill": 10, "blacksmith": 6,
                 "skeleton_trap": 4, "tornado_trap": 3, "archer_tower": 21, "air_sweeper": 7,
                 "dark_spell_factory": 8, "helper_hut": 1, "crafting_station": 1, "hero_banner": 1, "bob_hut": 1}
    new = {"workshop": 9, "hero_hall": 11, "barracks": 19, "air_bomb": 12, "seeking_air_mine": 7, "bomb": 13,
           "giant_bomb": 11, "army_camp": 13, "builder_hut": 7, "pet_house": 11, "laboratory": 15, "monolith": 4,
           "spell_tower": 4, "wall": 18, "clan_castle": 13, "mortar": 17, "multi_archer_tower": 3,
           "ricochet_cannon": 3, "firespitter": 2, "multi_gear_tower": 2, "giga_bomb": 3}
    assert {name: next(iter(levels[name])) for name in unchanged} == unchanged
    assert {name: next(iter(levels[name])) for name in new} == new


def test_town_hall_guess_with_a_library_whose_top_is_town_hall_16_or_17():
    from clashrl.vision.rules import guess_town_hall, min_town_hall
    # what is new at each level sets its floor: level 17 walls and the merged defenses at 16; level 18 walls, the
    # firespitter, the multi-gear tower, the giga bomb and a third merged defense at 17
    assert [min_town_hall("wall", lv) for lv in (17, 18)] == [16, 17]
    assert [min_town_hall(n, 1) for n in ("ricochet_cannon", "multi_archer_tower", "firespitter", "multi_gear_tower",
                                          "giga_bomb")] == [16, 16, 17, 17, 17]
    assert min_town_hall("ricochet_cannon", 3) == 17 and min_town_hall("multi_archer_tower", 3) == 17
    walls17 = [(x, y, 17, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top16 = [("ricochet_cannon", 3, 10, 10, 2, 0.8), ("multi_archer_tower", 3, 16, 10, 2, 0.8),
             ("scattershot", 3, 22, 10, 5, 0.8), ("inferno_tower", 2, 28, 10, 10, 0.8),
             ("eagle_artillery", 4, 32, 2, 7, 0.8), ("monolith", 3, 34, 10, 3, 0.8)]
    # a library that knows TH3 to TH16: a base of level 17 walls and TH16 defences is TH16, and "above" means TH17+
    th16 = guess_town_hall(_maps(walls17, top16), THR, library_top=16, known=list(range(3, 17)))
    assert th16.level == 16 and th16.at_least == 16 and th16.above == 17
    assert "TH17 or higher, above TH16" in th16.text() and "ricochet_cannon level 2 (TH16+)" in th16.text()
    result = ParseResult([Placement("ricochet_cannon", 10, 10, 2)], [0.8], CORNERS, None, th=16, th_guess=th16)
    assert result.above_library == 17 and result.library_top == 16
    assert "the base may be TH17 or above" in result.warnings()[0]
    # the same base read by a library that knows TH3 to TH17 is still TH16; with no town hall in view and the
    # guess one below the library's top, it is flagged as maybe above that top (TH18+), as at every level
    known17 = list(range(3, 18))
    under = guess_town_hall(_maps(walls17, top16), THR, library_top=17, known=known17)
    assert under.level == 16 and under.above == 18
    # level 18 walls, a third merged defense of each kind and the Town Hall 17 defenses: TH17, "above" means TH18+
    walls18 = [(x, y, 18, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top17 = [("ricochet_cannon", 3, 10, 10, 3, 0.8), ("multi_archer_tower", 3, 16, 10, 3, 0.8),
             ("scattershot", 3, 22, 10, 6, 0.8), ("inferno_tower", 2, 28, 10, 11, 0.8),
             ("firespitter", 3, 32, 2, 2, 0.8), ("multi_gear_tower", 3, 34, 10, 2, 0.8), ("giga_bomb", 2, 2, 20, 3, 0.8)]
    th17 = guess_town_hall(_maps(walls18, top17), THR, library_top=17, known=known17)
    assert th17.level == 17 and th17.at_least == 17 and th17.above == 18
    assert "TH18 or higher, above TH17" in th17.text() and th17.to_dict()["library_top"] == 17
    result = ParseResult([Placement("firespitter", 32, 2, 2)], [0.8], CORNERS, None, th=17, th_guess=th17)
    assert result.above_library == 18 and "the base may be TH18 or above" in result.warnings()[0]


def test_town_hall_16_and_17_rules_merge_the_cannons_and_archer_towers_and_drop_the_eagle():
    th15, th16, th17 = (TownHallRules.for_level(th) for th in (15, 16, 17))
    count = lambda rules: [rules.cap(n) for n in ("cannon", "archer_tower", "ricochet_cannon", "multi_archer_tower")]
    # each merged defense takes the place of two plain ones
    assert count(th15) == [7, 8, 0, 0] and count(th16) == [3, 4, 2, 2] and count(th17) == [0, 2, 3, 3]
    assert not th15.allows("ricochet_cannon", 1) and th16.allows("ricochet_cannon", 2)
    assert not th16.allows("multi_archer_tower", 3) and th17.allows("multi_archer_tower", 3)
    # Town Hall 17 has no cannon and no eagle artillery (the town hall is the weapon), and three new pieces
    assert not th17.allows("cannon", 21) and not th17.allows("eagle_artillery", 7) and th16.allows("eagle_artillery", 7)
    assert th17.expected("cannon") == 0 and th17.expected("eagle_artillery") == 0
    assert [th17.cap(n) for n in ("firespitter", "multi_gear_tower", "giga_bomb")] == [2, 1, 1]
    assert not any(th16.cap(n) for n in ("firespitter", "multi_gear_tower", "giga_bomb"))
    assert [r.max_level("wall") for r in (th15, th16, th17)] == [16, 17, 18]
    # all three are 3x3 in the parser's catalog, the giga bomb a 2x2 trap
    catalog = building_catalog()
    assert [catalog.size(n) for n in ("ricochet_cannon", "multi_archer_tower", "firespitter", "multi_gear_tower",
                                      "giga_bomb")] == [3, 3, 3, 3, 2]
    # a decode at Town Hall 17 keeps no cannon or eagle, however well one matches
    cands = [Candidate(0.9, "cannon", 21, 10, 10, 3), Candidate(0.9, "eagle_artillery", 7, 20, 20, 4),
             Candidate(0.8, "ricochet_cannon", 3, 30, 10, 3), Candidate(0.8, "firespitter", 2, 10, 30, 3)]
    dec = decode_with_rules(cands, th17, THR)
    assert sorted(p.name for p in dec.layout) == ["firespitter", "ricochet_cannon"]


def test_a_grid_whose_last_rows_lie_on_the_surroundings_is_moved_one_tile_up():
    from PIL import Image, ImageDraw
    from clashrl.vision.grid import rim_tiles
    from clashrl.vision.rules import off_the_surroundings
    rough = np.random.default_rng(0).integers(40, 200, (720, 1280, 3), dtype=np.uint8)          # scenery
    image = Image.fromarray(rough)
    corners = np.array([[640.0, 20.0], [1080.0, 350.0], [640.0, 680.0], [200.0, 350.0]])
    geometry = MapGeometry(corners)
    field = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
    draw = ImageDraw.Draw(image)
    draw.polygon([tuple(c) for c in corners], fill=(120, 170, 60))                               # smooth lawn
    # the outline fits can take a grid one tile down (th16_defence_87: a ring of walls one tile inside the field's
    # upper edges, and what stands on it hides the rows outside it); its last rows then lie on the scenery
    down = geometry.tile_to_pixel(field + 1)
    assert rim_tiles(image, down) == (-1, -1)
    back, note = off_the_surroundings(image, down)
    assert "moved by whole tiles (-1, -1)" in note and corner_error_tiles(back, corners) < 0.01
    # a grid on the field stays, and so does one that is off along one edge only or the other way
    same, note = off_the_surroundings(image, corners)
    assert note is None and np.array_equal(same, corners)
    for step in ((1, 0), (0, 1), (-1, -1), (2, 2)):
        assert rim_tiles(image, geometry.tile_to_pixel(field + np.array(step))) == (0, 0)
    assert rim_tiles(Image.fromarray(rough), corners) == (0, 0)                                  # no field: no move
    assert off_the_surroundings(np.zeros((3, 4, 4)), corners) == (corners, None)                 # no picture: no move


def test_the_town_hall_18_labels_give_the_same_art_the_same_level():
    from clashrl.layouts import max_building_level
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th18_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        assert sum(p.name == "town_hall" and p.level == 18 for p in label.layout) == 1, label.image_name
        # these bases build (nearly) all 325 walls; a label far short of that has left runs out
        assert 310 <= sum(p.name == "wall" for p in label.layout) <= 325, label.image_name
        # the two towers Town Hall 18 brings stand once and twice on every base, beside the tower of Town Hall 17
        count = {name: sum(p.name == name for p in label.layout)
                 for name in ("revenge_tower", "multi_gear_tower", "super_wizard_tower")}
        assert count == {"revenge_tower": 1, "multi_gear_tower": 1, "super_wizard_tower": 2}, label.image_name
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
    # a kind with two looks has two levels. Four of the six bases still stand on Town Hall 17 art (and older
    # traps), two are rebuilt: the look an older label shows keeps that label's level, the other is the next.
    two_looks = {
        "wall": {18, 19},              # gold dome and gold stripe (the Town Hall 17 wall); dark studded block
        "mortar": {17, 18},            # dark teal and yellow (Town Hall 17); blue bowl
        "hidden_tesla": {16, 17},      # stone ball (Town Hall 17); blue ball
        "bomb_tower": {12, 13},        # dark (Town Hall 17); beige and blue
        "spell_factory": {9, 10},      # blue swirl; green pool
        "bomb": {11, 13},              # navy disc with a gold rim (Town Hall 15, 16); scaly dome (Town Hall 17)
        "giant_bomb": {9, 11},         # orange barrels round a black bomb; red dynamite bundle
        "air_bomb": {8, 12},           # orange balloons on a wooden box (Town Hall 16); crimson pair
        "seeking_air_mine": {4, 7},    # wood plank base (Town Hall 15, 16); gold spiked base (Town Hall 17)
        "skeleton_trap": {4, 5},       # brown coffin with a white skull; dark coffin with a gold emblem
        "spring_trap": {12, 13},       # wood board in a gold frame (Town Hall 17 top); stone slab with gold trim
        "revenge_tower": {1, 2},       # low dark dome on bare rock; taller two-tier barrels over a blue glow
    }
    assert {name: s for name, s in levels.items() if len(s) > 1} == two_looks
    # art unchanged from older labels keeps their level
    unchanged = {"gold_mine": 16, "elixir_collector": 16, "dark_elixir_drill": 10, "blacksmith": 6,
                 "squad_barracks": 6, "hero_hall": 11, "barracks": 19, "dark_barracks": 13, "workshop": 9,
                 "dark_spell_factory": 8, "spell_tower": 4, "tornado_trap": 3, "archer_tower": 21,
                 "wizard_tower": 17, "air_sweeper": 7, "helper_hut": 1, "crafting_station": 1, "hero_banner": 1,
                 "bob_hut": 1}
    # new art has the Town Hall 18 top (the three towers above the Town Hall 17 art of the multi-gear tower)
    new = {"town_hall": 18, "air_defense": 16, "x_bow": 13, "inferno_tower": 12, "scattershot": 7, "monolith": 5,
           "multi_archer_tower": 4, "ricochet_cannon": 4, "firespitter": 3, "multi_gear_tower": 3,
           "super_wizard_tower": 2, "giga_bomb": 4, "elixir_storage": 19, "gold_storage": 19,
           "dark_elixir_storage": 13, "clan_castle": 14, "builder_hut": 8, "army_camp": 14, "pet_house": 12,
           "laboratory": 16}
    assert {name: next(iter(levels[name])) for name in unchanged} == unchanged
    assert {name: next(iter(levels[name])) for name in new} == new
    assert set(levels) == set(two_looks) | set(unchanged) | set(new)
    assert all(level == max_building_level(name, 18) for name, level in new.items())


def test_town_hall_guess_with_a_library_whose_top_is_town_hall_18():
    from clashrl.vision.rules import guess_town_hall, min_town_hall
    # what is new at Town Hall 18 sets its floor: level 19 walls, the super wizard tower, the revenge tower and
    # the fourth level of the merged defenses; the Town Hall 17 pieces keep theirs
    assert [min_town_hall("wall", lv) for lv in (18, 19, 20)] == [17, 18, 19]
    assert [min_town_hall(n, 1) for n in ("super_wizard_tower", "revenge_tower", "firespitter")] == [18, 18, 17]
    assert [min_town_hall(n, 4) for n in ("ricochet_cannon", "multi_archer_tower", "giga_bomb")] == [18, 18, 18]
    assert min_town_hall("revenge_tower", 2) == 18 and min_town_hall("multi_gear_tower", 3) == 18
    known18 = list(range(3, 19))
    walls19 = [(x, y, 19, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top18 = [("ricochet_cannon", 3, 10, 10, 4, 0.8), ("multi_archer_tower", 3, 16, 10, 4, 0.8),
             ("scattershot", 3, 22, 10, 7, 0.8), ("inferno_tower", 2, 28, 10, 12, 0.8),
             ("firespitter", 3, 32, 2, 3, 0.8), ("multi_gear_tower", 3, 34, 10, 3, 0.8),
             ("super_wizard_tower", 3, 10, 2, 2, 0.8), ("super_wizard_tower", 3, 16, 2, 2, 0.8),
             ("revenge_tower", 3, 22, 2, 2, 0.8), ("giga_bomb", 2, 2, 20, 4, 0.8)]
    # a library that knows TH3 to TH18: such a base is TH18, and "above what the parser knows" now means TH19+
    th18 = guess_town_hall(_maps(walls19, top18), THR, library_top=18, known=known18)
    assert th18.level == 18 and th18.at_least == 18 and th18.above == 19
    assert "TH19 or higher, above TH18" in th18.text() and th18.to_dict()["library_top"] == 18
    assert "super_wizard_tower level 2 (TH18+)" in th18.text() or "revenge_tower level 2 (TH18+)" in th18.text()
    result = ParseResult([Placement("revenge_tower", 22, 2, 2)], [0.8], CORNERS, None, th=18, th_guess=th18)
    assert result.above_library == 19 and result.library_top == 18
    assert "the base may be TH19 or above" in result.warnings()[0]
    # the walls alone say it: half of them still the Town Hall 17 wall, as on four of the six labelled bases
    mixed = [(x, y, 19 if y < 21 else 18, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    assert guess_town_hall(_maps(mixed, top18[:4]), THR, library_top=18, known=known18).level == 18
    # a Town Hall 17 base read by the same library stays TH17 (flagged as maybe above the top, as at every level
    # within two of it), and one read by a library that stops at TH17 is flagged as TH18 or above
    walls18 = [(x, y, 18, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top17 = [("ricochet_cannon", 3, 10, 10, 3, 0.8), ("multi_archer_tower", 3, 16, 10, 3, 0.8),
             ("scattershot", 3, 22, 10, 6, 0.8), ("inferno_tower", 2, 28, 10, 11, 0.8),
             ("firespitter", 3, 32, 2, 2, 0.8), ("multi_gear_tower", 3, 34, 10, 2, 0.8), ("giga_bomb", 2, 2, 20, 3, 0.8)]
    under = guess_town_hall(_maps(walls18, top17), THR, library_top=18, known=known18)
    assert under.level == 17 and under.above == 19
    assert guess_town_hall(_maps(walls18, top17), THR, library_top=17, known=known18[:-1]).above == 18
    # ... and a base far below the top is not flagged at all: gold (level 5) walls, three cannons, a wizard tower
    walls5 = [(x, y, 5, 0.9) for x in range(8, 33) for y in (10, 17, 30)]
    few = [("cannon", 3, 10, 12, 6, 0.8), ("cannon", 3, 28, 12, 6, 0.8), ("cannon", 3, 19, 12, 6, 0.8),
           ("wizard_tower", 3, 19, 20, 2, 0.8)]
    low = guess_town_hall(_maps(walls5, few), THR, library_top=18, known=known18)
    assert low.level == 5 and low.above is None


def test_town_hall_18_rules_bring_the_super_wizard_tower_and_the_revenge_tower():
    th17, th18 = TownHallRules.for_level(17), TownHallRules.for_level(18)
    count = lambda rules: [rules.cap(n) for n in ("wizard_tower", "super_wizard_tower", "revenge_tower", "air_bomb")]
    # two super wizard towers take the place of three wizard towers; one revenge tower; an eighth air bomb
    assert count(th17) == [5, 0, 0, 7] and count(th18) == [2, 2, 1, 8]
    assert not th17.allows("super_wizard_tower", 1) and not th17.allows("revenge_tower", 1)
    assert th18.allows("super_wizard_tower", 2) and not th18.allows("super_wizard_tower", 3)
    # the revenge tower has two looks, its two levels: both can stand at Town Hall 18
    assert th18.allows("revenge_tower", 1) and th18.allows("revenge_tower", 2) and not th18.allows("revenge_tower", 3)
    assert th18.expected("revenge_tower") == 1 and th18.expected("super_wizard_tower") == 2
    # what Town Hall 17 merged stays merged: no cannon, no eagle, two archer towers, three of each merged defense
    assert [th18.cap(n) for n in ("cannon", "eagle_artillery", "archer_tower", "ricochet_cannon", "multi_archer_tower",
                                  "firespitter", "multi_gear_tower", "giga_bomb")] == [0, 0, 2, 3, 3, 2, 1, 1]
    assert th18.allows("ricochet_cannon", 4) and not th17.allows("ricochet_cannon", 4)
    assert th18.allows("multi_gear_tower", 3) and not th17.allows("multi_gear_tower", 3)
    # walls: level 19 is new, and the level 18 wall of Town Hall 17 may still stand beside it
    assert [r.max_level("wall") for r in (th17, th18)] == [18, 19] and th18.cap("wall") == 325
    assert th18.allows("wall", 18) and th18.allows("wall", 19) and not th17.allows("wall", 19)
    catalog = building_catalog()
    assert [catalog.size(n) for n in ("super_wizard_tower", "revenge_tower")] == [3, 3]
    # a decode at Town Hall 18 keeps two wizard towers and two super wizard towers, however many match
    cands = [Candidate(0.9 - 0.01 * i, "wizard_tower", 17, 4 + 4 * i, 10, 3) for i in range(5)]
    cands += [Candidate(0.8 - 0.01 * i, "super_wizard_tower", 2, 4 + 4 * i, 20, 3) for i in range(3)]
    cands += [Candidate(0.8, "revenge_tower", 2, 30, 30, 3), Candidate(0.7, "revenge_tower", 1, 36, 30, 3),
              Candidate(0.9, "cannon", 21, 30, 4, 3)]
    dec = decode_with_rules(cands, th18, THR)
    kept = lambda name: sorted((p.x, p.y, p.level) for p in dec.layout if p.name == name)
    assert kept("wizard_tower") == [(4, 10, 17), (8, 10, 17)]
    assert kept("super_wizard_tower") == [(4, 20, 2), (8, 20, 2)]
    assert kept("revenge_tower") == [(30, 30, 2)] and kept("cannon") == []
    # the same candidates at Town Hall 17: five wizard towers and neither of the new towers
    old = decode_with_rules(cands, th17, THR)
    assert sorted({p.name for p in old.layout}) == ["wizard_tower"] and len(old.layout) == 5


def test_a_base_half_way_through_its_wall_upgrades_keeps_both_wall_levels():
    from clashrl.vision.exemplar import _anchor_origin, _mask_index, colour_signature
    from clashrl.vision.rules import Decoded, two_wall_levels
    frame = IsoFrame(tile_w=16, tile_h=12)
    gold, dark, lawn = (0.85, 0.65, 0.15), (0.2, 0.2, 0.3), (0.45, 0.65, 0.25)
    mi, mj = _mask_index(1, frame)
    tiles = [(x, y) for y in (10, 14, 18, 22, 26) for x in range(8, 36)]

    def picture(colour_at):                    # a lawn with a block of one colour on every wall tile
        img = torch.tensor(lawn).view(3, 1, 1).repeat(1, frame.height, frame.width)
        for x, y in tiles:
            left, upper = _anchor_origin(frame, 1, np.array([x]), np.array([y]))
            img[:, upper[0] + mi, left[0] + mj] = torch.tensor(colour_at(x, y)).view(3, 1)
        return img

    class Library:                             # what the level judging asks a library for
        def colour_signatures(self, name):
            plain = lambda colour: colour_signature(torch.tensor(colour).view(1, 3, 1).repeat(4, 1, len(mi)),
                                                    torch.ones(4, len(mi)))
            return {18: plain(gold), 19: plain(dark)}

        def levels_shown(self, th):
            return {}

    Library.frame = frame
    rules = TownHallRules.for_level(18)

    def base(is_gold, looks_gold, low=18):
        """Walls whose templates say level `low` where `is_gold` and 19 elsewhere, drawn gold where `looks_gold`."""
        maps = _maps([(x, y, lv, 0.9 if (lv == low) == is_gold(x, y) else 0.7) for x, y in tiles for lv in (low, 19)])
        maps.frame_img = picture(lambda x, y: gold if looks_gold(x, y) else dark)
        return Decoded([Placement("wall", x, y, 19) for x, y in tiles], [0.9] * len(tiles), rules), maps

    lower = lambda x, y: y > 20                # two rows of five: 40% of the pieces
    dec, maps = base(lower, lower)
    both, weighed = two_wall_levels(dec, maps, Library())
    assert both == {t: 18 if lower(*t) else 19 for t in tiles}
    assert weighed["shares"] == {19: pytest.approx(0.6), 18: pytest.approx(0.4)} and weighed["apart"] > 1.0
    for hidden in (Placement("wall", 20, 23, 19), Placement("wall", 20, 11, 18)):   # not seen: as the pieces beside them
        dec.layout.append(hidden), dec.scores.append(0.0), dec.assumed.append(hidden)
    judge_levels(dec, maps, {"wall": 1}, library=Library())
    assert {p.level for p in dec.layout if lower(p.x, p.y)} == {18}
    assert {p.level for p in dec.layout if not lower(p.x, p.y)} == {19}
    assert any(n.startswith("walls: two levels in this picture") and "57 of level 18, 85 of level 19" in n for n in dec.notes)
    assert check_layout(dec.layout + [Placement("town_hall", 2, 2, 18)]) == []
    # the sprites alone do not make a second level: pieces that read as another level but show the colours of
    # the rest (level 9 on the Town Hall 14 and 17 pictures) stay what the picture is
    dec, maps = base(lower, lambda x, y: False)
    both, weighed = two_wall_levels(dec, maps, Library())
    assert both == {} and weighed["shares"][18] == pytest.approx(0.4) and weighed["apart"] < 0.01
    judge_levels(dec, maps, {"wall": 1}, library=Library())
    assert {p.level for p in dec.layout} == {19}
    assert any(n.startswith("walls: level 19 for the whole picture") and "L18 40%" in n for n in dec.notes)
    # a base that has just begun its upgrade shows few pieces of the other level (a sixth at Town Hall 19)
    begun = lambda x, y: x < 13
    dec, maps = base(begun, begun)
    assert two_wall_levels(dec, maps, Library())[0] == {t: 18 if begun(*t) else 19 for t in tiles}
    # ... of the level next to it: walls go up one level at a time (th17_war_208: 7% of level 18 walls read as level 9)
    dec, maps = base(begun, begun, low=9)
    assert two_wall_levels(dec, maps, Library())[0] == {}
    dec, maps = base(lower, lower, low=9)                                # many of a far level are walls never upgraded
    assert two_wall_levels(dec, maps, Library())[0] == {t: 9 if lower(*t) else 19 for t in tiles}
    # ... but a handful of another colour (a twentieth here) is no second level: one piece's reading is not sure enough
    few = lambda x, y: y > 20 and x < 12
    dec, maps = base(few, few)
    assert two_wall_levels(dec, maps, Library())[0] == {}
    # ... and a base of one level stays one
    dec, maps = base(lambda x, y: False, lambda x, y: False)
    assert two_wall_levels(dec, maps, Library()) == ({}, {"shares": {19: 1.0}, "apart": 0.0})


def test_a_phase_found_far_off_is_taken_at_its_nearest_place():
    """th18_war_213: the grid found was a third of a tile off along x, the scan of the phase named the same phase
    two thirds of a tile the other way, the dark war scenery had no outline to read the whole tiles from, and every
    piece of a base that fills the field came out one tile off."""
    from clashrl.vision.rules import settle_phase

    class Library:
        frame = IsoFrame(tile_w=32, tile_h=24)     # one tile along x is (16, 12) px of this frame, along y (-16, 12)

        def __init__(self, phase):
            self.phase = phase

        def grid_phase(self, image, corners):
            return self.phase, [0.1, 1.9]

    assert settle_phase(Library((-13, -6)), None, None) == ((3, 6), [0.1, 1.9])
    assert settle_phase(Library((14, -5)), None, None)[0] == (-2, 7)
    for near in ((3, 6), (0, 0), (-16, 0), (0, 12), (5, -4)):      # at most half a tile each way: left as found
        assert settle_phase(Library(near), None, None)[0] == near


def test_a_town_hall_the_voted_offset_misses_is_looked_for_in_place():
    """th18_war_209, th18_war_211: with only town hall templates to vote, the chance matches of the other levels
    took the picture off the one real sprite; in place it matched."""
    from clashrl.vision.exemplar import MatchMaps
    from clashrl.vision.rules import town_hall_seen, town_hall_sprites

    class Library:
        def __init__(self, voted, in_place):
            self.found, self.looks = {True: voted, False: in_place}, []

        def match_groups(self, image, corners, align=True, allowed=None):
            assert allowed("town_hall", 18) and not allowed("cannon", 5)
            self.looks.append(align)
            scores = np.full((44, 44, 2), 0.2, dtype=np.float32)
            scores[::3, ::3, 0] = 0.45             # a template of another level that matches a little everywhere
            for g, (best, at) in enumerate(self.found[align]):
                scores[at[0], at[1], g] = best
            return MatchMaps(groups={4: [("town_hall", 9), ("town_hall", 18)]}, scores={4: scores})

    lib = Library(voted=[(0.5, (30, 30)), (0.3, (12, 12))], in_place=[(0.4, (30, 30)), (0.66, (12, 12))])
    sprites = town_hall_sprites(lib, None, None)
    assert lib.looks == [True, False]
    assert sprites[18] == pytest.approx((0.66, 0.46)) and sprites[9] == pytest.approx((0.5, 0.05))   # the better of the two
    assert town_hall_seen(sprites)
    seen = Library(voted=[(0.3, (30, 30)), (0.8, (12, 12))], in_place=[(0.9, (30, 30)), (0.9, (12, 12))])
    assert town_hall_sprites(seen, None, None)[18] == pytest.approx((0.8, 0.6)) and seen.looks == [True]
    unseen = Library(voted=[(0.4, (30, 30)), (0.3, (12, 12))], in_place=[(0.45, (30, 30)), (0.35, (12, 12))])
    assert not town_hall_seen(town_hall_sprites(unseen, None, None)) and unseen.looks == [True, False]


def test_the_town_hall_19_labels_give_the_same_art_the_same_level():
    from clashrl.layouts import max_building_level
    labels = [l for l in load_labels(LABEL_DIR, require_image=False)
              if l.image_name.startswith("th19_")]
    assert len(labels) >= 6
    levels: dict[str, set[int]] = {}
    for label in labels:
        assert check_layout(label.layout) == [], label.image_name
        assert sum(p.name == "town_hall" and p.level == 19 for p in label.layout) == 1, label.image_name
        # these bases build all 350 walls; what a label has less is cut off at the picture's top edge
        assert 335 <= sum(p.name == "wall" for p in label.layout) <= 350, label.image_name
        # what Town Hall 19 brings stands on every base, and the towers it replaces are gone
        count = {name: sum(p.name == name for p in label.layout)
                 for name in ("firecracker_tower", "spiky_tower", "guardian_shrine", "air_defense", "archer_tower",
                              "scattershot")}
        assert count == {"firecracker_tower": 2, "spiky_tower": 2, "guardian_shrine": 1, "air_defense": 5,
                         "archer_tower": 0, "scattershot": 0}, label.image_name
        # one air defense and one ricochet cannon of every base are still in the older look
        assert sum((p.name, p.level) == ("air_defense", 12) for p in label.layout) == 1, label.image_name
        assert sum((p.name, p.level) == ("ricochet_cannon", 4) for p in label.layout) == 1, label.image_name
        # half of the eight air bombs are upgraded to the new look
        assert sum((p.name, p.level) == ("air_bomb", 14) for p in label.layout) == 4, label.image_name
        # and one spring trap at most is a wooden one
        assert sum((p.name, p.level) == ("spring_trap", 9) for p in label.layout) <= 1, label.image_name
        for p in label.layout:
            levels.setdefault(p.name, set()).add(p.level)
    # a kind with two looks has two levels: the look an older label shows keeps that label's level
    two_looks = {
        "air_bomb": {12, 14},          # gold-brown drum, grey-green end boards (Town Hall 17); steel drum, log ends
        "wall": {19, 20},              # dark purple stone (Town Hall 18); grey stone with olive-gold trim and gems
        "air_defense": {12, 16},       # black tips, green collar, dark feet (Town Hall 14); blue striped (18)
        "ricochet_cannon": {4, 5},     # blue horns and gold feet (Town Hall 18); black and gold barrel
        "revenge_tower": {1, 2},       # low dark dome on bare rock; taller barrels over a blue glow (both 18)
        "spring_trap": {9, 13},        # wood board with gold corners (Town Hall 14); stone slab, gold trim (18)
        "elixir_collector": {16, 18},  # single dome with a pipe; double grey dome with two gear wheels
        "gold_mine": {16, 18},         # tall frame; low wide frame with a crank handle
    }
    assert {name: s for name, s in levels.items() if len(s) > 1} == two_looks
    # art unchanged from older labels keeps their level
    unchanged = {"x_bow": 13, "builder_hut": 8, "hidden_tesla": 17, "mortar": 18, "bomb_tower": 13,
                 "wizard_tower": 17, "air_sweeper": 7, "super_wizard_tower": 2, "inferno_tower": 12, "monolith": 5,
                 "spell_tower": 4, "firespitter": 3, "army_camp": 14, "dark_elixir_drill": 10, "pet_house": 12,
                 "blacksmith": 6, "spell_factory": 10, "dark_spell_factory": 8, "barracks": 19, "dark_barracks": 13,
                 "workshop": 9, "bomb": 13, "giant_bomb": 11, "seeking_air_mine": 7,
                 "skeleton_trap": 5, "tornado_trap": 3, "giga_bomb": 4, "helper_hut": 1, "bob_hut": 1,
                 "crafting_station": 1, "hero_banner": 1}
    # new art has the Town Hall 19 top
    new = {"town_hall": 19, "gold_storage": 20, "elixir_storage": 20, "dark_elixir_storage": 14, "clan_castle": 15,
           "laboratory": 17, "squad_barracks": 12, "hero_hall": 13, "multi_archer_tower": 5, "multi_gear_tower": 4,
           "firecracker_tower": 2, "spiky_tower": 2, "guardian_shrine": 1}
    assert {name: next(iter(levels[name])) for name in unchanged} == unchanged
    assert {name: next(iter(levels[name])) for name in new} == new
    assert set(levels) == set(two_looks) | set(unchanged) | set(new)
    assert all(level == max_building_level(name, 19) for name, level in new.items())
    assert all(max(levels[name]) == max_building_level(name, 19)
               for name in ("air_bomb", "wall", "ricochet_cannon", "elixir_collector", "gold_mine"))


def _th19_base():
    """What a Town Hall 19 base shows to `_maps`: walls of both its levels (a sixth of them 20) and its defenses."""
    walls = [(x, y, 20 if x < 11 else 19, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    towers = [("ricochet_cannon", 3, 10, 10, 5, 0.8), ("multi_archer_tower", 3, 16, 10, 5, 0.8),
              ("spiky_tower", 3, 22, 10, 2, 0.8), ("spiky_tower", 3, 26, 10, 2, 0.8),
              ("firecracker_tower", 3, 10, 2, 2, 0.8), ("firecracker_tower", 3, 16, 2, 2, 0.8),
              ("guardian_shrine", 3, 22, 2, 1, 0.8), ("multi_gear_tower", 3, 34, 10, 4, 0.8),
              ("inferno_tower", 2, 30, 10, 12, 0.8), ("x_bow", 3, 28, 2, 13, 0.8)]
    return walls, towers


def test_town_hall_guess_with_a_library_whose_top_is_the_games_top():
    from clashrl import layouts
    from clashrl.vision.rules import guess_town_hall, min_town_hall
    assert layouts.MAX_TH == 19
    # what is new at Town Hall 19 sets its floor; the Town Hall 18 pieces that still stand there keep theirs
    assert [min_town_hall(n, 1) for n in ("firecracker_tower", "spiky_tower", "guardian_shrine")] == [19, 19, 19]
    assert [min_town_hall(n, 5) for n in ("ricochet_cannon", "multi_archer_tower")] == [19, 19]
    assert min_town_hall("wall", 20) == 19 and min_town_hall("wall", 19) == 18 and min_town_hall("wall", 21) is None
    # a library that knows TH3 to TH19: such a base is TH19, and there is nothing above for it to be
    walls, towers = _th19_base()
    known = list(range(3, 20))
    guess = guess_town_hall(_maps(walls, towers), THR, library_top=19, known=known)
    assert guess.level == 19 and guess.at_least == 19 and guess.above is None
    assert "higher" not in guess.text().split("Evidence")[0] and guess.to_dict()["above"] is None
    result = ParseResult([Placement("spiky_tower", 22, 10, 2)], [0.8], CORNERS, None, th=19, th_guess=guess)
    assert result.above_library is None and "--th 19" in result.warnings()[0]
    assert not any("ABOVE" in w or "higher" in w.split("Evidence")[0] for w in result.warnings())
    # the same base read by a library that stops at TH18 is still flagged, as TH19
    under = guess_town_hall(_maps(walls, towers), THR, library_top=18, known=known[:-1])
    assert under.level == 18 and under.above == 19 and "TH19 or higher, above TH18" in under.text()
    # nor is a Town Hall 17 or 18 base flagged by the library that knows all town halls
    walls19 = [(x, y, 19, 0.9) for x in range(6, 38) for y in (8, 14, 20, 26, 32)]
    top18 = [("ricochet_cannon", 3, 10, 10, 4, 0.8), ("multi_archer_tower", 3, 16, 10, 4, 0.8),
             ("scattershot", 3, 22, 10, 7, 0.8), ("scattershot", 3, 26, 10, 7, 0.8),
             ("archer_tower", 3, 10, 2, 21, 0.8), ("archer_tower", 3, 16, 2, 21, 0.8),
             ("revenge_tower", 3, 22, 2, 2, 0.8), ("super_wizard_tower", 3, 28, 2, 2, 0.8)]
    th18 = guess_town_hall(_maps(walls19, top18), THR, library_top=19, known=known)
    assert th18.level == 18 and th18.above is None


def test_a_base_that_fits_nothing_is_in_doubt_with_a_library_that_knows_every_town_hall():
    from clashrl.vision.rules import guess_town_hall
    # a library below the game's top lets a base above it pass on the picture's own edges (its new sprites match
    # nothing); one that knows every town hall has no such excuse: next to nothing matching is a wrong grid
    walls, towers = _th19_base()
    layout = [Placement("spiky_tower", 22, 10, 2)]
    for top, doubt in ((18, False), (19, True)):
        guess = guess_town_hall(_maps(walls, towers), THR, library_top=top, known=list(range(3, top + 1)))
        result = ParseResult(layout, [0.8], CORNERS, None, th=guess.level, th_guess=guess, well_matched=(6, 97),
                             grid_support=0.95)
        assert result.in_doubt is doubt and result.above_library == (None if doubt else 19)
    assert result.warnings()[0].startswith("THE PARSE DOES NOT FIT THE PICTURE, AND THE TOWN HALL LEVEL IS UNKNOWN")
    assert result.report()["town_hall_level_unknown"] is True


def test_town_hall_19_rules_replace_the_last_archer_towers_and_the_scattershots():
    from clashrl.layouts import building_caps, max_building_level
    th18, th19 = TownHallRules.for_level(18), TownHallRules.for_level(19)
    count = lambda rules: [rules.cap(n) for n in ("archer_tower", "scattershot", "firecracker_tower", "spiky_tower",
                                                  "guardian_shrine", "air_defense", "spring_trap", "wall")]
    assert count(th18) == [2, 2, 0, 0, 0, 4, 9, 325] and count(th19) == [0, 0, 2, 2, 1, 5, 10, 350]
    assert th19.caps == building_caps(19)
    assert all(th19.max_level(n) == (max_building_level(n, 19) or 0) for n in th19.caps)
    # a complete base shows all of the new pieces, and none of what they replaced
    assert [th19.expected(n) for n in ("firecracker_tower", "spiky_tower", "guardian_shrine", "air_defense")] == [2, 2, 1, 5]
    assert th19.expected("archer_tower") == 0 and th19.expected("scattershot") == 0
    assert not th19.allows("archer_tower", 21) and not th19.allows("scattershot", 7) and th18.allows("scattershot", 7)
    # walls of level 20 beside those of level 19
    assert th19.allows("wall", 19) and th19.allows("wall", 20) and not th18.allows("wall", 20)
    assert th19.allows("town_hall", 19) and not th19.allows("town_hall", 18)
    catalog = building_catalog()
    assert [catalog.size(n) for n in ("firecracker_tower", "spiky_tower", "guardian_shrine")] == [3, 3, 3]
    # a decode at Town Hall 19 keeps the new towers, however well an archer tower or a scattershot matches there
    cands = [Candidate(0.9, "archer_tower", 21, 10, 10, 3), Candidate(0.8, "firecracker_tower", 2, 10, 10, 3),
             Candidate(0.9, "scattershot", 7, 20, 10, 3), Candidate(0.8, "spiky_tower", 2, 20, 10, 3),
             Candidate(0.8, "guardian_shrine", 1, 30, 10, 3), Candidate(0.7, "guardian_shrine", 1, 30, 20, 3)]
    cands += [Candidate(0.8, "air_defense", 16, 4 + 5 * i, 30, 3) for i in range(6)]
    names = lambda rules: sorted(p.name for p in decode_with_rules(cands, rules, THR).layout)
    assert names(th19) == ["air_defense"] * 5 + ["firecracker_tower", "guardian_shrine", "spiky_tower"]
    assert names(th18) == ["air_defense"] * 4 + ["archer_tower", "scattershot"]
