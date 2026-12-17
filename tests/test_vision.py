"""Screenshot -> layout: geometry, labels, synthetic pictures, grid detection,
the exemplar matcher, the detector's decoding and training, and the metrics."""

import json

import numpy as np
import pytest
import torch

from clashrl.vision import synth
from clashrl.vision.catalog import building_catalog
from clashrl.vision.dataset import (Augment, InputSpec, collate, decode_targets, encode_targets, make_example,
                                    make_input)
from clashrl.vision.exemplar import Candidate, ExemplarLibrary, decode_candidates
from clashrl.vision.geometry import (IsoFrame, MapGeometry, corners_to_dict, fit_homography, apply_homography,
                                     parse_corners, to_iso_frame)
from clashrl.vision.grid import detect_grid
from clashrl.vision.labels import Label, load_label, load_labels
from clashrl.vision.metrics import score_layout, score_layouts
from clashrl.vision.model import Detector, DetectorConfig, decode_grid, train
from clashrl.vision.overlay import draw_overlay
from clashrl.vision.pipeline import corner_error_tiles, parse_image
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

# Known weakness: on this synthetic view the detector misreads the tile size for
# some seeds (26 of seeds 1-32 pass). The seed picks the base, and so changes
# whenever a town hall is added. Seeds 2 and 6 are tracked by the xfail below.
@pytest.mark.parametrize("seed", [1, 8, pytest.param(2, marks=pytest.mark.xfail(strict=False)),
                                  pytest.param(6, marks=pytest.mark.xfail(strict=False))])
def test_grid_detection_on_game_like_view(seed):
    ex = synth.make_example([5, seed], size=(1600, 900), game_view=True)
    assert min(ex.corners[0, 1], ex.corners[3, 0]) < 0          # corners really are off screen
    grid = detect_grid(ex.image)
    assert corner_error_tiles(grid.corners, ex.corners) < 0.25
    assert all(grid.anchored)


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
    assert len(lib) > len(layout)                            # exemplars plus counter-examples
    lib.save(tmp_path / "lib.pt")
    lib = ExemplarLibrary.load(tmp_path / "lib.pt")
    result = parse_image(pictures[1][0], lib, pictures[1][1])
    score = score_layout(result.layout, layout)
    assert not footprints_overlap(result.layout, catalog)
    assert score.building.recall > 0.85 and score.building.precision > 0.85
    assert len(lib.without("seen.png")) == 0


# ------------------------------------------------------------------ detector

def test_targets_round_trip():
    catalog = building_catalog()
    ex = synth.make_example([3, 4], size=(960, 540))
    t = encode_targets(ex.layout, catalog)
    assert t["cls"].shape == (N, N) and int((t["cls"] > 0).sum()) == len(ex.layout)
    assert sorted(decode_targets(t["cls"], t["level"], catalog), key=lambda p: (p.x, p.y)) == \
        sorted(ex.layout, key=lambda p: (p.x, p.y))
    assert float(t["occ"].sum()) == sum(catalog.size(p.name) ** 2 for p in ex.layout)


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
