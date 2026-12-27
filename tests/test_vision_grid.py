"""Grid detection where the ground says little about the field: a base that
fills the 44x44 field on ground that runs on beyond it (the sceneries of
Town Hall 13 and above), and things that repeat at another pitch than the
tiles'.

The drawn pictures below are not what the game looks like; they hold what
the detector reads: a lattice of straight edges on tile lines, smooth bright
ground, rough dark land. The tests on real screenshots skip when the
picture is not there."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from clashrl.vision.geometry import MapGeometry
from clashrl.vision.grid import (CONTENT_OVERHANG, GridEstimate, _content_moves, _content_span, _Framing,
                                 _holds_run, _Lattice, _rim_place, _size_verdict, _work, detect_grid, holds_base)
from clashrl.vision.labels import load_label
from clashrl.vision.pipeline import corner_error_tiles
from clashrl.vision.rules import move_onto_field
from clashrl.world import MAP_SIZE

N = MAP_SIZE
ASPECT = 0.75
SAND, LAND = (214, 190, 138), (52, 84, 44)


def field_corners(size: tuple[int, int], tile: float, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Corners (top, right, bottom, left) of a field with tiles `tile` pixels
    wide, its middle `shift` pixels from the picture's."""
    cx, cy = size[0] / 2 + shift[0], size[1] / 2 + shift[1]
    a, b = tile / 2, tile / 2 * ASPECT
    return np.array([[cx, cy - N * b], [cx + N * a, cy], [cx, cy + N * b], [cx - N * a, cy]])


def drawn_base(tile: float = 42.0, size: tuple[int, int] = (2600, 1200), ground: float = 1.2,
               decoy: float | None = None, seed: int = 0, shift: tuple[float, float] = (0.0, 0.0),
               stripes: tuple = ()):
    """A picture of a base that fills the field, and the field's corners.

    Rough dark land; on it smooth bright ground of one colour with the
    field, a round diamond `ground` times as wide as the field (so the ground has an
    edge, but not at the field's; at 1 the ground is the field itself); on
    the field walls along its outer tiles and buildings all over it, each a
    dark footprint with a box that stands up from it.
    `decoy` adds rows of posts in the land, `decoy` tiles apart along the
    tile directions: a lattice at another pitch than the tiles'. `stripes`
    colours the rows of tiles round the field, from the field outward."""
    rng = np.random.default_rng(seed)
    w, h = size
    corners = field_corners(size, tile, shift)
    geom = MapGeometry(corners)
    px = lambda tiles: [tuple(p) for p in geom.tile_to_pixel(np.asarray(tiles, dtype=float))]

    rough = rng.normal(0.0, 1.0, size=(h // 6, w // 6)).astype(np.float32)
    rough = np.asarray(Image.fromarray(rough).resize((w, h), Image.BILINEAR))
    land = np.clip(np.array(LAND, dtype=np.float32)[None, None] * (1 + 0.3 * rough[:, :, None]), 0, 255)
    img = Image.fromarray(land.astype(np.uint8))
    d = ImageDraw.Draw(img)

    if decoy is not None:
        for x in np.arange(-30.0, N + 30.0, decoy):
            for y in np.arange(-30.0, N + 30.0, decoy):
                if -0.3 * N < x < 1.3 * N and -0.3 * N < y < 1.3 * N:
                    continue
                d.polygon(px([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]), fill=(24, 40, 30))

    if ground > 1:                                         # a diamond with round sides and a soft rim, as around an arena
        turn = np.linspace(0.0, 2 * np.pi, 400)
        bulge = lambda v: np.sign(v) * np.abs(v) ** (2 / 1.4)
        centre, half = corners.mean(axis=0), ground * N * tile / 2
        sand = Image.new("L", size, 0)
        ImageDraw.Draw(sand).polygon([(centre[0] + half * bulge(np.cos(t)), centre[1] + half * ASPECT * bulge(np.sin(t)))
                                      for t in turn], fill=255)
        img.paste(Image.new("RGB", size, SAND), mask=sand.filter(ImageFilter.GaussianBlur(tile / 4)))
    else:
        d.polygon(px([(0, 0), (N, 0), (N, N), (0, N)]), fill=SAND)

    for k in reversed(range(len(stripes))):                # the outermost row first, the field's own floor last
        d.polygon(px([(-k - 1, -k - 1), (N + k + 1, -k - 1), (N + k + 1, N + k + 1), (-k - 1, N + k + 1)]), fill=stripes[k])
    if stripes:
        d.polygon(px([(0, 0), (N, 0), (N, N), (0, N)]), fill=SAND)

    def building(x: int, y: int, s: int, height: float, colour):
        if s > 1:                                          # a building's footprint is marked on the ground, a wall's is not
            d.polygon(px([(x, y), (x + s, y), (x + s, y + s), (x, y + s)]), fill=tuple(int(c * 0.6) for c in SAND))
        i = 0.32 if s == 1 else 0.06                       # a wall is narrower than its tile
        base = np.array(px([(x + i, y + i), (x + s - i, y + i), (x + s - i, y + s - i), (x + i, y + s - i)]))
        top = base - np.array([0.0, height * tile * ASPECT])
        for k in ((1, 2), (2, 3)):                         # the two faces towards the camera
            d.polygon([tuple(base[k[0]]), tuple(base[k[1]]), tuple(top[k[1]]), tuple(top[k[0]])],
                      fill=tuple(int(c * (0.55 if k[0] == 1 else 0.7)) for c in colour))
        d.polygon([tuple(p) for p in top], fill=colour)

    taken = np.zeros((N, N), dtype=bool)
    items = []
    for k in range(N):                                     # a wall on the field's outer tiles
        for x, y in ((k, 0), (k, N - 1), (0, k), (N - 1, k)):
            if not taken[x, y]:
                taken[x, y] = True
                items.append((x, y, 1, 0.2, (120, 116, 110)))
    for _ in range(4000):
        s = int(rng.choice([2, 3, 3, 4]))
        x, y = (int(v) for v in rng.integers(1, N - s, size=2))
        if taken[x:x + s, y:y + s].any():
            continue
        taken[x:x + s, y:y + s] = True
        colour = tuple(int(v) for v in rng.integers(70, 230, size=3))
        items.append((x, y, s, float(rng.uniform(0.3, 1.3)), colour))
    for x, y, s, height, colour in sorted(items, key=lambda t: t[0] + t[1] + t[2]):   # back to front
        building(x, y, s, height, colour)
    return img.filter(ImageFilter.GaussianBlur(0.6)), corners


def lattice_of(image: Image.Image) -> tuple[_Lattice, float]:
    """The lattice of a picture as `detect_grid` reads it, and the scale of its working copy."""
    work, scale = _work(image)
    gray = np.asarray(work.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    rgb = np.asarray(work.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    return _Lattice(gray, rgb, ASPECT), scale


# ------------------------------------------------------------ the tile size

def test_the_lattice_names_the_tile_size_beside_a_lattice_at_another_pitch():
    image, _ = drawn_base(tile=42.0, decoy=1.37)
    lattice, scale = lattice_of(image)
    found = lattice.named()
    assert found is not None
    assert abs(found[0] / scale / 42.0 - 1) < 0.01


@pytest.mark.parametrize("wrong", [0.78, 0.9, 1.12, 1.3])
def test_a_grid_of_a_size_nothing_stands_on_gives_way_to_the_size_the_lattice_names(wrong):
    image, _ = drawn_base(tile=42.0)
    lattice, scale = lattice_of(image)
    verdict = _size_verdict(lattice, 42.0 * scale * wrong)
    assert verdict["replace"]
    assert abs(verdict["named"] / scale / 42.0 - 1) < 0.01


@pytest.mark.parametrize("related", [1.0, 2.0])
def test_the_lattice_leaves_the_tile_and_its_double_alone(related):
    # The lattice cannot tell a tile from two tiles (edges on tile lines are
    # on every second line's fold too): a grid at a simply related size that
    # has a line of its own keeps its size. The small bases of Town Hall 3
    # to 5 need this the other way round: their lattice is sharpest at half
    # a tile.
    image, _ = drawn_base(tile=42.0)
    lattice, scale = lattice_of(image)
    assert not _size_verdict(lattice, 42.0 * scale * related)["replace"]


def test_a_grid_near_double_the_tile_keeps_its_octave_where_the_ground_has_that_size():
    # A grid at double the tile, 4% small. The lattice cannot tell the tile
    # from its double; an outline of the ground at the double's size can.
    image, _ = drawn_base(tile=42.0)
    lattice, scale = lattice_of(image)
    grid = 2 * 42.0 * scale * 0.96
    verdict = _size_verdict(lattice, grid, outlines=lambda: [grid])
    assert verdict["replace"] and abs(verdict["named"] / scale / 84.0 - 1) < 0.01
    verdict = _size_verdict(lattice, grid, outlines=lambda: [42.0 * scale * 1.2])
    assert verdict["replace"] and abs(verdict["named"] / scale / 42.0 - 1) < 0.01


def test_a_size_at_which_the_base_is_longer_than_the_map_is_not_the_tile():
    # Walls in rows three tiles apart have lines at every whole part of three tiles, 3/4 of a tile among them: the
    # strong edges of th19_defence_24 are sharpest there, the straight lines at the tile, and the two named none.
    image, corners = drawn_base(tile=42.0)
    lattice, scale = lattice_of(image)
    shape = _work(image)[0].size[::-1]
    holds = lambda tile: _holds_run(lattice.strong, shape, tile, ASPECT, corners.mean(axis=0) * scale)
    tile = 42.0 * scale
    assert holds(tile) and holds(1.2 * tile) and not holds(0.75 * tile)

    class Divided(_Lattice):
        def __init__(self, plain):
            self.plain = plain

        def peaks(self, kind, count=3):
            return [(0.75 * tile, 4.6) if kind == "strong" else (tile, 4.7)]

        def strength(self, size, within=0.01):
            return (4.3, 4.7) if self.plain and abs(size / tile - 1) < 0.01 else (4.6, 1.0)

        def refine(self, size, reach):
            return size

    assert Divided(True).named() is None                        # nothing says which of the two it is
    assert Divided(True).named(holds=holds)[0] == tile
    assert Divided(False).named(holds=holds) is None            # no line at the size left
    assert Divided(True).named(holds=lambda size: True) is None


# ------------------------------------------------------- where the base ends

def test_the_base_says_where_the_field_ends():
    image, corners = drawn_base(tile=42.0)
    lattice, scale = lattice_of(image)
    a = 42.0 * scale / 2
    geom = MapGeometry(corners * scale)
    for off in ((0, 0), (3, 0), (-2, 4), (0, -5)):
        origin = geom.tile_to_pixel(np.array([[float(off[0]), float(off[1])]]))[0]
        ux, uy = (origin[0] / a + origin[1] / (a * ASPECT)) / 2, (-origin[0] / a + origin[1] / (a * ASPECT)) / 2
        spans = _content_span(lattice.strong, _work(image)[0].size[::-1], a, ASPECT, ux, uy)
        for axis in (0, 1):
            first, end, _, end_seen = spans[axis]
            assert end_seen and end == N - off[axis]           # the far end: where the base stops
            assert -CONTENT_OVERHANG <= first + off[axis] <= 0   # the near end: sprites lean out over it


def test_only_a_base_longer_than_the_field_pins_it():
    alone = lambda span: _content_moves([span, None])[0]
    assert alone((-2, N, True, True)) == (0, True)
    assert alone((1, N + 3, True, True)) == (3, True)
    assert alone((0, N, True, True)) == (0, False)             # may stop a tile short and lean out by one
    assert alone((-1, N - 1, True, True)) == (0, False)
    assert alone((8, N + 2, True, True)) == (2, False)         # a small base only has to lie on the field
    assert alone((8, N - 6, True, True)) == (0, False)
    assert alone((-2, N, True, False)) == (0, False)           # the end is at the picture's edge: unknown
    assert alone(None) == (0, False)
    assert alone((-6, N + 9, True, True)) == (0, False)        # longer than the map: scenery


def test_decorations_on_the_rim_say_where_the_rim_ends():
    # The map is the field and three tiles round it that cannot be built on; trees and stumps stand there. The run
    # of strips full of edges then ends three tiles past the field, or shows the rim's edge a tile on.
    alone = lambda span: _content_moves([span, None])[0]
    assert alone((-4, N + 3, True, True)) == (0, False)
    assert alone((-2, N + 5, True, True)) == (2, False)
    assert alone((-2, N + 4, True, True)) == (0, False)
    assert alone((-5, N + 1, True, True)) == (-2, False)
    # a run just as long as a base that leans out over the near end is one, unless the other axis shows decorations
    filled, rimmed = (0, N + 3, True, True), (-4, N + 3, True, True)
    assert _content_moves([filled, (-1, N, True, True)]) == [(3, True), (0, True)]
    assert _content_moves([filled, rimmed]) == [(0, False), (0, False)]


class Ground:
    """Stands in for `_Framing`: the ground's answer at every whole-tile place, none of them plain unless `framed`,
    and the middle of ground that runs on beyond the field."""

    def __init__(self, answers: dict, middle, framed: bool = False):
        self.answers, self.total, self.framed = answers, np.ones((1, 1)), framed
        (u, v), top = max(answers.items(), key=lambda t: t[1])
        self.best = (float(u), float(v), top, sorted(answers.values())[-2], framed)
        self.middle = middle + ("the bright ground",)

    def at(self, u, v):
        return self.answers.get((round(u), round(v)), 0.5), False


def place_with(monkeypatch, answers, middle, run_x, run_y, framed=False):
    """`_place_field` with the ground's answers and the base's runs of strips along x and y (first, end; as tiles of
    a field whose tile 0 is at (0, 0)) given."""
    import clashrl.vision.grid as grid
    monkeypatch.setattr(grid, "_Framing", lambda *args: Ground(answers, middle, framed))
    monkeypatch.setattr(grid, "_content_span", lambda strong, shape, a, aspect, ux, uy: [
        (int(np.floor(run_x[0] - ux)), int(np.ceil(run_x[1] - ux)), True, True),
        (int(np.floor(run_y[0] - uy)), int(np.ceil(run_y[1] - uy)), True, True)])
    return grid._place_field(None, np.zeros((8, 8, 3)), None, 10.0, ASPECT, (0.0, 0.0), (0.0, 0.0))


def test_along_an_axis_the_base_does_not_pin_the_ground_chooses_among_the_places_the_base_allows(monkeypatch):
    # th17_defence_85: the bright ground ran on beyond the field with a beach along one side, and its middle was
    # one tile along x from the field. Along y the base pinned the field (a run of 45 strips); along x decorations
    # stood past its far end (a run of 50), and the field stayed where the middle put it, though the lawn framed
    # it better one tile on.
    answers = {(-1, 0): 1.15, (0, 0): 1.47, (1, 0): 1.43}
    ux, uy, how = place_with(monkeypatch, answers, middle=(-1.0, 3.0), run_x=(-2, N + 4), run_y=(-1, N))
    assert (ux, uy) == (0.0, 0.0) and how["pinned"] == (False, True) and not how["sure"]
    assert "where the ground frames it best" in how["how"]
    # ... not where the ground answers hardly better than where the field lies
    ux, uy, _ = place_with(monkeypatch, {(-1, 0): 1.4, (0, 0): 1.47}, (-1.0, 3.0), (1, N - 1), (-1, N))
    assert (ux, uy) == (-1.0, 0.0)
    # ... nor where the base would stand out further beyond the field's upper side than sprites lean over it
    ux, uy, _ = place_with(monkeypatch, {(-1, 0): 1.15, (0, 0): 1.2, (3, 0): 1.9}, (-1.0, 3.0), (-1, N - 1), (-1, N))
    assert (ux, uy) == (-1.0, 0.0)
    # ... nor where the field would leave the far end of a base shorter than itself outside
    ux, uy, _ = place_with(monkeypatch, {(4, 0): 1.15, (0, 0): 1.9}, (0.0, 0.0), (6, N + 4), (-1, N))
    assert (ux, uy) == (4.0, 0.0)
    # an axis the base pins is left where the base ends, whatever the ground answers beside it
    ux, uy, _ = place_with(monkeypatch, {(0, 0): 1.0, (0, 1): 1.9, (1, 0): 1.9}, (0.0, 3.0), (-2, N), (-1, N))
    assert (ux, uy) == (0.0, 0.0)


def test_the_base_moves_a_plainly_framed_field_only_where_the_ground_answers_nearly_as_well(monkeypatch):
    def place(there, run_x=(-3, N - 1)):                       # the ground's best place is tile 0, -1 answers `there`
        ux, _, how = place_with(monkeypatch, {(0, 0): 4.0, (-1, 0): 4.0 * there}, (0.0, 0.0), run_x, (-1, N), framed=True)
        return ux, how["sure"]

    assert place(0.75) == (0.0, True)                          # a base that stops a tile short (th13_war_320)
    assert place(0.90) == (-1.0, False)                        # rough grass framed one tile along (th18_defence_102)
    assert place(0.98) == (-1.0, True)                         # the field between two places (th19_war_46)
    # an end that is a quarter of a tile past the field is the field's own: the lattice lies that far off (th19_war_43)
    past = lambda end: place_with(monkeypatch, {(0, 0): 4.0, (1, 0): 3.9}, (0.0, 0.0), (-1, end), (-1, N), framed=True)
    assert past(N + 0.2)[0] == 0.0 and past(N + 0.2)[2]["sure"]
    assert past(N + 0.6)[0] == 1.0
    # decorations that end a row before the rim does do not pin the field: only a tie moves it (th17_defence_90)
    assert place(0.90, (-3, N + 2)) == (0.0, True)
    assert place(0.98, (-3, N + 2)) == (-1.0, True)


def test_no_decoration_on_the_rims_last_row_takes_a_plain_answer_of_the_ground(monkeypatch):
    # The run of strips ends with the rim for a field at tile 0; at tile 1 the rim's last row would be bare.
    place = lambda there: place_with(monkeypatch, {(0, 0): 1.5, (1, 0): 1.5 * there}, (0.0, 0.0), (-2, N + 3), (-1, N))[0]
    assert place(1.2) == 0.0                                   # th19_defence_22
    assert place(1.5) == 1.0                                   # th17_defence_88


def origin_of(corners: np.ndarray, tile: float) -> tuple[float, float]:
    """Tile 0 of a grid in the picture's own tile coordinates, as `_place_field` has it."""
    x, y = corners[0] / (tile / 2)
    return float((x + y / ASPECT) / 2), float((-x + y / ASPECT) / 2)


FIELD = np.array([[0, 0], [N, 0], [N, N], [0, N]], dtype=float)
CARPET = ((178, 70, 62), (222, 126, 104), (178, 70, 62))


def test_the_rim_round_the_field_shows_its_place_on_a_floor_that_runs_on_beyond_it():
    image, corners = drawn_base(tile=42.0, ground=1.3, stripes=CARPET)
    work, scale = _work(image)
    rgb, tile = np.asarray(work, dtype=np.float32), 42.0 * scale
    u, v = origin_of(corners * scale, tile)
    for du, dv in ((0, 0), (2, -1), (-3, 4)):
        for off in (0.0, 0.25):                                # the lattice's phase can be that far off the tiles
            assert _rim_place(rgb, tile / 2, ASPECT, u + du + off, v + dv - off) == [-du, -dv]
    plain, _ = drawn_base(tile=42.0, ground=1.3)               # nothing is drawn round the field: nothing is said
    assert _rim_place(np.asarray(_work(plain)[0], dtype=np.float32), tile / 2, ASPECT, u, v) == [None, None]


def test_the_ground_frames_the_field_nearest_to_it_when_the_phase_is_between_two_places():
    # th19_war_43: the walls' lattice lies a third of a tile off the tiles, and the place on the far side of the
    # field answered as well as the near one.
    image, corners = drawn_base(tile=42.0, ground=1.0)
    work, scale = _work(image)
    rgb = np.asarray(work.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    tile = 42.0 * scale
    u, v = origin_of(corners * scale, tile)
    for off in ((0.3, 0.0), (-0.2, 0.3), (0.0, -0.2)):
        frame = _Framing(work, rgb, tile / 2, ASPECT, ((u + off[0]) % 1.0, (v + off[1]) % 1.0))
        assert frame.framed
        assert abs(frame.best[0] - u - off[0]) < 0.01 and abs(frame.best[1] - v - off[1]) < 0.01


def test_a_field_holds_the_base_or_leaves_its_end_outside():
    image, corners = drawn_base(tile=42.0, ground=1.2, seed=1)
    geom = MapGeometry(corners)
    assert holds_base(image, corners)
    assert holds_base(image, geom.tile_to_pixel(FIELD + (1.0, -1.0)))
    for move in ((6.0, 0.0), (0.0, -7.0), (-5.0, 4.0), (11.0, 12.0)):
        assert not holds_base(image, geom.tile_to_pixel(FIELD + move))


class Sightings:
    """Stands in for the exemplar library: buildings seen on and off the field, wherever the grid lies."""

    def __init__(self, on, off):
        self.on, self.off = on, off

    def beyond(self, image, corners):
        return self.on, self.off


def test_buildings_seen_beyond_a_field_that_holds_the_base_do_not_move_it():
    # Sprites the library does not know are matched wherever something looks
    # alike (th18_war_216: a grid a third of a tile out was moved 12 tiles
    # for five such matches). The base says where it ends: a move that would
    # leave it outside the field is not made.
    image, corners = drawn_base(tile=42.0, ground=1.2, seed=1)
    seen = Sightings(on=[(32, 0, 0.9), (32, 41, 0.9), (20, 20, 0.9)], off=[(-9, y, 0.9) for y in (4, 14, 24, 34)])
    same, note = move_onto_field(seen, image, corners)
    assert note is None and np.array_equal(same, corners)
    # the same sightings do move a grid whose field leaves the base outside
    away = MapGeometry(corners).tile_to_pixel(FIELD + (9.0, 0.0))
    back, note = move_onto_field(seen, image, away)
    assert note and corner_error_tiles(back, corners) < 0.05


def test_buildings_all_kept_on_the_field_move_it_whatever_stands_past_its_lower_edges(monkeypatch):
    # th18_defence_101: a base two tiles and one beyond the field's upper edges, 45 buildings matched on the field
    # and six just outside it; trees along the lower edges were full of strong edges, so the field moved onto the
    # buildings seemed to leave the base's end outside, and the move was not made.
    import clashrl.vision.rules as rules
    image, corners = drawn_base(tile=42.0, ground=1.2, seed=1)
    found = MapGeometry(corners).tile_to_pixel(FIELD + (2.0, 1.0))
    monkeypatch.setattr(rules, "holds_base", lambda image, c: bool(np.abs(np.asarray(c) - found).max() < 1.0))
    on = [(x, y, 0.9) for x in (0, 12, 25, 38) for y in (2, 20, 39)]
    off = [(-2, 10, 0.9), (-2, 30, 0.9), (10, -1, 0.8), (30, -1, 0.8)]
    back, note = move_onto_field(Sightings(on, off), image, found)
    assert note and "(-2, -1)" in note and corner_error_tiles(back, corners) < 0.05
    # ... not when the move takes a building off the field: the base is not where the others say
    same, note = move_onto_field(Sightings(on + [(41, 20, 0.9)], off + [(-2, 20, 0.9), (20, -1, 0.9)]), image, found)
    assert note is None and np.array_equal(same, found)
    # ... nor when those beyond are as many as those on it: chance matches of sprites the library does not know
    same, note = move_onto_field(Sightings(on[:4], off), image, found)
    assert note is None and np.array_equal(same, found)


def test_one_building_beyond_moves_a_grid_whose_place_was_not_sure_when_no_other_leaves_the_field():
    # th17_defence_85: a base that fills the field, the grid one tile along x; of the buildings on the last row
    # one was seen beyond the field. Nothing else in the parse notices a whole-tile move: every piece came out one
    # tile off. Three buildings are asked of a grid whose place the ground and the base agreed on.
    image, corners = drawn_base(tile=42.0, ground=1.2, seed=1)
    found = MapGeometry(corners).tile_to_pixel(FIELD + (-1.0, 0.0))
    on = [(x, y, 0.9) for x in (1, 12, 25, 38) for y in (0, 20, 41)]
    seen = Sightings(on, off=[(42, 13, 0.72)])
    same, note = move_onto_field(seen, image, found)
    assert note is None and np.array_equal(same, found)
    back, note = move_onto_field(seen, image, found, sure=False)
    assert note and "(+1, +0)" in note and corner_error_tiles(back, corners) < 0.05
    # ... not when the move would take a building off the field: one of the two is not the base's
    seen = Sightings(on + [(0, 30, 0.9)], off=[(42, 13, 0.72)])
    same, note = move_onto_field(seen, image, found, sure=False)
    assert note is None and np.array_equal(same, found)
    # ... nor for a building too far off for any field to hold it with the rest (scenery that looks like one)
    seen = Sightings(on, off=[(20, 52, 0.75)])
    same, note = move_onto_field(seen, image, found, sure=False)
    assert note is None and np.array_equal(same, found)


def test_a_grid_the_grid_stage_was_not_sure_of_is_parsed_as_such(monkeypatch):
    # `parse_image` hands the grid stage's own doubt on, and `parse_with_rules` hands it to `move_onto_field`.
    import clashrl.vision.pipeline as pipeline
    import clashrl.vision.rules as rules
    from clashrl.vision.exemplar import ExemplarLibrary

    corners = field_corners((640, 480), 10.0)
    asked = []

    class Parsed(Exception):
        pass

    def parse(library, image, c, th=None, corners_given=False, sure=True):
        asked.append((corners_given, sure))
        raise Parsed

    monkeypatch.setattr(pipeline, "settle_grid", lambda library, image, c: (c, None))
    monkeypatch.setattr(pipeline, "parse_with_rules", parse)
    for placed, sure in (({"sure": False}, False), ({"sure": True}, True)):
        grid = GridEstimate(corners, 10.0, 7.5, 0.5, 0.5, (True, True), {"placed": placed})
        monkeypatch.setattr(pipeline, "detect_grid", lambda image: grid)
        with pytest.raises(Parsed):
            pipeline.parse_image(Image.new("RGB", (640, 480)), ExemplarLibrary())
        assert asked[-1] == (False, sure)
    with pytest.raises(Parsed):                    # corners that were given are not doubted
        pipeline.parse_image(Image.new("RGB", (640, 480)), ExemplarLibrary(), corners=corners)
    assert asked[-1] == (True, True)

    class Stop(Exception):
        pass

    def moved(library, image, c, sure=True):
        asked.append(sure)
        raise Stop

    library = ExemplarLibrary()
    monkeypatch.setattr(rules, "settle_phase", lambda library, image, c, reread=True: ((0, 0), [0.0, 0.0]))
    monkeypatch.setattr(ExemplarLibrary, "fit_grid", lambda self, image, c: (c, None))
    monkeypatch.setattr(rules, "move_onto_field", moved)
    with pytest.raises(Stop):
        rules.parse_with_rules(library, Image.new("RGB", (640, 480)), corners, sure=False)
    assert asked[-1] is False


# ------------------------------------------------------------ the whole way

@pytest.mark.parametrize("tile, ground, shift, seed", [
    (42.0, 1.2, (60.0, -25.0), 1), (42.0, 1.3, (-40.0, 30.0), 1), (46.0, 1.2, (-80.0, 10.0), 3),
    (38.0, 1.15, (30.0, 40.0), 4), (42.0, 1.0, (0.0, 0.0), 1)])
def test_a_base_on_ground_wider_than_the_field_is_found(tile, ground, shift, seed):
    # The ground's outline is 1.4 times the field's size here and its tile
    # pattern says 1.2 to 1.5 times the tile: the grid used to be read off
    # those, 5 to 13 tiles out.
    image, corners = drawn_base(tile=tile, ground=ground, shift=shift, seed=seed)
    grid = detect_grid(image)
    assert corner_error_tiles(grid.corners, corners) < 0.35, grid.info
    assert abs(grid.tile_w / tile - 1) < 0.006


@pytest.mark.parametrize("tile, ground, seed", [(42.0, 1.2, 0), (40.0, 1.25, 2)])
def test_a_base_beside_a_lattice_at_another_pitch_is_found(tile, ground, seed):
    image, corners = drawn_base(tile=tile, ground=ground, decoy=1.37, seed=seed)
    grid = detect_grid(image)
    assert corner_error_tiles(grid.corners, corners) < 0.35, grid.info


def test_a_base_on_a_floor_with_a_carpet_round_the_field_is_found():
    image, corners = drawn_base(tile=38.0, ground=1.3, shift=(20.0, 15.0), seed=2, stripes=CARPET)
    grid = detect_grid(image)
    assert corner_error_tiles(grid.corners, corners) < 0.35, grid.info
    assert grid.confident


def test_a_grid_at_a_size_nothing_stands_on_is_not_confident():
    info = {"smooth": {"fits": True}, "lattice_size": {"backed": False}}
    grid = GridEstimate(np.zeros((4, 2)), 40.0, 0.75, 0.5, 0.5, (True, True), info)
    assert not grid.confident
    info["lattice_size"]["backed"] = True
    assert grid.confident
    info["placed"] = {"sure": False}
    assert not grid.confident


# ------------------------------------------------------------ real pictures

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOTS = ROOT / "data" / "screenshots"
LABELS = ROOT / "data" / "labels"

# Pictures the detector read 1 to 23 tiles off, sure of itself in half of
# them: the ground of their scenery runs on beyond the field, or is not
# smooth, and its outline set the grid's size and place.
WIDE_GROUND = ["th13_war_320", "th14_defence_100", "th14_defence_103", "th14_war_246", "th15_defence_101",
               "th15_defence_99", "th15_war_155",
               "th16_defence_86", "th16_farm_34", "th16_war_146", "th17_defence_89", "th17_defence_90", "th17_farm_41",
               "th17_war_208", "th18_war_216", "th18_defence_102", "th18_war_215", "th18_defence_103", "th18_war_214",
               "th18_war_213"]
# Pictures of the same sceneries it read right: they stay right.
RIGHT_BEFORE = ["th13_farm_83", "th13_war_321", "th14_farm_55", "th14_war_247", "th15_farm_42", "th15_war_153",
                "th16_war_144", "th16_war_145", "th17_war_206", "th17_war_207"]
# Town Hall 19: a wooden floor with a carpet round the field (3 and 17 tiles off), a lawn with walls in rows three
# tiles apart (the size 13% small), a sandy field among lava and rock.
NEW_GROUND = ["th19_defence_23", "th19_defence_24", "th19_defence_25", "th19_war_44", "th19_war_45", "th19_war_46"]


@pytest.mark.parametrize("name", WIDE_GROUND + RIGHT_BEFORE + NEW_GROUND)
def test_grid_on_labelled_screenshots_of_big_bases(name):
    path, label = SCREENSHOTS / f"{name}.jpg", LABELS / f"{name}.json"
    if not path.exists() or not label.exists():
        pytest.skip("screenshot or its label not available")
    grid = detect_grid(Image.open(path))
    assert corner_error_tiles(grid.corners, load_label(label).corners) < 0.5
