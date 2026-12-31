from collections import Counter
from dataclasses import replace
import dataclasses
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from clashrl import pathing, stats
from clashrl.basegen import generate_base, load_layout
from clashrl.baselines import FunnelAgent, RandomAgent, run_episode, scripted_attack, world_digest
from clashrl.env import (CHALLENGE_ARMIES, DEPLOY_TYPES, FULL_ARMIES, GRID_CHANNELS, HERO_TYPES,
                         ClashAttackEnv)
import clashrl.world as world_module
from clashrl.world import TICK, Troop, World, Placement


def spawn(w: World, name: str, x: float, y: float):
    """Put one troop of the army at an exact position (skipping the red zone)."""
    free = np.argwhere(w.deploy_mask())[0]
    assert w.deploy(name, int(free[0]), int(free[1]))
    t = w.troops[-1]
    t.x, t.y = x, y
    return t


def walked(w, troop, until):
    """Step until `until()` is true; returns how far the troop moved."""
    dist, last = 0.0, (troop.x, troop.y)
    while not until() and not w.done:
        w.step()
        dist += float(np.hypot(troop.x - last[0], troop.y - last[1]))
        last = (troop.x, troop.y)
    return dist


def pin(t):
    """Stop a troop from walking away so a test can reason about distances."""
    t.stats = replace(t.stats, speed=0.0)
    return t


def wall_ring(x0: int, y0: int, x1: int, y1: int, level: int = 1) -> list[Placement]:
    """A closed rectangle of walls with corners (x0, y0) and (x1, y1)."""
    tiles = [(x, y) for x in range(x0, x1 + 1) for y in (y0, y1)]
    tiles += [(x, y) for y in range(y0 + 1, y1) for x in (x0, x1)]
    return [Placement("wall", x, y, level) for x, y in tiles]


# ------------------------------------------------------------ deploy and stars

def test_cannot_deploy_in_red_zone():
    w = World([Placement("cannon", 20, 20)], {"barbarian": 1})
    assert not w.can_deploy("barbarian", 19, 19)  # 1-tile border
    assert not w.can_deploy("barbarian", 21, 21)  # on the building
    assert w.can_deploy("barbarian", 18, 18)


def test_destroying_building_frees_red_zone():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    w._damage_building(w.buildings[0], 1e9)
    assert w.can_deploy("barbarian", 20, 20)


def test_troop_appears_exactly_where_it_is_dropped():
    # MAP-9: no snapping and no random offset. A whole number is a tile and
    # means its center.
    w = World([Placement("cannon", 20, 20)], {"barbarian": 3, "lightning_spell": 1})
    assert w.deploy("barbarian", 5.25, 7.8) and (w.troops[-1].x, w.troops[-1].y) == (5.25, 7.8)
    assert w.deploy("barbarian", 5, 7) and (w.troops[-1].x, w.troops[-1].y) == (5.5, 7.5)
    assert w.deploy("barbarian", np.int64(5), np.int64(7)) and (w.troops[-1].x, w.troops[-1].y) == (5.5, 7.5)
    assert not w.can_deploy("barbarian", 19.9, 19.9)       # a point in the red zone
    assert w.deploy("lightning_spell", 21.25, 21.75)
    assert (w.spells_cast[-1].x, w.spells_cast[-1].y) == (21.25, 21.75)


def test_ring_around_the_map_is_always_deployable():
    # MAP-2: 3 tiles beyond the 44 x 44 on every side, whatever stands at the edge.
    from clashrl.world import LEVEL_SIZE, RING
    assert (RING, LEVEL_SIZE) == (3, 50)
    layout = [Placement("builder_hut", 0, 20), Placement("wall", 43, 43)]
    w = World(layout, {"barbarian": 4, "archer": 1})
    assert not w.can_deploy("barbarian", 0, 19) and not w.can_deploy("barbarian", 43, 42)
    for x, y in [(-1, 20), (-3, -3), (46, 46), (-0.01, 21.0), (46.99, 10.0), (20, -3), (44, 44)]:
        assert w.can_deploy("barbarian", x, y), (x, y)
    for x, y in [(-4, 20), (47, 20), (20, -3.01), (20.0, 47.0)]:
        assert not w.can_deploy("barbarian", x, y), (x, y)
    mask = w.deploy_mask()
    full = w.deploy_mask(ring=True)
    assert mask.shape == (44, 44) and full.shape == (50, 50)
    assert (full[3:-3, 3:-3] == mask).all() and full.sum() == mask.sum() + 50 * 50 - 44 * 44
    # Dropped out there, troops walk in and fight as usual.
    assert w.deploy("barbarian", -2.5, 21.0) and w.deploy("barbarian", 46, 46)
    assert w.deploy("archer", -3, -3)
    assert (w.troops[1].x, w.troops[1].y) == (46.5, 46.5)
    w.run(60)
    assert w.destruction == 1.0


def test_troops_walk_round_walls_through_the_ring():
    # A wall across the whole map, edge to edge: the way round is over the ring.
    layout = [Placement("builder_hut", 30, 20)] + [Placement("wall", 20, y) for y in range(22)]
    layout += [Placement("wall", 20, y) for y in range(22, 44)]
    w = World(layout, {"barbarian": 1}, mechanics=replace(stats.mechanics(), wall_cost_base=100.0))
    barb = spawn(w, "barbarian", 16.5, 3.5)
    hut = w.buildings[0]
    ys = []

    def arrived():
        ys.append(barb.y)
        return hut.hp < hut.stats.hp
    walked(w, barb, arrived)
    assert min(ys) < 0.0 and hut.hp < hut.stats.hp
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])


def test_stars():
    layout = [Placement("town_hall", 10, 10), Placement("builder_hut", 30, 30)]
    w = World(layout, {})
    w._damage_building(w.buildings[0], 1e9)
    assert w.stars == 2  # 50% + town hall
    w._damage_building(w.buildings[1], 1e9)
    assert w.stars == 3


def test_walls_do_not_count_toward_destruction():
    layout = [Placement("builder_hut", 10, 10), Placement("wall", 30, 30)]
    w = World(layout, {})
    w._damage_building(w.buildings[0], 1e9)
    assert w.destruction == 1.0


def test_destruction_percent_rounds_up():
    # 28 of 75 buildings is 37.33%, which the game shows as 38%.
    layout = [Placement("builder_hut", 3 + 3 * (i % 12), 3 + 3 * (i // 12)) for i in range(75)]
    w = World(layout, {"barbarian": 1})
    for b in w.buildings[:28]:
        w._damage_building(b, 1e9)
    assert w.destruction_percent == 38
    assert w.stars == 0
    for b in w.buildings[28:37]:
        w._damage_building(b, 1e9)
    assert w.destruction_percent == 50 and w.stars == 1  # 37/75 = 49.3% -> 50%


# ------------------------------------------------------------------- pathing

def test_troops_walk_through_a_gap_instead_of_breaking_walls():
    # Hut enclosed by walls with one gap, troop dropped in front of the gap.
    layout = [Placement("builder_hut", 20, 20)]
    layout += [p for p in wall_ring(18, 18, 23, 23) if (p.x, p.y) != (18, 21)]
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 15.5, 19.5)
    while w.buildings[0].alive and w.time < 40:
        w.step()
        assert barb.blocking_wall is None
    assert not w.buildings[0].alive
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])


def test_troops_slip_between_diagonal_walls():
    # A missing corner leaves two walls touching only diagonally: not a barrier.
    ring = [p for p in wall_ring(18, 18, 23, 23) if (p.x, p.y) != (18, 18)]
    w = World([Placement("builder_hut", 20, 20)] + ring, {"barbarian": 2})
    near = spawn(w, "barbarian", 16.5, 16.5)      # outside the open corner
    far = spawn(w, "barbarian", 25.5, 25.5)       # outside the opposite, closed corner
    w.step()
    assert near.blocking_wall is None
    assert far.blocking_wall is None              # a 15 tile walk round beats a healthy wall
    w.run(1.5)
    assert 18 < near.x < 20 and 18 < near.y < 20  # walked in through the corner
    w.run(30)
    assert not w.buildings[0].alive
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])


def test_open_ground_is_walked_in_a_straight_line():
    # PATH-1: with nothing in the way a troop walks the straight line to the
    # nearest point of the building, not a path along the grid.
    w = World([Placement("gold_storage", 30, 20)], {"barbarian": 1})
    barb = spawn(w, "barbarian", 6.3, 9.1)
    store = w.buildings[0]
    start, goal = (barb.x, barb.y), (30.5, 20.5)       # the nearest corner of the core
    ux, uy = goal[0] - start[0], goal[1] - start[1]
    straight = float(np.hypot(ux, uy))
    off = []

    def arrived():
        off.append(abs((barb.x - start[0]) * uy - (barb.y - start[1]) * ux) / straight)
        return store.hp < store.stats.hp
    dist = walked(w, barb, arrived)
    assert max(off) < 1e-6
    assert straight - 0.4 - 0.2 < dist < straight - 0.4 + 0.2
    assert barb.path is None


def test_path_turns_into_a_straight_line_once_the_way_is_clear():
    # A long wall between troop and hut: round the end of it on the grid, then
    # straight at the hut.
    layout = [Placement("builder_hut", 26, 20)] + [Placement("wall", 20, y) for y in range(10, 32)]
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 14.5, 14.5)
    hut = w.buildings[0]
    w.step()
    assert barb.path is not None and barb.blocking_wall is None
    seen_straight = []

    def arrived():
        if barb.path is None and not seen_straight:
            seen_straight.append((barb.x, barb.y))
        return hut.hp < hut.stats.hp
    dist = walked(w, barb, arrived)
    assert seen_straight and seen_straight[0][0] < 22.0      # as soon as it is past the wall
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])
    # round the wall's end at (20, 10) in two straight stretches, give or take the grid
    shortest = float(np.hypot(5.5, 4.5) + np.hypot(6.5, 10.5)) - 0.4
    assert shortest - 0.3 < dist < shortest + 1.5


def test_line_clear():
    s = pathing.stride(8)
    terr = [pathing.FREE] * (s * s)
    terr[(3 + 1) * s + 3 + 1] = pathing.WALL          # the cell [3,4) x [3,4)
    clear = lambda *line: pathing.line_clear(terr, s, *line)
    assert clear(0.5, 0.5, 7.5, 0.5) and clear(0.5, 2.9, 7.5, 2.9) and clear(1.2, 5.5, 1.2, 0.5)
    assert not clear(0.5, 3.5, 7.5, 3.5) and not clear(7.5, 3.5, 0.5, 3.5)
    assert not clear(3.5, 0.5, 3.5, 7.5) and not clear(0.5, 0.5, 7.5, 7.5)
    assert not clear(0.5, 3.5, 3.2, 3.5)              # ends inside it
    assert clear(3.5, 3.5, 7.5, 3.5)                  # the starting cell is not looked at
    assert clear(0.5, 0.5, 2.9, 2.9) and clear(0.5, 4.5, 2.5, 7.5)


def test_path_fields_keep_up_with_the_map():
    # Fields are searched toward whoever asks and kept while buildings and
    # walls fall. Whatever was asked before, the answer has to be the cost of
    # the cheapest path on the map as it is now.
    import heapq
    from clashrl.world import _CS

    def cheapest(w, goals, q):
        dist = w._blank[:]
        heap = [(0.0, g) for g in goals]
        for g in goals:
            dist[g] = 0.0
        moves = [(o, pathing.STEP) for o in (_CS, -_CS, 1, -1)]
        moves += [(o, pathing.DIAG) for o in (_CS + 1, _CS - 1, -_CS + 1, -_CS - 1)]
        while heap:
            cost, i = heapq.heappop(heap)
            if cost > dist[i]:
                continue
            cost += w._extra[i]
            for off, step in moves:
                if cost + step < dist[i + off]:
                    dist[i + off] = cost + step
                    heapq.heappush(heap, (cost + step, i + off))
        return dist[q]

    rng = np.random.default_rng(3)
    w = World(generate_base(5, rng), {"barbarian": 1}, seed=3)
    targets = [b for b in w.buildings if b.stats.name in ("town_hall", "mortar", "gold_storage")]
    fields = {b.id: pathing.Field(w._blank, b.cells) for b in targets}
    others = [b for b in w.buildings if b not in targets]
    checked = 0
    for _ in range(8):
        for b in targets:
            field = fields[b.id]
            pathing.catch_up(field, w._path_log, _CS)
            for _ in range(3):
                x, y = (int(v) for v in rng.integers(1, _CS - 1, 2))
                q = x * _CS + y
                got = pathing.settle(field, w._extra, _CS, q)
                assert got == pytest.approx(cheapest(w, b.cells, q))
                # the parent pointers lead to the building at that cost
                if 0.0 < got < pathing.INF:
                    i, total = q, 0.0
                    while field.parent[i] >= 0:
                        j = field.parent[i]
                        total += (pathing.STEP if abs(j - i) in (1, _CS) else pathing.DIAG) + w._extra[j]
                        i = j
                    assert field.dist[i] == 0.0 and total == pytest.approx(got)
                checked += 1
        for _ in range(6):                             # knock things down or weaken walls
            b = others[int(rng.integers(len(others)))]
            if b.hp > 0:
                w._damage_building(b, b.stats.hp * float(rng.choice([0.3, 0.6, 5.0])))
    assert checked >= 72


# ------------------------------------------------------------- building cores

def test_core_sizes():
    # U-6: the solid core is the footprint less half a tile on every side; the
    # 4x4 army camp has a 2x2 core; a wall fills its tile.
    layout = [Placement("town_hall", 10, 10), Placement("army_camp", 20, 10), Placement("cannon", 30, 10),
              Placement("builder_hut", 10, 20), Placement("wall", 20, 20)]
    w = World(layout, {})
    core = lambda b: (b.kx0, b.ky0, b.kx1, b.ky1)
    th, camp, cannon, hut, wall = w.buildings
    assert core(th) == (10.5, 10.5, 13.5, 13.5)
    assert core(camp) == (21.0, 11.0, 23.0, 13.0)
    assert core(cannon) == (30.5, 10.5, 32.5, 12.5)
    assert core(hut) == (10.5, 20.5, 11.5, 21.5)
    assert core(wall) == (20.0, 20.0, 21.0, 21.0)


def test_troops_walk_between_buildings_that_touch():
    # Five storages side by side. Their cores leave 1-tile corridors, so a
    # giant heading for the cannon behind them walks straight through the row.
    layout = [Placement("cannon", 16, 26)]
    layout += [Placement("gold_storage", x, 20) for x in (10, 13, 16, 19, 22)]
    w = World(layout, {"giant": 1})
    giant = spawn(w, "giant", 18.5, 17.5)
    cannon = w.buildings[0]
    xs = []

    def arrived():
        if 20.5 < giant.y < 22.5:
            xs.append(giant.x)
        return cannon.hp < cannon.stats.hp
    assert walked(w, giant, arrived) < 10          # round the end of the row is over 20
    assert xs and all(18.5 <= x <= 19.5 for x in xs)   # between two cores


def test_building_touching_a_wall_leaves_half_a_tile():
    # A long wall with a storage plugging its gap: the storage's rim is a way through.
    layout = [Placement("cannon", 26, 20), Placement("gold_storage", 20, 20)]
    layout += [Placement("wall", 20, y) for y in list(range(8, 20)) + list(range(23, 35))]
    w = World(layout, {"giant": 1})
    giant = spawn(w, "giant", 15.5, 21.5)
    cannon = w.buildings[0]
    assert walked(w, giant, lambda: cannon.hp < cannon.stats.hp) < 13
    assert giant.blocking_wall is None
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])


def test_range_is_measured_to_the_core():
    # U-7: a barbarian (range 0.4) has to step into the rim of the footprint;
    # an archer (3.5) stops less than 3 tiles from the edge of a 3x3 building.
    w = World([Placement("gold_storage", 20, 20)], {"barbarian": 1, "archer": 1})
    store = w.buildings[0]
    barb = spawn(w, "barbarian", 10.5, 21.5)
    archer = spawn(w, "archer", 10.5, 21.5)
    w.run(10)
    assert store.hp < store.stats.hp
    assert store.dist_to(barb.x, barb.y) == 0.0 and 0.0 < store.core_dist(barb.x, barb.y) < 0.4
    assert 3.0 <= store.core_dist(archer.x, archer.y) < 3.5
    assert 2.5 <= store.dist_to(archer.x, archer.y) < 3.0


def test_nearest_building_is_judged_by_its_core():
    # TGT-3: the camp's footprint is nearer, the hut's core is.
    layout = [Placement("army_camp", 14, 19), Placement("builder_hut", 6, 20)]
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 11.2, 21.0)
    camp, hut = w.buildings
    assert camp.dist_to(11.2, 21.0) < hut.dist_to(11.2, 21.0)
    assert camp.core_dist(11.2, 21.0) > hut.core_dist(11.2, 21.0)
    w.step()
    assert barb.target is hut


def test_air_troops_measure_center_to_center():
    w = World([Placement("cannon", 20, 20)], {"balloon": 1})
    balloon = spawn(w, "balloon", 12.0, 21.5)
    cannon = w.buildings[0]
    while cannon.hp == cannon.stats.hp and w.time < 30:
        w.step()
    assert 0.3 < abs(balloon.x - cannon.cx) <= 0.5 and balloon.y == cannon.cy


# ----------------------------------------------------------------- wall cost

def ring_with_far_gap():
    """A hut in a 15x15 wall ring whose only gap is on the right side. For a
    troop on the left the way round is about 30 tiles longer than straight
    through the wall."""
    layout = [Placement("builder_hut", 16, 16)]
    return layout + [p for p in wall_ring(10, 10, 24, 24) if (p.x, p.y) != (24, 17)]


def test_full_health_wall_is_walked_around():
    # PATH-2/PATH-3: a full-health piece costs about 40 tiles of walking.
    w = World(ring_with_far_gap(), {"barbarian": 1})
    barb = spawn(w, "barbarian", 8.5, 17.5)
    w.step()
    assert barb.blocking_wall is None
    walked, last = 0.0, (barb.x, barb.y)
    while w.buildings[0].hp == 250 and w.time < 40:
        w.step()
        walked += np.hypot(barb.x - last[0], barb.y - last[1])
        last = (barb.x, barb.y)
    assert 28 < walked < 40                       # the long way round, through the gap
    assert all(b.hp == b.stats.hp for b in w.buildings[1:])


def test_nearly_dead_wall_is_attacked_instead():
    # The same wall at 20% health costs about 16 tiles: cheaper than the detour.
    w = World(ring_with_far_gap(), {"barbarian": 1})
    for b in w.buildings[1:]:
        w._damage_building(b, 80)
    barb = spawn(w, "barbarian", 8.5, 17.5)
    w.step()
    wall = barb.blocking_wall
    assert wall is not None and wall.x == 10
    w.run(6)
    assert not wall.alive                         # three hits of 9 on its last 20 hit points
    assert sum(not b.alive for b in w.buildings[1:]) == 1


def test_wall_cost_follows_health():
    flat = replace(stats.mechanics(), wall_cost_random=0.0)
    w = World([Placement("builder_hut", 20, 20), Placement("wall", 10, 10, 5)], {}, mechanics=flat)
    wall = w.buildings[1]
    cost = lambda: w._extra[wall.cells[0]] * len(wall.cells) ** 0.5
    assert cost() == pytest.approx(40.0)
    w._damage_building(wall, 0.1 * wall.stats.hp)
    assert cost() == pytest.approx(40.0)          # not re-costed for a scratch
    w._damage_building(wall, 0.4 * wall.stats.hp)
    assert cost() == pytest.approx(10 + 30 * 0.5)
    w._damage_building(wall, 0.45 * wall.stats.hp)
    assert cost() == pytest.approx(10 + 30 * 0.05)


def test_troops_converge_on_a_wall_another_troop_chose():
    # PATH-2: a piece some troop picked in the last 4 s is cheaper for the rest.
    flat = replace(stats.mechanics(), wall_cost_random=0.0)
    layout = [Placement("builder_hut", 20, 20)] + wall_ring(18, 18, 23, 23)

    def second_troop_wall(with_first: bool):
        w = World(layout, {"barbarian": 2}, mechanics=flat)
        if with_first:
            first = spawn(w, "barbarian", 15.5, 20.5)     # goes through the left side
            w.step()
            assert first.blocking_wall.x == 18
        second = spawn(w, "barbarian", 17.5, 15.5)        # nearer to the top side
        w.step()
        return second.blocking_wall, w

    alone, _ = second_troop_wall(False)
    assert alone.y == 18                                  # on its own: the top side
    joined, w = second_troop_wall(True)
    assert joined is w.troops[0].blocking_wall            # with company: the piece already chosen
    # The discount runs out 4 s after the last troop chose the piece.
    cost = lambda: w._extra[joined.cells[0]] * len(joined.cells) ** 0.5
    assert cost() == pytest.approx(10 + 30 * 0.75)
    for t in w.troops:
        pin(t)
    w.run(4.2)
    w._expire_selected()
    assert cost() == pytest.approx(40.0)


def test_barbarian_destroys_undefended_hut():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    assert w.deploy("barbarian", 10, 10)
    w.run(120)
    assert w.destruction == 1.0 and w.done


# ------------------------------------------------------- looking again

def test_wall_attackers_pour_through_the_first_hole():
    # PATH-5: when any wall piece goes down, troops breaking other pieces drop
    # theirs and search again within 0.8 s.
    layout = [Placement("builder_hut", 20, 20)] + wall_ring(18, 18, 23, 23, level=5)
    w = World(layout, {"barbarian": 2})
    left = spawn(w, "barbarian", 15.5, 20.5)
    right = spawn(w, "barbarian", 26.5, 21.5)
    w.run(3)
    a, b = left.blocking_wall, right.blocking_wall
    assert a.x == 18 and b.x == 23 and a.hp < 1200 and b.hp < 1200
    w._damage_building(a, 1e9)                    # the left piece falls
    hp = b.hp
    w.run(1.5)
    assert right.blocking_wall is None and left.blocking_wall is None
    w.run(20)
    assert b.hp >= hp - 9                         # at most the swing already under way
    assert right.x < 22                           # it went round and in through the hole
    assert sum(not x.alive for x in w.buildings[1:]) == 1
    assert w.buildings[0].hp < 250


def test_walking_troop_looks_again_after_six_seconds():
    # TGT-7: a troop on its way does not switch to a building that became
    # reachable, until 6 s have passed without it getting into range.
    layout = [Placement("builder_hut", 24, 20), Placement("builder_hut", 4, 20)]
    layout += wall_ring(2, 18, 7, 23) + wall_ring(1, 17, 8, 24)
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 9.5, 20.5)
    barb.stats = replace(barb.stats, speed=0.5)
    far, near = w.buildings[:2]
    w.step()
    assert barb.target is far                     # two walls in the way of the near one
    for wall in w.buildings[2:]:
        w._damage_building(wall, 1e9)
    w.run(5.7)
    assert barb.target is far and barb.x > 9.5    # still walking to its first choice
    w.run(0.4)
    assert barb.target is near


# -------------------------------------------------------------- target choice

def walled_and_open_huts():
    """A hut 3.5 tiles away inside a closed wall ring, another 5.5 tiles away in the open."""
    layout = [Placement("builder_hut", 14, 20), Placement("builder_hut", 10, 26)]
    return layout + wall_ring(12, 18, 17, 23)


def test_target_is_the_cheapest_walk_not_the_nearest_building():
    # TGT-4: every wall piece on the way counts as 7 tiles of walking.
    w = World(walled_and_open_huts(), {"barbarian": 1})
    barb = spawn(w, "barbarian", 10.5, 20.5)
    w.step()
    walled, open_ = w.buildings[:2]
    assert walled.dist_to(barb.x, barb.y) < open_.dist_to(barb.x, barb.y)
    assert barb.target is open_ and barb.blocking_wall is None


def test_wall_penalty_decides_between_candidates():
    # With no penalty per wall piece the nearer, walled hut wins again.
    m = replace(stats.mechanics(), wall_path_penalty=0.0)
    w = World(walled_and_open_huts(), {"barbarian": 1}, mechanics=m)
    barb = spawn(w, "barbarian", 10.5, 20.5)
    w.step()
    assert barb.target is w.buildings[0]
    assert barb.blocking_wall is not None and barb.blocking_wall.x == 12


def test_target_already_in_range_wins_without_moving():
    # TGT-4 step 1 / TGT-10: an archer shoots the walled hut over the wall.
    w = World(walled_and_open_huts(), {"archer": 1})
    archer = spawn(w, "archer", 11.5, 20.5)       # 3 tiles from the hut's core, wall in between
    w.run(3)
    assert archer.target is w.buildings[0] and archer.blocking_wall is None
    assert (archer.x, archer.y) == (11.5, 20.5)
    assert w.buildings[0].hp < 250
    assert all(b.hp == b.stats.hp for b in w.buildings[2:])   # no wall was touched


def test_only_the_nearest_candidates_are_compared():
    # Three walled huts are nearer than the open one. With a list of 3 the open
    # hut is never looked at; with a list of 4 it wins. (The huts are spaced so
    # that the random part of the wall cost cannot change the order.)
    layout = [Placement("builder_hut", 14, 20), Placement("builder_hut", 14, 14),
              Placement("builder_hut", 14, 26), Placement("builder_hut", 1, 20)]
    layout += wall_ring(12, 12, 17, 29)
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 10.5, 21.0)
    w.step()
    assert barb.target is w.buildings[0] and barb.blocking_wall is not None
    w = World(layout, {"barbarian": 1}, mechanics=replace(stats.mechanics(), target_list_size=4))
    barb = spawn(w, "barbarian", 10.5, 21.0)
    w.step()
    assert barb.target is w.buildings[3]


def test_giants_compare_walks_among_defenses_only():
    # The nearer cannon is walled in, the farther one is open; the hut next to
    # the giant is not a candidate at all.
    layout = [Placement("cannon", 14, 20), Placement("cannon", 9, 27), Placement("builder_hut", 8, 20)]
    layout += wall_ring(12, 18, 18, 24)
    w = World(layout, {"giant": 1})
    giant = spawn(w, "giant", 10.5, 21.5)
    w.step()
    assert giant.target is w.buildings[1] and giant.blocking_wall is None


# ------------------------------------------------------------ data and caps

def test_movement_speed_is_internal_speed_over_100():
    assert stats.troop("barbarian").speed == pytest.approx(2.2)
    assert stats.troop("goblin").speed == pytest.approx(4.0)
    assert stats.troop("balloon").speed == pytest.approx(1.3)


def test_damage_per_hit():
    assert stats.troop("giant", 1).damage_per_hit == pytest.approx(24)       # 12 dps, 2 s
    assert stats.troop("wizard", 2).damage_per_hit == pytest.approx(105)     # 70 dps, 1.5 s
    assert stats.troop("wall_breaker", 2).damage_per_hit == pytest.approx(20)
    assert stats.building("cannon", 1).damage_per_hit == pytest.approx(5.6)
    assert stats.building("wizard_tower", 1).damage_per_hit == pytest.approx(14.3)


def test_unit_levels_per_town_hall():
    lv = stats.troop_level_at_th
    assert [lv("barbarian", th) for th in range(1, 6)] == [1, 1, 2, 2, 3]
    assert [lv("archer", th) for th in range(1, 6)] == [0, 1, 2, 2, 3]
    assert [lv("giant", th) for th in range(1, 6)] == [0, 1, 1, 2, 2]
    assert [lv("goblin", th) for th in range(1, 6)] == [0, 1, 2, 2, 3]
    assert [lv("wall_breaker", th) for th in range(1, 6)] == [0, 0, 1, 2, 2]
    assert [lv("balloon", th) for th in range(1, 6)] == [0, 0, 0, 2, 2]
    assert [lv("wizard", th) for th in range(1, 6)] == [0, 0, 0, 0, 2]
    assert [lv("lightning_spell", th) for th in range(1, 6)] == [0, 0, 0, 0, 4]


def test_camp_and_spell_capacity_per_town_hall():
    assert [stats.camp_capacity(th) for th in range(1, 6)] == [20, 30, 70, 80, 135]
    assert [stats.spell_capacity(th) for th in range(1, 6)] == [0, 0, 0, 0, 2]


def test_building_levels_per_town_hall():
    lv = stats.building_level_at_th
    assert [lv("cannon", th) for th in range(1, 6)] == [1, 3, 4, 5, 6]
    assert [lv("archer_tower", th) for th in range(1, 6)] == [0, 2, 3, 4, 6]
    assert [lv("mortar", th) for th in range(1, 6)] == [0, 0, 1, 2, 3]
    assert [lv("air_defense", th) for th in range(1, 6)] == [0, 0, 0, 2, 3]
    assert [lv("wizard_tower", th) for th in range(1, 6)] == [0, 0, 0, 0, 2]
    assert [lv("wall", th) for th in range(1, 6)] == [0, 2, 3, 4, 5]
    assert [lv("bomb", th) for th in range(1, 6)] == [0, 0, 2, 2, 3]
    assert [lv("spring_trap", th) for th in range(1, 6)] == [0, 0, 0, 1, 1]
    assert [lv("air_bomb", th) for th in range(1, 6)] == [0, 0, 0, 0, 2]


@pytest.mark.parametrize("th", [1, 2, 3, 4, 5])
def test_default_armies_are_legal(th):
    assert stats.army_problems(FULL_ARMIES[th], th) == []
    assert stats.army_problems(CHALLENGE_ARMIES[th], th) == []
    assert stats.army_housing(FULL_ARMIES[th]) == (stats.camp_capacity(th), stats.spell_capacity(th))
    assert stats.army_problems({"wizard": 1}, 4) != []     # not unlocked yet
    assert stats.army_problems({"giant": 7}, 2) != []      # 35 housing > 30


@pytest.mark.parametrize("th", [1, 2, 3, 4, 5])
def test_basegen_respects_town_hall_caps(th):
    for seed in range(5):
        layout = generate_base(th, np.random.default_rng(seed))
        World(layout, {})  # valid: nothing overlaps or leaves the map
        counts = Counter(p.name for p in layout)
        caps = {**stats.building_counts(th), **stats.trap_counts(th)}
        assert set(counts) <= set(caps)
        for name, cap in caps.items():
            if name == "wall":
                assert counts[name] <= cap
            else:
                assert counts[name] == cap, name
        for p in layout:
            assert p.level == stats.building_level_at_th(p.name, th), p.name
    assert not any(stats.building(p.name).is_trap
                   for p in generate_base(th, np.random.default_rng(0), traps=False))


# --------------------------------------------------------------- attack timing

def hit_times(w, building, seconds):
    """Times (start of the tick) at which a building lost hit points."""
    times = []
    for _ in range(int(round(seconds / TICK))):
        before, now = building.hp, w.time
        w.step()
        if building.hp < before:
            times.append(round(now, 1))
    return times


def test_first_hit_lands_one_windup_after_arriving():
    # U-8: a level 1 barbarian standing in range hits after 1 s, then once per second.
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    spawn(w, "barbarian", 20.2, 21.0)
    hut = w.buildings[0]
    assert hit_times(w, hut, 4.5) == [1.0, 2.0, 3.0, 4.0]
    assert hut.hp == 250 - 4 * 9


def test_windup_is_capped_and_then_the_attack_period_takes_over():
    # A giant hits every 2 s, but the first hit comes 1.5 s after it arrives.
    w = World([Placement("cannon", 20, 20)], {"giant": 1})
    spawn(w, "giant", 19.8, 21.5)
    assert hit_times(w, w.buildings[0], 8) == [1.5, 3.5, 5.5, 7.5]


def test_balloon_drops_its_first_bomb_early():
    # U-8 / AIR-2: 0.75 s after arriving (rounded up to a tick), then every 3 s.
    w = World([Placement("cannon", 20, 20)], {"balloon": 1})
    spawn(w, "balloon", 21.5, 21.5)
    assert stats.troop("balloon").windup == 0.75
    assert hit_times(w, w.buildings[0], 8) == [0.8, 3.8, 6.8]


def test_windup_starts_when_the_troop_arrives():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    barb = spawn(w, "barbarian", 15.0, 21.0)
    hut = w.buildings[0]
    arrived = None
    while hut.hp == 250:
        if arrived is None and hut.core_dist(barb.x, barb.y) < barb.stats.range:
            arrived = w.time
        w.step()
    assert w.time - TICK == pytest.approx(arrived + 1.0)


def test_troop_pauses_after_destroying_its_target():
    # U-9: idle for 0.2 to 1.0 s before it looks for the next target.
    pauses = []
    for seed in range(8):
        layout = [Placement("builder_hut", 20, 20, 1), Placement("builder_hut", 26, 20)]
        w = World(layout, {"barbarian": 1}, seed=seed)
        barb = spawn(w, "barbarian", 20.2, 21.0)
        w.buildings[0].hp = 9.0
        while w.buildings[0].alive:
            w.step()
        killed, pos = w.time, (barb.x, barb.y)
        assert barb.target is w.buildings[0]            # nothing new chosen yet
        while (barb.x, barb.y) == pos:
            w.step()
        assert barb.target is w.buildings[1]
        pauses.append(w.time - TICK - killed)
    assert all(0.2 - 1e-6 <= p <= 1.0 + TICK for p in pauses)
    assert max(pauses) - min(pauses) > 0.2              # it is random


def test_cooldown_equals_attack_speed_on_the_tick_of_a_shot():
    # The replay recorder relies on this to detect shots. The damage follows
    # when the cannonball arrives: 6.5 tiles at 12 tiles/s is 6 ticks of flight.
    w = World([Placement("cannon", 20, 20)], {"giant": 1})
    g = pin(spawn(w, "giant", 15.0, 21.5))
    cannon = w.buildings[0]
    fired, hit = [], []
    for tick in range(40):
        before = g.hp
        w.step()
        if cannon.cooldown == cannon.stats.attack_speed:
            fired.append(tick)
        if g.hp < before:
            hit.append(tick)
    # DEF-3: first shot one wind-up (0.8 s) after picking the target, then every 0.8 s.
    assert fired == [8, 16, 24, 32]
    assert hit == [f + 5 for f in fired]


def test_troop_cooldown_equals_attack_speed_only_on_the_tick_of_a_hit():
    w = World([Placement("builder_hut", 20, 20)], {"barbarian": 1})
    barb = spawn(w, "barbarian", 20.2, 21.0)
    hut = w.buildings[0]
    for _ in range(45):
        before = hut.hp
        w.step()
        assert (barb.cooldown == barb.stats.attack_speed) == (hut.hp < before)


def fire_ticks(w, defense, seconds):
    times = []
    for _ in range(int(round(seconds / TICK))):
        now = w.time
        w.step()
        if defense.cooldown == defense.stats.attack_speed:
            times.append(round(now, 1))
    return times


def test_mortar_winds_up_once_then_keeps_its_rhythm():
    # DEF-3: 1.5 s to the first shell, then one per 5 s, also across a change of target.
    w = World([Placement("mortar", 20, 20)], {"giant": 2})
    a = pin(spawn(w, "giant", 29.5, 21.5))
    pin(spawn(w, "giant", 30.5, 21.5))
    mortar = w.buildings[0]
    assert fire_ticks(w, mortar, 3.0) == [1.5]
    w._damage_troop(a, 1e9)                       # the target dies in the middle of the cycle
    assert fire_ticks(w, mortar, 9.0) == [6.5, 11.5]


def test_cannon_winds_up_again_on_a_new_target():
    w = World([Placement("cannon", 20, 20)], {"giant": 2})
    a = pin(spawn(w, "giant", 15.0, 21.5))
    pin(spawn(w, "giant", 14.5, 21.5))
    cannon = w.buildings[0]
    assert fire_ticks(w, cannon, 2.0) == [0.8, 1.6]
    w._damage_troop(a, 1e9)
    # Picks the other giant on the next tick (2.0), fires 0.8 s later, not at 2.4.
    assert fire_ticks(w, cannon, 2.0) == [2.8, 3.6]


def test_idle_defense_looks_for_targets_twice_a_second():
    # DEF-2: a troop that appears in range is noticed at the next search.
    w = World([Placement("cannon", 20, 20)], {"giant": 1})
    cannon = w.buildings[0]
    w._alive = 1                                  # make the cannon search with nobody there
    w.run(0.2)
    w._alive = 0
    pin(spawn(w, "giant", 15.0, 21.5))            # appears at 0.2, between two searches
    assert fire_ticks(w, cannon, 2.0) == [1.3, 2.1]   # seen at 0.5, first shot 0.8 s later


def test_defense_range_half_tile_is_a_switch():
    # DEF-1: the extra half tile of reach is off until it is confirmed.
    def shot_at(distance, **changes):
        w = World([Placement("cannon", 20, 20)], {"archer": 1},
                  mechanics=replace(stats.mechanics(), **changes))
        archer = pin(spawn(w, "archer", 21.5 - distance, 21.5))
        w.run(3)
        return archer.hp < archer.stats.hp
    assert stats.mechanics().defense_range_bonus == 0.0
    assert shot_at(9.0) and not shot_at(9.3)
    assert shot_at(9.3, defense_range_bonus=0.5) and not shot_at(9.6, defense_range_bonus=0.5)


def test_air_troop_range_half_tile_is_a_switch():
    def stop_distance(**changes):
        w = World([Placement("cannon", 20, 20)], {"balloon": 1},
                  mechanics=replace(stats.mechanics(), **changes))
        balloon = spawn(w, "balloon", 12.0, 21.5)
        cannon = w.buildings[0]
        while cannon.hp == cannon.stats.hp and w.time < 30:
            w.step()
        return cannon.cx - balloon.x
    assert 0.3 < stop_distance() <= 0.5
    assert 0.8 < stop_distance(air_troop_range_bonus=0.5) <= 1.0


# --------------------------------------------------------------- projectiles

def run_until_shot(w, limit=10.0):
    """Step until a projectile is in the air; returns it."""
    while not w.projectiles and w.time < limit:
        w.step()
    return w.projectiles[0]


def test_shots_in_flight_are_listed_for_the_replay():
    w = World([Placement("mortar", 20, 20)], {"barbarian": 1})
    pin(spawn(w, "barbarian", 29.5, 21.5))
    assert w.projectiles == []
    shell = run_until_shot(w)
    assert shell.kind == "mortar" and shell.splash == 1.5
    assert (shell.target_x, shell.target_y) == (29.5, 21.5)
    assert shell.y == 21.5 and 21.5 < shell.x < 23.0      # just left the mortar, 5 tiles/s
    w.run(1.0)
    assert 26.5 < w.projectiles[0].x < 27.6
    w.run(1.0)
    assert w.projectiles == []                            # landed after 8 / 5 = 1.6 s


def test_mortar_shell_misses_a_troop_that_walked_on():
    # DEF-4: the shell lands where the target stood when it was fired.
    layout = [Placement("mortar", 20, 20), Placement("gold_mine", 35, 27)]
    w = World(layout, {"goblin": 1})
    walker = spawn(w, "goblin", 8.0, 28.5)          # runs past the mortar, 7 tiles south of it
    shells = {}
    while walker.x < 33:
        w.step()
        shells.update({p.id: p for p in w.projectiles})
    w.run(3)
    assert shells and all(p.spent for p in shells.values())   # fired at, and every shell landed
    assert all(abs(p.x - walker.x) > 1.5 for p in shells.values())
    assert walker.hp == walker.stats.hp
    # A troop that stands still is hit.
    w = World(layout, {"goblin": 1})
    stander = pin(spawn(w, "goblin", 21.5, 28.5))
    fired = run_until_shot(w).fired_at
    w.run(1.2)
    assert stander.hp == stander.stats.hp           # 7 tiles at 5 tiles/s: still in the air
    w.run(0.3)
    assert stander.hp == stander.stats.hp - 20
    assert fired == pytest.approx(1.5)


def test_cannonball_follows_its_target():
    layout = [Placement("cannon", 20, 20), Placement("builder_hut", 35, 28)]
    w = World(layout, {"goblin": 1})
    runner = spawn(w, "goblin", 14.0, 28.5)         # runs past at 4 tiles/s
    w.run(2.5)
    assert runner.hp < runner.stats.hp


def test_single_target_shot_at_a_dead_unit_is_wasted():
    # U-11: two archers side by side, the cannonball is in the air when its target dies.
    w = World([Placement("cannon", 20, 20)], {"archer": 2})
    a = pin(spawn(w, "archer", 12.6, 21.5))
    b = pin(spawn(w, "archer", 12.6, 21.5))
    ball = run_until_shot(w)
    assert ball.target is a
    w._damage_troop(a, 1e9)
    w.step()
    assert w.projectiles == []
    w.run(0.3)
    assert b.hp == b.stats.hp                       # it did not carry on into the neighbor


def test_splash_shell_still_lands_after_its_target_died():
    w = World([Placement("mortar", 20, 20)], {"barbarian": 2})
    a = pin(spawn(w, "barbarian", 29.5, 21.5))
    b = pin(spawn(w, "barbarian", 30.0, 21.5))
    run_until_shot(w)
    w._damage_troop(a, 1e9)
    w.run(1.7)
    assert b.hp == b.stats.hp - 20


# ---------------------------------------------------------------- air layer

def test_air_defense_never_hits_ground_troops():
    w = World([Placement("air_defense", 20, 20)], {"barbarian": 3})
    for _ in range(3):
        w.deploy("barbarian", 17, 21)
    ad = w.buildings[0]
    while not w.done:
        w.step()
        assert ad.target is None
    assert w.destruction == 1.0 and w.troops_lost == 0
    assert all(t.hp == t.stats.hp for t in w.troops)


def test_air_defense_shoots_down_balloons():
    w = World([Placement("air_defense", 20, 20, 2)], {"balloon": 1})
    w.deploy("balloon", 12, 21)
    w.run(60)
    assert w.troops_lost == 1 and w.destruction == 0.0


@pytest.mark.parametrize("defense", ["cannon", "mortar"])
def test_ground_only_defenses_cannot_hit_air(defense):
    w = World([Placement(defense, 20, 20)], {"balloon": 1})
    w.deploy("balloon", 10, 21)
    w.run(120)
    assert w.destruction == 1.0
    assert w.troops[0].hp == w.troops[0].stats.hp


def test_balloons_ignore_walls_and_target_defenses():
    # Cannon behind a closed wall ring, with a hut right next to the drop point.
    layout = [Placement("cannon", 20, 20), Placement("builder_hut", 10, 21)]
    layout += wall_ring(18, 18, 24, 24)
    w = World(layout, {"balloon": 1})
    w.deploy("balloon", 7, 21)
    balloon = w.troops[0]
    cannon = w.buildings[0]
    ys = []
    while cannon.alive and w.time < 60:
        w.step()
        assert balloon.target is cannon and balloon.blocking_wall is None
        ys.append(balloon.y)
    assert not cannon.alive
    assert max(ys) - min(ys) < 0.5  # flew straight across the walls
    assert w.buildings[1].alive      # the nearer hut was not its first pick
    # Its bombs splash the ring (1.2 tiles) but it never had to break through.
    assert sum(b.alive for b in w.buildings if b.stats.is_wall) >= 20


def test_balloon_death_damage_hits_buildings_below():
    w = World([Placement("builder_hut", 20, 20), Placement("builder_hut", 30, 30)], {"balloon": 1})
    balloon = spawn(w, "balloon", 21.0, 21.0)
    w._damage_troop(balloon, 1e9)
    assert w.buildings[0].hp == 250 - 25   # level 1 balloon: 25 death damage
    assert w.buildings[1].hp == 250        # out of the 1.2 tile radius


def test_mortar_splash_does_not_reach_the_air():
    w = World([Placement("mortar", 20, 20)], {"barbarian": 1, "balloon": 1})
    barb = pin(spawn(w, "barbarian", 28.0, 21.5))
    balloon = pin(spawn(w, "balloon", 28.0, 21.5))
    w.run(3)
    assert barb.hp < barb.stats.hp
    assert balloon.hp == balloon.stats.hp


def test_wizard_tower_splash_stays_on_the_layer_of_its_target():
    # DEF-5: it can shoot at both layers, but one blast only reaches the layer
    # of the unit it was fired at.
    w = World([Placement("wizard_tower", 20, 20)], {"giant": 2, "balloon": 1})
    giant = pin(spawn(w, "giant", 26.0, 21.5))          # the nearest: gets shot at
    other = pin(spawn(w, "giant", 26.5, 21.9))
    balloon = pin(spawn(w, "balloon", 26.5, 21.5))
    w.run(4)
    assert giant.hp < giant.stats.hp and giant.hp == other.hp
    assert (giant.stats.hp - giant.hp) % 14.3 == pytest.approx(0, abs=1e-6)
    assert balloon.hp == balloon.stats.hp
    # With only the balloon in range, the balloon is what gets hit.
    w = World([Placement("wizard_tower", 20, 20)], {"balloon": 1})
    balloon = pin(spawn(w, "balloon", 26.5, 21.5))
    w.run(4)
    assert balloon.hp < balloon.stats.hp


# -------------------------------------------------------- favorite targets

def test_giants_go_for_defenses_first():
    layout = [Placement("builder_hut", 12, 20), Placement("cannon", 30, 20)]
    w = World(layout, {"giant": 1, "barbarian": 1})
    w.deploy("giant", 9, 21)
    w.deploy("barbarian", 9, 21)
    w.step()
    giant, barb = w.troops
    assert giant.target.stats.name == "cannon"
    assert barb.target.stats.name == "builder_hut"


def test_goblins_go_for_resources_and_hit_them_twice_as_hard():
    layout = [Placement("builder_hut", 12, 20), Placement("gold_storage", 30, 20),
              Placement("town_hall", 30, 30)]
    w = World(layout, {"goblin": 3})
    goblin = spawn(w, "goblin", 9.5, 21.5)
    w.step()
    assert goblin.target.stats.name == "gold_storage"   # not the nearer hut
    hut, storage, th = w.buildings
    dmg = goblin.stats.damage_per_hit
    for b in (hut, storage, th):
        w._troop_attack(goblin, b)
    assert hut.hp == hut.stats.hp - dmg
    assert storage.hp == storage.stats.hp - 2 * dmg
    assert th.hp == th.stats.hp - 2 * dmg     # the town hall counts as a resource building


def test_goblins_fall_back_to_any_building():
    w = World([Placement("builder_hut", 20, 20)], {"goblin": 1})
    w.deploy("goblin", 10, 10)
    w.run(60)
    assert w.destruction == 1.0


def test_wizard_splash_hits_touching_buildings():
    w = World([Placement("builder_hut", 20, 20), Placement("builder_hut", 22, 20),
               Placement("builder_hut", 30, 30)], {"wizard": 1})
    wiz = spawn(w, "wizard", 21.9, 18.0)   # the hit lands 0.1 tiles from the second hut
    w._troop_attack(wiz, w.buildings[0])
    assert w.buildings[0].hp == 250 - 75
    assert w.buildings[1].hp == 250 - 75
    assert w.buildings[2].hp == 250


# ------------------------------------------------------------ wall breakers

def test_wall_breaker_opens_the_ring_around_a_building():
    # Open hut right at the drop point, another hut closed in by walls.
    layout = [Placement("builder_hut", 10, 20), Placement("builder_hut", 30, 20)]
    layout += wall_ring(28, 18, 33, 23)
    w = World(layout, {"wall_breaker": 1})
    w.deploy("wall_breaker", 7, 21)
    w.step()
    wb = w.troops[0]
    assert wb.target is w.buildings[1]      # it skips the hut it could just walk to
    w.run(30)
    assert not wb.alive
    walls = [b for b in w.buildings if b.stats.is_wall]
    broken = [b for b in walls if not b.alive]
    assert broken                           # 10 damage x40 against 100 hp walls
    assert all(b.dist_to(wb.x, wb.y) <= 3.0 for b in broken)
    assert w.buildings[0].hp == 250         # the open hut was left alone


def test_wall_breaker_judges_walls_like_pathing_does():
    def breaker_with_gap(gap):
        layout = [Placement("builder_hut", 10, 20), Placement("builder_hut", 32, 20)]
        layout += [p for p in wall_ring(25, 13, 40, 28) if (p.x, p.y) != gap]
        w = World(layout, {"wall_breaker": 1})
        spawn(w, "wall_breaker", 8.5, 21.5)        # within 25 tiles of the hut inside
        w.step()
        return w.troops[0], w
    # A gap on the far side is a long way round: the walls still count.
    wb, w = breaker_with_gap((40, 21))
    assert wb.target is w.buildings[1]
    assert wb.blocking_wall.x == 25 and abs(wb.blocking_wall.y - 21) <= 1
    # A gap right in front: the hut inside is not walled off, so nothing is
    # (PATH-7: an open compartment does not attract it). It falls back to the
    # nearest piece of the wall.
    wb, w = breaker_with_gap((25, 21))
    assert wb.target.stats.is_wall and wb.target.x == 25


def test_wall_breaker_pays_half_for_walls():
    # PATH-2: with the far gap about 30 tiles away a barbarian walks round
    # (a wall costs it 40), a wall breaker counts the hut as walled in (20).
    w = World(ring_with_far_gap(), {"barbarian": 1, "wall_breaker": 1})
    barb = spawn(w, "barbarian", 8.5, 17.5)
    wb = spawn(w, "wall_breaker", 8.5, 17.5)
    w.step()
    assert barb.blocking_wall is None
    assert wb.blocking_wall is not None and wb.blocking_wall.x == 10


def test_wall_breaker_blast_reaches_the_pieces_touching_its_wall():
    # PATH-8: 0.8 tiles from the center of the piece it hits. On a straight
    # wall of level 1 pieces that is three pieces (open question 6).
    layout = [Placement("builder_hut", 20, 20)]
    layout += wall_ring(14, 14, 27, 27)
    w = World(layout, {"wall_breaker": 1})
    wb = spawn(w, "wall_breaker", 11.5, 21.5)
    w.run(10)
    assert not wb.alive
    dead = sorted((b.x, b.y) for b in w.buildings if b.stats.is_wall and not b.alive)
    assert len(dead) == 3 and {x for x, _ in dead} == {14}
    assert dead[2][1] - dead[0][1] == 2             # three in a row
    assert w.buildings[0].hp == 250


def test_wall_breaker_damage():
    layout = [Placement("wall", 20, 20, 5), Placement("wall", 21, 20, 5), Placement("wall", 22, 20, 5),
              Placement("builder_hut", 20, 21)]
    w = World(layout, {"wall_breaker": 2})
    wb = spawn(w, "wall_breaker", 20.5, 19.5)
    w._troop_attack(wb, w.buildings[0])
    assert not wb.alive
    assert w.buildings[0].hp == 1200 - 400    # x40 on walls
    assert w.buildings[1].hp == 1200 - 400    # the piece touching it
    assert w.buildings[2].hp == 1200          # one piece further: out of the 0.8 tile blast
    assert w.buildings[3].hp == 250 - 10      # x1 on anything else
    # Shot before it gets there: the smaller "damage when destroyed", 1.5 tiles around it.
    wb2 = spawn(w, "wall_breaker", 20.5, 19.8)
    w._damage_troop(wb2, 1e9)
    assert w.buildings[0].hp == 1200 - 400 - 240
    assert w.buildings[1].hp == 1200 - 400 - 240
    assert w.buildings[2].hp == 1200          # just over 1.5 tiles away
    assert w.buildings[3].hp == 250 - 10 - 6


def test_wall_breaker_keeps_its_wall_piece():
    # PATH-7: it changes target only when its own wall piece is destroyed.
    layout = [Placement("builder_hut", 20, 20), Placement("builder_hut", 40, 40)]
    layout += wall_ring(16, 16, 25, 25, level=5)
    w = World(layout, {"wall_breaker": 1})
    wb = spawn(w, "wall_breaker", 8.5, 21.5)
    w.step()
    piece = wb.blocking_wall
    assert wb.target is w.buildings[0] and piece.x == 16
    # Another wall goes down, then the hut itself: it carries on to its piece.
    other = next(b for b in w.buildings if b.stats.is_wall and (b.x, b.y) == (25, 20))
    w._damage_building(other, 1e9)
    w.run(0.5)
    assert wb.blocking_wall is piece
    w._damage_building(w.buildings[0], 1e9)
    w.run(0.5)
    assert wb.blocking_wall is piece
    # Its own piece is destroyed: it looks again (after the usual short pause).
    w._damage_building(piece, 1e9)
    w.run(1.2)
    assert wb.alive and wb.target is not w.buildings[0] and wb.blocking_wall is not piece


def test_wall_breaker_with_nothing_walled_in_goes_for_a_run_of_walls():
    # A lone piece right next to it is ignored: it needs two neighbors.
    layout = [Placement("builder_hut", 30, 20), Placement("wall", 12, 21)]
    layout += [Placement("wall", 18, y) for y in range(18, 25)]
    w = World(layout, {"wall_breaker": 1})
    wb = spawn(w, "wall_breaker", 10.5, 21.5)
    w.step()
    assert wb.target.stats.is_wall and wb.target.x == 18 and wb.target.y == 21
    w.run(10)
    assert not wb.alive and sum(not b.alive for b in w.buildings) == 3
    assert w.buildings[1].alive and w.buildings[0].hp == 250


def test_wall_breakers_stop_being_smart_in_a_crowd():
    # PATH-7: over the limit of wall-seeking units the search for walled-in
    # buildings is skipped and they take the nearest run of walls.
    layout = [Placement("builder_hut", 30, 20)] + wall_ring(26, 16, 35, 25)
    layout += [Placement("wall", 14, y) for y in range(19, 24)]
    smart = World(layout, {"wall_breaker": 1})
    crowd = World(layout, {"wall_breaker": 1}, mechanics=replace(stats.mechanics(), wb_smart_limit=0))
    for w in (smart, crowd):
        spawn(w, "wall_breaker", 10.5, 21.5)
        w.step()
    # The smart one walks round the short loose wall to the ring that encloses the hut.
    assert smart.troops[0].target is smart.buildings[0] and smart.troops[0].blocking_wall.x == 26
    assert crowd.troops[0].target.stats.is_wall and crowd.troops[0].target.x == 14


def test_wall_breaker_without_walls_hits_the_nearest_building():
    w = World([Placement("builder_hut", 20, 20)], {"wall_breaker": 1})
    w.deploy("wall_breaker", 15, 21)
    w.run(30)
    assert w.troops_lost == 1
    assert w.buildings[0].hp == 250 - 10


# --------------------------------------------------------------------- traps

def test_traps_are_not_buildings():
    layout = [Placement("builder_hut", 20, 20), Placement("bomb", 10, 10), Placement("air_bomb", 23, 20)]
    w = World(layout, {"barbarian": 1})
    assert [b.stats.name for b in w.buildings] == ["builder_hut"]
    assert [t.stats.name for t in w.traps] == ["bomb", "air_bomb"]
    assert w.can_deploy("barbarian", 10, 10)          # no red zone: drop right on it
    assert w.terrain[10, 10] == pathing.FREE
    w._damage_building(w.buildings[0], 1e9)
    assert w.destruction == 1.0 and w.stars == 2      # traps do not count
    with pytest.raises(ValueError):
        World([Placement("builder_hut", 20, 20), Placement("bomb", 21, 21)], {})


def test_bomb_explodes_after_its_fuse_and_only_hurts_ground_troops():
    layout = [Placement("builder_hut", 30, 30), Placement("bomb", 20, 20, 2)]
    w = World(layout, {"barbarian": 2, "balloon": 1})
    near = spawn(w, "barbarian", 19.4, 20.5)     # walks to within 1.5 tiles: sets it off
    far = pin(spawn(w, "barbarian", 16.0, 20.5))   # 4.5 tiles away: outside the 3 tile blast
    balloon = pin(spawn(w, "balloon", 20.5, 21.0))
    bomb = w.traps[0]
    assert bomb.armed and not bomb.revealed
    w.step()
    pin(near)
    assert bomb.revealed and near.hp == near.stats.hp
    w.run(1.3)
    assert near.hp == near.stats.hp               # still fizzing at 1.4 s
    w.step()
    assert bomb.state == "spent"
    assert near.hp == near.stats.hp - 24          # level 2 bomb
    assert far.hp == far.stats.hp
    assert balloon.hp == balloon.stats.hp


def test_trap_goes_off_under_a_troop_dropped_on_it():
    # Archers dropped in range of their target never take a step.
    w = World([Placement("builder_hut", 20, 20), Placement("bomb", 17, 21)], {"archer": 1})
    w.deploy("archer", 17, 21)
    assert w.traps[0].revealed
    w.run(1.5)
    assert w.troops[0].hp == w.troops[0].stats.hp - 20


def test_bomb_is_not_set_off_by_air_troops():
    w = World([Placement("cannon", 30, 20), Placement("bomb", 20, 21)], {"balloon": 1})
    w.deploy("balloon", 10, 21)   # flies right over the bomb on its way to the cannon
    w.run(60)
    assert w.traps[0].armed


def test_spring_trap_throws_out_one_troop_the_biggest():
    layout = [Placement("builder_hut", 30, 30), Placement("spring_trap", 20, 20)]
    w = World(layout, {"barbarian": 3, "giant": 2})
    barbs = [spawn(w, "barbarian", 20.4 + 0.1 * i, 20.5) for i in range(3)]
    giants = [spawn(w, "giant", 20.5, 20.3 + 0.2 * i) for i in range(2)]
    for t in w.troops:
        t.target = w.buildings[0]
    w.run(0.4)
    assert w.troops_lost == 0                       # short delay before it springs
    w.run(0.4)
    gone = [t for t in w.troops if not t.alive]
    assert len(gone) == 1 and gone[0].stats.name == "giant" and gone[0].ejected
    assert w.traps[0].state == "spent"
    w.run(5)
    assert w.troops_lost == 1                       # one use only


def test_goblins_outrun_the_spring_trap_but_barbarians_do_not():
    def run_across(name):
        w = World([Placement("builder_hut", 30, 20), Placement("spring_trap", 20, 20)], {name: 1})
        t = spawn(w, name, 15.5, 20.5)     # the straight walk to the hut crosses the trap
        w.run(6)
        return t.alive, w.traps[0].state
    assert run_across("goblin") == (True, "armed")       # speed 32: gone before it springs
    assert run_across("barbarian") == (False, "spent")


def test_spring_trap_capacity():
    layout = [Placement("builder_hut", 30, 30), Placement("spring_trap", 20, 20)]
    w = World(layout, {"giant": 1})
    assert w.traps[0].stats.capacity == 10
    # A weaker spring (capacity 3) cannot throw a 5-housing giant.
    w.traps[0].stats = replace(w.traps[0].stats, capacity=3)
    giant = spawn(w, "giant", 20.5, 20.5)
    w.run(1.0)
    assert giant.alive and w.traps[0].state == "spent"


def test_spring_trap_ignores_air_troops():
    w = World([Placement("cannon", 30, 20), Placement("spring_trap", 20, 21)], {"balloon": 1})
    w.deploy("balloon", 10, 21)
    w.run(30)
    assert w.traps[0].armed and w.troops[0].alive


def test_air_bomb_hunts_air_troops_only():
    layout = [Placement("builder_hut", 40, 40), Placement("air_bomb", 20, 20, 2)]
    w = World(layout, {"barbarian": 1, "balloon": 3})
    barb = spawn(w, "barbarian", 20.5, 21.0)
    w.run(1.0)
    assert w.traps[0].armed                         # a ground troop walks right over it
    a = spawn(w, "balloon", 23.5, 20.5)             # 3 tiles away: inside the 4 tile trigger
    b = spawn(w, "balloon", 25.0, 20.5)             # within 3 tiles of where it goes off
    c = spawn(w, "balloon", 30.0, 20.5)             # too far
    w.run(3.0)
    assert w.traps[0].state == "spent"
    assert a.hp == a.stats.hp - 120 and b.hp == b.stats.hp - 120
    assert c.hp == c.stats.hp
    assert barb.hp == barb.stats.hp


# -------------------------------------------------------------------- spells

def test_lightning_damage_and_immunity():
    layout = [Placement("cannon", 20, 20, 6), Placement("gold_storage", 23, 20),
              Placement("town_hall", 20, 23), Placement("wall", 19, 21, 5),
              Placement("builder_hut", 30, 30)]
    w = World(layout, {"lightning_spell": 2, "barbarian": 1}, {"lightning_spell": 4})
    cannon, storage, th, wall, hut = w.buildings
    assert not w.can_deploy("barbarian", 21, 21)
    assert w.deploy("lightning_spell", 21, 21)          # spells ignore the red zone
    assert cannon.hp == 660 - 240                 # level 4 lightning
    assert wall.hp == 1200 - 240
    assert storage.hp == storage.stats.hp         # storages, town hall: immune
    assert th.hp == th.stats.hp
    assert hut.hp == hut.stats.hp                 # out of range
    assert len(w.troops) == 0 and len(w.spells_cast) == 1
    assert w.army_left["lightning_spell"] == 1


def test_lightning_radius_is_two_tiles():
    # Dropped on the middle of a tile it reaches 21 tiles: a 5x5 block without corners.
    layout = [Placement("wall", 18 + i, 18 + j) for i in range(5) for j in range(5)]
    layout.append(Placement("builder_hut", 30, 30))
    w = World(layout, {"lightning_spell": 1})
    w.deploy("lightning_spell", 20, 20)
    dead = {(b.x, b.y) for b in w.buildings if not b.alive}
    assert len(dead) == 21
    assert not dead & {(18, 18), (18, 22), (22, 18), (22, 22)}


def test_lightning_stuns_a_defense_and_makes_it_retarget():
    w = World([Placement("cannon", 20, 20, 6)], {"giant": 1, "lightning_spell": 1})
    spawn(w, "giant", 15.0, 21.5)
    cannon = w.buildings[0]
    w.run(0.5)
    assert cannon.target is not None
    w.deploy("lightning_spell", 21, 21)
    assert cannon.target is None
    w.step()
    assert cannon.target is None      # stunned for this tick
    w.step()
    assert cannon.target is not None


def test_unused_spells_keep_the_battle_going():
    w = World([Placement("builder_hut", 20, 20)], {"lightning_spell": 1})
    assert not w.done                 # no troops, but a spell is still in hand
    w.deploy("lightning_spell", 30, 30)
    assert w.done


# ----------------------------------------------------------------------- env

def test_sim_is_deterministic():
    def run():
        layout = generate_base(3, np.random.default_rng(7))
        w = World(layout, {"barbarian": 10, "giant": 2}, seed=3)
        for _ in range(10):
            w.deploy("barbarian", 1, 22)
        for _ in range(2):
            w.deploy("giant", 1, 22)
        w.run(180)
        return w.result()
    assert run() == run()


def test_sim_is_deterministic_with_air_traps_and_spells():
    def run():
        layout = generate_base(5, np.random.default_rng(11))
        w = World(layout, FULL_ARMIES[5], {n: stats.troop_level_at_th(n, 5) for n in FULL_ARMIES[5]},
                  seed=5)
        spots = [(1, 22), (22, 1), (42, 22), (22, 42)]
        i = 0
        for name, n in FULL_ARMIES[5].items():
            for _ in range(n):
                x, y = (22, 22) if name == "lightning_spell" else spots[i % 4]
                assert w.deploy(name, x, y)
                w.step()
                i += 1
        w.run(180)
        return w.result(), [(t.x, t.y, t.hp) for t in w.troops], [t.state for t in w.traps]
    assert run() == run()


@pytest.mark.parametrize("th", [1, 2, 3, 4, 5])
def test_basegen_layouts_are_valid(th):
    for seed in range(10):
        World(generate_base(th, np.random.default_rng(seed)), {})


def test_env_passes_gymnasium_checks():
    check_env(ClashAttackEnv(), skip_render_check=True)


def test_env_passes_gymnasium_checks_at_th5():
    check_env(ClashAttackEnv(th_level=5, army=FULL_ARMIES[5]), skip_render_check=True)


def test_env_spaces_follow_the_data():
    env = ClashAttackEnv(th_level=5, army=FULL_ARMIES[5])
    obs, _ = env.reset(seed=0)
    assert DEPLOY_TYPES == stats.troop_names() + stats.spell_names()
    assert HERO_TYPES == stats.hero_names() and set(HERO_TYPES) <= set(DEPLOY_TYPES)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * env.G * env.G
    assert obs["grid"].shape[0] == len(GRID_CHANNELS)
    assert obs["vec"].shape == (len(DEPLOY_TYPES) + len(HERO_TYPES) + 3,)
    for name in stats.defense_names():
        assert f"{name}_hp" in GRID_CHANNELS
    # Troop levels default to what the town hall's laboratory allows.
    assert env.troop_levels["wizard"] == 2 and env.troop_levels["lightning_spell"] == 4
    assert ClashAttackEnv(th_level=3).troop_levels["barbarian"] == 2


def test_env_taps_near_the_center_of_a_tile():
    scatter = stats.mechanics().env_tap_scatter
    assert 0.0 <= scatter < 0.5                      # stays inside the tile
    points = []
    for seed in (0, 0, 1):
        env = ClashAttackEnv(th_level=3)
        env.reset(seed=seed)
        name = next(iter(env.army))
        cell = int(np.flatnonzero(env._cell_mask())[0])
        x, y = env._cell_tile(cell)
        env.world.step = lambda: None                # look before the troop walks off
        env.step(1 + DEPLOY_TYPES.index(name) * env.G * env.G + cell)
        troop = env.world.troops[0]
        assert abs(troop.x - (x + 0.5)) <= scatter and abs(troop.y - (y + 0.5)) <= scatter
        points.append((troop.x, troop.y))
    assert points[0] == points[1] != points[2]       # by the seed of the episode


def test_env_with_the_deploy_ring():
    env = ClashAttackEnv(th_level=3, deploy_ring=True)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.G == 25 and obs["grid"].shape[1:] == (50, 50)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 25 * 25
    deployable = obs["grid"][GRID_CHANNELS.index("deployable")]
    assert deployable[:3].all() and deployable[:, -3:].all()
    assert (deployable[3:-3, 3:-3] == env.world.deploy_mask()).all()
    th = next(b for b in env.world.buildings if b.stats.name == "town_hall")
    layer = obs["grid"][GRID_CHANNELS.index("town_hall_hp")]
    assert layer[th.x + 3, th.y + 3] == 1.0 and layer.sum() == th.size ** 2
    # Cell 0 is the corner of the ring: the troop lands on the center of tile
    # (-3, -3) and has walked for one tick since.
    k = DEPLOY_TYPES.index("barbarian")
    mask = env.action_masks()
    assert mask[1 + k * 625] and mask[1 + k * 625 + 624]
    obs, *_ = env.step(1 + k * 625)
    troop = env.world.troops[0]
    assert np.hypot(troop.x + 2.5, troop.y + 2.5) <= troop.stats.speed * TICK + 0.5
    assert obs["grid"][GRID_CHANNELS.index("barbarian")].sum() > 0
    # The plain agents play it to the end.
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        result = run_episode(env, agent, seed=1)
        assert 0.0 <= result["destruction"] <= 1.0


def test_env_without_the_ring_is_the_44_grid():
    env = ClashAttackEnv(th_level=3)
    obs, _ = env.reset(seed=0)
    assert env.G == 22 and env.ring == 0 and obs["grid"].shape[1:] == (44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22


def test_env_spell_action_casts_anywhere():
    env = ClashAttackEnv(th_level=5, army={"barbarian": 1, "lightning_spell": 1})
    env.reset(seed=0)
    G2 = env.G * env.G
    k = DEPLOY_TYPES.index("lightning_spell")
    mask = env.action_masks()
    assert mask[1 + k * G2:1 + (k + 1) * G2].all()             # every cell, red zone or not
    barb = DEPLOY_TYPES.index("barbarian")
    assert not mask[1 + barb * G2:1 + (barb + 1) * G2].all()
    th = next(b for b in env.world.buildings if b.stats.name == "cannon")
    cell = (th.x + 1) // env.cell * env.G + (th.y + 1) // env.cell
    env.step(1 + k * G2 + cell)
    assert len(env.world.spells_cast) == 1 and th.hp < th.stats.hp
    assert env.world.army_left["lightning_spell"] == 0
    assert not env.action_masks()[1 + k * G2:1 + (k + 1) * G2].any()


def test_traps_are_invisible_in_the_observation():
    layout = generate_base(5, np.random.default_rng(3))
    bare = [p for p in layout if not stats.building(p.name).is_trap]
    assert len(bare) < len(layout)
    a = ClashAttackEnv(th_level=5, fixed_layout=layout)
    b = ClashAttackEnv(th_level=5, fixed_layout=bare)
    obs_a, _ = a.reset(seed=0)
    obs_b, _ = b.reset(seed=0)
    assert len(a.world.traps) == 8 and len(b.world.traps) == 0
    assert np.array_equal(obs_a["grid"], obs_b["grid"])
    assert np.array_equal(obs_a["vec"], obs_b["vec"])
    assert np.array_equal(a.action_masks(), b.action_masks())


def test_observation_separates_ground_and_air_threat():
    env = ClashAttackEnv(th_level=4, fixed_layout=[Placement("town_hall", 5, 5),
                                                   Placement("cannon", 20, 20),
                                                   Placement("air_defense", 30, 30)])
    obs, _ = env.reset(seed=0)
    ground = obs["grid"][GRID_CHANNELS.index("threat_ground")]
    air = obs["grid"][GRID_CHANNELS.index("threat_air")]
    assert ground[21, 26] > 0 and air[21, 26] == 0      # next to the cannon
    assert air[31, 36] > 0 and ground[31, 36] == 0      # next to the air defense
    env.world.deploy("balloon", 1, 1) if env.world.army_left.get("balloon") else None


def test_layouts_are_json_serializable(tmp_path):
    from clashrl.basegen import load_layout, save_layout
    layout = generate_base(5, np.random.default_rng(0))
    save_layout(layout, tmp_path / "base.json")
    assert load_layout(tmp_path / "base.json") == layout


def test_base_pool_only_uses_pool_layouts():
    env = ClashAttackEnv(base_pool=3)
    seen = set()
    for i in range(30):
        env.reset(seed=i)
        seen.add(tuple((b.stats.name, b.x, b.y) for b in env.world.buildings))
    assert len(seen) == 3


# ---------------------------------------------------------------- heroes

def king_world(th=4, extra=(), army=None, levels=None):
    layout = [Placement("town_hall", 2, 2, th), Placement("builder_hut", 20, 20), *extra]
    return World(layout, army or {"barbarian_king": 1}, levels)


def test_barbarian_king_is_weaker_at_town_halls_4_and_5():
    # Level 1 hero plus his two level 1 pieces of equipment (puppet: hit points,
    # vial: damage), with the reduced rows of town halls 4 and 5.
    expect = {4: (722.5 + 154.5, 51 + 8.5), 5: (1083.75 + 231.75, 76.5 + 12.75), 6: (1445 + 309, 102 + 17)}
    for th, (hp, dps) in expect.items():
        st = stats.hero("barbarian_king", 1, th)
        assert (st.hp, st.dps) == (hp, dps)
        assert st.damage_per_hit == pytest.approx(dps * 1.2)
        assert (st.speed, st.range, st.attack_speed, st.targets) == (2.0, 1.0, 1.2, "any")
        assert st.hero and st.housing == 0 and st.trap_housing == 25
    assert stats.hero("barbarian_king", 1) == stats.hero("barbarian_king", 1, 6)     # full strength
    assert [stats.troop_level_at_th("barbarian_king", th) for th in range(1, 7)] == [0, 0, 0, 1, 1, 1]
    # The attacker is taken to be of the base's town hall unless told otherwise.
    assert king_world(4).attacker_th == 4
    w = World([Placement("town_hall", 2, 2, 4)], {"barbarian_king": 1}, attacker_th=5)
    assert spawn(w, "barbarian_king", 30.5, 30.5).hp == 1315.5


def test_barbarian_king_hits_every_1_2_seconds():
    w = king_world(4)
    king = spawn(w, "barbarian_king", 19.6, 21.0)      # 0.9 from the hut's core: in range
    hut = w.buildings[1]
    hut.hp = 1e6
    dealt = []
    for _ in range(37):
        w.step()
        dealt.append(round(1e6 - hut.hp, 6))
    # First hit one 1.2 s wind-up after arriving, then one per 1.2 s; 59.5 dps.
    assert dealt[11] == 0.0 and dealt[12] == 71.4 and dealt[23] == 71.4 and dealt[24] == 142.8
    assert dealt[36] == pytest.approx(214.2)
    assert king.hp == 877.0


def test_king_ability_heals_enrages_and_summons_barbarians():
    w = king_world(4, levels={"barbarian": 2})
    king = spawn(w, "barbarian_king", 19.6, 21.0)
    hut = w.buildings[1]
    hut.hp = 1e6
    w.run(4.0)
    assert not w.can_deploy("barbarian", 1, 1)
    king.hp = 500.0
    assert w.ability_ready("barbarian_king") and w.abilities_ready() == ["barbarian_king"]
    assert w.deploy("barbarian_king", 1, 1)             # the second "drop" is the ability
    assert king.hp == 500.0 + 100 + 55 + 75             # hero + puppet + vial recovery at TH4
    assert king.damage_mult == 2.2 and king.speed == 2.0 + 18 * 0.125      # +120 %, +18 speed for 10 s
    barbs = w.troops[1:]
    assert len(barbs) == 8 and all(b.stats.name == "barbarian" and b.summoned for b in barbs)
    assert all(b.stats.level == 2 for b in barbs)       # the level the attacker has researched
    assert all(b.damage_mult == 2.0 and b.speed == pytest.approx(2.2 + 9.5 * 0.125) for b in barbs)
    assert all(np.hypot(b.x - king.x, b.y - king.y) == pytest.approx(1.0) or (b.x, b.y) == (king.x, king.y)
               for b in barbs)
    assert w.abilities_used == [("barbarian_king", 4.0)]
    # Once per attack.
    assert not w.ability_ready("barbarian_king") and not w.use_ability("barbarian_king")
    assert not w.deploy("barbarian_king", 1, 1) and len(w.troops) == 9
    # 3 s on: the king hit twice at 2.2x, the barbarians twice each at 2x (12 dps at level 2).
    before = hut.hp
    w.run(3.0)
    assert before - hut.hp == pytest.approx(2 * 71.4 * 2.2 + 8 * 2 * 12 * 2)
    w.run(7.1)
    assert king.damage_mult == 1.0 and king.speed == 2.0            # his rage lasted 10 s
    assert all(b.damage_mult == 2.0 for b in barbs)                 # theirs lasts 20 s
    w.run(10.0)
    assert all(b.damage_mult == 1.0 and b.speed == 2.2 for b in barbs)


def test_ability_heal_stops_at_full_health_and_scales_with_town_hall():
    w = king_world(6)
    king = spawn(w, "barbarian_king", 30.5, 30.5)
    king.hp -= 100.0
    assert w.use_ability("barbarian_king") and king.hp == 1754.0
    assert stats.hero_ability("barbarian_king", 1, 6).recovery == 200 + 110 + 150
    assert stats.hero_ability("barbarian_king", 1, 5).recovery == 150 + 82.5 + 112.5


def test_unused_ability_goes_off_when_the_king_falls():
    w = king_world(4)
    king = spawn(w, "barbarian_king", 30.5, 30.5)
    w.step()
    w._damage_troop(king, 1e6)
    assert not king.alive and len(w.troops) == 1
    w.step()
    assert len(w.troops) == 9 and not king.alive        # the barbarians come, he stays down
    assert not w.done and w.troops_lost == 1
    # Switched off, nothing happens.
    off = replace(stats.mechanics(), hero_auto_ability=False)
    w = World([Placement("town_hall", 2, 2, 4)], {"barbarian_king": 1}, mechanics=off)
    king = spawn(w, "barbarian_king", 30.5, 30.5)
    w._damage_troop(king, 1e6)
    w.step()
    assert len(w.troops) == 1 and w.done


def test_spring_trap_cannot_throw_a_hero():
    w = king_world(4, extra=[Placement("spring_trap", 30, 30)])
    king = spawn(w, "barbarian_king", 30.5, 30.5)
    pin(king)
    w.run(1.0)
    # 25 housing space for traps: too big for the spring (10), which is used up.
    assert king.alive and not king.ejected and king.hp == 877.0 and w.traps[0].state == "spent"
    # A spring that does damage hurts a hero half as much.
    w = king_world(4, extra=[Placement("spring_trap", 30, 30)])
    w.traps[0].stats = replace(w.traps[0].stats, damage=250.0)
    king = pin(spawn(w, "barbarian_king", 30.5, 30.5))
    w.run(1.0)
    assert king.hp == 877.0 - 125.0


def test_hero_does_not_pause_after_a_kill():
    w = king_world(4, extra=[Placement("builder_hut", 23, 20)], army={"barbarian_king": 1, "barbarian": 1})
    king = spawn(w, "barbarian_king", 19.6, 21.0)
    barb = spawn(w, "barbarian", 19.6, 20.6)
    w.buildings[1].hp = 1.0
    w.run(1.3)                                          # the king's first hit destroys the hut
    assert not w.buildings[1].alive
    w.run(0.2)
    assert king.target is w.buildings[2] and king.x > 19.6     # already on his way (search interval only)
    assert barb.search_at is not None or barb.target is w.buildings[2]


def test_hero_in_an_army():
    assert stats.army_problems({"barbarian_king": 1, "barbarian": 80}, 4) == []
    assert stats.army_problems({"barbarian_king": 2}, 4) == ["there is only one barbarian_king"]
    assert stats.army_problems({"barbarian_king": 1}, 3) == ["barbarian_king is not unlocked at town hall 3"]
    assert stats.army_housing({"barbarian_king": 1, "giant": 2}) == (10, 0)
    for th in (4, 5):
        assert FULL_ARMIES[th]["barbarian_king"] == 1 and stats.army_problems(FULL_ARMIES[th], th) == []
    assert "barbarian_king" in stats.units_at_th(4) and "barbarian_king" not in stats.units_at_th(3)


def test_env_hero_ability_is_the_first_cell_of_his_type():
    env = ClashAttackEnv(th_level=4, army={"barbarian_king": 1, "barbarian": 1},
                         fixed_layout=[Placement("town_hall", 20, 20, 4)])
    obs, _ = env.reset(seed=0)
    G2 = env.G * env.G
    k = DEPLOY_TYPES.index("barbarian_king")
    ready = len(DEPLOY_TYPES) + HERO_TYPES.index("barbarian_king")
    assert obs["vec"].shape == (len(DEPLOY_TYPES) + len(HERO_TYPES) + 3,) and obs["vec"][ready] == 0.0
    mask = env.action_masks()
    cell = int(np.flatnonzero(mask[1 + k * G2:1 + (k + 1) * G2])[0])
    obs, *_ = env.step(1 + k * G2 + cell)
    king = env.world.troops[0]
    assert king.stats.name == "barbarian_king" and king.hp == 877.0       # town hall 4 strength
    assert obs["vec"][ready] == 1.0 and obs["vec"][k] == 0.0
    assert obs["grid"][GRID_CHANNELS.index("barbarian_king")].sum() == pytest.approx(0.2)
    mask = env.action_masks()
    assert mask[1 + k * G2] and mask[1 + k * G2:1 + (k + 1) * G2].sum() == 1
    b = DEPLOY_TYPES.index("barbarian")
    cell = int(np.flatnonzero(mask[1 + b * G2:1 + (b + 1) * G2])[0])
    obs, _, done, _, _ = env.step(1 + b * G2 + cell)
    assert not done and env.world.time == pytest.approx(0.2)    # army is out, but the ability is a decision left
    obs, *_ = env.step(1 + k * G2)
    assert king.ability_used and len(env.world.troops) == 10
    assert obs["vec"][ready] == 0.0 and not env.action_masks()[1 + k * G2]
    assert env.world.done                                        # nothing left to decide: played out


# ---------------------------------------------------- clan castle troops

def castle_world(troops, army, level=2, extra=(), **kw):
    layout = [Placement("town_hall", 2, 2, 4), Placement("clan_castle", 20, 20, level, troops=troops), *extra]
    return World(layout, army, **kw)


def test_clan_castle_is_empty_unless_the_layout_says_so():
    w = World([Placement("town_hall", 2, 2, 4), Placement("clan_castle", 20, 20, 2)], {"barbarian": 1})
    spawn(w, "barbarian", 21.5, 25.0)
    w.run(5)
    assert w.defenders == [] and w.buildings[1].garrison == []
    assert stats.building("clan_castle", 1).capacity == 10 and stats.building("clan_castle", 2).capacity == 15
    assert stats.building("clan_castle", 3).capacity == 20 and stats.building("clan_castle").trigger_radius == 12.0
    with pytest.raises(ValueError, match="holds 10 housing space, not 11"):
        castle_world(["barbarian"] * 11, {"barbarian": 1}, level=1)
    with pytest.raises(ValueError, match="cannot hold defending troops"):
        World([Placement("town_hall", 2, 2, 4, troops=["barbarian"])], {"barbarian": 1})
    for bad in ("wall_breaker", "barbarian_king", "lightning_spell", "lassi", "unicorn", "bear", "skeleton",
                "golemite", "firemite", "wall_wrecker", "battle_drill"):
        with pytest.raises(ValueError):
            castle_world([bad], {"barbarian": 1})


def test_clan_castle_troops_come_out_one_at_a_time():
    w = castle_world(["barbarian", ["archer", 2], "barbarian"], {"giant": 1})
    cc = w.buildings[1]
    giant = spawn(w, "giant", 21.5, 34.0)        # 12.5 tiles from the castle's center, walking in
    giant.target = cc
    out = []
    for _ in range(14):
        w.step()
        out.append(len(w.defenders))
    # Nothing until he is within 12 tiles (after 3 ticks at 1.5 tiles/s), then one
    # per 0.32 s, which is every fourth tick here, in the stored order.
    assert out == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
    assert [(d.stats.name, d.stats.level) for d in w.defenders] == [("barbarian", 1), ("archer", 2), ("barbarian", 1)]
    assert all(d.defender and (d.x, d.y) == (21.5, 21.5) for d in w.defenders) and cc.garrison == []
    # They wait in the castle until he is within 9 tiles of them, then come for him.
    w.run(0.8)
    assert giant.y > 30.5 and all((d.x, d.y) == (21.5, 21.5) for d in w.defenders)
    w.run(1.0)
    assert giant.y < 30.5 and w.defenders[0].y > 21.5
    # They are not buildings: nothing to destroy, no stars.
    assert w.total_scored == 2 and w.destruction == 0.0


def test_only_clan_castle_troops_that_can_hit_air_come_out_for_air_troops():
    w = castle_world(["barbarian", "archer", "barbarian", "wizard"], {"balloon": 1, "barbarian": 1},
                     extra=[Placement("cannon", 21, 30)])
    spawn(w, "balloon", 21.5, 30.0)
    w.run(2.0)
    assert [d.stats.name for d in w.defenders] == ["archer", "wizard"]
    assert [st.name for st in w.buildings[1].garrison] == ["barbarian", "barbarian"]
    spawn(w, "barbarian", 21.5, 26.0)            # a ground troop: the rest follow
    w.run(1.0)
    assert [d.stats.name for d in w.defenders] == ["archer", "wizard", "barbarian", "barbarian"]


def test_defending_archer_shoots_an_attacker_and_troops_turn_on_it():
    # One level 1 archer (8 dps, range 3.5) defends. A giant walks at the castle
    # with an archer of his own behind him.
    w = castle_world(["archer"], {"giant": 1, "archer": 1})
    cc = w.buildings[1]
    giant = spawn(w, "giant", 21.5, 28.0)
    mine = spawn(w, "archer", 21.5, 29.5)
    giant.target = mine.target = cc
    pin(giant)
    w.step()
    d = w.defenders[0]
    w.run(0.5)
    assert d.foe is giant and d.y > 21.5                 # it runs at the giant ...
    w.run(1.0)
    assert d.y == pytest.approx(24.5)                    # ... and stops when he is 3.5 tiles away
    hp = []
    for _ in range(30):
        w.step()
        hp.append(giant.hp)
    assert d.y == pytest.approx(24.5)
    assert hp[0] == 400.0 and sorted(set(hp)) == [376.0, 384.0, 392.0, 400.0]     # 8 per second
    # TGT-8: the first arrow alerted the attacker's archer (no favourite target,
    # within 7 tiles of the giant and of the defender). The giant never reacts.
    assert mine.foe is d and mine.target is None and giant.foe is None and giant.target is cc
    w.run(4.0)
    assert not d.alive and d.hp == 0.0                   # 22 hit points, 8 per arrow: three arrows
    w.run(1.5)
    assert mine.foe is None and mine.target is cc        # back to the buildings
    assert w.troops_lost == 0 and w.defenders == [d]


def test_troop_takes_a_defender_that_is_nearer_than_any_building():
    def run(name):
        w = castle_world(["barbarian"], {name: 1}, extra=[Placement("builder_hut", 21, 32)])
        t = spawn(w, name, 21.5, 29.0)           # 2.5 tiles from the hut's core
        w.step()
        d = w.defenders[0]
        d.x, d.y = 21.5, 27.5                    # stands 1.5 tiles from the troop
        t.search_at, t.target = w.time, None
        w.step()
        return t, d, w
    t, d, w = run("barbarian")                   # TGT-5: no favourite target
    assert t.foe is d and t.target is None
    t, d, w = run("goblin")                      # TGT-2: goes for resources, ignores the defender
    assert t.foe is None and t.target.stats.name in ("clan_castle", "town_hall")
    # A defender farther away than the nearest building is left alone.
    w = castle_world(["barbarian"], {"barbarian": 1}, extra=[Placement("builder_hut", 21, 32)])
    t = spawn(w, "barbarian", 21.5, 31.0)
    w.run(0.5)
    assert w.defenders and t.foe is None and t.target is w.buildings[2]


def test_defending_barbarian_fights_an_attacking_barbarian():
    w = castle_world(["barbarian"], {"barbarian": 1}, extra=[Placement("builder_hut", 21, 30)])
    mine = pin(spawn(w, "barbarian", 21.5, 26.0))
    w.run(6.0)
    d = w.defenders[0]
    # The defender closes in to its 0.4 range; its first hit alerts my barbarian,
    # which winds up and hits back from 1.1 s later: 9 damage a second each way,
    # 45 hit points each. Mine falls to the fifth hit having landed three.
    assert np.hypot(d.x - mine.x, d.y - mine.y) <= 0.4 + 1e-9
    w.run(6.0)
    assert not mine.alive and d.alive and d.hp == 45.0 - 3 * 9.0
    assert w.troops_lost == 1
    # CC-3: with nobody left in reach it walks back to the castle.
    w.army_left["barbarian"] = 1                 # (keeps the battle going)
    w._hand = 1
    w.run(6.0)
    assert (d.x, d.y) == (21.5, 21.5)


def test_defender_does_not_leave_the_castle_radius():
    w = castle_world(["barbarian"], {"archer": 2})
    lure = pin(spawn(w, "archer", 21.5, 33.0))   # 11.5 from the castle: brings it out
    far = pin(spawn(w, "archer", 21.5, 35.0))    # 13.5: outside the radius
    w.step()
    lure.x, lure.y = 21.5, 35.5                  # steps back out of the radius
    w.run(8.0)
    d = w.defenders[0]
    assert d.foe is None and (d.x, d.y) == (21.5, 21.5) and far.hp == far.stats.hp


def test_lightning_hits_defending_troops():
    w = castle_world(["barbarian", "giant"], {"lightning_spell": 1, "barbarian": 1},
                     troop_levels={"lightning_spell": 1})
    pin(spawn(w, "barbarian", 21.5, 32.0))       # near enough to bring them out, too far to chase
    w.run(1.0)
    barb, giant = w.defenders
    assert w.deploy("lightning_spell", 21.5, 21.5)
    assert not barb.alive and giant.hp == 400.0 - 150.0
    assert w.buildings[1].hp == w.buildings[1].stats.hp          # the castle itself is immune


def test_troops_inside_a_destroyed_castle_are_lost():
    w = castle_world(["barbarian"] * 3, {"barbarian": 1})
    w._damage_building(w.buildings[1], 1e9)
    pin(spawn(w, "barbarian", 21.5, 25.0))
    w.run(3.0)
    assert w.defenders == [] and w._castles == []


def test_splash_troop_hits_defenders_standing_together():
    w = castle_world(["barbarian", "barbarian"], {"wizard": 1}, troop_levels={"wizard": 1})
    wiz = pin(spawn(w, "wizard", 21.5, 26.0))
    w.run(0.6)
    a, b = w.defenders
    a.x = b.x = 21.5
    a.y, b.y = 24.0, 24.2                        # 0.2 apart, inside the wizard's 0.3 splash
    pin(a), pin(b)
    wiz.search_at, wiz.target = w.time, None
    w.run(1.8)                                   # search, 1.5 s wind-up, one fireball of 75
    assert wiz.foe is not None or not a.alive
    assert not a.alive and not b.alive


def test_layout_options_are_saved_only_when_set(tmp_path):
    import json
    from clashrl.basegen import load_layout, save_layout
    layout = [Placement("town_hall", 2, 2, 4), Placement("clan_castle", 20, 20, 2, troops=["archer", ["giant", 2]])]
    save_layout(layout, tmp_path / "base.json")
    raw = json.loads((tmp_path / "base.json").read_text())
    assert raw[0] == {"name": "town_hall", "x": 2, "y": 2, "level": 4}
    assert raw[1]["troops"] == ["archer", ["giant", 2]]
    again = load_layout(tmp_path / "base.json")
    assert again == layout
    w = World(again, {"barbarian": 1})
    assert [(st.name, st.level) for st in w.buildings[1].garrison] == [("archer", 1), ("giant", 2)]


def test_env_shows_defenders_once_they_are_out():
    layout = [Placement("town_hall", 2, 2, 4), Placement("clan_castle", 20, 20, 2, troops=["archer"])]
    env = ClashAttackEnv(th_level=4, army={"barbarian": 2}, fixed_layout=layout)
    obs, _ = env.reset(seed=0)
    layer = GRID_CHANNELS.index("defender")
    assert obs["grid"][layer].sum() == 0.0
    env.world.deploy("barbarian", 21.5, 26.0)
    obs, *_ = env.step(0)
    assert env.world.defenders and obs["grid"][layer].sum() == pytest.approx(0.2)


def test_air_bomb_rises_then_flies_at_two_and_a_half_tiles_a_second():
    st = stats.building("air_bomb")
    assert (st.delay, st.speed) == (0.29, 2.5)
    w = World([Placement("builder_hut", 40, 40), Placement("air_bomb", 20, 20)], {"balloon": 1})
    b = pin(spawn(w, "balloon", 23.5, 20.5))            # 3 tiles from the trap
    trap = w.traps[0]
    w._trip_traps(b)
    w.run(0.2)
    assert (trap.px, trap.py) == (20.5, 20.5)            # still rising (0.29 s: the third tick is the first move)
    w.run(0.4)
    assert trap.px == pytest.approx(20.5 + 4 * 0.25) and trap.state == "triggered"
    w.run(0.7)
    assert trap.state == "triggered" and b.hp == b.stats.hp
    w.run(0.1)
    assert trap.state == "spent" and b.hp == b.stats.hp - 100      # 3 tiles took 1.2 s


# ------------------------------------------------------------ town hall 6

def th6_world(army, extra=(), **kw):
    return World([Placement("town_hall", 2, 2, 6), Placement("builder_hut", 36, 36), *extra], army, **kw)


def test_town_hall_6_data():
    assert stats.th_levels()[:6] == [1, 2, 3, 4, 5, 6]
    counts, traps = stats.building_counts(6), stats.trap_counts(6)
    assert (counts["air_sweeper"], counts["mortar"], counts["air_defense"], counts["wizard_tower"]) == (1, 2, 2, 2)
    assert (counts["wall"], counts["army_camp"], counts["gold_mine"]) == (125, 3, 6)
    assert traps == {"bomb": 4, "spring_trap": 4, "air_bomb": 2, "giant_bomb": 1}
    lv = stats.building_level_at_th
    assert [lv(n, 6) for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "air_sweeper",
                                "wall", "giant_bomb", "clan_castle", "spell_factory")] == [7, 7, 4, 4, 3, 2, 6, 2, 3, 2]
    assert lv("air_sweeper", 5) == 0 and lv("giant_bomb", 5) == 0
    assert stats.camp_capacity(6) == 150 and stats.spell_capacity(6) == 4
    tl = stats.troop_level_at_th
    assert [tl(n, 6) for n in ("barbarian", "wizard", "healer", "lightning_spell", "healing_spell")] == [3, 3, 1, 4, 3]
    assert tl("healer", 5) == 0 and tl("healing_spell", 5) == 0
    for army in (FULL_ARMIES[6], CHALLENGE_ARMIES[6]):
        assert stats.army_problems(army, 6) == []
    assert stats.army_housing(FULL_ARMIES[6]) == (150, 4)         # fills the camps and the factory exactly
    sweeper = stats.building("air_sweeper", 2)
    assert (sweeper.size, sweeper.range, sweeper.min_range, sweeper.attack_speed, sweeper.push) == (2, 15.0, 1.0, 5.0, 2.0)
    assert sweeper.is_defense and sweeper.dps == 0 and sweeper.hits_air and not sweeper.hits_ground
    assert stats.building("air_sweeper", 1).push == 1.6 and sweeper.core_inset == 0.5
    healer = stats.troop("healer")
    assert (healer.housing, healer.hp, healer.dps, healer.range, healer.splash_radius) == (14, 500.0, 0.0, 5.0, 1.5)
    assert healer.heal == pytest.approx(25.2) and healer.heal_hero == pytest.approx(13.3) and healer.flying


def test_env_and_generator_at_town_hall_6():
    layout = generate_base(6, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["air_sweeper"] == 1 and names["giant_bomb"] == 1 and names["wall"] <= 125
    World(layout, {})                                     # the 2x2 trap overlaps nothing
    env = ClashAttackEnv(th_level=6, army=FULL_ARMIES[6])
    check_env(env, skip_render_check=True)
    assert env.troop_levels["healing_spell"] == 3 and env.troop_levels["healer"] == 1
    assert "air_sweeper_hp" in GRID_CHANNELS and "healer" in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        result = run_episode(env, agent, seed=2)
        assert 0.0 < result["destruction"] <= 1.0


# ------------------------------------------------------------- giant bomb

def test_giant_bomb_is_a_two_by_two_trap():
    w = th6_world({"giant": 3, "balloon": 1}, extra=[Placement("giant_bomb", 20, 20, 1)])
    trap = w.traps[0]
    assert trap.center == (21.0, 21.0) and trap.stats.trigger_radius == 2.0
    assert (trap.stats.damage, trap.stats.splash_radius) == (175.0, 3.0)
    assert w.can_deploy("giant", 20, 20)                  # no red zone
    air = pin(spawn(w, "balloon", 21.0, 21.0))
    w.run(2.0)
    assert trap.armed                                     # air troops do not set it off
    far = pin(spawn(w, "giant", 21.0, 24.5))              # 3.5 away: outside the 3.0 blast
    near = pin(spawn(w, "giant", 21.0, 23.9))             # 2.9 away: inside it, outside the 2.0 trigger
    w.run(2.0)
    assert trap.armed
    walker = pin(spawn(w, "giant", 21.0, 22.9))           # 1.9 from the center: sets it off
    w._trip_traps(walker)
    w.run(1.5)
    assert trap.state == "triggered" and walker.hp == 400.0      # 1.54 s fuse: the 16th tick
    w.step()
    assert trap.state == "spent"
    assert walker.hp == near.hp == 400.0 - 175.0 and far.hp == 400.0 and air.hp == air.stats.hp


def test_giant_bomb_level_2_reaches_further():
    st = stats.building("giant_bomb", 2)
    assert (st.damage, st.splash_radius, st.delay, st.size) == (200.0, 3.5, 1.54, 2)
    w = th6_world({"giant": 2}, extra=[Placement("giant_bomb", 20, 20, 2)])
    a = pin(spawn(w, "giant", 21.0, 22.0))
    b = pin(spawn(w, "giant", 21.0, 24.4))                # 3.4 away
    w._trip_traps(a)
    w.run(1.6)
    assert a.hp == b.hp == 400.0 - 200.0


def test_two_by_two_trap_placement_is_checked():
    base = [Placement("town_hall", 2, 2, 6)]
    with pytest.raises(ValueError, match="overlaps a building"):
        World(base + [Placement("builder_hut", 21, 21), Placement("giant_bomb", 20, 20)], {})
    with pytest.raises(ValueError, match="overlaps another trap"):
        World(base + [Placement("giant_bomb", 20, 20), Placement("bomb", 21, 21)], {})
    with pytest.raises(ValueError, match="off the map"):
        World(base + [Placement("giant_bomb", 43, 20)], {})
    World(base + [Placement("giant_bomb", 20, 20), Placement("bomb", 22, 20)], {})      # side by side is fine


# ------------------------------------------------------------- air sweeper

def sweeper_world(army, facing=0, level=1, extra=()):
    return World([Placement("town_hall", 2, 2, 6), Placement("air_sweeper", 20, 20, level, facing=facing), *extra], army)


def test_air_sweeper_blows_air_troops_back():
    w = sweeper_world({"balloon": 4, "barbarian": 1})
    sweeper = w.buildings[1]
    assert sweeper.center == (21.0, 21.0) and sweeper.facing == 0.0
    target = pin(spawn(w, "balloon", 31.0, 21.0))        # 10 tiles out, dead ahead
    beside = pin(spawn(w, "balloon", 31.0, 22.5))        # 8.5 degrees off the gust: outside its 10 degree arc
    behind = pin(spawn(w, "balloon", 26.0, 21.2))        # nearer on the same line (2.3 degrees off)
    side = pin(spawn(w, "balloon", 21.0, 31.0))          # 90 degrees from where it faces: outside the cone
    ground = pin(spawn(w, "barbarian", 30.0, 21.0))
    xs = []
    for _ in range(66):
        w.step()
        xs.append(round(behind.x, 6))
    # It picks the nearest air troop in its cone at once, blows 1.5 s later
    # (the wind-up), then every 5 s. Level 1 pushes 1.6 tiles straight away.
    assert sweeper.target is behind
    assert xs[14] == 26.0 and xs[15] == pytest.approx(26.0 + 1.6 * 5.0 / np.hypot(5.0, 0.2))
    assert xs[64] == xs[15] and xs[65] > xs[64]
    assert [round(t, 1) for t, _, _ in w.gusts] == [1.5, 6.5]
    assert target.x == pytest.approx(31.0 + 2 * 1.6, abs=0.01)      # in the same gust both times
    assert (beside.x, beside.y) == (31.0, 22.5) and (side.x, side.y) == (21.0, 31.0)
    assert (ground.x, ground.y) == (30.0, 21.0)
    assert all(t.hp == t.stats.hp for t in w.troops)                 # no damage


def test_air_sweeper_cone_range_and_level():
    # Facing 2 is +y. 45 degrees either side of it; 1 to 15 tiles.
    w = sweeper_world({"balloon": 4}, facing=2, level=2)
    sweeper = w.buildings[1]
    assert sweeper.facing == pytest.approx(np.pi / 2)
    edge = pin(spawn(w, "balloon", 21.0 + 7.0, 21.0 + 7.1))       # just inside 45 degrees
    out = pin(spawn(w, "balloon", 21.0 + 8.4, 21.0 + 5.4))        # 57 degrees off
    close = pin(spawn(w, "balloon", 21.0, 21.9))                  # inside the 1 tile blind spot
    far = pin(spawn(w, "balloon", 21.0, 36.5))                    # 15.5 tiles
    assert w._in_cone(sweeper, edge) and not any(w._in_cone(sweeper, t) for t in (out, close, far))
    just_out = Troop(id=99, stats=out.stats, x=21.0 + 7.1, y=21.0 + 7.0, hp=1.0)
    assert not w._in_cone(sweeper, just_out)
    w.run(2.0)
    assert sweeper.target is edge and len(w.gusts) == 1
    assert np.hypot(edge.x - 28.0, edge.y - 28.1) == pytest.approx(2.0)     # level 2 pushes 2 tiles
    assert (out.x, out.y) == (29.4, 26.4) and (close.y, far.y) == (21.9, 36.5)


def test_air_sweeper_without_a_facing_points_away_from_the_base():
    layout = [Placement("town_hall", 20, 20, 6), Placement("builder_hut", 20, 26), Placement("air_sweeper", 30, 21)]
    w = World(layout, {})
    assert w.buildings[2].facing == 0.0                  # the base is to its -x side
    layout[2] = Placement("air_sweeper", 21, 10)
    assert World(layout, {}).buildings[2].facing == pytest.approx(-np.pi / 2 % (2 * np.pi))
    assert Placement("air_sweeper", 1, 1).facing is None


def test_air_sweeper_only_delays_a_balloon():
    def first_bomb(facing):
        w = sweeper_world({"balloon": 1}, facing=facing)
        sweeper = w.buildings[1]
        b = spawn(w, "balloon", 33.0, 21.0)              # 12 tiles out on the +x side
        xs = []
        while sweeper.hp == sweeper.stats.hp and not w.done:
            w.step()
            xs.append(b.x)
        assert b.target is sweeper                        # a defense like any other for a balloon
        return w.time, xs, len(w.gusts)
    # Facing away it never blows: 11.5 tiles at 1.3 tiles/s, then the 0.75 s first bomb.
    t0, xs, gusts = first_bomb(4)
    assert gusts == 0 and t0 == pytest.approx(9.7, abs=0.11) and all(a >= b for a, b in zip(xs, xs[1:]))
    # Facing the balloon it blows it back 1.6 tiles at 1.5 s and at 6.5 s; the
    # balloon flies those 3.2 tiles again (the next gust would come at 11.5 s,
    # by then it is inside the 1 tile blind spot).
    t1, xs, gusts = first_bomb(0)
    # (0.13 is the tenth of a second it flew on the same tick.)
    assert gusts == 2 and xs[15] == pytest.approx(xs[14] - 0.13 + 1.6) and xs[65] == pytest.approx(xs[64] - 0.13 + 1.6)
    assert t1 == pytest.approx(t0 + 3.2 / 1.3, abs=0.11)


def test_balloon_blown_off_its_target_has_to_fly_back():
    layout = [Placement("town_hall", 2, 2, 6), Placement("air_sweeper", 10, 20, 1, facing=0),
              Placement("cannon", 20, 20, 1)]
    w = World(layout, {"balloon": 1})
    cannon = w.buildings[2]
    balloon = spawn(w, "balloon", 23.0, 21.5)
    hp = {}
    for _ in range(100):
        w.step()
        hp[round(w.time, 1)] = (cannon.hp, round(balloon.x, 2))
    # In range of the cannon after 0.8 s; the gust at 1.5 s comes before its
    # first bomb and throws it 1.6 tiles back. It returns and bombs (75 damage)
    # once before the next gust at 6.5 s, and once more after that one.
    assert [round(t, 1) for t, _, _ in w.gusts] == [1.5, 6.5]
    assert hp[1.5] == (300.0, 21.96) and hp[1.6][1] == pytest.approx(21.96 + 1.6, abs=0.01)
    assert hp[3.5][0] == 300.0 and hp[3.7][0] == 225.0 and hp[6.5][0] == 225.0
    assert hp[6.6][1] > 23.0 and hp[8.5][0] == 225.0 and hp[9.0][0] == 150.0


def test_renderer_draws_the_new_things():
    layout = [Placement("town_hall", 2, 2, 6), Placement("air_sweeper", 20, 20, 1, facing=0),
              Placement("giant_bomb", 30, 30), Placement("clan_castle", 10, 30, 1, troops=["archer"])]
    w = World(layout, {"balloon": 1, "healer": 1, "giant": 1, "healing_spell": 1, "barbarian_king": 1})
    for name, x, y in (("balloon", 30.0, 21.0), ("healer", 30.0, 30.0), ("giant", 12.0, 36.0), ("barbarian_king", 30, 25)):
        spawn(w, name, x, y)
    w.deploy("healing_spell", 30.5, 30.5)
    w.run(2.0)
    assert w.gusts and w.defenders
    from clashrl.render import Renderer
    frame = Renderer(headless=True).draw(w)
    assert frame is None or frame.shape[2] == 3
    # Town hall 7: a tesla in hiding, a defending king, the new troops, a rage spell.
    w = World([TH7, Placement("hidden_tesla", 20, 20, 1), Placement("hero_hall", 30, 30, 1)],
              {"dragon": 1, "minion": 1, "hog_rider": 1, "rage_spell": 1})
    for name, x, y in (("dragon", 10.0, 30.0), ("minion", 12.0, 30.0), ("hog_rider", 14.0, 36.0)):
        spawn(w, name, x, y)
    w.deploy("rage_spell", 12.0, 31.0)
    w.run(1.0)
    assert w.buildings[1].hidden and w.defenders
    frame = Renderer(headless=True).draw(w)
    assert frame is None or frame.shape[2] == 3


# ----------------------------------------------------------------- healer

def test_healer_heals_the_ground_troops_around_her_patient():
    w = th6_world({"healer": 1, "giant": 2, "balloon": 1, "barbarian_king": 1})
    giant = pin(spawn(w, "giant", 20.5, 20.5))
    other = pin(spawn(w, "giant", 20.5, 21.4))            # within 1.5 of both the giant and the king
    balloon = pin(spawn(w, "balloon", 20.5, 20.0))
    king = pin(spawn(w, "barbarian_king", 21.5, 20.5))
    giant.hp, other.hp, balloon.hp, king.hp = 100.0, 390.0, 50.0, 1000.0
    healer = spawn(w, "healer", 20.5, 28.5)
    hp = []
    for _ in range(40):
        w.step()
        hp.append((round(giant.hp, 6), round(other.hp, 6), round(king.hp, 6)))
    # She flies 2 tiles/s until the most hurt area is within 5 tiles, winds up
    # 0.7 s and then pulses every 0.7 s: 36 hp per second, 19 to a hero.
    assert healer.patient in (giant, king) and healer.target is None
    assert np.hypot(healer.x - healer.patient.x, healer.y - healer.patient.y) <= 5.0
    first = next(i for i, v in enumerate(hp) if v[0] > 100.0)
    assert hp[first] == (125.2, 400.0, 1013.3)            # never above full health
    assert hp[first + 6] == hp[first] and hp[first + 7] == (150.4, 400.0, 1026.6)
    assert balloon.hp == 50.0 and healer.hp == 500.0      # not air troops, not herself
    assert w.buildings[1].hp == 250.0                     # and she does no damage


def test_several_healers_on_one_troop_give_less_each():
    assert stats.mechanics().heal_stack == (1.0, 1.0, 0.9, 0.9, 0.7, 0.4, 0.1, 0.0)
    w = th6_world({"healer": 3, "giant": 1})
    giant = pin(spawn(w, "giant", 20.5, 20.5))
    giant.hp = 100.0
    healers = [spawn(w, "healer", 20.5, 23.5 + 0.1 * i) for i in range(3)]
    w.run(0.7)
    assert giant.hp == 100.0
    w.step()
    # All three pulse on the same tick: 100 %, 100 % and 90 % of 25.2.
    assert giant.hp == pytest.approx(100.0 + 25.2 * 2.9)
    w.run(0.7)
    assert giant.hp == pytest.approx(100.0 + 2 * 25.2 * 2.9)


def test_healer_goes_where_most_housing_space_is_hurt():
    w = th6_world({"healer": 1, "giant": 3, "barbarian": 2})
    lone = pin(spawn(w, "barbarian", 20.5, 20.5))
    group = [pin(spawn(w, "giant", 10.2 + 0.3 * i, 10.5)) for i in range(3)]
    lone.hp = 10.0
    healer = spawn(w, "healer", 20.5, 22.5)               # right next to the barbarian
    w.step()
    assert healer.patient is lone                          # the only one hurt
    group[0].hp = 100.0                                    # 5 housing hurt there, 1 here: clearly more
    w.run(0.6)
    assert healer.patient is group[0]
    # She does not leave for an area that is not 1.5 times better.
    lone2 = pin(spawn(w, "barbarian", 30.5, 30.5))
    for g in group[1:]:
        g.hp = 100.0                                       # 15 housing hurt around her patient
    w.run(1.0)
    assert healer.patient is group[0]
    assert stats.mechanics().healer_switch_factor == 1.5 and stats.mechanics().healer_area == 3.0
    # With nobody hurt she stays with the troop she is on.
    for t in w.troops:
        t.hp = t.stats.hp
    w.run(1.0)
    assert healer.patient is group[0] and lone2.hp == 45.0


def test_healers_alone_do_not_keep_the_battle_going():
    # AIR-7 / MAP-13: only units that can do damage count.
    w = th6_world({"healer": 1, "barbarian": 1, "healing_spell": 1})
    barb = spawn(w, "barbarian", 20.5, 20.5)
    healer = spawn(w, "healer", 20.5, 22.5)
    w.step()
    assert not w.done
    w._damage_troop(barb, 1e6)
    assert healer.alive and w.army_left["healing_spell"] == 1 and w.done
    # Anything left to deploy that is a troop or a damaging spell keeps it going.
    w = th6_world({"lightning_spell": 1, "barbarian": 1, "healer": 1})
    barb = spawn(w, "barbarian", 20.5, 20.5)
    w._damage_troop(barb, 1e6)
    assert not w.done
    assert w.deploy("lightning_spell", 30.5, 30.5) and not w.done      # a healer still in the hand
    assert w.deploy("healer", 30.5, 30.5) and w.done                   # on the map she does not count


def test_healer_is_an_air_troop_for_defenses_and_traps():
    extra = [Placement("archer_tower", 20, 20, 1), Placement("cannon", 20, 26, 1), Placement("air_bomb", 22, 30)]
    w = th6_world({"healer": 1, "giant": 1}, extra=extra)
    giant = pin(spawn(w, "giant", 21.5, 40.0))             # out of reach of both defenses
    healer = spawn(w, "healer", 21.5, 23.5)                # flies along x = 21.5 toward the giant, over the cannon
    w.run(3.0)
    assert healer.y == pytest.approx(29.5)
    assert w.buildings[2].target is healer and w.buildings[3].target is None     # archer tower yes, cannon no
    assert w.traps[0].state != "armed"                     # TRAP-6: she sets off air traps
    assert healer.hp < 500.0 and giant.hp == 400.0


# ---------------------------------------------------------- healing spell

def test_healing_spell_pulses_for_twelve_seconds():
    sp = stats.spell("healing_spell", 1)
    assert (sp.housing, sp.radius, sp.pulses, sp.pulse_interval, sp.heal, sp.duration) == (2, 5.0, 41, 0.3, 15.0, 12.0)
    assert [stats.spell("healing_spell", lv).heal for lv in (2, 3)] == [20.0, 25.0]
    w = th6_world({"healing_spell": 1, "giant": 3, "balloon": 1, "barbarian_king": 1}, troop_levels={"giant": 3})
    inside = pin(spawn(w, "giant", 20.5, 25.4))            # 4.9 from the spell
    outside = pin(spawn(w, "giant", 20.5, 25.6))           # 5.1
    late = pin(spawn(w, "giant", 30.5, 30.5))
    balloon = pin(spawn(w, "balloon", 22.5, 20.5))
    king = pin(spawn(w, "barbarian_king", 20.5, 18.5))
    for t in w.troops:
        t.hp = 1.0
    assert w.deploy("healing_spell", 20.5, 20.5)
    cast = w.spells_cast[0]
    assert (cast.name, cast.radius, cast.duration) == ("healing_spell", 5.0, 12.0)
    # The first pulse at once: 15 hit points, 55 % of it to a hero, air troops too.
    assert inside.hp == 16.0 and balloon.hp == 16.0 and king.hp == pytest.approx(1.0 + 8.25) and outside.hp == 1.0
    hp, khp = [], []
    for _ in range(125):
        w.step()
        hp.append(inside.hp)
        khp.append(king.hp)
    assert hp[2] == 16.0 and hp[3] == 31.0 and hp[5] == 31.0 and hp[6] == 46.0      # then every 0.3 s
    assert hp[116] == 1.0 + 39 * 15.0 and hp[117] == 600.0  # capped at full health (a level 3 giant)
    # 41 pulses: the last one 12.0 s after the first. A hero got 338.25 in all.
    assert khp[119] == pytest.approx(1.0 + 40 * 8.25) and khp[120] == pytest.approx(1.0 + 41 * 8.25) == khp[124]
    assert balloon.hp == balloon.stats.hp and not w._spells
    late.x, late.y = 20.5, 21.5                             # walks in when it is over
    w.run(1.0)
    assert late.hp == 1.0 and outside.hp == 1.0


def test_two_healing_spells_add_up():
    w = th6_world({"healing_spell": 2, "giant": 1}, troop_levels={"healing_spell": 3})
    giant = pin(spawn(w, "giant", 20.5, 20.5))
    giant.hp = 1.0
    w.deploy("healing_spell", 20.5, 20.5)
    w.deploy("healing_spell", 21.5, 20.5)
    assert giant.hp == 51.0                                 # 25 each at level 3 (SPELL-11)
    w.run(0.3)
    assert giant.hp == 51.0
    w.step()
    assert giant.hp == 101.0


def test_funnel_agent_heals_a_hurt_army():
    env = ClashAttackEnv(th_level=6, army={"giant": 4, "healing_spell": 1},
                         fixed_layout=[Placement("town_hall", 20, 20, 6), Placement("cannon", 26, 20, 7)])
    agent = FunnelAgent()
    env.reset(seed=0)
    agent._waits, agent._phase_done = 0, False
    done, cast_at = False, None
    while not done:
        _, _, done, _, _ = env.step(agent.act(env))
        if cast_at is None and env.world.spells_cast:
            cast_at = env.world.time
            sp = env.world.spells_cast[0]
            assert min(np.hypot(t.x - sp.x, t.y - sp.y) for t in env.world.troops) < 2.0
    assert cast_at is not None and cast_at > 1.0            # not before somebody was hurt


# ------------------------------------------------------------ town hall 7

TH7 = Placement("town_hall", 2, 2, 7)


def test_town_hall_7_data():
    assert stats.th_levels()[:7] == [1, 2, 3, 4, 5, 6, 7]
    counts, traps = stats.building_counts(7), stats.trap_counts(7)
    assert [counts[n] for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "air_sweeper",
                                "hidden_tesla", "army_camp", "wall", "dark_elixir_drill", "dark_barracks")] == \
        [5, 4, 3, 3, 2, 1, 2, 4, 175, 1, 1]
    assert traps == {"bomb": 6, "spring_trap": 4, "air_bomb": 2, "giant_bomb": 2, "seeking_air_mine": 1}
    lv = stats.building_level_at_th
    assert [lv(n, 7) for n in ("town_hall", "cannon", "archer_tower", "mortar", "air_defense", "wizard_tower",
                                "air_sweeper", "hidden_tesla", "wall", "bomb", "spring_trap", "air_bomb",
                                "giant_bomb", "seeking_air_mine", "dark_elixir_storage")] == \
        [7, 8, 8, 5, 5, 4, 3, 3, 7, 4, 2, 3, 2, 1, 2]
    assert [lv(n, 6) for n in ("hidden_tesla", "seeking_air_mine", "dark_barracks", "cannon", "spring_trap")] == [0, 0, 0, 7, 1]
    assert stats.camp_capacity(7) == 200 and stats.spell_capacity(7) == 6
    tl = stats.troop_level_at_th
    assert [tl(n, 7) for n in ("barbarian", "wizard", "healer", "dragon", "minion", "hog_rider", "barbarian_king",
                                "lightning_spell", "healing_spell", "rage_spell")] == [4, 4, 2, 2, 2, 2, 10, 4, 4, 4]
    assert [tl(n, 6) for n in ("dragon", "minion", "hog_rider", "rage_spell", "barbarian_king")] == [0, 0, 0, 0, 1]
    for army in (FULL_ARMIES[7], CHALLENGE_ARMIES[7]):
        assert stats.army_problems(army, 7) == []
    assert stats.army_housing(FULL_ARMIES[7]) == (200, 6)
    assert set(FULL_ARMIES) == set(stats.th_levels()) == set(CHALLENGE_ARMIES)
    king = stats.hero("barbarian_king", 10, 7)
    assert (king.hp, king.dps) == (1805.0 + 309.0, 122.0 + 17.0)       # level 10 and his level 1 equipment
    assert stats.hero_ability("barbarian_king", 10, 7).recovery == 310.0 + 110.0 + 150.0
    dragon, minion, hog = stats.troop("dragon"), stats.troop("minion"), stats.troop("hog_rider")
    assert (dragon.housing, dragon.hp, dragon.damage_per_hit, dragon.range, dragon.splash_radius) == (20, 1900.0, 175.0, 3.0, 0.3)
    assert dragon.flying and dragon.hits_air and minion.flying and minion.hits_air and not hog.flying
    assert (minion.housing, minion.hp, minion.dps, minion.speed, minion.range) == (2, 58.0, 38.0, 4.0, 2.75)
    assert (hog.housing, hog.hp, hog.dps, hog.speed, hog.range, hog.targets, hog.jumps) == (5, 270.0, 60.0, 3.0, 0.6, "defenses", True)


def test_env_and_generator_at_town_hall_7():
    layout = generate_base(7, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["hidden_tesla"] == 2 and names["seeking_air_mine"] == 1 and names["dark_elixir_storage"] == 1
    env = ClashAttackEnv(th_level=7, army=FULL_ARMIES[7])
    check_env(env, skip_render_check=True)
    assert env.troop_levels["barbarian_king"] == 10 and env.troop_levels["rage_spell"] == 4
    for name in ("hidden_tesla_hp", "dragon", "minion", "hog_rider"):
        assert name in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        result = run_episode(env, agent, seed=2)
        assert 0.0 < result["destruction"] <= 1.0
        assert env.world.defenders and env.world.defenders[0].stats.name == "barbarian_king"


# ------------------------------------------------------------ hidden tesla

def test_hidden_tesla_is_out_of_the_battle_until_someone_comes_near():
    layout = [TH7, Placement("hidden_tesla", 20, 20, 1), Placement("builder_hut", 21, 30)]
    w = World(layout, {"barbarian": 2, "wizard": 1, "lightning_spell": 1, "balloon": 1})
    tesla, hut = w.buildings[1], w.buildings[2]
    assert tesla.hidden and tesla.center == (21.0, 21.0) and tesla.stats.trigger_radius == 6.0
    assert w.total_scored == 3 and w.defenses_alive == 0            # it counts, but is not there yet
    # MAP-6: it makes no red zone, so a troop can be dropped right on top of it.
    assert w.can_deploy("barbarian", 20, 20) and w.can_deploy("barbarian", 19, 19)
    assert w.deploy_mask()[19:23, 19:23].all()
    # Nothing can go for it or hurt it: a barbarian right beside it walks to the
    # hut 9 tiles away, lightning and a wizard's splash do nothing to it.
    w.mechanics = replace(w.mechanics, reveal_interval=1e9)
    w._reveal_ticks = 10 ** 9
    w.step()
    barb = spawn(w, "barbarian", 21.0, 23.5)
    w.deploy("lightning_spell", 21.0, 21.0)
    w.step()
    assert barb.target is hut and tesla.hp == 600.0 and tesla.hidden
    w._damage_building(tesla, 50.0)
    assert tesla.hp == 600.0


def test_hidden_tesla_shows_itself_and_shoots():
    layout = [TH7, Placement("hidden_tesla", 20, 20, 1), Placement("builder_hut", 36, 36)]
    w = World(layout, {"giant": 2, "balloon": 1})
    tesla = w.buildings[1]
    w.damaged = []
    w.run(0.2)
    far = pin(spawn(w, "giant", 21.0, 27.1))        # 6.1 from its center: not near enough
    w.run(1.0)
    assert tesla.hidden and w.reveals == 0
    near = pin(spawn(w, "balloon", 21.0, 26.9))     # 5.9: air troops count too
    seen = {}
    for _ in range(30):
        w.step()
        seen[round(w.time, 1)] = (tesla.hidden, near.hp, far.hp)
    # It looks twice a second (ticks 0, 5, 10, ...): the balloon came at 1.2 s,
    # so it shows itself in the tick that ends at 1.6 s. Then it is a defense like
    # any other: range 7, a first hit after 0.6 s, 34 x 0.6 = 20.4 per hit, at once.
    assert seen[1.5][0] and not seen[1.6][0]
    assert w.reveals == 1 and w.defenses_alive == 1 and tesla in w.damaged and tesla in w._scored
    assert tesla.target is near                     # the nearer of the two, and it hits air
    assert seen[2.1][1] == 150.0 and seen[2.2][1] == pytest.approx(150.0 - 20.4)
    assert seen[2.7][1] == seen[2.2][1] and seen[2.8][1] == pytest.approx(150.0 - 2 * 20.4)
    assert seen[4.2][1] == pytest.approx(150.0 - 4 * 20.4) and far.hp == 400.0


def test_hidden_tesla_shows_itself_at_51_percent_destruction():
    # DEF-13: 5 buildings. Two destroyed is 40 %, three is 60 %.
    huts = [Placement("builder_hut", 10 + 4 * i, 10) for i in range(3)]
    layout = [TH7, Placement("hidden_tesla", 30, 30, 2), *huts]
    w = World(layout, {"barbarian": 1})
    tesla = w.buildings[1]
    assert w.mechanics.reveal_at_destruction == 51.0 and not w.mechanics.reveal_when_alone
    spawn(w, "barbarian", 10.5, 12.5)
    w._damage_building(w.buildings[0], 1e6)
    w._damage_building(w.buildings[2], 1e6)
    assert tesla.hidden and w.destruction_percent == 40 and w.stars == 1
    w._damage_building(w.buildings[3], 1e6)
    assert not tesla.hidden and w.destruction_percent == 60 and w.reveals == 1 and not w.done
    w._damage_building(w.buildings[4], 1e6)
    assert w.stars == 2 and not w.done              # it counts: no third star yet
    w._damage_building(tesla, 1e6)
    assert w.stars == 3 and w.done


def test_hidden_teslas_stay_hidden_when_everything_else_is_gone_before_51_percent():
    # Exactly half destroyed is not enough, even with nothing else standing:
    # the troops stand where they are and the attack runs out of time.
    layout = [TH7, Placement("hidden_tesla", 30, 30, 1), Placement("hidden_tesla", 34, 30, 1),
              Placement("builder_hut", 10, 10)]
    w = World(layout, {"barbarian": 1})
    barb = spawn(w, "barbarian", 10.5, 12.5)
    w._damage_building(w.buildings[0], 1e6)
    w._damage_building(w.buildings[3], 1e6)
    assert w.destruction_percent == 50 and all(b.hidden for b in w.buildings[1:3])
    w.run(5.0)
    assert barb.target is None and (barb.x, barb.y) == (10.5, 12.5) and not w.done and w.stars == 2
    # The old switch still works for a base like that.
    w = World(layout, {"barbarian": 1}, mechanics=replace(stats.mechanics(), reveal_when_alone=True))
    spawn(w, "barbarian", 10.5, 12.5)
    w._damage_building(w.buildings[0], 1e6)
    w._damage_building(w.buildings[3], 1e6)
    assert not any(b.hidden for b in w.buildings[1:3])


def test_a_tesla_that_shows_itself_makes_troops_look_again():
    # The archer is shooting the hut when the tesla, which is nearer to her,
    # pops up: she turns to it at once. With the rule off she carries on.
    layout = [TH7, Placement("hidden_tesla", 20, 20, 1), Placement("builder_hut", 20, 27),
              Placement("builder_hut", 36, 36)]
    for retarget in (True, False):
        w = World(layout, {"archer": 1}, mechanics=replace(stats.mechanics(), reveal_retargets=retarget))
        tesla, hut = w.buildings[1], w.buildings[2]
        w._reveal_ticks = 10 ** 9                           # it does not look by itself
        w.step()
        archer = spawn(w, "archer", 21.0, 24.0)             # 2.5 from the tesla's core, 3.5 from the hut's
        w.run(1.5)
        assert archer.target is hut and tesla.hidden
        w._reveal(tesla)
        w.run(0.6)
        assert archer.target is (tesla if retarget else hut)


def test_env_hides_a_tesla_until_it_shows_itself():
    layout = [TH7, Placement("hidden_tesla", 20, 20, 3), Placement("cannon", 30, 30, 8)]
    env = ClashAttackEnv(th_level=7, fixed_layout=layout, army={"barbarian": 4})
    obs, _ = env.reset(seed=0)
    ch = GRID_CHANNELS.index("hidden_tesla_hp")
    air = GRID_CHANNELS.index("threat_air")
    r = env.ring
    assert obs["grid"][ch].sum() == 0.0 and obs["grid"][air].sum() == 0.0
    assert obs["grid"][GRID_CHANNELS.index("deployable"), 20 + r, 20 + r] == 1.0     # MAP-6: no red zone gives it away
    w = env.world
    w.troops.append(spawn(w, "barbarian", 21.0, 24.0)) if False else spawn(w, "barbarian", 21.0, 24.0)
    obs, *_ = env.step(0)
    assert not w.buildings[1].hidden
    assert obs["grid"][ch, 20 + r:22 + r, 20 + r:22 + r].tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert obs["grid"][air, 21 + r, 26 + r] == pytest.approx(48.0 / 200.0)           # its 48 dps over range 7


# ------------------------------------------------------- seeking air mine

def test_seeking_air_mine_takes_one_big_air_unit():
    w = World([TH7, Placement("seeking_air_mine", 20, 20, 1), Placement("builder_hut", 36, 36)],
              {"minion": 1, "balloon": 2, "barbarian": 1})
    mine = w.traps[0]
    assert (mine.stats.damage, mine.stats.trigger_radius, mine.stats.min_housing, mine.stats.delay) == (1500.0, 4.0, 5, 0.29)
    for name in ("minion", "barbarian"):            # 2 housing space, and not in the air
        small = pin(spawn(w, name, 20.5, 21.5))
        w._trip_traps(small)
    w.run(1.0)
    assert mine.armed
    one = pin(spawn(w, "balloon", 20.5, 24.0))      # 3.5 away
    two = pin(spawn(w, "balloon", 20.6, 24.0))      # right beside it
    w._trip_traps(one)
    assert mine.state == "triggered" and mine.target is one
    w.run(0.2)
    assert mine.py == 20.5                           # 0.29 s to rise: it moves on the third tick
    w.run(1.3)
    assert mine.py == pytest.approx(20.5 + 13 * 0.25) and one.hp == 150.0       # 2.5 tiles per second
    w.step()
    assert mine.state == "spent" and one.hp == 0.0 and two.hp == 150.0          # 1500 to that one unit only
    assert small.hp == 45.0


def test_seeking_air_mine_is_wasted_when_its_unit_dies_first():
    w = World([TH7, Placement("seeking_air_mine", 20, 20, 1), Placement("builder_hut", 36, 36)], {"balloon": 2})
    one = pin(spawn(w, "balloon", 20.5, 24.0))
    two = pin(spawn(w, "balloon", 20.6, 24.0))
    w._trip_traps(one)
    w.run(0.5)
    one.hp = 0.0
    w.run(2.0)
    assert w.traps[0].state == "spent" and two.hp == 150.0


def test_healer_sets_off_a_seeking_air_mine():
    w = World([TH7, Placement("seeking_air_mine", 20, 20, 1), Placement("builder_hut", 36, 36)],
              {"healer": 1, "barbarian": 1})
    healer = spawn(w, "healer", 20.5, 22.5)
    w._trip_traps(healer)
    w.run(1.5)
    assert w.traps[0].state == "spent" and not healer.alive      # 14 housing space; 1500 > her 500 (TRAP-6)


# ----------------------------------------------------------- spring trap

def test_level_2_spring_trap_hurts_what_it_cannot_throw():
    st = stats.building("spring_trap", 2)
    assert (st.capacity, st.damage) == (12, 250.0)
    w = World([TH7, Placement("spring_trap", 20, 20, 2), Placement("spring_trap", 30, 30, 2),
               Placement("builder_hut", 36, 36)], {"giant": 1, "barbarian_king": 1})
    giant = pin(spawn(w, "giant", 20.5, 20.5))
    king = pin(spawn(w, "barbarian_king", 30.5, 30.5))
    full = king.hp
    for t in (giant, king):
        w._trip_traps(t)
    w.run(1.0)
    assert giant.ejected and not giant.alive          # 5 housing space: thrown out
    assert king.alive and king.hp == full - 125.0     # too big: half the 250 damage for a hero (TRAP-4)


# ---------------------------------------------------------- new troops

def test_dragon_and_minion_fly_and_hit():
    w = World([TH7, Placement("builder_hut", 20, 20), Placement("wall", 22, 20, 1), Placement("cannon", 30, 30, 1)],
              {"dragon": 1, "minion": 1})
    hut, wall = w.buildings[1], w.buildings[2]
    dragon = spawn(w, "dragon", 21.0, 25.0)
    w.run(0.4)
    assert dragon.y == pytest.approx(24.2)            # 2 tiles per second, straight
    w.run(1.7)
    # In range (3 tiles, center to center) after 0.6 s; one breath per 1.25 s:
    # 175 to the hut (250 hit points) and, 0.3 tiles of splash, nothing to a wall 1.5 tiles away.
    assert dragon.y == pytest.approx(23.8) and hut.hp == 75.0 and wall.hp == wall.stats.hp
    w.run(1.2)
    assert not hut.alive and wall.hp == wall.stats.hp
    cannon = w.buildings[3]
    minion = spawn(w, "minion", 31.5, 37.5)
    w.run(0.5)
    assert minion.y == pytest.approx(35.5) and minion.target is cannon      # 4 tiles per second, straight
    w.run(1.5)
    assert minion.y == pytest.approx(33.9)            # the first step that puts it within 2.75 of its center
    assert cannon.hp == 300.0 - 38.0                  # the first hit a second after arriving
    assert cannon.target is None                      # a cannon cannot shoot back at it


def test_hog_rider_jumps_walls():
    ring = [Placement("wall", x, y, 7) for x in range(18, 25) for y in range(18, 25) if x in (18, 24) or y in (18, 24)]
    layout = [TH7, Placement("cannon", 20, 20, 1), Placement("builder_hut", 24, 29), *ring]
    w = World(layout, {"hog_rider": 1, "giant": 1})
    cannon = w.buildings[1]
    hog = spawn(w, "hog_rider", 21.5, 32.5)
    w.run(1.0)
    assert hog.target is cannon                      # defenses first, past the hut beside its way
    assert (hog.x, hog.y) == (21.5, pytest.approx(29.5))      # 3 tiles per second, straight at it
    w.run(2.5)
    # Over the wall at y = 24 without stopping, to 0.6 tiles from the cannon's core.
    assert hog.y == pytest.approx(22.9) and cannon.hp == 300.0
    w.run(1.1)
    assert cannon.hp == 240.0                        # the first hit a second after arriving, 60 a hit
    assert all(b.hp == b.stats.hp for b in w.buildings if b.is_wall)
    # A giant from the same place has to break in.
    w = World(layout, {"giant": 1})
    giant = spawn(w, "giant", 21.5, 32.5)
    w.step()
    assert giant.target is w.buildings[1] and giant.blocking_wall is not None


def test_hog_rider_walks_round_buildings():
    # PATH-10: he jumps walls, not buildings. A 4x4 storage (core 3x3) stands
    # between him and the cannon: he goes round its core, over the wall behind.
    wall = [Placement("wall", x, 24, 7) for x in range(14, 30)]
    layout = [TH7, Placement("cannon", 20, 18, 1), Placement("gold_storage", 20, 26, 1), *wall]
    w = World(layout, {"hog_rider": 1})
    cannon, storage = w.buildings[1], w.buildings[2]
    hog = spawn(w, "hog_rider", 22.0, 34.0)
    crossed = False
    for _ in range(80):
        w.step()
        assert not (storage.kx0 < hog.x < storage.kx1 and storage.ky0 < hog.y < storage.ky1)
        crossed = crossed or 24.0 < hog.y < 25.0
    assert hog.target is cannon and crossed and cannon.hp < 300.0
    assert all(b.hp == b.stats.hp for b in w.buildings if b.is_wall)
    # The straight way is 11.9 tiles (4.0 s); the way round costs him under a second more.
    assert hog.engaged is cannon and 4.0 < _TIMES_ARRIVED(hog) < 5.0


def _TIMES_ARRIVED(t):
    return t.arrive_tick * 0.1


def test_hog_rider_is_a_ground_troop_for_traps():
    w = World([TH7, Placement("cannon", 20, 20, 1), Placement("spring_trap", 21, 26, 1)], {"hog_rider": 1})
    hog = spawn(w, "hog_rider", 21.5, 30.5)
    w.run(2.5)
    assert hog.ejected and w.traps[0].state == "spent"       # 5 housing space


# ------------------------------------------------------------ rage spell

def test_rage_spell_boosts_damage_and_speed():
    sp = stats.spell("rage_spell", 1)
    assert (sp.housing, sp.radius, sp.pulses, sp.pulse_interval, sp.boost_time, sp.damage_mult, sp.speed_add) == \
        (2, 5.0, 60, 0.3, 1.0, 2.3, 2.5)                     # "130 %" is an increase: 2.3 times the damage
    assert [stats.spell("rage_spell", lv).damage_mult for lv in (2, 3, 4)] == [2.4, 2.5, 2.6]
    w = World([TH7, Placement("builder_hut", 40, 26)], {"barbarian": 3, "giant": 1, "rage_spell": 2}, {"rage_spell": 1})
    hall = w.buildings[0]
    hitter = pin(spawn(w, "barbarian", 4.0, 5.8))            # at the town hall
    outside = pin(spawn(w, "barbarian", 4.0, 12.5))          # 5.5 from the spell
    walker = spawn(w, "barbarian", 24.0, 26.5)               # these two walk to the hut
    giant = spawn(w, "giant", 24.0, 27.0)
    assert w.deploy("rage_spell", 4.0, 7.0) and w.deploy("rage_spell", 26.0, 26.5)
    assert hitter.damage_mult == 2.3 and outside.damage_mult == 1.0          # the first pulse at once
    w.step()
    assert walker.speed == stats.troop("barbarian").speed + 2.5              # +20 on the speed shown in the game
    assert giant.speed == 1.5 + 1.25                         # a troop with a favorite target gets half
    w.run(1.0)
    assert hall.hp == pytest.approx(hall.stats.hp - stats.troop("barbarian").damage_per_hit * 2.3)   # one hit, times 2.3
    w.run(17.5)                                              # 60 pulses: the last one at 17.7 s, good for 1 s more
    assert hitter.damage_mult == 2.3 and not w._spells and outside.damage_mult == 1.0
    w.run(0.2)
    assert hitter.damage_mult == 1.0 and hitter.speed_add == 0.0
    assert [c.duration for c in w.spells_cast] == [pytest.approx(17.7)] * 2


def test_rage_lingers_a_second_and_the_stronger_boost_stays():
    w = World([TH7, Placement("builder_hut", 40, 40)], {"barbarian": 1, "barbarian_king": 1, "rage_spell": 1})
    barb = pin(spawn(w, "barbarian", 5.0, 9.0))
    king = pin(spawn(w, "barbarian_king", 4.0, 6.3))
    assert w.use_ability("barbarian_king") and king.damage_mult == 2.2       # his own rage: +120 %
    w.deploy("rage_spell", 4.0, 7.0)
    w.run(0.5)
    assert king.damage_mult == 2.2 and barb.damage_mult == 2.3               # SPELL-11: they do not add
    barb.x = 40.0                                            # out of the circle after the pulse at 0.3 s
    w.run(0.7)
    assert barb.damage_mult == 2.3                           # that pulse still holds at 1.2 s ...
    w.run(0.2)
    assert barb.damage_mult == 1.0                           # ... and is over a second after it came
    w.run(8.5)
    assert king.damage_mult == 2.2                           # 9.9 s: still his own
    king.x, king.y = 4.0, 7.0
    w.run(0.4)
    # The spell takes over when his own has run out. A hero gets half of both
    # boosts: +65 % damage, +10 on the speed shown in the game.
    assert king.damage_mult == 1.65 and king.speed_add == 1.25


def test_funnel_agent_uses_every_spell():
    env = ClashAttackEnv(th_level=7, army=FULL_ARMIES[7])
    run_episode(env, FunnelAgent(), seed=1)
    assert sorted(c.name for c in env.world.spells_cast) == ["healing_spell", "lightning_spell", "lightning_spell", "rage_spell"]


# ---------------------------------------------------------- defending king

def guard_world(army, th=7, troops=None, extra=()):
    return World([Placement("town_hall", 2, 2, th), Placement("hero_hall", 20, 20, 1, troops=troops),
                  Placement("builder_hut", 40, 40), *extra], army)


def test_king_defends_from_town_hall_7():
    assert stats.hero_defends("barbarian_king", 7) and not stats.hero_defends("barbarian_king", 6)
    assert guard_world({}, th=6).defenders == [] and guard_world({}, th=4).defenders == []
    assert guard_world({}, troops=[]).defenders == []                         # the layout says he is away
    assert World([TH7], {}).defenders == []                                   # no hero hall, no hero
    w = guard_world({"barbarian": 3, "balloon": 1})
    king = w.defenders[0]
    assert (king.stats.name, king.stats.level, king.hp, king.stats.dps) == ("barbarian_king", 10, 1805.0, 122.0)   # no equipment on defense
    assert (king.x, king.y) == (22.0, 22.0) and king.defender        # at the middle of his hall
    low = guard_world({}, troops=[["barbarian_king", 3]]).defenders[0]
    assert (low.stats.level, low.hp) == (3, 1518.0)
    with pytest.raises(ValueError, match="not a hero"):
        guard_world({}, troops=["archer"])


def test_defending_king_fights_what_comes_within_nine_tiles():
    w = guard_world({"barbarian": 3, "balloon": 1})
    king = w.defenders[0]
    balloon = pin(spawn(w, "balloon", 22.0, 24.0))
    far = pin(spawn(w, "barbarian", 22.0, 31.5))          # 9.5 from the middle of the hall
    w.run(1.0)
    assert king.foe is None and (king.x, king.y) == (22.0, 22.0)     # not air troops, not beyond 9 tiles
    near = pin(spawn(w, "barbarian", 22.0, 29.0))         # 7 tiles
    w.run(3.0)
    assert king.foe is near and king.y == pytest.approx(28.0)        # 2 tiles per second
    w.run(1.2)
    assert king.y == pytest.approx(28.2) and near.hp == 45.0         # inside his range of 1; 1.2 s to the first hit
    w.run(0.4)
    assert not near.alive                                 # 122 x 1.2 = 146.4 a hit
    w.run(3.6)
    assert (king.x, king.y) == (22.0, 22.0) and far.alive and balloon.hp == balloon.stats.hp      # back at his hall


def test_spells_on_a_defending_king():
    w = guard_world({"lightning_spell": 1, "rage_spell": 1, "healing_spell": 1, "barbarian": 1})
    king = w.defenders[0]
    pin(spawn(w, "barbarian", 40.0, 5.0))
    w.deploy("rage_spell", 22.0, 22.0)
    w.run(0.5)
    assert king.damage_mult == 1.0                        # the attacker's spells boost the attacker's troops only
    w.deploy("lightning_spell", 22.0, 22.0)
    w.run(2.0)
    assert king.hp == 1805.0 - 150.0                      # lightning hurts him (level 1: 150)
    w.deploy("healing_spell", 22.0, 22.0)
    w.run(2.0)
    assert king.hp == 1805.0 - 150.0


def test_attackers_turn_on_the_king_when_he_hits_one():
    w = guard_world({"barbarian": 6})
    king = w.defenders[0]
    barbs = [spawn(w, "barbarian", 21.0 + 0.4 * i, 26.5) for i in range(6)]
    w.run(6.0)
    assert sum(b.alive for b in barbs) < 6 and king.hp < king.stats.hp       # he kills, and they hit back (TGT-8)
    assert all(b.foe is king or not b.alive or b.target is not None for b in barbs)


# ------------------------------------------------------ layout blueprints

def _attributes(value):
    """The attributes of an object, from its dictionary or its slots."""
    if hasattr(value, "__dict__"):
        return vars(value)
    names = [n for c in type(value).__mro__ for n in getattr(c, "__slots__", ())]
    return {n: getattr(value, n) for n in names if hasattr(value, n)}


def _has_attributes(value):
    return hasattr(value, "__dict__") or isinstance(
        value, (world_module.Building, world_module.Trap, world_module.Troop, world_module.Projectile))


def _plain(value, seen):
    """A world attribute as plain data, to compare two worlds field by field."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v, seen) for v in value]
    if isinstance(value, dict):
        return {repr(k): _plain(v, seen) for k, v in value.items()}
    if _has_attributes(value) and not isinstance(value, type):
        if id(value) in seen:
            return f"<{type(value).__name__} {getattr(value, 'id', '')}>"
        seen.add(id(value))
        return {k: _plain(v, seen) for k, v in _attributes(value).items()
                if k not in ("rng", "_rnd", "mechanics", "mold", "_kit")}
    return value


def _mutable_parts(value, out, seen):
    """Every list, dict, array and object reachable from a world."""
    if isinstance(value, (str, int, float, bool, type(None), type)) or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        for v in value:
            _mutable_parts(v, out, seen)
    elif isinstance(value, dict):
        for v in value.values():
            _mutable_parts(v, out, seen)
    elif hasattr(value, "__dict__") and not dataclasses.is_dataclass(value) or isinstance(value, (world_module.Building, world_module.Trap)):
        for v in _attributes(value).values():
            _mutable_parts(v, out, seen)
    if isinstance(value, (list, dict, np.ndarray, World, world_module.Building, world_module.Trap)):
        out[id(value)] = value


@pytest.mark.parametrize("name", ["th3_turtle", "th5_compartment", "th6_corner", "th7_funnel"])
def test_world_from_a_blueprint_is_the_same_world(name, monkeypatch):
    th = int(name[2])
    layout = load_layout(Path(__file__).resolve().parent.parent / "bases" / f"{name}.json")
    layout[next(i for i, p in enumerate(layout) if p.name == "clan_castle")].troops = ["archer", ["barbarian", 2]]
    army = FULL_ARMIES[th]
    monkeypatch.setattr(world_module, "BLUEPRINTS", 0)
    slow = World(layout, army, seed=5)
    monkeypatch.setattr(world_module, "BLUEPRINTS", 4)
    world_module._BLUEPRINT_CACHE.clear()
    first, second = World(layout, army, seed=1), World(layout, army, seed=2)     # seen, kept
    assert isinstance(next(iter(world_module._BLUEPRINT_CACHE.values())), world_module._Blueprint)
    fast = World(layout, army, seed=5)
    other = World(layout, army, seed=5)
    assert _plain(fast, set()) == _plain(slow, set())
    # Two worlds from one blueprint share nothing that a battle writes to: only
    # the cell lists and the two grids that are never written after the setup.
    a, b = {}, {}
    _mutable_parts(fast, a, set())
    _mutable_parts(other, b, set())
    shared = [a[k] for k in a.keys() & b.keys()]
    allowed = {id(fast._occ), id(fast._cell_occ)} | {id(x.cells) for x in fast.buildings}
    assert all(id(v) in allowed for v in shared), [type(v) for v in shared if id(v) not in allowed][:5]
    # A battle on one of them leaves the next world on the layout untouched.
    played = [scripted_attack(layout, army, th, "line", 3) for _ in range(2)]
    monkeypatch.setattr(world_module, "BLUEPRINTS", 0)
    assert world_digest(played[0]) == world_digest(played[1]) == world_digest(scripted_attack(layout, army, th, "line", 3))


def test_blueprints_follow_the_layout_not_the_list():
    world_module._BLUEPRINT_CACHE.clear()
    layout = [Placement("town_hall", 20, 20, 3), Placement("cannon", 26, 20, 1), Placement("wall", 30, 30)]
    for _ in range(3):
        assert World(layout, {}).buildings[1].stats.level == 1
    layout[1] = Placement("cannon", 26, 20, 4)                  # same list, changed in place
    layout[2].x = 31
    w = World(layout, {})
    assert w.buildings[1].stats.level == 4 and w.buildings[2].x == 31 and w.occupant[30, 30] == -1
    assert len(world_module._BLUEPRINT_CACHE) == 2
    # The cache is bounded.
    for k in range(world_module.BLUEPRINTS + 5):
        World([Placement("town_hall", 10 + k, 10, 1)], {})
    assert len(world_module._BLUEPRINT_CACHE) == world_module.BLUEPRINTS


# ------------------------------------------------- speed work changes nothing
#
# The simulator's hot paths get reworked for speed from time to time. These
# attacks were recorded before the first such change and must keep coming out
# the same to the last bit: (buildings destroyed, stars, time, troops lost,
# troops deployed, sum of building hit points, sum of troop hit points,
# sum of troop x + 2y). After a change that is meant to alter behavior, check
# the new results make sense and record them again:
#
#     uv run python tests/test_sim.py --record
#
# Recorded again since: the six full-army attacks at town halls 4 and 5 when the
# Barbarian King joined those armies (the other six did not change).
# th3_compartment/line/0 when a destroyed wall piece stopped costing wall breakers
# anything to walk through (the other eleven did not change).
# The eight at town halls 4 and 5 when the hero hall became 3x3 (2026-12-18):
# the fixtures were drawn again and the hall's footprint changed.
# The ten at town halls 3 to 5 when the fixtures got a trap style each
# (2026-12-18): their traps moved.
# The four at town hall 13 when the units that come out of others got their
# missing level rows (2026-12-19): a level 3 yeti's yetimites were level 2.
# The seven that change when the hero hall went back to 4x4 (2026-12-21): the
# hall's footprint, and the th13 bases moved what stood in its way.

BASES = Path(__file__).resolve().parent.parent / "bases"

RECORDED_ATTACKS = {
    # base / drop pattern / seed (even seed: full army, odd seed: challenge army)
    "th1_spread/line/0": (10, 3, 47.2, 5, 20, 0.0, 675.0, 1008.5543583285998),
    "th2_funnel/point/1": (11, 2, 102.6, 13, 13, 5796.0, 0.0, 763.3432388139432),
    "th3_compartment/line/0": (23, 3, 61.7, 11, 49, 16000.0, 1751.6, 3971.436570782823),
    "th3_turtle/random/3": (9, 0, 169.8, 19, 19, 25242.0, 0.0, 1130.5070331376314),
    "th4_corner/point/2": (29, 3, 125.9, 24, 45, 50640.0, 3181.5, 2119.440320613115),
    "th4_funnel/line/2": (29, 3, 79.5, 13, 53, 56144.0, 2479.8, 3884.822048036006),
    "th5_compartment/line/0": (37, 3, 74.8, 45, 65, 94280.0, 1870.8, 4159.7263601281165),
    "th5_turtle/random/2": (24, 1, 64.7, 73, 73, 114901.7, 0.0, 4833.691793846852),
    "th5_spread/point/0": (37, 3, 149.2, 46, 65, 105132.0, 2862.800000000001, 4172.129337646634),
    "th5_farming/line/2": (37, 3, 77.1, 31, 65, 99817.0, 2281.9000000000005, 4033.485348528641),
    "th5_funnel/random/1": (12, 0, 105.1, 31, 31, 137220.0, 0.0, 1991.1388173529942),
    "th5_corner/line/3": (8, 0, 52.5, 31, 31, 133816.0, 0.0, 3214.453972559459),
    # Town hall 13 (added with it; the ones above did not change).
    "th13_turtle/line/0": (62, 1, 105.1, 150, 150, 2476850.4, 0.0, 9072.605773088113),
    "th13_spread/point/1": (16, 1, 49.3, 71, 71, 2809033.0, 0.0, 3632.94960580015),
    "th13_funnel/random/2": (61, 1, 76.1, 133, 133, 2530505.08, 0.0, 6030.481654144997),
    "th13_compartment/line/3": (24, 0, 36.5, 74, 74, 2717259.9, 0.0, 7061.07124077246),
}


def recorded_attack(key):
    from clashrl.basegen import load_layout
    from clashrl.baselines import scripted_attack, world_digest
    base, pattern, seed = key.split("/")
    th, seed = int(base[2:base.index("_")]), int(seed)
    army = FULL_ARMIES[th] if seed % 2 == 0 else CHALLENGE_ARMIES[th]
    return world_digest(scripted_attack(load_layout(BASES / f"{base}.json"), army, th, pattern, seed))


@pytest.mark.parametrize("key", list(RECORDED_ATTACKS))
def test_recorded_attacks_come_out_the_same(key):
    assert recorded_attack(key) == RECORDED_ATTACKS[key]


def test_scripted_attacks_are_deterministic_and_differ_by_pattern():
    from clashrl.basegen import load_layout
    from clashrl.baselines import SCRIPT_PATTERNS, scripted_attack, scripted_deploys, world_digest
    layout = load_layout(BASES / "th3_turtle.json")
    army = FULL_ARMIES[3]
    digests = [world_digest(scripted_attack(layout, army, 3, p, 1)) for p in SCRIPT_PATTERNS]
    assert digests == [world_digest(scripted_attack(layout, army, 3, p, 1)) for p in SCRIPT_PATTERNS]
    assert len(set(digests)) == len(SCRIPT_PATTERNS)
    w = World(layout, dict(army))
    for pattern in SCRIPT_PATTERNS:
        drops = scripted_deploys(w, army, pattern, seed=2)
        assert Counter(name for _, name, _, _ in drops) == Counter(army)
        assert all(w.can_deploy(name, x, y) for _, name, x, y in drops)
    with pytest.raises(ValueError):
        scripted_deploys(w, army, "sideways")


def test_waiting_troops_are_skipped_but_their_timers_read_the_same():
    # A troop that only waits for its next hit is not updated at all. Its
    # cooldown and wind-up still read as if they were counted down each tick.
    w = World([Placement("builder_hut", 20, 20, 1), Placement("builder_hut", 30, 30)], {"giant": 1})
    giant = spawn(w, "giant", 19.6, 21.0)       # range 1.0: 0.9 from the hut's core
    w.buildings[0].hp = 1e9
    updates = []
    update = w._update_troop
    w._update_troop = lambda t, tick: (updates.append(tick), update(t, tick))[1]
    seen = []
    for _ in range(60):
        w.step()
        seen.append((round(giant.windup, 6), round(giant.cooldown, 6)))
    # Tick 0: search and arrive. First hit after the 1.5 s wind-up cap, then one per 2 s.
    assert updates == [0, 15, 35, 55]
    assert seen[0] == (1.5, 0.0) and seen[1] == (1.4, 0.0) and seen[14] == (0.1, 0.0)
    assert seen[15] == (0.0, 2.0) and seen[16] == (0.0, 1.9) and seen[34] == (0.0, 0.1)
    assert seen[35] == (0.0, 2.0)
    assert w.buildings[0].hp == 1e9 - 3 * giant.stats.damage_per_hit


def test_sleeping_troop_wakes_when_its_target_falls():
    w = World([Placement("builder_hut", 20, 20), Placement("builder_hut", 26, 20)], {"giant": 1})
    giant = spawn(w, "giant", 19.6, 21.0)
    w.run(0.5)
    assert giant.wake > w._tick + 5                # asleep until its first hit
    w._damage_building(w.buildings[0], 1e9)        # someone else finishes the hut
    assert giant.wake <= w._tick
    w.run(2.0)
    assert giant.target is w.buildings[1] and giant.x > 19.6


def test_observation_kept_up_to_date_equals_one_drawn_from_scratch():
    for ring in (False, True):
        env = ClashAttackEnv(th_level=5, army=FULL_ARMIES[5], deploy_ring=ring)
        agent = RandomAgent(seed=3)
        env.reset(seed=3)
        done, steps = False, 0
        while not done:
            obs, _, done, _, _ = env.step(agent.act(env))
            if steps % 7 == 0 or done:
                env._base = env._zone_key = env._threat = None      # forget everything cached
                fresh = env._obs()
                assert np.array_equal(obs["grid"], fresh["grid"]) and np.array_equal(obs["vec"], fresh["vec"])
                assert obs["grid"].dtype == np.float32 and obs["grid"].max() <= 1.0
            steps += 1
        assert env.world.destroyed_scored > 0


def test_many_troops_on_one_tile_saturate_their_layer():
    env = ClashAttackEnv(th_level=1, army={"barbarian": 8}, fixed_layout=[Placement("town_hall", 30, 30)])
    env.reset(seed=0)
    env.world.step = lambda: None
    layer = GRID_CHANNELS.index("barbarian")
    values = []
    for _ in range(8):
        env.world.deploy("barbarian", 5.5, 5.5)
        values.append(float(env._obs()["grid"][layer, 5, 5]))
    assert values[:4] == pytest.approx([0.2, 0.4, 0.6, 0.8]) and values[4:] == [1.0] * 4



# ------------------------------------------------------------ town hall 8

def th8_world(extra, army, levels=None):
    """A town hall 8 base with the town hall and a builder hut out of the way."""
    return World([Placement("town_hall", 2, 2, 8), Placement("builder_hut", 40, 40), *extra], army, levels or {})


def test_town_hall_8_data():
    assert 8 in stats.th_levels()
    counts, traps = stats.building_counts(8), stats.trap_counts(8)
    assert [counts[n] for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "hidden_tesla",
                                "bomb_tower", "wall", "dark_spell_factory", "blacksmith", "squad_barracks")] == \
        [5, 5, 4, 3, 3, 3, 1, 225, 1, 1, 1]
    assert traps == {"bomb": 6, "spring_trap": 6, "air_bomb": 4, "giant_bomb": 3, "seeking_air_mine": 2,
                     "skeleton_trap": 2}
    lv = stats.building_level_at_th
    assert [lv(n, 8) for n in ("town_hall", "cannon", "hidden_tesla", "bomb_tower", "skeleton_trap", "wall",
                                "hero_hall", "dark_spell_factory", "spring_trap")] == [8, 10, 6, 2, 2, 8, 2, 2, 3]
    assert stats.camp_capacity(8) == 200 and stats.spell_capacity(8) == 7 and stats.spell_capacity(7) == 6
    tl = stats.troop_level_at_th
    assert [tl(n, 8) for n in ("pekka", "valkyrie", "golem", "archer_queen", "barbarian_king", "poison_spell",
                                "earthquake_spell", "lightning_spell", "golemite", "trap_skeleton")] == \
        [3, 2, 2, 10, 20, 2, 2, 5, 0, 0]
    assert [tl(n, 7) for n in ("pekka", "golem", "archer_queen", "poison_spell")] == [0, 0, 0, 0]
    assert "golemite" not in DEPLOY_TYPES and "trap_skeleton" not in DEPLOY_TYPES
    assert "archer_queen" in HERO_TYPES
    for army in (FULL_ARMIES[8], CHALLENGE_ARMIES[8]):
        assert stats.army_problems(army, 8) == []
    assert stats.army_housing(FULL_ARMIES[8]) == (200, 7)
    # Equipment: level 9 with the blacksmith of town hall 8, level 1 before.
    assert stats.equipment_level_at_th("archer_puppet", 8) == 9 and stats.equipment_level_at_th("rage_vial", 7) == 1
    queen = stats.hero("archer_queen", 10, 8, (9, 9))
    assert (queen.hp, queen.dps, queen.range, queen.hits_air) == (699.0 + 340.0, 169.0 + 99.0, 5.0, True)
    ab = stats.hero_ability("archer_queen", 10, 8, (9, 9))
    assert (ab.recovery, ab.summons, ab.summoned, ab.summon_cloak, ab.cloak_duration, ab.cloak_bonus) == \
        (145.0 + 308.0, "archer", 20, 5.0, 6.0, 1120.0)
    king = stats.hero("barbarian_king", 20, 8, (9, 9))
    assert (king.hp, king.dps) == (2309.0 + 1045.0, 148.0 + 60.0)
    assert stats.hero_ability("barbarian_king", 20, 8, (9, 9)).summoned == 30
    assert stats.hero("archer_queen", 1, 8).hp == 580.0 + 80.0         # level 1 pieces
    pekka, valk, golem, mite = (stats.troop(n, 2) for n in ("pekka", "valkyrie", "golem", "golemite"))
    assert (pekka.housing, pekka.hp, pekka.damage_per_hit) == (25, 3500.0, 522.0)
    assert (valk.housing, valk.damage_per_hit, valk.splash_radius, valk.splash_around) == (8, 106.0 * 1.8, 1.0, True)
    assert (golem.housing, golem.hp, golem.death_damage, golem.death_radius, golem.splits, golem.splits_into) == \
        (30, 5400.0, 400.0, 1.5, 2, "golemite")
    assert (mite.hp, mite.dps, mite.targets) == (1080.0, 8.0, "defenses")
    bt = stats.building("bomb_tower", 2)
    assert (bt.hp, bt.damage_per_hit, bt.range, bt.hits_air, bt.death_damage, bt.death_radius, bt.death_delay) == \
        (700.0, 28.0 * 1.1, 6.0, False, 180.0, 2.75, 1.0)
    quake, poison = stats.spell("earthquake_spell", 2), stats.spell("poison_spell", 1)
    assert (quake.percent, quake.radius, quake.pulses, quake.damage_mult) == (17.0, 3.8, 5, 1.0)
    assert (poison.max_dps, poison.slow_speed, poison.slow_attack, poison.linger) == (90.0, 0.26, 0.35, 6.0)


def test_bomb_tower_hits_ground_only_and_blows_up_when_destroyed():
    w = th8_world([Placement("bomb_tower", 20, 20, 2)], {"giant": 1, "minion": 1}, {"giant": 5, "minion": 4})
    minion = pin(spawn(w, "minion", 21.5, 25.0))
    w.run(3.0)
    assert minion.hp == minion.stats.hp                       # never shoots air units
    giant = pin(spawn(w, "giant", 21.5, 26.0))
    hits = []
    for _ in range(40):
        before = giant.hp
        w.step()
        if giant.hp != before:
            hits.append((round(w.time, 1), round(before - giant.hp, 6)))
    assert hits[:3] == [(4.7, 30.8), (5.8, 30.8), (6.9, 30.8)]   # 28 x 1.1 a bomb, one every 1.1 s

    w = th8_world([Placement("bomb_tower", 20, 20, 2)], {"giant": 2, "minion": 1}, {"giant": 5, "minion": 4})
    near = pin(spawn(w, "giant", 21.5, 24.0))              # 2.5 from its center
    far = pin(spawn(w, "giant", 21.5, 24.3))               # 2.8
    air = pin(spawn(w, "minion", 21.5, 22.0))
    tower = next(b for b in w.buildings if b.stats.name == "bomb_tower")
    w._damage_building(tower, tower.hp)
    w.run(1.0)
    assert near.hp == 900.0
    w.step()                                               # one second after it fell
    assert (near.hp, far.hp, air.hp) == (900.0 - 180.0, 900.0, air.stats.hp)


def test_skeleton_trap_lets_out_skeletons_of_its_mode():
    w = th8_world([Placement("skeleton_trap", 20, 20, 2), Placement("skeleton_trap", 30, 30, 2, mode="air")],
                  {"barbarian": 1, "minion": 1}, {"barbarian": 5, "minion": 4})
    ground, air = w.traps
    assert ground.sets_off(False) and not ground.sets_off(True) and air.sets_off(True) and not air.sets_off(False)
    barb = pin(spawn(w, "barbarian", 20.5, 24.0))          # 3.5 tiles away: inside its 5
    w._trip_traps(barb)
    minion = pin(spawn(w, "minion", 34.0, 30.5))
    w._trip_traps(minion)
    assert ground.state == air.state == "triggered"
    out = []
    for _ in range(27):
        w.step()
        out.append(len(w.defenders))
    # 2.14 s to the first one, then one every 0.15 s, three each at level 2.
    assert out[20:26] == [0, 0, 2, 4, 4, 6]
    walkers = [d for d in w.defenders if not d.stats.flying]
    floaters = [d for d in w.defenders if d.stats.flying]
    assert len(walkers) == len(floaters) == 3
    assert all(d.stats.hits_air and not d.stats.hits_ground and d.stats.speed == pytest.approx(2.2) for d in floaters)
    assert all(not d.stats.hits_air and d.stats.speed == 3.0 for d in walkers)
    assert all(d.foe is barb for d in walkers) and all(d.foe is minion for d in floaters)
    with pytest.raises(ValueError, match="mode"):
        th8_world([Placement("bomb", 20, 20, 1, mode="air")], {})
    with pytest.raises(ValueError, match="mode"):
        th8_world([Placement("skeleton_trap", 20, 20, 1, mode="sky")], {})


def test_valkyrie_hits_everything_around_her():
    w = th8_world([Placement("builder_hut", 10, 10), Placement("builder_hut", 12, 10)], {"valkyrie": 1},
                  {"valkyrie": 2})
    pin(spawn(w, "valkyrie", 11.9, 11.0))                  # in range of the first, a tenth of a tile from the second
    first, second = w.buildings[2], w.buildings[3]
    while first.hp == first.stats.hp:
        w.step()
    assert first.stats.hp - first.hp == second.stats.hp - second.hp == pytest.approx(106.0 * 1.8)


def test_golem_blows_up_and_splits_into_golemites():
    w = th8_world([Placement("cannon", 20, 20, 10)], {"golem": 1}, {"golem": 2})
    golem = pin(spawn(w, "golem", 19.5, 21.0))
    w._damage_troop(golem, golem.hp)
    assert w.buildings[2].hp == 960.0 - 400.0               # its blast
    assert not w.done                                      # the golemites are on their way
    w.step()
    mites = [t for t in w.troops if t.stats.name == "golemite"]
    assert [(t.stats.level, t.hp, t.stats.dps) for t in mites] == [(2, 1080.0, 8.0)] * 2
    assert sorted((t.x, t.y) for t in mites) == [(19.0, 21.0), (20.0, 21.0)]


def test_pekka_is_too_heavy_for_a_spring_trap():
    w = th8_world([Placement("spring_trap", 20, 20, 3)], {"pekka": 1}, {"pekka": 3})
    pekka = pin(spawn(w, "pekka", 20.5, 20.5))
    w._trip_traps(pekka)
    w.run(1.0)
    assert (pekka.alive, pekka.hp, w.traps[0].state) == (True, 4000.0 - 300.0, "spent")


def test_archer_queen_ability_hides_her_and_her_archers():
    w = th8_world([Placement("cannon", 20, 20, 10)], {"archer_queen": 1}, {"archer_queen": 1})
    queen = pin(spawn(w, "archer_queen", 26.0, 21.5))
    cannon = w.buildings[2]
    w.run(2.0)
    assert (queen.stats.hp, cannon.target, cannon.hp) == (580.0 + 80.0, queen, 960.0 - 2 * 123.0)
    assert w.use_ability("archer_queen")
    assert cannon.target is None and len(w.troops) == 6          # 5 archers come with her ability
    assert [t.cloak for t in w.troops] == [20 + 42] + [20 + 35] * 5   # 4.2 s for her, 3.5 s for the archers
    before = cannon.hp
    while cannon.hp == before:
        w.step()
    assert before - cannon.hp == 123.0 + 340.0                   # her stronger shot while invisible

    w = th8_world([Placement("cannon", 20, 20, 10)], {"archer_queen": 1}, {"archer_queen": 1})
    queen = pin(spawn(w, "archer_queen", 28.5, 21.5))              # in the cannon's range, out of hers
    cannon = w.buildings[2]
    w.run(2.0)
    w.use_ability("archer_queen")
    seen = []
    for _ in range(40):
        w.step()
        name = cannon.target.stats.name if cannon.target else None
        if not seen or seen[-1][1] != name:
            seen.append((round(w.time, 1), name))
    assert seen == [(2.1, None), (5.6, "archer")]                  # nobody to shoot until the archers show


def test_heroes_defend_town_hall_8_without_equipment():
    # One hero slot at town hall 8 (hero hall level 2): one hero defends, the
    # king unless the layout names another.
    assert [stats.hero_slots(th) for th in (3, 4, 7, 8)] == [0, 1, 1, 1]
    assert stats.default_guards(8) == ["barbarian_king"] and stats.default_guards(6) == []
    w = guard_world({}, th=8)
    assert [(d.stats.name, d.stats.level, d.hp, d.stats.dps, d.stats.hits_air) for d in w.defenders] == \
        [("barbarian_king", 20, 2309.0, 148.0, False)]
    w = guard_world({}, th=8, troops=["archer_queen"])
    assert [(d.stats.name, d.stats.level, d.hp, d.stats.dps, d.stats.hits_air) for d in w.defenders] == \
        [("archer_queen", 10, 699.0, 169.0, True)]
    with pytest.raises(ValueError, match="slot"):
        guard_world({}, th=8, troops=["archer_queen", "barbarian_king"])
    # The attacker brings one hero too.
    assert stats.army_problems({"barbarian_king": 1, "archer_queen": 1}, 8) == \
        ["2 heroes, the hero hall has 1 slot(s)"]
    assert stats.army_problems({"archer_queen": 1}, 8) == []


def test_poison_ramps_up_on_defending_units_and_slows_them():
    w = guard_world({"barbarian": 1, "poison_spell": 1}, th=8)
    pin(spawn(w, "barbarian", 40.0, 5.0))
    king = w.defenders[0]
    w.deploy("poison_spell", 22.0, 22.0)
    w.run(1.2)
    # Pulses every 0.4 s: 4.5, then 9, then 13.5 damage per second (a hero
    # takes half of 90 x time in it / 4 s), 4 ticks each.
    assert king.hp == pytest.approx(2309.0 - 0.4 * (4.5 + 9.0 + 13.5))
    assert (king.speed, king.slow_attack) == (pytest.approx(2.0 * 0.74), 0.35)
    w.run(4.0)
    assert king.poison_dps == 45.0                         # the most it does to a hero
    assert all(b.hp == b.stats.hp for b in w.buildings)    # never touches buildings


def test_earthquake_takes_a_share_of_the_most_hit_points():
    w = th8_world([Placement("cannon", 20, 20, 10), Placement("wall", 23, 21, 8), Placement("gold_storage", 20, 24, 11)],
                  {"earthquake_spell": 4, "barbarian": 1}, {"earthquake_spell": 1})
    pin(spawn(w, "barbarian", 42.0, 2.0))
    cannon, wall, storage = w.buildings[2:5]
    took = []
    for _ in range(4):
        c0, w0 = cannon.hp, wall.hp
        w.deploy("earthquake_spell", 22.0, 22.5)
        w.run(2.0)
        took.append((c0 - cannon.hp, w0 - wall.hp))
    # 14.5% of 960, then a third, a fifth, a seventh of it; a wall piece (3000)
    # 1/n of 14.5% plus 5 (n - 1)^2 percent, so the fourth always breaks it.
    assert [c for c, _ in took] == pytest.approx([139.2, 46.4, 27.84, 139.2 / 7])
    assert [x for _, x in took[:3]] == pytest.approx([435.0, 367.5, 745.0])
    assert not wall.alive and storage.hp == storage.stats.hp


def test_env_and_generator_at_town_hall_8():
    layout = generate_base(8, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["bomb_tower"] == 1 and names["skeleton_trap"] == 2 and names["dark_spell_factory"] == 1
    assert sorted(p.mode for p in layout if p.name == "skeleton_trap") == ["air", "ground"]
    env = ClashAttackEnv(th_level=8, army=FULL_ARMIES[8])
    check_env(env, skip_render_check=True)
    assert env.troop_levels["archer_queen"] == 10 and env.troop_levels["archer_puppet"] == 9
    assert env.troop_levels["poison_spell"] == 2
    for name in ("bomb_tower_hp", "pekka", "valkyrie", "golem", "archer_queen"):
        assert name in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    # Golemites are drawn on the golem's layer (they used to have none).
    env.reset(seed=0)
    golem = spawn(env.world, "golem", 0.5, 0.5)
    env.world._damage_troop(golem, golem.hp)
    env.world.step()
    grid = env._obs()["grid"]
    layer = grid[GRID_CHANNELS.index("golem")]
    assert (layer[0, 0], layer[1, 0], layer.sum()) == pytest.approx((0.2, 0.2, 0.4))   # one golemite on each
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th8_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[8], 8, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[8], 8, "line", 0)
    assert world_digest(w1) == world_digest(w2)

# ------------------------------------------------------------ town hall 9

def th9_world(extra, army, levels=None):
    """A town hall 9 base with the town hall and a builder hut out of the way."""
    return World([Placement("town_hall", 2, 2, 9), Placement("builder_hut", 40, 40), *extra], army, levels or {})


def test_town_hall_9_data():
    assert 9 in stats.th_levels()
    counts, traps = stats.building_counts(9), stats.trap_counts(9)
    assert [counts[n] for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "air_sweeper",
                                "hidden_tesla", "bomb_tower", "x_bow", "helper_hut", "wall")] == \
        [5, 6, 4, 4, 4, 2, 4, 1, 2, 1, 250]
    assert traps == {"bomb": 6, "spring_trap": 6, "air_bomb": 4, "giant_bomb": 4, "seeking_air_mine": 4,
                     "skeleton_trap": 2}
    lv = stats.building_level_at_th
    assert [lv(n, 9) for n in ("town_hall", "cannon", "x_bow", "hero_hall", "wall", "dark_spell_factory",
                                "spell_factory", "army_camp", "clan_castle")] == [9, 11, 3, 3, 10, 4, 4, 7, 5]
    assert (stats.camp_capacity(9), stats.spell_capacity(9)) == (220, 9)
    tl = stats.troop_level_at_th
    assert [tl(n, 9) for n in ("baby_dragon", "witch", "lava_hound", "minion_prince", "archer_queen", "barbarian_king",
                                "jump_spell", "freeze_spell", "haste_spell", "skeleton_spell")] == \
        [2, 2, 2, 10, 30, 30, 2, 2, 2, 1]
    assert [tl(n, 8) for n in ("baby_dragon", "witch", "lava_hound", "minion_prince", "jump_spell", "haste_spell")] == \
        [0] * 6
    for name in ("skeleton", "lava_pup", "henchman", "spell_skeleton"):
        assert name not in DEPLOY_TYPES and tl(name, 9) == 0
    assert "minion_prince" in HERO_TYPES
    for army in (FULL_ARMIES[9], CHALLENGE_ARMIES[9]):
        assert stats.army_problems(army, 9) == []
    assert stats.army_housing(FULL_ARMIES[9]) == (220, 9)
    # X-Bow: two modes, ground by default (DEF-15).
    xb, xa = stats.building("x_bow", 3), stats.building("x_bow", 3, "ground_and_air")
    assert (xb.mode, xb.range, xb.hits_air, xb.attack_speed, xb.dps, xb.hp) == ("ground", 14.0, False, 0.128, 80.0, 2300.0)
    assert (xa.mode, xa.range, xa.hits_air, xa.damage_per_hit) == ("ground_and_air", 11.5, True, pytest.approx(10.24))
    with pytest.raises(ValueError):
        stats.building("x_bow", 3, "air")
    with pytest.raises(ValueError):
        stats.building("cannon", 1, "ground")
    bd, witch, hound, pup = (stats.troop(n, 2) for n in ("baby_dragon", "witch", "lava_hound", "lava_pup"))
    assert (bd.housing, bd.hp, bd.damage_per_hit, bd.flying, bd.tantrum_radius, bd.tantrum_hit) == \
        (10, 1300.0, 85.0, True, 4.5, 170.0)
    assert (witch.housing, witch.hp, witch.summons, witch.summon, witch.summon_max, witch.summon_interval) == \
        (12, 320.0, "skeleton", 4, 8, 7.0)
    assert (hound.housing, hound.hp, hound.targets, hound.hits_air, hound.splits, hound.splits_defense,
            hound.splits_into, hound.death_damage, hound.death_radius) == \
        (30, 6500.0, "air_defense", False, 10, 9, "lava_pup", 150.0, 3.5)
    assert (pup.hp, pup.dps, pup.flying) == (50.0, 35.0, True)
    assert not stats.troop("skeleton", 2).triggers_traps and stats.troop("spell_skeleton", 1).hp == 30.0 + 30.0
    jump, freeze, haste, skel = (stats.spell(n, lvl) for n, lvl in
                                 (("jump_spell", 2), ("freeze_spell", 2), ("haste_spell", 2), ("skeleton_spell", 1)))
    assert (jump.housing, jump.radius, jump.jump_time) == (2, 3.5, 40.0)
    assert (freeze.housing, freeze.radius, freeze.freeze) == (1, 3.5, 3.0)
    assert (haste.housing, haste.radius, haste.duration, haste.speed_add, haste.pulses, haste.hero_factor) == \
        (1, 4.0, 15.0, 34 * 0.125, 51, 0.5)
    assert (skel.housing, skel.summons, skel.count, skel.spawn_time) == (1, "spell_skeleton", 12, 12.0)
    # Minion prince with level 1 pieces; at town hall 9 they go to level 9.
    assert stats.equipment_level_at_th("dark_orb", 9) == 9 and stats.equipment_level_at_th("henchmen_puppet", 9) == 9
    mp = stats.hero("minion_prince", 1, 9)
    assert (mp.hp, mp.dps, mp.range, mp.flying, mp.hits_air) == (1288.0, 216.0, 3.5, True, True)
    ab = stats.hero_ability("minion_prince", 1, 9)
    assert (ab.summons, ab.summoned, ab.summon_level, ab.cloak_duration, ab.orb_damage, ab.orb_radius, ab.orb_slow,
            ab.orb_slow_time) == ("henchman", 2, 1, 1.0, 45.0, 5.0, 0.2, 8.0)


def test_x_bow_ground_mode_fires_fast_and_far_on_ground_only():
    w = th9_world([Placement("x_bow", 20, 20, 3)], {"giant": 1, "minion": 1}, {"giant": 6, "minion": 5})
    giant = pin(spawn(w, "giant", 21.5, 21.5 + 13.9))
    minion = pin(spawn(w, "minion", 21.5, 21.5 + 5.0))
    shots = 0
    for _ in range(100):
        n = w._shots_fired
        w.step()
        shots += w._shots_fired != n
    # A 0.128 s period on 0.1 s ticks: 76 shots in 10 s (after the windup),
    # not one every 0.2 s.
    assert shots == 76
    assert 1100.0 - giant.hp == pytest.approx(72 * 10.24)     # four still in the air
    assert minion.hp == minion.stats.hp


def test_x_bow_ground_and_air_mode_is_shorter():
    w = th9_world([Placement("x_bow", 20, 20, 3, mode="ground_and_air")], {"giant": 1, "minion": 1},
                  {"giant": 6, "minion": 5})
    giant = pin(spawn(w, "giant", 21.5, 21.5 + 11.6))
    minion = pin(spawn(w, "minion", 21.5, 21.5 + 11.4))
    w.run(3.0)
    assert not minion.alive and giant.hp == giant.stats.hp


def test_baby_dragon_throws_a_tantrum_alone():
    # In a tantrum a hit every 2/3 s (6.67 ticks): the fraction of a tick
    # carries over, so the hits land on 1.1, 1.8, 2.5, 3.1, 3.8.
    for friend, expect in ((False, [(1.1, 170.0), (1.8, 170.0), (2.5, 170.0), (3.1, 170.0), (3.8, 170.0)]),
                           (True, [(1.1, 85.0), (2.1, 85.0), (3.1, 85.0)])):
        w = th9_world([Placement("cannon", 20, 20, 11)], {"baby_dragon": 1, "minion": 1},
                      {"baby_dragon": 2, "minion": 1})
        pin(spawn(w, "baby_dragon", 21.5, 24.0))
        if friend:
            pin(spawn(w, "minion", 21.5, 27.5))          # another flyer within 4.5 tiles
        cannon, hits = w.buildings[2], []
        for _ in range(40):
            h0 = cannon.hp
            w.step()
            if cannon.hp != h0:
                hits.append((round(w.time, 1), round(h0 - cannon.hp, 3)))
        assert hits == expect


def test_witch_raises_skeletons_in_waves_up_to_her_cap():
    w = th9_world([Placement("cannon", 20, 20, 1)], {"witch": 1}, {"witch": 2})
    spawn(w, "witch", 10.5, 21.5)
    counts = []
    for _ in range(160):
        w.step()
        counts.append(sum(1 for t in w.troops if t.stats.name == "skeleton"))
    changes = [(round((i + 1) * TICK, 1), c) for i, c in enumerate(counts) if i == 0 or c != counts[i - 1]]
    # Four at once, four more after 7 s, then only as many as keep 8 alive.
    assert changes == [(0.1, 4), (7.1, 8), (14.1, 9)]
    assert sum(1 for t in w.live_troops() if t.stats.name == "skeleton") == 8


def test_lava_hound_goes_for_air_defenses_and_bursts_into_pups():
    w = th9_world([Placement("air_defense", 30, 30, 7), Placement("cannon", 10, 10, 11)], {"lava_hound": 1},
                  {"lava_hound": 2})
    hound = spawn(w, "lava_hound", 12.5, 15.0)
    w.step()
    assert hound.target.stats.name == "air_defense"
    w = th9_world([Placement("cannon", 20, 20, 11), Placement("gold_mine", 24, 20, 1)], {"lava_hound": 1},
                  {"lava_hound": 2})
    hound = pin(spawn(w, "lava_hound", 21.5, 23.0))
    w._damage_troop(hound, hound.hp)
    cannon, mine = w.buildings[2], w.buildings[3]
    assert (cannon.stats.hp - cannon.hp, mine.stats.hp - mine.hp) == (150.0, 75.0)
    w.step()
    pups = [t for t in w.troops if t.stats.name == "lava_pup"]
    assert len(pups) == 10 and all(p.hp == 50.0 for p in pups)


def test_jump_spell_lets_troops_over_walls():
    for jump, cannon_hp in ((False, 300.0), (True, 248.0)):
        walls = [Placement("wall", 18, y, 8) for y in range(10, 34)]
        w = th9_world([Placement("cannon", 10, 20, 1), *walls], {"barbarian": 1, "jump_spell": 1},
                      {"barbarian": 6, "jump_spell": 1})
        barb = spawn(w, "barbarian", 25.5, 21.5)
        if jump:
            w.deploy("jump_spell", 18.5, 21.5)
        w.run(8.0)
        assert w.buildings[2].hp == cannon_hp
        assert (barb.x < 18) == jump                     # over the wall, or still walking round it
        assert all(x.hp == x.stats.hp for x in w.buildings if x.is_wall)
        w.run(20.0)
        assert not any(x.jumped for x in w.buildings if x.is_wall)


def test_freeze_spell_stops_a_defense():
    w = th9_world([Placement("cannon", 20, 20, 11)], {"giant": 1, "freeze_spell": 1}, {"giant": 6, "freeze_spell": 2})
    pin(spawn(w, "giant", 21.5, 26.0))
    fired = []
    for i in range(60):
        if i == 15:
            w.deploy("freeze_spell", 21.5, 21.5)          # frozen from 1.5 s for 3 s
        n = w._shots_fired
        w.step()
        if w._shots_fired != n:
            fired.append(round(w.time, 1))
    assert fired == [0.9, 4.6, 5.4]


def test_haste_spell_adds_speed_and_less_for_giants_and_heroes():
    w = th9_world([Placement("cannon", 20, 20, 11)],
                  {"barbarian": 1, "giant": 1, "barbarian_king": 1, "haste_spell": 1},
                  {"barbarian": 6, "giant": 6, "barbarian_king": 30, "haste_spell": 1})
    barb, giant, king = spawn(w, "barbarian", 5.5, 5.5), spawn(w, "giant", 6.5, 5.5), spawn(w, "barbarian_king", 5.5, 6.5)
    w.deploy("haste_spell", 6.0, 6.0)
    add = 28 * 0.125
    assert (barb.speed, giant.speed, king.speed) == pytest.approx((2.2 + add, 1.5 + add / 2, 2.0 + add / 2))
    w.run(12.0)                                           # 10 s and the 1 s linger are over
    assert (barb.speed, giant.speed, king.speed) == pytest.approx((2.2, 1.5, 2.0))


def test_skeleton_spell_raises_one_skeleton_a_second():
    w = th9_world([Placement("cannon", 20, 20, 1)], {"skeleton_spell": 1}, {"skeleton_spell": 1})
    w.deploy("skeleton_spell", 10.0, 10.0)
    counts = []
    for _ in range(130):
        counts.append(len(w.troops))
        w.step()
    assert [round(i * TICK, 1) for i in range(1, 130) if counts[i] != counts[i - 1]] == \
        [0.1] + [round(0.1 + k, 1) for k in range(1, 12)]
    assert counts[-1] == 12 and w.troops[0].hp == 60.0


def test_minion_prince_ability_sends_henchmen_and_a_dark_orb():
    w = th9_world([Placement("cannon", 20, 20, 11), Placement("archer_tower", 26, 20, 11),
                   Placement("gold_mine", 34, 20, 1)], {"minion_prince": 1}, {"minion_prince": 1})
    prince = pin(spawn(w, "minion_prince", 21.5, 30.0))
    w.run(1.0)
    assert prince.target.stats.name == "cannon"
    w.use_ability("minion_prince")
    hench = [t for t in w.troops if t.stats.name == "henchman"]
    assert [(t.stats.level, t.hp) for t in hench] == [(1, 1600.0), (1, 1600.0)]
    assert prince.cloak == 20                              # hidden for 1 s (until tick 20)
    cannon, tower, mine = w.buildings[2], w.buildings[3], w.buildings[4]
    w.run(2.5)
    # The orb hit both defenses within 5 tiles of where it burst, and slowed them.
    assert (cannon.stats.hp - cannon.hp, cannon.chill, tower.stats.hp - tower.hp, tower.chill) == (45.0, 0.2, 45.0, 0.2)
    assert mine.hp == mine.stats.hp


def test_town_hall_9_has_two_hero_slots():
    assert (stats.hero_slots(8), stats.hero_slots(9)) == (1, 2)
    assert stats.default_guards(9) == ["barbarian_king", "archer_queen"]
    assert stats.army_problems({"barbarian_king": 1, "archer_queen": 1, "minion_prince": 1}, 9) == \
        ["3 heroes, the hero hall has 2 slot(s)"]
    w = World([Placement("town_hall", 2, 2, 9), Placement("hero_hall", 20, 20, 3), Placement("builder_hut", 40, 40)], {})
    assert [(d.stats.name, d.stats.level, d.hp) for d in w.defenders] == \
        [("barbarian_king", 30, 2956.0), ("archer_queen", 30, 1059.0)]
    w = World([Placement("town_hall", 2, 2, 9), Placement("builder_hut", 40, 40),
               Placement("hero_hall", 20, 20, 3, troops=["minion_prince", "archer_queen"])], {})
    assert [(d.stats.name, d.hp, d.stats.flying) for d in w.defenders] == \
        [("minion_prince", 578.0, True), ("archer_queen", 1059.0, False)]
    with pytest.raises(ValueError):
        World([Placement("town_hall", 2, 2, 9), Placement("builder_hut", 40, 40),
               Placement("hero_hall", 20, 20, 3, troops=["minion_prince", "archer_queen", "barbarian_king"])], {})


def test_hero_banners_post_the_defending_heroes():
    # Wiki Hero_Banner (626643): 2x2, one from TH7, two from TH9, three from
    # TH11; not targetable, no hit points, not counted; no deploying on it.
    from clashrl import layouts as L
    assert [L.building_caps(th)["hero_banner"] for th in (6, 7, 8, 9, 10, 11)] == [0, 1, 1, 2, 2, 3]
    base = [Placement("town_hall", 2, 2, 9), Placement("hero_hall", 20, 20, 3), Placement("builder_hut", 40, 40)]
    w = World(base + [Placement("hero_banner", 10, 30)], {})
    # The first guard stands at the banner, the second (no banner left) at the hall.
    assert [(d.stats.name, d.x, d.y) for d in w.defenders] == \
        [("barbarian_king", 11.0, 31.0), ("archer_queen", 22.0, 22.0)]
    assert all(b.stats.name != "hero_banner" for b in w.buildings)
    assert w.total_scored == World(base, {}).total_scored
    assert w.no_deploy[9:13, 29:33].all() and not w.no_deploy[8, 29] and not w.no_deploy[13, 29]
    with pytest.raises(ValueError):
        World(base + [Placement("hero_banner", 21, 21)], {})   # on the hero hall
    assert L.validate_layout(base + [Placement("hero_banner", 10, 30)]) == []
    assert any("hero_banner: TH8 allows 1" in p for p in
               L.validate_layout([Placement("town_hall", 2, 2, 8), Placement("hero_banner", 10, 30),
                                  Placement("hero_banner", 14, 30)]))


def test_env_and_generator_at_town_hall_9():
    layout = generate_base(9, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["x_bow"] == 2 and names["helper_hut"] == 1 and names["hero_hall"] == 1
    assert sorted(p.mode for p in layout if p.name == "x_bow") == ["ground", "ground_and_air"]
    env = ClashAttackEnv(th_level=9, army=FULL_ARMIES[9])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.troop_levels["minion_prince"] == 10 and env.troop_levels["archer_queen"] == 30
    for name in ("x_bow_hp", "baby_dragon", "witch", "lava_hound", "minion_prince"):
        assert name in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    # A skeleton spell's skeletons are drawn on the witch's layer.
    env.reset(seed=0)
    env.world._skeleton_spell(stats.spell("skeleton_spell", 1), 0.5, 0.5)
    env.world.step()
    assert env._obs()["grid"][GRID_CHANNELS.index("witch")].sum() == pytest.approx(0.2)
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th9_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[9], 9, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[9], 9, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------- town hall 10

def th10_world(extra, army, levels=None):
    """A town hall 10 base with the town hall and a builder hut out of the way."""
    return World([Placement("town_hall", 2, 2, 10), Placement("builder_hut", 40, 40), *extra], army, levels or {}, seed=0)


def damage_log(w, unit, ticks, at=None):
    """(time, damage) of every tick a unit lost hit points; `at` maps a tick
    number to something to do just before it."""
    out = []
    for i in range(ticks):
        if at and i in at:
            at[i]()
        h0 = unit.hp
        w.step()
        if unit.hp != h0:
            out.append((round(w.time, 1), round(h0 - unit.hp, 3)))
    return out


def test_town_hall_10_data():
    assert 10 in stats.th_levels()
    counts, traps = stats.building_counts(10), stats.trap_counts(10)
    assert [counts[n] for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "air_sweeper",
                                "hidden_tesla", "bomb_tower", "x_bow", "inferno_tower", "bob_hut", "wall")] == \
        [6, 7, 4, 4, 4, 2, 4, 2, 3, 2, 1, 275]
    assert traps == {"bomb": 6, "spring_trap": 6, "air_bomb": 5, "giant_bomb": 5, "seeking_air_mine": 5,
                     "skeleton_trap": 3}
    lv = stats.building_level_at_th
    assert [lv(n, 10) for n in ("town_hall", "cannon", "archer_tower", "air_defense", "inferno_tower", "x_bow",
                                 "hero_hall", "wall", "spell_factory", "dark_spell_factory", "army_camp",
                                 "clan_castle", "blacksmith", "barracks", "dark_barracks", "laboratory")] == \
        [10, 13, 13, 8, 3, 4, 4, 11, 5, 5, 8, 6, 3, 12, 7, 8]
    assert (stats.camp_capacity(10), stats.spell_capacity(10), stats.hero_slots(10)) == (240, 11, 2)
    tl = stats.troop_level_at_th
    assert [tl(n, 10) for n in ("barbarian", "dragon", "pekka", "golem", "witch", "lava_hound", "miner", "bowler",
                                 "barbarian_king", "archer_queen", "minion_prince", "lightning_spell", "freeze_spell",
                                 "clone_spell", "bat_spell", "skeleton_spell")] == \
        [7, 5, 6, 5, 3, 3, 3, 2, 40, 40, 20, 7, 5, 3, 3, 3]
    assert [tl(n, 9) for n in ("miner", "bowler", "clone_spell", "bat_spell")] == [0] * 4
    assert "bat" not in DEPLOY_TYPES and tl("bat", 10) == 0
    for army in (FULL_ARMIES[10], CHALLENGE_ARMIES[10]):
        assert stats.army_problems(army, 10) == []
    assert stats.army_housing(FULL_ARMIES[10]) == (240, 11)
    assert stats.equipment_level_at_th("barbarian_puppet", 10) == 12
    king = stats.hero("barbarian_king", 40, 10, (12, 12))
    assert (king.hp, king.dps) == (3785.0 + 1445.0, 220.0 + 79.0)
    # Inferno tower: two modes, single by default (DEF-16).
    single, multi = stats.building("inferno_tower", 3), stats.building("inferno_tower", 3, "multi")
    assert (single.mode, single.range, single.attack_speed, single.dps, single.dps2, single.dps3, single.ramp_times,
            single.hits_ground, single.hits_air, single.hp) == \
        ("single", 9.0, 0.128, 40.0, 120.0, 1200.0, (1.5, 5.25), True, True, 2100.0)
    assert (multi.mode, multi.range, multi.dps, multi.max_targets, multi.ramp) == ("multi", 10.0, 40.0, 5, False)
    miner, bowler, bat = stats.troop("miner", 3), stats.troop("bowler", 2), stats.troop("bat", 1)
    assert (miner.housing, miner.hp, miner.damage_per_hit, miner.speed, miner.burrows, miner.jumps) == \
        (6, 670.0, pytest.approx(163.2), 4.0, True, True)
    assert (bowler.housing, bowler.hp, bowler.damage_per_hit, bowler.range, bowler.bounce) == \
        (6, 375.0, pytest.approx(158.4), 3.0, 3.0)
    assert (bat.hp, bat.dps, bat.flying, bat.targets, bat.resource_mult, bat.triggers_traps) == \
        (20.0, 30.0, True, "defenses", 0.4, False)
    clone, bats = stats.spell("clone_spell", 3), stats.spell("bat_spell", 3)
    assert (clone.housing, clone.radius, clone.capacity, clone.lifespan, clone.duration) == \
        (3, 3.5, 26, 30.0, pytest.approx(18.0))
    assert (bats.housing, bats.summons, bats.count, bats.summon_level, bats.spawn_time) == (1, "bat", 11, 1, 4.0)


def test_inferno_single_mode_heats_up_on_one_target():
    w = th10_world([Placement("inferno_tower", 20, 20, 3)], {"golem": 1}, {"golem": 5})
    golem = pin(spawn(w, "golem", 21.0, 29.0))
    hits = damage_log(w, golem, 80)
    # A hit every 0.128 s, no shot in flight: 40, then 120 after 1.5 s, then
    # 1200 damage per second after 5.25 s on the same target.
    steps = [hits[0]] + [h for k, h in enumerate(hits[1:]) if h[1] != hits[k][1]]
    assert steps == [(0.3, 5.12), (1.8, 15.36), (5.6, 153.6)]
    assert len(hits) == 61 and golem.stats.hp - golem.hp == pytest.approx(11 * 5.12 + 30 * 15.36 + 20 * 153.6)


def test_inferno_starts_over_after_a_freeze_or_a_lightning_bolt():
    w = th10_world([Placement("inferno_tower", 20, 20, 3)], {"golem": 1, "freeze_spell": 1},
                   {"golem": 5, "freeze_spell": 5})
    golem = pin(spawn(w, "golem", 21.0, 29.0))
    hits = damage_log(w, golem, 140, {60: lambda: w.deploy("freeze_spell", 21.0, 21.0)})
    # Frozen at 6.0 s for 4.5 s; then the heat starts over on the same target.
    assert hits[44:47] == [(6.0, 153.6), (10.6, 5.12), (10.7, 5.12)]
    w = th10_world([Placement("inferno_tower", 20, 20, 3)], {"golem": 1, "lightning_spell": 1},
                   {"golem": 5, "lightning_spell": 7})
    golem = pin(spawn(w, "golem", 21.0, 29.0))
    hits = damage_log(w, golem, 80, {70: lambda: w.deploy("lightning_spell", 21.0, 21.0)})
    assert hits[-6:] == [(7.0, 153.6), (7.4, 5.12), (7.6, 5.12), (7.7, 5.12), (7.8, 5.12), (8.0, 5.12)]
    assert w.buildings[2].hp == 2100.0 - 400.0


def test_inferno_multi_mode_hits_five_at_a_steady_rate():
    w = th10_world([Placement("inferno_tower", 20, 20, 3, mode="multi")], {"giant": 7}, {"giant": 7})
    giants = [pin(spawn(w, "giant", 21.0 + 0.5 * k, 30.0)) for k in range(7)]
    w.run(3.0)
    assert len(w.buildings[2].beams) == 5 and w.buildings[2].target is giants[0]
    assert [round(g.stats.hp - g.hp, 2) for g in giants] == [112.64] * 5 + [0.0, 0.0]   # 22 hits of 5.12


def test_miner_burrows_under_walls_and_comes_up_at_its_target():
    w = th10_world([Placement("gold_mine", 20, 20, 1), *wall_ring(18, 18, 24, 24, 11),
                    Placement("archer_tower", 20, 27, 13), Placement("bomb", 21, 12, 7), Placement("bomb", 20, 19, 7)],
                   {"miner": 1}, {"miner": 3})
    miner = spawn(w, "miner", 21.5, 6.0)
    tower = next(b for b in w.buildings if b.stats.name == "archer_tower")
    log = []
    for _ in range(60):
        w.step()
        log.append((round(w.time, 1), miner.under, tower.target is miner, [t.state for t in w.traps]))
    # Underground from his first step: straight under the wall, past the bomb
    # on the way, and inside the tower's range from 18.5 on without being
    # picked; he comes up next to the gold mine, where the second bomb goes off.
    assert [r[0] for r in log if not r[1]][0] == 3.7
    assert not any(r[2] for r in log if r[1]) and [r[0] for r in log if r[2]][0] == 4.1
    assert log[-1][3] == ["armed", "spent"]
    assert all(b.hp == b.stats.hp for b in w.buildings if b.is_wall)
    # The bomb and two arrows hit him while he was up; with the mine gone he
    # is underground again, on his way to the tower.
    assert miner.hp == 670.0 - 72.0 - 2 * 39.0 and not w.buildings[2].alive
    assert miner.under and miner.target is tower and tower.target is None


def test_bowler_boulder_hits_what_is_behind_its_target():
    w = th10_world([Placement("cannon", 20, 20, 13), Placement("gold_mine", 20, 24, 13),
                    Placement("elixir_collector", 20, 28, 13)], {"bowler": 1}, {"bowler": 2})
    pin(spawn(w, "bowler", 21.5, 18.0))
    w.run(4.0)
    cannon, mine, collector = w.buildings[2:5]
    assert (cannon.stats.hp - cannon.hp, mine.stats.hp - mine.hp, collector.hp) == \
        (pytest.approx(2 * 158.4), pytest.approx(2 * 158.4), collector.stats.hp)


def test_clone_spell_copies_up_to_its_housing_space_for_thirty_seconds():
    w = th10_world([Placement("cannon", 30, 30, 1)], {"balloon": 2, "golem": 1, "clone_spell": 1},
                   {"balloon": 6, "golem": 5, "clone_spell": 3})
    b1, b2, golem = (pin(spawn(w, n, x, 10.0)) for n, x in (("balloon", 10.0), ("balloon", 10.5), ("golem", 11.0)))
    b1.hp = 100.0
    w.deploy("clone_spell", 10.0, 10.0)
    counts = []
    for _ in range(320):
        counts.append(sum(1 for t in w.troops if t.hp > 0))
        w.step()
    # 26 housing: five balloons (25); the golem (30) does not fit. A copy has
    # full health; it vanishes after 30 s, with no crash damage.
    assert [(round(i * TICK, 1), counts[i]) for i in range(len(counts)) if i == 0 or counts[i] != counts[i - 1]] == \
        [(0.0, 5), (0.4, 8), (30.1, 6), (30.4, 3)]
    copies = w.troops[3:]
    assert [t.stats.name for t in copies] == ["balloon"] * 5 and copies[0].clone_until == 300
    assert w.troops_lost == 0 and w.buildings[2].hp == w.buildings[2].stats.hp


def test_bat_spell_bats_go_for_defenses_and_set_off_nothing():
    w = th10_world([Placement("cannon", 20, 20, 1), Placement("gold_mine", 26, 20, 13),
                    Placement("clan_castle", 30, 30, 6, troops=["archer"]), Placement("air_bomb", 22, 16, 4)],
                   {"bat_spell": 1}, {"bat_spell": 3})
    w.deploy("bat_spell", 21.5, 12.0)
    counts = []
    for _ in range(45):
        counts.append(len(w.troops))
        w.step()
    # Eleven bats one after another over 4 s.
    assert [round(i * TICK, 1) for i in range(1, 45) if counts[i] != counts[i - 1]] == \
        [0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.3, 2.7, 3.1, 3.4, 3.8]
    assert {(t.stats.name, t.stats.level, t.target.stats.name) for t in w.troops} == {("bat", 1, "cannon")}
    w.run(15.0)
    mine = w.buildings[3]
    assert not w.buildings[2].alive and mine.stats.hp - mine.hp > 0
    assert (mine.stats.hp - mine.hp) % (60 * 0.4) == pytest.approx(0.0)
    assert [t.state for t in w.traps] == ["armed"] and w.defenders == []


def test_env_and_generator_at_town_hall_10():
    layout = generate_base(10, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["inferno_tower"] == 2 and names["x_bow"] == 3 and names["bomb_tower"] == 2
    assert sorted(p.mode for p in layout if p.name == "inferno_tower") == ["multi", "single"]
    env = ClashAttackEnv(th_level=10, army=FULL_ARMIES[10])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.troop_levels["archer_queen"] == 40 and env.troop_levels["barbarian_puppet"] == 12
    for name in ("inferno_tower_hp", "miner", "bowler"):
        assert name in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    # A bat spell's bats are drawn on the minion layer.
    env.reset(seed=0)
    env.world._skeleton_spell(stats.spell("bat_spell", 1), 0.5, 0.5)
    env.world.step()
    assert env._obs()["grid"][GRID_CHANNELS.index("minion")].sum() == pytest.approx(0.2)
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th10_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[10], 10, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[10], 10, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------- town hall 11

def th11_world(extra, army, levels=None, **kw):
    """A town hall 11 base with the town hall and a builder hut out of the way."""
    return World([Placement("town_hall", 2, 2, 11), Placement("builder_hut", 40, 40), *extra], army, levels or {},
                 seed=0, **kw)


def test_town_hall_11_data():
    assert 11 in stats.th_levels()
    counts, traps = stats.building_counts(11), stats.trap_counts(11)
    assert [counts[n] for n in ("cannon", "archer_tower", "mortar", "air_defense", "wizard_tower", "air_sweeper",
                                "hidden_tesla", "bomb_tower", "x_bow", "inferno_tower", "eagle_artillery",
                                "crafting_station", "wall")] == [7, 8, 4, 4, 5, 2, 4, 2, 4, 2, 1, 1, 300]
    assert traps["tornado_trap"] == 1 and traps["skeleton_trap"] == 3
    lv = stats.building_level_at_th
    assert [lv(n, 11) for n in ("town_hall", "cannon", "inferno_tower", "eagle_artillery", "tornado_trap",
                                 "hero_hall", "wall", "spell_factory", "army_camp", "laboratory", "blacksmith")] == \
        [11, 15, 5, 2, 2, 5, 12, 6, 9, 9, 4]
    assert (stats.camp_capacity(11), stats.spell_capacity(11), stats.hero_slots(11)) == (260, 11, 3)
    assert stats.default_guards(11) == ["barbarian_king", "archer_queen", "minion_prince"]
    tl = stats.troop_level_at_th
    assert [tl(n, 11) for n in ("electro_dragon", "ice_golem", "sneaky_goblin", "super_wall_breaker", "super_archer",
                                 "grand_warden", "barbarian_king", "minion_prince", "invisibility_spell",
                                 "lightning_spell")] == [2, 3, 7, 7, 8, 20, 50, 30, 2, 8]
    assert [tl(n, 10) for n in ("electro_dragon", "ice_golem", "sneaky_goblin", "grand_warden",
                                 "invisibility_spell")] == [0] * 5
    for army in (FULL_ARMIES[11], CHALLENGE_ARMIES[11]):
        assert stats.army_problems(army, 11) == []
    assert stats.army_housing(FULL_ARMIES[11]) == (260, 11)
    assert stats.army_problems({"sneaky_goblin": 1, "super_archer": 1, "super_wall_breaker": 1}, 11) == \
        ["3 kinds of super troop (sneaky_goblin, super_archer, super_wall_breaker), at most 2 can be boosted"]
    assert stats.army_problems({"sneaky_goblin": 1}, 10) == ["sneaky_goblin is not unlocked at town hall 10"]
    # Super troops have their base troop's level (wiki Super_Troops).
    sg = stats.troop("sneaky_goblin", 7)
    assert (sg.level, sg.hp, sg.damage_per_hit, sg.housing, sg.speed, sg.deploy_cloak) == (7, 270.0, 155.0, 3, 4.0, 5.0)
    swb = stats.troop("super_wall_breaker", 7)
    assert (swb.splash_radius, swb.death_radius, swb.death_damage, swb.damage_per_hit, swb.wall_damage_mult,
            swb.mega_bomb) == (1.6, 1.6, 175.0, 78.0, 40.0, True)
    eagle = stats.building("eagle_artillery", 2)
    assert (eagle.size, eagle.hp, eagle.damage_per_hit, eagle.shock_damage, eagle.range, eagle.min_range,
            eagle.burst, eagle.burst_interval, eagle.activation) == (4, 4400.0, 250.0, 25.0, 50.0, 7.0, 3, 10.0, 200)
    edrag = stats.troop("electro_dragon", 2)
    assert (edrag.hp, edrag.damage_per_hit, edrag.range, edrag.chain_targets, edrag.chain_decay, edrag.strikes,
            edrag.strike_damage) == (3900.0, 1015.0, 3.0, 5, 0.2, 6, 75.0)
    warden = stats.hero("grand_warden", 20, 11, (12, 12))
    ab = stats.hero_ability("grand_warden", 20, 11, (12, 12))
    assert (warden.hp, warden.dps, warden.range, warden.jumps, warden.support) == (1275.0 + 398.0, 94.0 + 47.0, 7.0,
                                                                                   True, True)
    assert (ab.recovery, ab.tome_duration, ab.aura_hp_percent, ab.aura_hp_cap, ab.aura_housing) == \
        (135.0, 7.2, 100.0, 1010.0, 260)
    assert stats.equipment_level_at_th("eternal_tome", 11) == 12 and stats.hero_modes("grand_warden") == ["ground", "air"]
    inv = stats.spell("invisibility_spell", 2)
    assert (inv.radius, inv.cloak_time, inv.pulses, inv.pulse_interval) == (4.0, 0.25, 38, 0.1)


def test_eagle_artillery_wakes_at_200_housing_and_fires_bursts():
    w = th11_world([Placement("eagle_artillery", 20, 20, 2)], {"golem": 6, "barbarian": 20, "rage_spell": 1},
                   {"golem": 7, "barbarian": 8})
    golems = [pin(spawn(w, "golem", 40.0 + 0.1 * k, 5.0)) for k in range(6)]
    near = [pin(spawn(w, "barbarian", 40.0, 7.0)) for _ in range(19)]
    for _ in range(30):
        w.step()
    # 6 x 30 + 19 = 199 housing space: still asleep.
    assert w._deployed_weight == 199 and w._shots_fired == 0
    pin(spawn(w, "barbarian", 41.0, 5.0))
    fired, seen = [], set()
    for _ in range(250):
        w.step()
        for p in w.projectiles:
            if p.kind == "eagle_artillery" and p.id not in seen:
                seen.add(p.id)
                fired.append((round(p.fired_at, 1), p.target_x, p.target_y))
    # Three shells 0.75 s apart (on the tick grid: 0.8, then 0.7), a burst
    # every 10 s, all at the spot with the most hit points around it.
    assert fired == [(t, 40.0, 5.0) for t in (3.0, 3.8, 4.5, 13.0, 13.8, 14.5, 23.0, 23.8, 24.5)]
    # Inside the splash: 250 a shell; 2 tiles away only the shockwave (25).
    assert [g.stats.hp - g.hp for g in golems] == [9 * 250.0] * 6
    assert near[0].hp == 0.0 and w.troops_lost == 20
    # A spell counts 5 per housing space, a hero 25 (DEF-19).
    w2 = th11_world([Placement("eagle_artillery", 20, 20, 2)], {"rage_spell": 1, "archer_queen": 1, "barbarian": 1})
    w2.deploy("rage_spell", 40.0, 40.0)
    w2.deploy("archer_queen", 0, 0)
    w2.deploy("barbarian", 0, 43)
    assert w2._deployed_weight == 2 * 5 + 25 + 1 == w2.deployed_weight
    with pytest.raises(AttributeError):
        w2.deployed_weight = 0                           # read-only


def test_eagle_artillery_cannot_hit_within_its_min_range():
    w = th11_world([Placement("eagle_artillery", 20, 20, 1)], {"golem": 7}, {"golem": 7})
    inside = pin(spawn(w, "golem", 22.0, 27.5))      # 5.5 tiles from its center (22, 22)
    for _ in range(6):
        pin(spawn(w, "golem", 40.0, 40.0))
    for _ in range(40):
        w.step()
    assert inside.hp == inside.stats.hp and w._shots_fired == 3


def test_tornado_trap_pulls_and_hurts_for_its_duration():
    w = th11_world([Placement("tornado_trap", 20, 20, 2), Placement("gold_mine", 20, 30, 1)],
                   {"barbarian": 1, "golem": 1}, {"barbarian": 8, "golem": 7})
    bar = pin(spawn(w, "barbarian", 20.5, 23.0))     # 2.5 tiles from its center
    golem = pin(spawn(w, "golem", 22.5, 20.5))
    track = []
    for _ in range(70):
        track.append((bar.y, golem.x))
        w.step()
    # Pull weight 1 (a barbarian): 3 tiles/s; 5 (a golem, 30 housing): 0.6 tiles/s.
    assert [round(y, 3) for y, _ in track[:4]] == [23.0, 22.7, 22.4, 22.1]
    assert [round(x, 3) for _, x in track[:4]] == [22.5, 22.44, 22.38, 22.32]
    assert bar.y == 20.5 and track[9][0] == 20.5
    # Level 2: 47 in all over 6 s, the same share every tick.
    assert bar.stats.hp - bar.hp == pytest.approx(47.0) and golem.stats.hp - golem.hp == pytest.approx(47.0)
    assert w.traps[0].state == "spent"


def test_electro_dragon_chains_through_buildings_not_walls():
    w = th11_world([Placement("gold_storage", 20, 20, 12), Placement("gold_storage", 24, 20, 12),
                    Placement("elixir_storage", 28, 20, 12), Placement("gold_mine", 32, 20, 14),
                    Placement("cannon", 20, 30, 15), Placement("wall", 23, 19, 1)],
                   {"electro_dragon": 1}, {"electro_dragon": 1})
    pin(spawn(w, "electro_dragon", 21.5, 18.5))
    hits = []
    for _ in range(40):
        before = [b.hp for b in w.buildings]
        w.step()
        hits += [(round(w.time, 1), b.stats.name, b.x, round(h - b.hp, 2))
                 for b, h in zip(w.buildings, before) if h != b.hp]
    # 910 on the target, then 20 % less on each jump to the nearest building
    # within 3 tiles; the wall next to it is skipped, the cannon is too far.
    assert hits == [(1.6, "gold_storage", 20, 910.0), (1.6, "gold_storage", 24, 728.0),
                    (1.6, "elixir_storage", 28, 582.4), (1.6, "gold_mine", 32, 465.92)]
    # The same hit, as observers read it: (tick, dragon id, buildings in order).
    ids = [b.id for b in w.buildings if b.stats.name in ("gold_storage", "elixir_storage", "gold_mine")]
    assert w.chain_hits == [(15, w.troops[0].id, ids)]


def test_electro_dragon_death_bolts():
    w = th11_world([Placement("gold_storage", 20, 20, 12)], {"electro_dragon": 1}, {"electro_dragon": 2})
    e = pin(spawn(w, "electro_dragon", 21.5, 21.5))
    e.hp = 1.0
    w._damage_troop(e, 5.0)
    # Six bolts of 75 within 3 tiles of it; a bolt hits what is within 1 tile.
    lost = w.buildings[2].stats.hp - w.buildings[2].hp
    assert lost % 75.0 == 0 and 0 < lost <= 6 * 75.0
    # Where they landed, for observers: six spots within 3 tiles of it, and
    # the storage lost 75 for each that landed within 1 tile of it.
    assert [(tick, tid) for tick, tid, _, _ in w.death_bolts] == [(0, e.id)] * 6
    assert all((x - 21.5) ** 2 + (y - 21.5) ** 2 <= 9.0 + 1e-9 for _, _, x, y in w.death_bolts)
    near = sum(w.buildings[2].dist_to(x, y) <= 1.0 for _, _, x, y in w.death_bolts)
    assert lost == 75.0 * near


def test_ice_golem_slows_what_it_hits_and_freezes_when_it_dies():
    w = th11_world([Placement("cannon", 20, 20, 1), Placement("cannon", 32, 20, 1), Placement("archer_tower", 20, 26, 1)],
                   {"ice_golem": 1}, {"ice_golem": 1})
    ig = pin(spawn(w, "ice_golem", 21.5, 19.8))
    cannon = w.buildings[2]
    for _ in range(50):
        if ig.hit_tick >= 0:
            break
        w.step()
    # Half the attack rate for 2 s (DEF-21).
    assert (cannon.chill, cannon.chill_until) == (0.5, ig.hit_tick + 20)
    ig.hp = 1.0
    w._damage_troop(ig, 5.0)
    # Level 1: 4 s, every defense with a part of its footprint within 7.5 tiles.
    assert [(b.stats.name, b.stun) for b in w.buildings[2:]] == [("cannon", 4.0), ("cannon", 0.0), ("archer_tower", 4.0)]


def test_defending_ice_golem_freezes_attackers_around_it():
    w = th11_world([Placement("clan_castle", 20, 20, 7, troops=["ice_golem"])], {"barbarian": 2}, {"barbarian": 8})
    near = pin(spawn(w, "barbarian", 21.5, 26.0))
    far = pin(spawn(w, "barbarian", 21.5, 40.0))
    for _ in range(50):
        if w.defenders:
            break
        w.step()
    golem = w.defenders[0]
    golem.x, golem.y = 21.5, 23.0
    golem.hp = 1.0
    w._hurt(golem, 5.0)
    assert (near.frozen, far.frozen) == (w._tick + 20, 0)      # 2 s, 5.5 tiles
    x, y = near.x, near.y
    for _ in range(19):
        w.step()
        assert near.hit_tick < 0 and (near.x, near.y) == (x, y)


def test_invisibility_spell_hides_the_attackers_inside():
    w = th11_world([Placement("cannon", 20, 20, 1)], {"giant": 1, "invisibility_spell": 1}, {"giant": 8})
    giant = pin(spawn(w, "giant", 21.5, 25.0))
    hits = []
    for i in range(80):
        if i == 20:
            w.deploy("invisibility_spell", 21.5, 25.0)
        hp = giant.hp
        w.step()
        if giant.hp != hp:
            hits.append(round(w.time, 1))
    # Cast at 2.0 s: 3.5 s of pulses, each hiding it for 0.25 s (3 ticks).
    assert giant.cloak == 58
    assert hits[:2] == [1.1, 1.9] and all(t >= 5.8 for t in hits[2:])
    assert not w._keeps_going("invisibility_spell")


def test_grand_warden_life_gem_and_eternal_tome():
    levels = {"grand_warden": 20, "eternal_tome": 12, "life_gem": 12, "giant": 8, "golem": 7}
    w = th11_world([Placement("cannon", 20, 20, 15)], {"grand_warden": 1, "giant": 1, "golem": 1}, levels)
    warden = pin(spawn(w, "grand_warden", 21.5, 30.0))
    giant = pin(spawn(w, "giant", 21.5, 25.5))
    golem = pin(spawn(w, "golem", 21.5, 40.0))
    w.step()
    # 100 % of its hit points, at most 1010; the golem is out of the aura (7 tiles).
    assert (giant.shield, giant.hp, golem.shield, warden.shield) == (1010.0, 1500.0, 0.0, 0.0)
    log = []
    for i in range(60):
        if i == 20:
            assert w.deploy("grand_warden", 0, 0)        # his ability: the eternal tome
        hp, shield = giant.hp, giant.shield
        w.step()
        if (giant.hp, giant.shield) != (hp, shield):
            log.append((round(w.time, 1), giant.hp, giant.shield))
    # The cannon's hits come off the extra hit points first; none land during the tome.
    assert log == [(1.2, 1500.0, 926.0), (2.0, 1500.0, 842.0)]
    assert warden.immune == 21 + 72 and giant.immune == w._tick + 9
    # Out of the aura: the extra hit points are gone.
    giant.y = 10.0
    w.step()
    assert giant.shield == 0.0 and giant.gem is None


def test_grand_warden_follows_the_crowd_and_can_fly():
    w = th11_world([Placement("cannon", 20, 20, 1), Placement("gold_mine", 30, 20, 1), Placement("gold_mine", 20, 30, 1)],
                   {"grand_warden": 1, "barbarian": 3}, {"grand_warden": 1})
    for k in range(3):
        spawn(w, "barbarian", 31.0 + 0.3 * k, 16.0)
    warden = spawn(w, "grand_warden", 26.0, 15.0)
    for _ in range(3):
        w.step()
    # The cannon is nearer to him, but the barbarians are after the mine.
    assert warden.target is w.buildings[3]
    w2 = th11_world([Placement("cannon", 20, 20, 1)], {"grand_warden": 1}, {"grand_warden": 1},
                    hero_modes={"grand_warden": "air"})
    assert spawn(w2, "grand_warden", 26.0, 15.0).stats.flying
    with pytest.raises(ValueError):
        th11_world([], {"grand_warden": 1}, hero_modes={"grand_warden": "water"})


def test_sneaky_goblin_is_unseen_for_five_seconds():
    w = th11_world([Placement("cannon", 20, 20, 1), Placement("gold_mine", 20, 25, 1)], {"sneaky_goblin": 1},
                   {"sneaky_goblin": 7})
    goblin = spawn(w, "sneaky_goblin", 21.5, 30.0)
    assert goblin.cloak == 50
    for _ in range(50):
        w.step()
    assert goblin.hp == goblin.stats.hp and w.buildings[3].hp == 0.0     # 310 a hit on a mine


def test_super_wall_breaker_blows_up_twice_on_its_wall():
    w = th11_world([Placement("cannon", 20, 20, 1), *wall_ring(18, 18, 24, 24, 12)], {"super_wall_breaker": 1},
                   {"super_wall_breaker": 7})
    swb = spawn(w, "super_wall_breaker", 21.5, 28.0)
    for _ in range(60):
        w.step()
    # 78 x 40 + 175 x 40 = 10120 to every wall piece within 1.6 tiles of the one it reached.
    assert swb.hp == 0.0
    assert sorted((b.x, b.y) for b in w.buildings if b.is_wall and b.hp == 0.0) == \
        [(19, 24), (20, 24), (21, 24), (22, 24), (23, 24)]


def test_super_archer_arrow_flies_through_buildings():
    w = th11_world([Placement("gold_mine", 20, 20, 13), Placement("gold_mine", 20, 24, 13),
                    Placement("gold_mine", 20, 28, 13), Placement("gold_mine", 20, 32, 13), Placement("wall", 21, 23, 1)],
                   {"super_archer": 1}, {"super_archer": 8})
    pin(spawn(w, "super_archer", 21.5, 15.0))
    for _ in range(25):
        w.step()
    # 180 a hit; the arrow goes on to 11.5 tiles from her (y = 26.5): the
    # second mine is hit, the wall in between is not, the third and fourth are too far.
    assert [b.stats.hp - b.hp for b in w.buildings[2:]] == [180.0, 180.0, 0.0, 0.0, 0.0]


def test_env_and_generator_at_town_hall_11():
    layout = generate_base(11, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["eagle_artillery"] == 1 and names["crafting_station"] == 1 and names["tornado_trap"] == 1
    assert names["x_bow"] == 4
    env = ClashAttackEnv(th_level=11, army=FULL_ARMIES[11])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.troop_levels["grand_warden"] == 20 and env.troop_levels["sneaky_goblin"] == 7
    for name in ("eagle_artillery_hp", "crafting_station_hp", "electro_dragon", "grand_warden"):
        assert name in GRID_CHANNELS
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th11_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[11], 11, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[11], 11, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------- town hall 12

def th12_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 12 base: the town hall (with its Giga Tesla) and a
    builder hut out of the way, plus `extra`."""
    return World([Placement("town_hall", hall[0], hall[1], 12), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, **kw)


def test_town_hall_12_data():
    assert 12 in stats.th_levels()
    counts, traps = stats.building_counts(12), stats.trap_counts(12)
    assert [counts[n] for n in ("cannon", "archer_tower", "hidden_tesla", "inferno_tower", "x_bow", "workshop",
                                "wall")] == [7, 8, 5, 3, 4, 1, 300]
    assert [traps[n] for n in ("spring_trap", "air_bomb", "giant_bomb", "seeking_air_mine")] == [8, 6, 6, 6]
    assert (stats.camp_capacity(12), stats.spell_capacity(12), stats.hero_slots(12)) == (280, 11, 3)
    assert (stats.siege_capacity(11), stats.siege_capacity(12), stats.castle_capacity(12)) == (0, 1, 40)
    assert [stats.troop_level_at_th(n, 12) for n in ("yeti", "headhunter", "wall_wrecker", "battle_blimp",
                                                      "stone_slammer", "overgrowth_spell", "barbarian_king",
                                                      "grand_warden")] == [2, 2, 3, 3, 3, 2, 65, 40]
    assert [stats.troop_level_at_th(n, 11) for n in ("yeti", "headhunter", "wall_wrecker", "overgrowth_spell")] == \
        [0, 0, 0, 0]
    hall = stats.building("town_hall", 12)
    assert (hall.hp, hall.dps, hall.damage_per_hit, hall.range, hall.max_targets, hall.multi) == \
        (7500.0, 140.0, 70.0, 10.0, 4, True)
    assert (hall.death_damage, hall.death_radius, hall.death_air, hall.wake_at) == (500.0, 4.0, True, 51)
    assert not stats.building("town_hall", 11).multi and stats.building("town_hall", 11).dps == 0.0
    # Siege machines take no camp space; one at most.
    for army in (FULL_ARMIES[12], CHALLENGE_ARMIES[12]):
        assert stats.army_problems(army, 12) == []
    assert stats.army_housing(FULL_ARMIES[12]) == (280, 11)
    assert stats.army_problems({"wall_wrecker": 1, "battle_blimp": 1}, 12) == \
        ["2 siege machines, the clan castle holds 1"]
    ww, bb, ss = (stats.troop(n, 3) for n in ("wall_wrecker", "battle_blimp", "stone_slammer"))
    assert (ww.hp, ww.damage_per_hit, ww.wall_damage_mult, ww.speed) == (6500.0, 455.0, 10.0, 1.5)
    assert (bb.hp, bb.damage_per_hit, bb.death_damage, bb.flying, bb.speed) == (4000.0, 270.0, 900.0, True, 2.25)
    assert (ss.damage_per_hit, ss.slam_min, ss.slam_max, ss.slam_wall_mult) == (1500.0, 200.0, 400.0, 25.0)
    assert stats.troop("headhunter", 1).speed == 3.0      # game files (300), not her page's 32


def test_giga_tesla_sleeps_until_the_town_hall_is_hit():
    w = th12_world([], {"golem": 5}, {"golem": 9}, hall=(20, 20))
    hall = w._hall
    golems = [pin(spawn(w, "golem", 22.0, 26.0 + k)) for k in range(5)]    # 4, 5, .. 8 tiles from its center
    for _ in range(30):
        w.step()
    assert not hall.awake and hall not in w._defenses and all(g.hp == g.stats.hp for g in golems)
    w._damage_building(hall, 1.0)
    assert hall.awake and hall in w._defenses
    for _ in range(50):
        w.step()
    taken = [g.stats.hp - g.hp for g in golems]
    # Four beams at once, 70 a hit; the fifth golem is left alone.
    assert taken[4] == 0.0 and len(set(taken[:4])) == 1 and taken[0] > 0 and taken[0] % 70.0 == 0.0
    for _ in range(20):                                   # 2 s more: 4 more hits (one every 0.5 s)
        w.step()
    assert [g.stats.hp - g.hp for g in golems] == [taken[0] + 280.0] * 4 + [0.0]


def test_giga_tesla_wakes_at_51_percent():
    w = th12_world([Placement("builder_hut", 30, 2), Placement("builder_hut", 34, 2)], {"barbarian": 1})
    huts = [b for b in w.buildings if b.stats.name == "builder_hut"]
    w._damage_building(huts[0], 1e9)
    w._damage_building(huts[1], 1e9)
    assert w.destruction_percent == 50 and not w._hall.awake
    w._damage_building(huts[2], 1e9)
    assert w.destruction_percent == 75 and w._hall.awake and w._hall.hp == 7500.0
    assert w.defenses_alive == 1


def test_giga_tesla_death_blast_hits_both_layers():
    w = th12_world([], {"golem": 2, "balloon": 1}, {"golem": 9, "balloon": 8}, hall=(20, 20))
    near = pin(spawn(w, "golem", 22.0, 25.5))          # 3.5 tiles from the center
    air = pin(spawn(w, "balloon", 25.0, 22.0))         # 3 tiles
    far = pin(spawn(w, "golem", 22.0, 26.5))           # 4.5 tiles
    w._damage_building(w._hall, 1e9)
    assert w.town_hall_destroyed
    for _ in range(9):
        w.step()
    assert near.hp == near.stats.hp and air.hp == air.stats.hp
    for _ in range(2):
        w.step()
    assert (near.stats.hp - near.hp, air.stats.hp - air.hp, far.stats.hp - far.hp) == (500.0, 500.0, 0.0)


def test_wall_wrecker_breaks_through_to_the_town_hall_and_lets_out_the_castle_troops():
    walls = [Placement("wall", 26, y, 13) for y in range(18, 28)]
    w = th12_world(walls, {"wall_wrecker": 1}, {"wall_wrecker": 1}, hall=(34, 20),
                   castle_troops=["pekka", ["valkyrie", 7]])
    assert not w.can_deploy("clan_castle", 0, 0)        # they ride in the siege machine
    assert w.deploy("wall_wrecker", 10.0, 22.0)
    ww = w.troops[0]
    piece = next(b for b in w.buildings if b.is_wall and b.y == 22)
    while piece.hp == piece.stats.hp:
        w.step()
    assert piece.stats.hp - piece.hp == 3250.0           # 325 x 10 on a wall
    while ww.hp > 0:
        w.step()
    # It broke apart at the town hall (not lost); the troops come out there, at the end of that tick.
    assert w._hall.core_dist(ww.x, ww.y) < 1.5 and w.troops_lost == 0
    assert [(t.stats.name, t.stats.level) for t in w.troops[1:]] == [("pekka", 8), ("valkyrie", 7)]
    assert all(abs(t.x - ww.x) <= 0.5 + 1e-9 and abs(t.y - ww.y) <= 0.5 + 1e-9 for t in w.troops[1:])
    assert not w.can_deploy("clan_castle", 0, 0)


def test_battle_blimp_bombs_on_its_way_and_crashes_at_the_town_hall():
    w = th12_world([Placement("gold_mine", 14, 21, 15)], {"battle_blimp": 1}, {"battle_blimp": 1}, hall=(30, 20),
                   castle_troops=["minion"])
    mine = next(b for b in w.buildings if b.stats.name == "gold_mine")
    assert w.deploy("battle_blimp", 0.5, 22.0)
    blimp = w.troops[0]
    while blimp.hp > 0:
        w.step()
    w.step()
    hit = mine.stats.hp - mine.hp
    assert hit > 0 and hit % 150.0 == 0.0                 # bombs of 150 at level 1
    # It breaks within reach of the town hall: 700 crash damage to it, which wakes the Giga Tesla.
    assert w._hall.stats.hp - w._hall.hp == 700.0 and w._hall.awake
    assert [t.stats.name for t in w.troops[1:]] == ["minion"] and w.troops_lost == 0


def test_stone_slammer_second_blow_and_release():
    w = th12_world([Placement("cannon", 20, 20, 17), *(Placement("wall", x, 21, 13) for x in (23, 24, 25))],
                   {"stone_slammer": 1}, {"stone_slammer": 1}, castle_troops=["archer"])
    cannon = next(b for b in w.buildings if b.stats.name == "cannon")
    near_wall, mid_wall, far_wall = (b for b in w.buildings if b.is_wall)
    slammer = pin(spawn(w, "stone_slammer", 21.5, 21.5))
    w._troop_attack(slammer, cannon)
    # First blow 1000 plus the second blow at full strength (200) on the cannon.
    assert cannon.stats.hp - cannon.hp == 1200.0
    # The walls are 1.5, 2.5 and 3.5 tiles from the landing spot (the slammer
    # is over the cannon): 200 (full out to 2 tiles), 150 (half way down to the
    # 100 at 3 tiles) and nothing, x25 on walls.
    assert [b.stats.hp - b.hp for b in (near_wall, mid_wall, far_wall)] == [5000.0, 3750.0, 0.0]
    assert w.release_castle() and slammer.hp == 0.0
    w.step()
    assert [t.stats.name for t in w.troops[1:]] == ["archer"] and w.troops_lost == 0


def test_siege_machines_ignore_the_attackers_spells_and_springs_throw_none():
    w = th12_world([Placement("spring_trap", 10, 10, 7)], {"wall_wrecker": 1, "rage_spell": 1, "healing_spell": 1},
                   {"wall_wrecker": 1, "rage_spell": 6, "healing_spell": 9})
    ww = pin(spawn(w, "wall_wrecker", 30.0, 35.0))
    ww.hp -= 1000.0
    w.deploy("rage_spell", 30.0, 35.0)
    w.deploy("healing_spell", 30.0, 35.0)
    for _ in range(10):
        w.step()
    assert ww.damage_mult == 1.0 and ww.hp == ww.stats.hp - 1000.0
    ww.x, ww.y = 10.5, 10.5
    spring = w.traps[0]
    w._check_traps(ww, [spring])
    for _ in range(10):                                   # its 0.6 s fuse
        w.step()
    assert ww.hp > 0 and not ww.ejected
    assert ww.stats.hp - 1000.0 - ww.hp == spring.stats.damage * 0.5


def test_yeti_lets_out_yetimites_as_he_is_hurt_and_the_rest_when_he_falls():
    w = th12_world([], {"yeti": 1}, {"yeti": 2})
    yeti = pin(spawn(w, "yeti", 20.0, 20.0))
    mites = lambda: [t for t in w.troops if t.stats.name == "yetimite"]
    w._damage_troop(yeti, 1199.0)
    w.step()
    assert mites() == []
    w._damage_troop(yeti, 1.0)
    w.step()
    assert len(mites()) == 1
    w._damage_troop(yeti, 1300.0)          # 2500 in all: two more (at 1800 and 2400)
    w.step()
    assert len(mites()) == 3
    w._damage_troop(yeti, 1e9)
    w.step()
    assert len(mites()) == 9 and all(m.stats.level == 2 and m.stats.hp == 350.0 for m in mites())
    assert w.troops_lost == 1


def test_yetimite_damage_multipliers():
    w = th12_world([Placement("cannon", 20, 20, 1), Placement("gold_mine", 25, 20, 1), Placement("army_camp", 30, 20, 1)],
                   {"barbarian": 1})
    mite = stats.troop("yetimite", 1)
    by_name = {b.stats.name: b for b in w.buildings}
    mult = [World._favorite_mult(mite, by_name[n]) for n in ("cannon", "town_hall", "gold_mine", "army_camp")]
    assert mult == [4.0, 2.0, 0.5, 1.0]
    w._damage_building(w._hall, 1.0)                      # awake, the town hall is a defense
    assert World._favorite_mult(mite, w._hall) == 4.0


def test_headhunter_goes_over_walls_for_a_defending_hero_and_poisons_him():
    ring = wall_ring(16, 16, 27, 27, 13)
    w = World([Placement("town_hall", 2, 2, 12), Placement("hero_hall", 20, 20, 6, troops=["barbarian_king"]), *ring],
              {"headhunter": 1}, {"headhunter": 1}, seed=0)
    king = w.defenders[0]
    hh = spawn(w, "headhunter", 10.0, 22.0)
    for _ in range(5):
        w.step()
    assert hh.foe is king
    before = king.hp
    while king.hp == before and hh.hp > 0:
        w.step()
    # 63 x 4 to a hero, then poisoned (220 a second, 22 on the same tick): slower, attacking less often.
    assert before - king.hp == pytest.approx(252.0 + 22.0)
    assert king.slow_attack == 0.55 and king.speed_add == -king.stats.speed * 0.40 and king in w._poisoned


def test_overgrowth_hides_buildings_and_stops_defenses_for_its_duration():
    w = th12_world([Placement("cannon", 20, 20, 1), Placement("gold_mine", 30, 30, 1)],
                   {"archer": 1, "overgrowth_spell": 1}, {"overgrowth_spell": 1})
    cannon, mine = (b for b in w.buildings if b.stats.name in ("cannon", "gold_mine"))
    archer = pin(spawn(w, "archer", 21.5, 25.0))            # in the cannon's range
    w.deploy("overgrowth_spell", 21.5, 21.5)
    assert cannon.hidden and cannon not in w._scored and cannon not in w._defenses and mine in w._scored
    for _ in range(50):
        w.step()
    assert archer.hp == archer.stats.hp and cannon.hp == cannon.stats.hp
    assert archer.target is not cannon
    w._damage_building(cannon, 100.0)
    assert cannon.hp == cannon.stats.hp
    for _ in range(22 * 10 - 50):
        w.step()
    assert cannon.hidden                                  # 22 s at level 1
    w.step()
    assert not cannon.hidden and cannon in w._defenses and cannon in w._scored


def test_castle_troops_are_dropped_by_hand_without_a_siege_machine():
    w = th12_world([], {"archer": 1}, castle_troops=["pekka", "wizard", "wizard"])
    assert w.can_deploy("clan_castle", 0, 0) and w.deploy("clan_castle", 0, 0)
    assert [t.stats.name for t in w.troops] == ["pekka", "wizard", "wizard"]
    assert not w.can_deploy("clan_castle", 0, 0)
    with pytest.raises(ValueError):
        th12_world([], {"archer": 1}, castle_troops=["pekka"] * 3)      # 75 housing space, the castle holds 40
    with pytest.raises(ValueError):
        th12_world([], {"archer": 1}, castle_troops=["wall_wrecker"])


def test_env_and_generator_at_town_hall_12():
    layout = generate_base(12, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["workshop"] == 1 and names["hidden_tesla"] == 5 and names["inferno_tower"] == 3
    env = ClashAttackEnv(th_level=12, army=FULL_ARMIES[12], castle_troops=["pekka", "wizard"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.observation_space["vec"].shape == (len(DEPLOY_TYPES) + len(HERO_TYPES) + 3,)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("yeti", "headhunter", "wall_wrecker", "battle_blimp", "stone_slammer"):
        assert name in GRID_CHANNELS and name in DEPLOY_TYPES
    assert "overgrowth_spell" in DEPLOY_TYPES
    assert env.troop_levels["yeti"] == 2 and env.troop_levels["wall_wrecker"] == 3
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th12_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[12], 12, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[12], 12, "line", 0)
    assert world_digest(w1) == world_digest(w2)



def test_hero_banners_take_their_tiles():
    """A banner overlapping a building (placed before or after it), another
    banner or a trap is refused, as validate_layout and the editor do."""
    base = [Placement("town_hall", 20, 20, 11), Placement("cannon", 10, 10, 10)]
    banner = lambda x, y: Placement("hero_banner", x, y, 1)
    for layout in ([*base, banner(10, 10)], [banner(10, 10), *base], [banner(11, 9), *base],
                   [*base, banner(30, 30), banner(31, 31)], [*base, banner(30, 30), Placement("bomb", 31, 31, 1)],
                   [Placement("bomb", 31, 31, 1), *base, banner(30, 30)]):
        with pytest.raises(ValueError):
            World(layout, {})
    w = World([*base, banner(30, 30), banner(32, 30), Placement("bomb", 34, 30, 1)], {})
    assert len(w.banners) == 2 and len(w.traps) == 1
    for path in sorted(Path(__file__).resolve().parents[1].glob("bases/th1[12]_*.json")):
        assert len(World(load_layout(path), {}).banners) == 3, path.name


# ------------------------------------------------------------- town hall 13

def th13_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 13 base: the town hall (with its Giga Inferno) and a
    builder hut out of the way, plus `extra`."""
    return World([Placement("town_hall", hall[0], hall[1], 13), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 13), **kw)


def test_town_hall_13_data():
    assert 13 in stats.th_levels()
    counts, traps = stats.building_counts(13), stats.trap_counts(13)
    assert [counts[n] for n in ("cannon", "scattershot", "inferno_tower", "x_bow", "eagle_artillery", "wall")] == \
        [7, 2, 3, 4, 1, 300]
    assert [traps[n] for n in ("bomb", "spring_trap", "air_bomb", "giant_bomb", "seeking_air_mine")] == [7, 9, 6, 6, 7]
    assert (stats.camp_capacity(13), stats.spell_capacity(13), stats.hero_slots(13)) == (300, 11, 4)
    assert (stats.siege_capacity(13), stats.castle_capacity(13)) == (1, 45)
    assert [stats.troop_level_at_th(n, 13) for n in ("dragon_rider", "apprentice_warden", "siege_barracks",
                                                      "log_launcher", "recall_spell", "royal_champion",
                                                      "barbarian_king", "grand_warden", "wall_wrecker")] == \
        [2, 2, 4, 4, 2, 25, 75, 50, 4]
    assert [stats.troop_level_at_th(n, 12) for n in ("dragon_rider", "apprentice_warden", "siege_barracks",
                                                      "log_launcher", "recall_spell", "royal_champion")] == [0] * 6
    assert stats.default_guards(13) == ["barbarian_king", "archer_queen", "minion_prince", "grand_warden"]
    hall = stats.building("town_hall", 13)
    assert (hall.hp, hall.dps, hall.attack_speed, hall.max_targets, hall.multi, hall.range) == \
        (8200.0, 220.0, 0.128, 4, True, 10.0)
    assert abs(hall.damage_per_hit - 28.16) < 1e-9
    assert (hall.death_damage, hall.death_radius, hall.death_air, hall.death_slow, hall.death_slow_time) == \
        (700.0, 4.0, True, 0.5, 8.0)
    assert stats.building("town_hall", 12).attack_speed == 0.5 and stats.building("town_hall", 12).death_slow == 0.0
    ss = stats.building("scattershot", 2)
    assert (ss.hp, ss.damage_per_hit, ss.range, ss.min_range, ss.attack_speed, ss.hits_air) == \
        (4200.0, 480.0, 10.0, 3.0, 3.2, True)
    assert (ss.scatter_cone, ss.scatter_inner, ss.scatter_outer, ss.inner_min, ss.outer_max, ss.outer_min) == \
        (90.0, 1.0, 5.0, 360.0, 360.0, 120.0)
    for army in (FULL_ARMIES[13], CHALLENGE_ARMIES[13]):
        assert stats.army_problems(army, 13) == []
    assert stats.army_housing(FULL_ARMIES[13]) == (300, 11)
    dr, aw = stats.troop("dragon_rider", 2), stats.troop("apprentice_warden", 2)
    assert (dr.hp, dr.damage_per_hit, dr.death_damage, dr.death_radius, dr.flying, dr.targets, dr.housing) == \
        (4400.0, 444.0, 800.0, 2.0, True, "defenses", 25)
    assert (aw.hp, aw.aura_hp, aw.aura_radius, aw.support, aw.jumps, aw.housing) == (1650.0, 22.0, 7.0, True, True, 20)
    sb, ll = stats.troop("siege_barracks", 4), stats.troop("log_launcher", 4)
    assert (sb.hp, sb.spawns, sb.lifetime, sb.decay, sb.speed) == (4500.0, (("pekka", 1), ("wizard", 11)), 30.0, 150.0, 0.0)
    assert (ll.hp, ll.damage_per_hit, ll.point_blank, ll.wall_damage_mult, ll.decay, ll.log_range, ll.log_hits) == \
        (5200.0, 600.0, 3200.0, 4.0, 156.0, 20.0, 4)
    rc = stats.hero("royal_champion", 25, 13, (15, 15))
    assert (rc.targets, rc.fights_units, rc.jumps, rc.hits_air, rc.range, rc.speed) == \
        ("defenses", True, True, True, 3.0, 3.0)
    ab = stats.hero_ability("royal_champion", 1, 13, (1, 1))
    assert (ab.recovery, ab.shield_damage, ab.shield_targets) == (1600.0, 1000.0, 4)     # 400 + the royal gem's 1200
    rc1 = stats.hero("royal_champion", 1, 13, (1, 1))
    assert (rc1.hp, rc1.dps) == (2508.0 + 60 + 40, 340.0 + 35)
    assert stats.spell("recall_spell", 2).capacity == 89 and stats.spell("recall_spell", 1).radius == 5.0


def test_giga_inferno_beams_four_units_every_0_128_s():
    w = th13_world([], {"golem": 5}, {"golem": 10}, hall=(20, 20))
    golems = [pin(spawn(w, "golem", 22.0, 26.0 + k)) for k in range(5)]
    w._damage_building(w._hall, 1.0)
    assert w._hall.awake
    while golems[0].hp == golems[0].stats.hp:
        w.step()
    start = [g.hp for g in golems]
    for _ in range(128):                                     # 12.8 s: 100 beam hits of 28.16
        w.step()
    taken = [round(s - g.hp, 6) for s, g in zip(start, golems)]
    assert taken == [2816.0] * 4 + [0.0]


def test_giga_inferno_blast_slows_what_it_hits():
    w = th13_world([], {"golem": 2, "balloon": 1}, {"golem": 10, "balloon": 9}, hall=(20, 20))
    near = pin(spawn(w, "golem", 22.0, 25.5))          # 3.5 tiles from the center
    air = pin(spawn(w, "balloon", 25.0, 22.0))         # 3 tiles
    far = pin(spawn(w, "golem", 22.0, 26.5))           # 4.5 tiles
    w._damage_building(w._hall, 1e9)
    for _ in range(11):
        w.step()
    assert (near.stats.hp - near.hp, air.stats.hp - air.hp, far.stats.hp - far.hp) == (700.0, 700.0, 0.0)
    assert (near.chill, air.chill, far.chill) == (0.5, 0.5, 0.0)
    near.stats = replace(near.stats, speed=1.0)
    assert near.speed == 0.5
    # Its next hit comes twice as late: a golem hits every 2.4 s (24 ticks), slowed every 48.
    assert w._next_fire(near, w._tick) == w._tick + 48
    for _ in range(80):                                # 8 s after the blast it wears off
        w.step()
    assert near.chill == 0.0 and near.speed == 1.0


def test_giga_inferno_slow_gets_through_the_eternal_tome():
    w = th13_world([], {"golem": 1}, {"golem": 10}, hall=(20, 20))
    g = pin(spawn(w, "golem", 22.0, 25.5))
    g.immune = 10_000
    w._damage_building(w._hall, 1e9)
    for _ in range(11):
        w.step()
    assert g.hp == g.stats.hp and g.chill == 0.5


def test_scattershot_cone_behind_its_target():
    from clashrl.world import Projectile
    w = th13_world([Placement("scattershot", 10, 20, 2)], {"golem": 6, "balloon": 1}, {"golem": 10, "balloon": 9})
    ss = next(b for b in w.buildings if b.stats.name == "scattershot")      # center (11.5, 21.5)
    tgt = pin(spawn(w, "golem", 17.5, 21.5))
    behind_half = pin(spawn(w, "golem", 18.0, 21.5))       # 0.5 behind: half way from 480 to 360
    behind_3 = pin(spawn(w, "golem", 20.5, 21.5))          # 3 behind: half way from 360 to 120
    edge = pin(spawn(w, "golem", 19.5, 23.6))              # 2 behind, 2.1 aside: just outside the 90 degree cone
    beside = pin(spawn(w, "golem", 17.5, 22.5))            # beside the target
    front = pin(spawn(w, "golem", 16.5, 21.5))             # in front of it
    air = pin(spawn(w, "balloon", 18.0, 21.5))             # behind, but in the air
    p = Projectile(id=1, kind="scattershot", x=ss.cx, y=ss.cy, target_x=tgt.x, target_y=tgt.y, speed=5.0,
                   damage=480.0, splash=5.0, homing=True, target=tgt, air=False, source=ss, cone=True)
    w._impact(p)
    lost = [round(t.stats.hp - t.hp, 6) for t in (tgt, behind_half, behind_3, edge, beside, front, air)]
    assert lost == [480.0, 420.0, 240.0, 0.0, 0.0, 0.0, 0.0]


def test_scattershot_does_not_shoot_inside_three_tiles():
    w = th13_world([Placement("scattershot", 10, 20, 1)], {"golem": 1}, {"golem": 10})
    g = pin(spawn(w, "golem", 13.5, 21.5))                 # 2 tiles from its center
    for _ in range(100):
        w.step()
    assert g.hp == g.stats.hp
    g.x = 16.0                                             # 4.5 tiles
    for _ in range(100):
        if g.hp < g.stats.hp:
            break
        w.step()
    assert g.stats.hp - g.hp == 400.0


def test_royal_champion_seeking_shield_goes_defense_to_defense():
    extra = [Placement("cannon", 10, 10, 19), Placement("archer_tower", 16, 10, 19), Placement("mortar", 22, 10, 13),
             Placement("gold_mine", 28, 10, 15), Placement("wall", 13, 20, 14)]
    w = th13_world(extra, {"royal_champion": 1}, {"royal_champion": 1}, hall=(36, 30))
    rc = pin(spawn(w, "royal_champion", 8.0, 11.5))
    cannon, tower, mortar, mine = (next(b for b in w.buildings if b.stats.name == n)
                                   for n in ("cannon", "archer_tower", "mortar", "gold_mine"))
    hp_before = rc.hp = 100.0
    assert w.use_ability("royal_champion")
    # Cannon (nearest to her), then the archer tower and mortar along the row, then the
    # awake-less town hall is not a defense: the gold mine is the nearest building left.
    assert w.shield_hits == [(0, rc.id, [("building", cannon.id), ("building", tower.id), ("building", mortar.id),
                                        ("building", mine.id)])]
    assert [b.stats.hp - b.hp for b in (cannon, tower, mortar, mine)] == [1000.0] * 4
    assert rc.hp == hp_before + 1600.0


def test_royal_champion_takes_on_a_defending_unit_like_a_troop_with_no_favourite():
    w = th13_world([Placement("cannon", 30, 30, 19), Placement("clan_castle", 10, 20, 9, troops=["pekka"])],
                   {"royal_champion": 1, "golem": 1}, {"royal_champion": 1, "golem": 10}, hall=(36, 2))
    pin(spawn(w, "golem", 11.5, 30.0))                    # brings the pekka out
    for _ in range(20):
        w.step()
    assert w.defenders
    pekka = w.defenders[0]
    # Nearer to her than any building: she goes for it (a balloon, also after defenses, would not).
    rc = spawn(w, "royal_champion", pekka.x - 2.0, pekka.y)
    w.step()
    assert rc.foe is pekka and rc.target is None


def test_apprentice_warden_auras_do_not_add_up_and_leave_out_siege_machines():
    w = th13_world([], {"apprentice_warden": 2, "golem": 1, "wall_wrecker": 1},
                   {"apprentice_warden": 1, "golem": 10, "wall_wrecker": 1}, hall=(36, 36))
    a1 = pin(spawn(w, "apprentice_warden", 10.0, 10.0))
    a2 = pin(spawn(w, "apprentice_warden", 14.0, 10.0))
    g = pin(spawn(w, "golem", 12.0, 10.0))
    ww = pin(spawn(w, "wall_wrecker", 12.0, 11.0))
    w._apprentice_aura()
    # 20 % of the golem's 8200 (two auras do not add up); each warden gets it from the other one.
    assert (g.ward, a1.ward, a2.ward, ww.ward) == (1640.0, 300.0, 300.0, 0.0)
    w._damage_troop(g, 1000.0)
    assert (g.hp, g.ward) == (8200.0, 640.0)
    g.x = 20.5                                            # 6.5 from a2, 10.5 from a1: still one aura
    w._apprentice_aura()
    assert g.ward == 640.0
    g.x = 30.0
    w._apprentice_aura()
    assert g.ward == 0.0 and g not in w._warded


def test_apprentice_aura_and_life_gem_give_the_larger_bonus():
    levels = {"grand_warden": 20, "life_gem": 12, "giant": 8, "golem": 10, "apprentice_warden": 1}
    w = th13_world([], {"grand_warden": 1, "apprentice_warden": 1, "giant": 1, "golem": 1}, levels, hall=(36, 36))
    pin(spawn(w, "grand_warden", 10.0, 10.0))
    pin(spawn(w, "apprentice_warden", 10.0, 12.0))
    giant = pin(spawn(w, "giant", 11.0, 11.0))
    golem = pin(spawn(w, "golem", 9.0, 11.0))
    w.step()
    # Giant: the life gem's 1010 beats 20 % of 1500. Golem: the gem gives 1010, the
    # apprentice 1640 of 8200, so 630 more on top of the gem's.
    assert (giant.shield, giant.ward) == (1010.0, 0.0)
    assert (golem.shield, golem.ward) == (1010.0, 630.0)


def test_siege_barracks_lets_out_its_troops_and_the_castle_troops():
    w = th13_world([], {"siege_barracks": 1}, {"siege_barracks": 1, "pekka": 9, "wizard": 11}, hall=(36, 36),
                   castle_troops=["valkyrie"])
    assert w.deploy("siege_barracks", 5.0, 5.0)
    sb = w.troops[0]
    assert w.castle_carrier == sb.id
    names = lambda: [(t.stats.name, t.stats.level) for t in w.troops[1:]]
    w.step()
    assert names() == [("pekka", 9)]                   # at once
    w.troops[1].hp = 0.0                               # keep the field quiet
    while len(w.troops) < 3:
        w.step()
    assert w._tick == 44                               # 30 s / 7 units: the next one on tick 43 (4.3 s)
    assert abs(sb.hp - (3300.0 - 11.0 * 44)) < 1e-6    # it loses 3300 / 30 a second, 11 a tick
    while sb.hp > 0:
        w.step()
    assert w.time == 30.0 and w.siege_breaks == [(299, sb.id)]       # its time ran out: a break, not lost
    assert Counter(t.stats.name for t in w.troops[1:]) == Counter({"pekka": 1, "wizard": 6, "valkyrie": 1})


def test_log_launcher_rolls_logs_through_buildings_and_walls():
    extra = [Placement("wall", 20, 30, 14), Placement("gold_mine", 19, 25, 15), Placement("cannon", 19, 21, 19),
             Placement("elixir_collector", 19, 17, 15), Placement("archer_tower", 19, 13, 19),
             Placement("army_camp", 19, 8, 11)]
    w = th13_world(extra, {"log_launcher": 1}, {"log_launcher": 1}, hall=(19, 2))
    wall, mine, cannon, coll, tower, camp = (next(b for b in w.buildings if b.stats.name == n) for n in
                                             ("wall", "gold_mine", "cannon", "elixir_collector", "archer_tower",
                                              "army_camp"))
    assert w.deploy("log_launcher", 20.5, 33.0)
    ll = w.troops[0]
    w.step()
    # One log at once: the wall piece (420 x 4, not counted), then four buildings; the camp is safe.
    assert w.logs == [(0, ll.id, [wall.id, mine.id, cannon.id, coll.id, tower.id])]
    assert [b.stats.hp - b.hp for b in (wall, mine, cannon, coll, tower, camp)] == [1680.0] + [420.0] * 4 + [0.0]
    assert abs(ll.hp - (4000.0 - 15.6)) < 1e-9
    # It rolls up to the wall piece and stops there: the next log's point-blank blast takes 2900 x 4 off it.
    while wall.hp > 0:
        w.step()
    assert w._tick == 31 and wall.hp == 0.0              # the second log, on tick 30 (3 s)


def test_recall_spell_takes_units_back_with_their_hit_points():
    w = th13_world([], {"royal_champion": 1, "pekka": 3, "wizard": 2, "siege_barracks": 1, "recall_spell": 1},
                   {"royal_champion": 1, "pekka": 9, "wizard": 11, "recall_spell": 1}, hall=(36, 36))
    rc = pin(spawn(w, "royal_champion", 10.0, 10.0))
    pk = [pin(spawn(w, "pekka", 10.0 + k, 11.0)) for k in range(3)]
    wz = [pin(spawn(w, "wizard", 11.0, 9.0 + k)) for k in range(2)]
    sb = pin(spawn(w, "siege_barracks", 9.0, 9.0))
    rc.hp, pk[1].hp = 1000.0, 500.0
    assert w.use_ability("royal_champion")
    assert w.deploy("recall_spell", 10.0, 10.0)
    # 83 housing space: the champion (25), two pekkas (25 each), then the two wizards (4 each);
    # the third pekka does not fit, and the siege barracks is never recalled.
    assert w.recalls == [(0, [rc.id, pk[0].id, pk[1].id, wz[0].id, wz[1].id])]
    assert w.army_left["royal_champion"] == 1 and w.army_left["pekka"] == 2 and w.army_left["wizard"] == 2
    assert pk[2].hp > 0 and sb.hp > 0 and rc.hp == 0.0
    assert w.deploy("pekka", 30, 30) and w.deploy("pekka", 30, 31)
    assert [t.hp for t in w.troops[-2:]] == [pk[0].stats.hp, 500.0]
    assert w.deploy("royal_champion", 30, 32)
    rc2 = w.troops[-1]
    assert rc2.hp == 2600.0 and rc2.ability_used and not w.use_ability("royal_champion")
    assert w.troops_lost == 0


def test_env_hero_modes():
    env = ClashAttackEnv(th_level=11, army={"grand_warden": 1, "barbarian": 5}, hero_modes={"grand_warden": "air",
                                                                                          "royal_champion": "air"})
    assert env.hero_modes == {"grand_warden": "air"}
    env.reset(seed=0)
    assert env.world.hero_modes == {"grand_warden": "air"}
    with pytest.raises(ValueError):
        ClashAttackEnv(th_level=11, army={"grand_warden": 1}, hero_modes={"grand_warden": "underground"})


def test_castle_carrier_and_siege_breaks():
    w = th12_world([], {"wall_wrecker": 1}, {"wall_wrecker": 1}, hall=(34, 20), castle_troops=["pekka"])
    assert w.castle_carrier is None and w.siege_breaks == []
    w.deploy("wall_wrecker", 10.0, 22.0)
    ww = w.troops[0]
    assert w.castle_carrier == ww.id
    while ww.hp > 0:
        w.step()
    assert w.siege_breaks == [(w._tick - 1, ww.id)] and w.castle_carrier == ww.id
    # Destroyed on the way: a kill, not a break.
    w = th12_world([], {"wall_wrecker": 1}, {"wall_wrecker": 1}, hall=(34, 20), castle_troops=["pekka"])
    w.deploy("wall_wrecker", 10.0, 22.0)
    w._damage_troop(w.troops[0], 1e9)
    assert w.siege_breaks == [] and w.troops_lost == 1



# ------------------------------------------------------------- town hall 14

def th14_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 14 base: the town hall (with its Giga Inferno) and a plain
    builder hut out of the way, plus `extra`."""
    return World([Placement("town_hall", hall[0], hall[1], 14), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 14), **kw)


def named(w, name):
    return next(b for b in w.buildings if b.stats.name == name)


def test_town_hall_14_data():
    assert 14 in stats.th_levels()
    counts, traps = stats.building_counts(14), stats.trap_counts(14)
    assert [counts[n] for n in ("pet_house", "builder_hut", "scattershot", "cannon", "wall")] == [1, 5, 2, 7, 325]
    assert traps == {"bomb": 8, "spring_trap": 9, "air_bomb": 7, "giant_bomb": 7, "seeking_air_mine": 8,
                     "skeleton_trap": 4, "tornado_trap": 1}
    assert (stats.camp_capacity(14), stats.spell_capacity(14), stats.hero_slots(14)) == (300, 11, 4)
    assert (stats.siege_capacity(14), stats.castle_capacity(14)) == (1, 45)
    assert [stats.troop_level_at_th(n, 14) for n in ("electro_titan", "druid", "flame_flinger", "ice_block_spell",
                                                      "barbarian_king", "grand_warden", "royal_champion",
                                                      "wall_breaker", "recall_spell")] == [2, 2, 4, 2, 85, 60, 30, 10, 3]
    assert [stats.troop_level_at_th(n, 13) for n in ("electro_titan", "druid", "flame_flinger",
                                                      "ice_block_spell")] == [0] * 4
    assert [stats.pet_level_at_th(n, 14) for n in stats.pet_names()] == [10] * 4 + [0] * 8    # TH15-18 pets last
    assert [stats.pet_level_at_th(n, 13) for n in stats.pet_names()] == [0] * len(stats.pet_names())
    hall = stats.building("town_hall", 14)
    assert (hall.hp, hall.dps, hall.attack_speed, hall.max_targets, hall.death_damage, hall.death_slow,
            hall.death_slow_time, hall.death_poison) == (8900.0, 280.0, 0.128, 4, 900.0, 0.5, 12.0, 180.0)
    hut1, hut4 = stats.building("builder_hut", 1), stats.building("builder_hut", 4)
    assert (hut1.is_defense, hut1.dps, hut1.repair) == (False, 0.0, 0.0)
    assert (hut4.is_defense, hut4.hp, hut4.dps, hut4.damage_per_hit, hut4.range, hut4.hits_air, hut4.repair,
            hut4.repair_range, hut4.repair_speed, hut4.builder_speed) == \
        (True, 1600.0, 120.0, 48.0, 7.0, True, 70.0, 7.0, 0.75, 2.5)
    assert "builder_hut" in stats.defense_names() and stats.building("pet_house", 4).hp == 1000.0
    et, dr, bear = stats.troop("electro_titan", 2), stats.troop("druid", 2), stats.troop("bear", 2)
    assert (et.hp, et.damage_per_hit, et.aura_damage, et.aura_radius, et.aura_speed, et.housing, et.hits_air) == \
        (7700.0, 300.0, 40.0, 3.5, 0.4, 32, True)
    assert (dr.hp, dr.heal, dr.heal_hero, dr.heal_chain, dr.heal_bounce, dr.transform_after, dr.transforms_into,
            dr.jumps, dr.housing) == (1400.0, 85.0, 89.25, 4, 3.0, 30.0, "bear", True, 16)
    assert (bear.hp, bear.dps, bear.targets, bear.jumps, bear.summoned_only) == (2000.0, 160.0, "defenses", False, True)
    ff = stats.troop("flame_flinger", 4)
    assert (ff.hp, ff.damage_per_hit, ff.fire_dps, ff.burst, ff.attack_speed, ff.range, ff.decay, ff.fire_time,
            ff.siege, ff.targets) == (2000.0, 300.0, 120.0, 3, 5.0, 11.0, 17.0, 22.0, True, "defenses")
    ib = stats.spell("ice_block_spell", 2)
    assert (ib.block_time, ib.reduction, ib.radius, ib.housing, ib.dark_spell_factory) == (7.0, 0.88, 5.0, 1, 7)
    lassi, owl, yak, uni = (stats.troop(n, 10) for n in ("lassi", "electro_owl", "mighty_yak", "unicorn"))
    assert (lassi.hp, lassi.dps, lassi.pet_radius, lassi.jumps) == (3700.0, 260.0, 2.5, True)
    assert (owl.hp, owl.flying, owl.chain_targets, owl.chain_decay, owl.triggers_traps) == (2500.0, True, 2, 0.2, False)
    assert (yak.hp, yak.wall_damage_mult, yak.pet_radius, yak.rage_time, yak.rage_mult, yak.rage_speed, yak.windup) == \
        (5550.0, 20.0, 7.0, 8.0, 1.7, 2.0, 0.5)
    assert (uni.hp, uni.heal, uni.range, uni.jumps, uni.dps) == (1950.0, 70.0, 2.5, True, 0.0)
    assert stats.default_pets(14, ["barbarian_king", "archer_queen", "grand_warden", "royal_champion"]) == \
        {"barbarian_king": "mighty_yak", "archer_queen": "unicorn", "grand_warden": "electro_owl",
         "royal_champion": "lassi"}
    assert stats.default_pets(14, ["minion_prince", "archer_queen"]) == {"archer_queen": "unicorn",
                                                                         "minion_prince": "lassi"}
    assert stats.default_pets(13, ["barbarian_king"]) == {}
    for army in (FULL_ARMIES[14], CHALLENGE_ARMIES[14]):
        assert stats.army_problems(army, 14) == []
    assert stats.army_housing(FULL_ARMIES[14]) == (300, 11)


def test_builder_repairs_damaged_buildings_near_his_hut():
    extra = [Placement("builder_hut", 20, 20, 2), Placement("gold_storage", 24, 20, 14),
             Placement("wall", 20, 27, 14), Placement("elixir_storage", 30, 20, 14)]
    w = th14_world(extra, {"barbarian": 1})
    hut, near, far, wall = (named(w, n) for n in ("builder_hut", "gold_storage", "elixir_storage", "wall"))
    hut = next(b for b in w.buildings if b.stats.name == "builder_hut" and b.stats.level == 2)
    assert hut in w._defenses and len(w.builders) == 1          # the level 1 hut has no builder
    assert (near.dist_to(hut.cx, hut.cy), far.dist_to(hut.cx, hut.cy)) == (3.0, 9.0)
    for b in (near, far, wall):
        b.hp -= 500.0
    for _ in range(60):
        w.step()
    # He walks 2 tiles at 2.5 a second (8 ticks), then repairs 37.5 (50 x 0.75) every 0.75 s from
    # one interval after he got there; the far storage (out of his 7 tiles) and walls are never repaired.
    assert w.repairs == [(t, hut.id, near.id, 37.5) for t in (15, 22, 30, 37, 45, 52)]
    assert (near.stats.hp - near.hp, far.stats.hp - far.hp, wall.stats.hp - wall.hp) == (275.0, 500.0, 500.0)
    assert (w.builders[0].x, w.builders[0].y) == (23.0, 21.0)
    # His hut falls: no more repairs.
    w._damage_building(hut, 1e9)
    for _ in range(30):
        w.step()
    assert len(w.repairs) == 6 and w.builders == []


def test_builder_hut_level_2_shoots_and_is_a_defense_target():
    w = th14_world([Placement("builder_hut", 20, 20, 2), Placement("gold_mine", 30, 20, 1)], {"giant": 1})
    hut = next(b for b in w.buildings if b.stats.name == "builder_hut" and b.stats.level == 2)
    g = spawn(w, "giant", 21.0, 30.0)
    w.step()
    assert g.target is hut                       # giants go for defenses
    while g.hp == g.stats.hp:
        w.step()
    assert g.stats.hp - g.hp == 32.0             # one bolt of 32 (80 a second, every 0.4 s)


def test_giga_inferno_14_leaves_a_poison_cloud():
    w = th14_world([], {"golem": 2, "barbarian_king": 1}, {"golem": 11, "barbarian_king": 85}, hall=(20, 20),
                   pets={})
    near = pin(spawn(w, "golem", 22.0, 25.5))          # 3.5 tiles from the center
    far = pin(spawn(w, "golem", 22.0, 26.5))           # 4.5 tiles
    king = pin(spawn(w, "barbarian_king", 22.0, 18.0))  # 4 tiles
    w._damage_building(w._hall, 1e9)
    taken = []
    for _ in range(200):
        w.step()
        taken.append((near.stats.hp - near.hp, king.stats.hp - king.hp))
    # The blast (900) on tick 10, and the cloud's first pulse with it. Every 0.4 s in the cloud adds
    # 18 a second (180 over the poison spell's 4 s ramp): 7.2 x (1 + ... + 10) = 396 in the first 4 s,
    # then 180 a second until 6 s after the cloud's last pulse (tick 130): 14 s more, 2520.
    assert taken[9] == (0.0, 0.0)
    assert abs(taken[10][0] - (900.0 + 1.8)) < 1e-9
    assert abs(taken[49][0] - (900.0 + 396.0)) < 1e-6
    assert abs(taken[189][0] - (900.0 + 396.0 + 2520.0)) < 1e-6 and taken[199][0] == taken[189][0]
    assert abs(taken[189][1] - (900.0 + (396.0 + 2520.0) / 2)) < 1e-6      # a hero takes half the poison
    assert far.hp == far.stats.hp
    assert near.chill == 0.0 and w._clouds == [] and w._toxic == []
    w2 = th14_world([], {"golem": 1}, {"golem": 11}, hall=(20, 20))
    g = pin(spawn(w2, "golem", 22.0, 25.5))
    w2._damage_building(w2._hall, 1e9)
    for _ in range(80):
        w2.step()
    assert g.chill == 0.5                               # slowed while the poison works


def test_electro_titan_aura_hits_buildings_around_her_every_0_4_s():
    extra = [Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 20, 24, 15),
             Placement("wall", 25, 21, 1), Placement("gold_storage", 20, 30, 14)]
    w = th14_world(extra, {"electro_titan": 1}, {"electro_titan": 1})
    et = pin(spawn(w, "electro_titan", 23.6, 21.5))
    mine, coll, wall, far = (named(w, n) for n in ("gold_mine", "elixir_collector", "wall", "gold_storage"))
    assert (round(mine.dist_to(et.x, et.y), 6), round(wall.dist_to(et.x, et.y), 6)) == (0.6, 1.4)
    for _ in range(14):                                 # ticks 0, 4, 8, 12; her whip's first hit is at 1.5 s
        w.step()
    assert [b.stats.hp - b.hp for b in (mine, coll, wall, far)] == [120.0, 120.0, 0.0, 0.0]
    w.step()
    assert mine.stats.hp - mine.hp == 120.0
    w.step()                                            # tick 15: the 1.5 s wind-up over, the whip (270)
    assert mine.stats.hp - mine.hp == 390.0


def test_druid_heals_in_a_chain_then_turns_into_a_bear():
    w = th14_world([], {"druid": 1, "pekka": 5, "barbarian_king": 1}, {"druid": 1, "pekka": 1, "barbarian_king": 85},
                   hall=(36, 36), pets={})
    pk = [pin(spawn(w, "pekka", 10.0 + 2 * k, 10.0)) for k in range(5)]
    king = pin(spawn(w, "barbarian_king", 10.0, 12.0))
    for u in pk + [king]:
        u.hp -= 1000.0
    dr = pin(spawn(w, "druid", 10.0, 14.0))
    w.step()
    # The king is nearest (84, a hero's rate), then the nearest hurt unit within 3 tiles, 4 in all.
    assert [u.stats.hp - u.hp for u in pk] == [920.0, 920.0, 920.0, 1000.0, 1000.0]
    assert king.stats.hp - king.hp == 916.0
    assert w.heal_chains == [(0, dr.id, [king.id, pk[0].id, pk[1].id, pk[2].id])]    # who, in chain order
    for _ in range(10):
        w.step()
    assert [u.stats.hp - u.hp for u in pk] == [840.0, 840.0, 840.0, 1000.0, 1000.0]
    while dr.hp > 0:
        w.step()
    bear = w.troops[-1]
    assert w.transforms == [(300, dr.id, bear.id)] and w._tick == 301          # 30 s after he was dropped
    assert (bear.stats.name, bear.stats.level, bear.hp) == ("bear", 1, 1900.0) and w.troops_lost == 0
    # Killed first, he turns at once; thrown by a spring trap, he does not.
    w = th14_world([], {"druid": 2}, {"druid": 1}, hall=(36, 36))
    a = pin(spawn(w, "druid", 10.0, 10.0))
    w._damage_troop(a, 1e9)
    assert w.troops[-1].stats.name == "bear" and w.troops_lost == 0
    w = th14_world([Placement("spring_trap", 10, 20, 9)], {"druid": 1, "pekka": 1}, {"druid": 1}, hall=(36, 36))
    hurt = pin(spawn(w, "pekka", 10.5, 27.0))
    hurt.hp -= 100.0
    b = spawn(w, "druid", 10.5, 17.0)            # walks over the trap towards the pekka
    while b.hp > 0:
        w.step()
    assert b.ejected and w.transforms == [] and w.troops_lost == 1


def test_ice_block_freezes_and_shields_the_units_inside():
    w = th14_world([Placement("cannon", 20, 20, 20)], {"pekka": 2, "ice_block_spell": 1},
                   {"pekka": 1, "ice_block_spell": 1})
    a = spawn(w, "pekka", 21.5, 27.0)
    b = spawn(w, "pekka", 10.0, 10.0)
    cannon = named(w, "cannon")
    for _ in range(10):
        w.step()
    assert cannon.target is a and a.hp == a.stats.hp
    assert w.deploy("ice_block_spell", a.x, a.y)
    pos, hp, c0 = (a.x, a.y), a.hp, cannon.hp
    for _ in range(70):
        w.step()
    # 7 s standing still and not hitting; the cannon's 9 shots of 120 do 14 % of their damage.
    assert (a.x, a.y) == pos and cannon.hp == c0
    assert abs((hp - a.hp) - 9 * 120.0 * 0.14) < 1e-6
    assert a.block_until == 80 and b.block_until == 0
    for _ in range(30):
        w.step()
    assert cannon.hp < c0


def test_flame_flinger_bursts_and_sets_fires():
    extra = [Placement("cannon", 20, 20, 20), Placement("gold_mine", 23, 20, 15), Placement("wall", 21, 23, 1)]
    w = th14_world(extra, {"flame_flinger": 1}, {"flame_flinger": 1})
    ff = spawn(w, "flame_flinger", 21.5, 34.0)
    cannon, mine, wall = (named(w, n) for n in ("cannon", "gold_mine", "wall"))
    for _ in range(26):
        w.step()
    # It stops 11 tiles off; the first shot lands on the cannon's center on tick 22: 225 to everything
    # within 1.5 tiles, then its fire burns 80 a second (8 a tick) from that tick on.
    assert w.flings[0] == (22, ff.id, 21.5, 21.5)
    assert [b.stats.hp - b.hp for b in (cannon, mine)] == [225.0 + 4 * 8.0] * 2
    assert wall.hp == 0.0
    for _ in range(50):
        w.step()
    assert [f[0] for f in w.flings] == [22, 27, 32, 72]       # bursts of 3, 0.5 s apart, every 5 s
    assert abs(ff.hp - (1700.0 - 17.0 * 7.6)) < 1e-6          # 17 a second


def test_pets_come_down_with_their_heroes():
    extra = [Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 30, 20, 15)]
    w = th14_world(extra, {"barbarian_king": 1, "recall_spell": 1})
    assert w.pets == {"barbarian_king": "mighty_yak"}
    assert w.deploy("barbarian_king", 21, 30)
    king, yak = w.troops
    assert (yak.stats.name, yak.stats.level, yak.owner, king.pet) == ("mighty_yak", 10, king, yak)
    assert (yak.x, yak.y) == (king.x, king.y) and w.deployed_weight == 25      # the eagle does not count it
    for _ in range(30):
        w.step()
    assert king.target is named(w, "gold_mine") and yak.target is king.target
    w._damage_troop(king, 1e9)
    # Its hero knocked out: the yak is enraged for 8 s, 70 % more damage, 2 tiles a second faster.
    assert (yak.damage_mult, yak.speed_add, yak.boost_until) == (1.7, 2.0, 110)
    # A pet stays near its hero: L.A.S.S.I goes for the champion's target only within 2.5 tiles of him.
    w = th14_world([Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 20, 26, 15)],
                   {"royal_champion": 1}, pets={"royal_champion": "lassi"})
    assert w.deploy("royal_champion", 21, 34)
    rc, lassi = w.troops
    lassi.x, lassi.y = 21.5, 24.5
    rc.target = named(w, "gold_mine")
    rc.x, rc.y = 21.5, 31.0
    w._search(lassi)
    assert lassi.target is named(w, "elixir_collector")       # the mine is 8 tiles from him, the collector 2
    # The electro owl goes for his hero's target; the unicorn heals her hero.
    w = th14_world([Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 20, 24, 15)],
                   {"grand_warden": 1, "archer_queen": 1}, {"archer_queen": 1})
    assert w.deploy("grand_warden", 21, 34) and w.deploy("archer_queen", 30, 34)
    gw, owl, q, uni = w.troops
    assert (owl.stats.name, uni.stats.name) == ("electro_owl", "unicorn")
    pin(q).hp -= 300.0
    for _ in range(20):
        w.step()
    assert owl.target is gw.target is not None
    assert q.stats.hp - q.hp == 300.0 - 2 * 70.0             # 70 on ticks 0 and 10
    # None asked for, none brought; below town hall 14, none by default.
    assert th14_world([], {"barbarian_king": 1}, pets={}).pets == {}
    assert th13_world([], {"barbarian_king": 1}).pets == {}
    with pytest.raises(ValueError):
        th14_world([], {"barbarian_king": 1}, pets={"barbarian_king": "dragon"})


def test_a_pet_that_walls_stop_does_not_follow_a_hero_that_flies():
    # Which pets walls stop: the yak (and the town hall 15+ walkers); not the
    # owl (flies), L.A.S.S.I and the unicorn (jump walls) or diggy (burrows).
    assert [p for p in stats.pet_names() if stats.pet_walled(p)] == \
        ["mighty_yak", "frosty", "poison_lizard", "spirit_fox"]
    assert stats.hero_flies("minion_prince") and stats.hero_flies("dragon_duke")
    assert not stats.hero_flies("grand_warden") and stats.hero_flies("grand_warden", {"grand_warden": "air"})
    # No king: the recommended pairs would leave the yak to the minion prince.
    # It goes to a hero that walks instead (the champion: the queen keeps her
    # unicorn, and L.A.S.S.I jumps the walls under the prince).
    air = ["grand_warden", "minion_prince", "archer_queen", "royal_champion"]
    assert stats.default_pets(14, air, {"grand_warden": "air"}) == {
        "grand_warden": "electro_owl", "minion_prince": "lassi", "archer_queen": "unicorn",
        "royal_champion": "mighty_yak"}
    assert stats.default_pets(14, air) == stats.default_pets(14, air, {"grand_warden": "air"})
    # Three heroes, four pets: the yak stays home rather than fly with one.
    assert stats.default_pets(14, ["minion_prince", "grand_warden", "archer_queen"], {"grand_warden": "air"}) \
        == {"minion_prince": "lassi", "grand_warden": "electro_owl", "archer_queen": "unicorn"}
    # Only fliers: the yak goes to one of them all the same (a pet for every hero first).
    assert sorted(stats.default_pets(14, ["minion_prince", "grand_warden"], {"grand_warden": "air"}).values()) \
        == ["electro_owl", "lassi"]
    assert sorted(stats.default_pets(14, ["minion_prince", "grand_warden", "dragon_duke"],
                                     {"grand_warden": "air"}).values()) == ["electro_owl", "lassi", "unicorn"]
    # With the king, nothing changes: the recommended pairs, the prince the pet left.
    assert stats.default_pets(14, ["grand_warden", "barbarian_king", "minion_prince", "archer_queen"]) == {
        "grand_warden": "electro_owl", "barbarian_king": "mighty_yak", "archer_queen": "unicorn",
        "minion_prince": "lassi"}
    # More heroes than pets: the first in order without a recommended pet goes without.
    five = ["barbarian_king", "archer_queen", "grand_warden", "royal_champion", "minion_prince"]
    assert "minion_prince" not in stats.default_pets(14, five) and len(stats.default_pets(14, five)) == 4
    # The world gives the pets by the heroes' modes.
    w = th14_world([], {h: 1 for h in air}, hero_modes={"grand_warden": "air"})
    assert w.pets["minion_prince"] == "lassi" and w.pets["royal_champion"] == "mighty_yak"
    # The pairings refining tries: the default first, then swaps and trades
    # for spare pets, none with more walled pets behind fliers than it has.
    opts = stats.pet_pairings(15, air, {"grand_warden": "air"})
    assert opts[0] == stats.default_pets(15, air, {"grand_warden": "air"})
    assert len(opts) == len({tuple(sorted(o.items())) for o in opts}) > 5
    assert any(o["minion_prince"] == "diggy" for o in opts)
    for o in opts:
        assert len(set(o.values())) == len(o)
        assert not any(stats.pet_walled(p) for h, p in o.items() if stats.hero_flies(h, {"grand_warden": "air"}))
    assert stats.pet_pairings(13, air) == [{}]


def test_env_and_generator_at_town_hall_14():
    layout = generate_base(14, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["pet_house"] == 1 and names["builder_hut"] == 5
    env = ClashAttackEnv(th_level=14, army=FULL_ARMIES[14], castle_troops=["pekka"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("electro_titan", "druid", "flame_flinger", "builder_hut_hp"):
        assert name in GRID_CHANNELS
    assert "ice_block_spell" in DEPLOY_TYPES and "lassi" not in DEPLOY_TYPES and "bear" not in DEPLOY_TYPES
    assert env.troop_levels["electro_titan"] == 2 and env.troop_levels["flame_flinger"] == 4
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    assert set(env.world.pets.values()) == {"mighty_yak", "unicorn", "electro_owl", "lassi"}
    assert ClashAttackEnv(th_level=14, army=FULL_ARMIES[14], pets={}).reset(seed=0) is not None
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th14_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[14], 14, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[14], 14, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------ town hall 15

def th15_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 15 base: the town hall (with its Giga Inferno) and a plain
    builder hut out of the way, plus `extra`. No pets unless asked for."""
    kw.setdefault("pets", {})
    return World([Placement("town_hall", hall[0], hall[1], 15), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 15), **kw)


def test_town_hall_15_data():
    assert 15 in stats.th_levels()
    counts, traps = stats.building_counts(15), stats.trap_counts(15)
    assert [counts[n] for n in ("spell_tower", "monolith", "pet_house", "builder_hut", "cannon", "wall")] == \
        [2, 1, 1, 5, 7, 325]
    assert traps == stats.trap_counts(14)
    assert (stats.camp_capacity(15), stats.spell_capacity(15), stats.hero_slots(15)) == (320, 11, 4)
    assert (stats.siege_capacity(15), stats.castle_capacity(15)) == (1, 50)
    names = ("root_rider", "furnace", "battle_drill", "revive_spell", "angry_spell", "dragon_duke")
    assert [stats.troop_level_at_th(n, 15) for n in names] == [2, 2, 4, 2, 1, 10]
    assert [stats.troop_level_at_th(n, 14) for n in names] == [0] * 6
    assert [stats.pet_level_at_th(n, 15) for n in ("frosty", "diggy", "poison_lizard", "phoenix", "lassi",
                                                   "mighty_yak", "unicorn")] == [10, 10, 10, 10, 15, 15, 10]
    assert stats.pet_level_at_th("lassi", 14) == 10 and stats.pet_level_at_th("phoenix", 14) == 0
    th = stats.building("town_hall", 15)
    assert (th.hp, th.dps, th.death_damage, th.death_radius, th.death_poison) == (9600.0, 300.0, 1000.0, 4.5, 180.0)
    rage, poison, invis = (stats.building("spell_tower", 3, m) for m in ("rage", "poison", "invisibility"))
    assert (rage.range, rage.spell_radius, rage.duration, rage.recharge, rage.dwell, rage.boost) == \
        (9.0, 5.0, 18.0, 70.0, 1.2, 0.6)
    assert (poison.duration, poison.poison_dps, poison.poison_slow) == (12.0, 60.0, 0.35)
    assert (invis.range, invis.spell_radius, invis.duration, invis.recharge) == (4.5, 4.5, 4.5, 50.0)
    with pytest.raises(ValueError):
        stats.building("spell_tower", 2, "invisibility")              # from level 3
    duke = stats.hero("dragon_duke", 1, 15, (1, 1))
    assert (duke.flying, duke.targets, duke.tantrum_radius, duke.tantrum_hit) == (True, "any", 6.0, 729.6)
    ab = stats.hero_ability("dragon_duke", 1, 15, (1, 1))
    assert (ab.self_heal, ab.defeat_damage, ab.defeat_radius, ab.cone_damage, ab.cone_radius) == \
        (50.0, 1000.0, 4.0, 1300.0, 12.0)


def test_monolith_adds_a_share_of_its_targets_hit_points():
    w = th15_world([Placement("monolith", 20, 20, 2)], {"pekka": 1}, {"pekka": 10})
    p = pin(spawn(w, "pekka", 21.5, 28.0))
    while p.hp == p.stats.hp:
        w.step()
    # 262.5 and 12 % of the pekka's 7200.
    assert (w._tick, p.stats.hp - p.hp) == (19, 262.5 + 864.0)


def test_rage_spell_tower_boosts_defenses_nearby():
    w = th15_world([Placement("spell_tower", 20, 20, 1, mode="rage"), Placement("cannon", 24, 20, 21)],
                   {"golem": 1}, {"golem": 13})
    g = pin(spawn(w, "golem", 21.0, 27.5))
    cannon = named(w, "cannon")
    hits = []
    for _ in range(40):
        hp = g.hp
        w.step()
        if g.hp != hp:
            hits.append((w._tick, round(hp - g.hp, 6)))
    # 1.2 s with the golem in its range, then rage on the tower (tick 12) for 18 s: the cannon's next
    # shots do 60 % more. Its shot on tick 15 left before the cast.
    assert w.tower_casts == [(12, 2, "rage", 21.0, 21.0)]
    assert hits == [(15, 128.0), (23, 204.8), (31, 204.8), (39, 204.8)]
    assert (cannon.raged_until, cannon.rage_boost, named(w, "spell_tower").ready_at) == (192, 0.6, 892)


def test_poison_spell_tower_poisons_the_unit_that_set_it_off():
    w = th15_world([Placement("spell_tower", 20, 20, 2, mode="poison")], {"golem": 1}, {"golem": 13})
    g = pin(spawn(w, "golem", 21.0, 27.5))
    taken = []
    for _ in range(300):
        w.step()
        taken.append(g.stats.hp - g.hp)
    # As the TH14 Giga Inferno's cloud (DEF-26) with 60 a second: 132 over the 4 s ramp, then 60 a
    # second until 6 s after the cloud's last pulse.
    assert w.tower_casts == [(12, 2, "poison", 21.0, 27.5)]
    assert taken[11] == 0.0 and abs(taken[52] - 138.0) < 1e-6
    assert abs(taken[-1] - 972.0) < 1e-6 and g.chill == 0.0


def test_invisibility_spell_tower_hides_buildings_when_one_is_hit():
    extra = [Placement("spell_tower", 20, 20, 3, mode="invisibility"), Placement("gold_storage", 23, 20, 16),
             Placement("cannon", 20, 23, 21), Placement("elixir_collector", 30, 30, 15)]
    w = th15_world(extra, {"golem": 1}, {"golem": 13})
    g = spawn(w, "golem", 29.0, 21.5)
    storage, cannon, coll = (named(w, n) for n in ("gold_storage", "cannon", "elixir_collector"))
    while not w.tower_casts:
        w.step()
    # The golem's first hit on the cannon: the cannon, the storage and the tower itself vanish for
    # 4.5 s; the golem goes for what it can still see; the cannon keeps shooting.
    assert w.tower_casts == [(54, 2, "invisibility", 21.0, 21.0)] and w._tick == 55
    assert cannon.hidden and storage.hidden and not coll.hidden and w.cloakings == 1
    hp = cannon.hp
    w.step()
    assert g.target is coll
    before = g.hp
    for _ in range(43):
        w.step()
    assert cannon.hp == hp and g.hp < before and cannon.hidden
    w.step()
    assert not cannon.hidden and w.cloakings == 2 and w._tick == 100


def test_root_rider_rides_through_walls():
    w = th15_world(wall_ring(18, 18, 25, 25, 16) + [Placement("cannon", 20, 20, 21)], {"root_rider": 1},
                   {"root_rider": 2})
    spawn(w, "root_rider", 21.5, 30.0)
    hits = []
    for _ in range(40):
        w.step()
        hits.append(sorted(b.stats.hp - b.hp for b in w.buildings if b.is_wall and b.hp < b.stats.hp))
    # 4000 a hit on a wall piece, one every 0.4 s, no wind-up: a level 16 piece (11000) in three.
    assert [k for k in range(1, 40) if hits[k] != hits[k - 1]] == [22, 26, 30]
    assert hits[-1] == [11000.0]


def test_furnace_lets_out_firemites_and_burns_out():
    w = th15_world([Placement("gold_storage", 20, 20, 16)], {"furnace": 1}, {"furnace": 2})
    f = spawn(w, "furnace", 21.5, 26.0)
    for _ in range(599):
        w.step()
    mites = [t for t in w.troops if t.stats.name == "firemite"]
    assert f.hp > 0 and len(mites) == 20 and {m.stats.level for m in mites} == {2}
    w.step()
    # Burnt out after 60 s: gone, not lost.
    assert f.hp <= 0 and f not in w.live_troops()
    assert w.troops_lost == sum(m.hp <= 0 for m in mites)
    # A firemite blows up on what it reaches and leaves a fire (120 a second at level 2).
    w = th15_world([Placement("gold_storage", 20, 20, 16)], {"furnace": 1}, {"furnace": 2})
    spawn(w, "furnace", 21.5, 26.0)
    storage = named(w, "gold_storage")
    taken = []
    for _ in range(40):
        w.step()
        taken.append(storage.stats.hp - storage.hp)
    first = next(k for k, v in enumerate(taken) if v)
    # (its fire burns from the same tick: 60 + 12, then 12 a tick)
    assert (taken[first], taken[first + 1]) == (72.0, 84.0) and len(w._fires) >= 1


def test_battle_drill_stuns_defenses_and_breaks_walls_as_it_comes_up():
    extra = [Placement("cannon", 20, 20, 21), Placement("archer_tower", 24, 20, 21), Placement("wall", 21, 23, 16),
             Placement("wall", 22, 23, 16)]
    w = th15_world(extra, {"battle_drill": 1}, {"battle_drill": 4})
    d = spawn(w, "battle_drill", 21.5, 34.0)
    cannon, tower = named(w, "cannon"), named(w, "archer_tower")
    while not w.stuns:
        w.step()
    # Underground to the cannon, up on tick 35: the cannon (within 2.5 tiles) stunned 2 s, the archer
    # tower (further) not, the wall pieces within 1.5 tiles broken.
    assert w.stuns == [(35, d.id, (cannon.id,))]
    assert (cannon.stun, tower.stun) == (pytest.approx(1.9), 0.0)
    assert [b.hp for b in w.buildings if b.is_wall] == [0.0, 0.0]


def test_revive_spell_brings_back_the_nearest_knocked_out_hero():
    w = th15_world([Placement("gold_mine", 20, 20, 15)],
                   {"barbarian_king": 1, "archer_queen": 1, "revive_spell": 1}, {"revive_spell": 2})
    k = pin(spawn(w, "barbarian_king", 10.0, 10.0))
    q = pin(spawn(w, "archer_queen", 30.0, 30.0))
    w.step()
    k.ability_used = True
    w._damage_troop(k, 1e9)
    w._damage_troop(q, 1e9)
    assert w.deploy("revive_spell", 12.0, 10.0)
    w.step()
    king = w._heroes["barbarian_king"]
    # At 65 % of his hit points (level 2), where he fell, his ability still spent; the queen is too far.
    assert king is not k and king.hp == pytest.approx(0.65 * king.stats.hp) and (king.x, king.y) == (10.0, 10.0)
    assert king.ability_used and w.revives == [(1, "barbarian_king", "spell")]
    assert w._heroes["archer_queen"].hp <= 0


def test_angry_spell_sends_units_after_defenses():
    w = th15_world([Placement("gold_mine", 20, 20, 15), Placement("cannon", 30, 20, 21)],
                   {"barbarian": 3, "angry_spell": 1}, {"barbarian": 11})
    near = [spawn(w, "barbarian", 21.5 + 0.2 * k, 24.0) for k in range(2)]
    far = spawn(w, "barbarian", 21.5, 34.0)
    for _ in range(5):
        w.step()
    assert {b.target.stats.name for b in near + [far]} == {"gold_mine"}
    assert w.deploy("angry_spell", 21.5, 24.0)
    for _ in range(12):
        w.step()
    # Inside its 6 tiles they go for defenses for 7 s; the one outside does not.
    assert [b.target.stats.name for b in near + [far]] == ["cannon", "cannon", "gold_mine"]
    assert [b.angry_until for b in near + [far]] == [84, 84, 0]


def test_dragon_duke_heals_himself_breathes_fire_and_blows_up():
    extra = [Placement("gold_mine", 20, 20, 15), Placement("elixir_collector", 24, 20, 15),
             Placement("cannon", 20, 14, 21)]
    w = th15_world(extra, {"dragon_duke": 1})
    d = spawn(w, "dragon_duke", 21.5, 27.0)
    d.hp -= 1000.0
    w.step()
    assert d.stats.hp - d.hp == 1000.0 - 5.0                  # the fire heart: 50 a second
    for _ in range(20):
        w.step()
    mine, coll, cannon = (named(w, n) for n in ("gold_mine", "elixir_collector", "cannon"))
    assert d.target is mine
    hp = {b.id: b.hp for b in (mine, coll, cannon)}
    w.use_ability("dragon_duke")
    # The flame blower: 1300 to what is within 12 tiles and 30 degrees of the line to his target.
    assert w.breaths == [(21, d.id, pytest.approx(-np.pi / 2))]
    assert [round(hp[b.id] - b.hp, 6) for b in (cannon, coll)] == [1300.0, 0.0] and mine.hp == 0.0
    w._damage_troop(d, 1e9)
    # Knocked out: the fire heart's 1000 within 4 tiles.
    assert coll.stats.hp - coll.hp == 1000.0 and cannon.hp == hp[cannon.id] - 1300.0


def test_town_hall_15_pets():
    pets = {"barbarian_king": "diggy", "archer_queen": "poison_lizard", "minion_prince": "frosty",
            "dragon_duke": "phoenix"}
    w = th15_world([Placement("gold_mine", 20, 20, 15), Placement("cannon", 26, 20, 21)],
                   {"barbarian_king": 1, "archer_queen": 1, "minion_prince": 1, "dragon_duke": 1}, pets=pets)
    for h, x in (("barbarian_king", 21), ("archer_queen", 24), ("minion_prince", 27), ("dragon_duke", 30)):
        assert w.deploy(h, x, 34)
    assert [(t.stats.name, t.stats.level) for t in w.troops if t.stats.pet] == \
        [("diggy", 10), ("poison_lizard", 10), ("frosty", 10), ("phoenix", 10)]
    duke = w._heroes["dragon_duke"]
    egg = duke.pet
    assert egg.egg == 1 and egg.under
    for _ in range(80):
        w.step()
    cannon = named(w, "cannon")
    assert (egg.x, egg.y) == (duke.x, duke.y)                 # the egg goes with him
    assert (68, w._heroes["barbarian_king"].pet.id, (cannon.id,)) in w.stuns      # diggy stuns its target
    # The duke knocked out: his phoenix brings him back at full health, unhurt for 8.5 s (level 10);
    # then he falls for good and the phoenix hatches.
    w._damage_troop(duke, 1e9)
    assert duke.hp == duke.stats.hp and duke.immune == 165 and w.revives == [(80, "dragon_duke", "phoenix")]
    w._damage_troop(duke, 1e9)
    assert duke.hp == duke.stats.hp
    while w._tick <= 165:
        w.step()
    assert duke.hp <= 0 and egg.egg == 0 and not egg.under and egg.hp > 0
    # Without a phoenix (or below town hall 15) nothing of the sort.
    assert th15_world([], {"barbarian_king": 1}, attacker_th=14, pets=None).pets == \
        {"barbarian_king": "mighty_yak"}


def test_env_and_generator_at_town_hall_15():
    layout = generate_base(15, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert names["spell_tower"] == 2 and names["monolith"] == 1
    env = ClashAttackEnv(th_level=15, army=FULL_ARMIES[15], castle_troops=["pekka"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("spell_tower_hp", "monolith_hp", "root_rider", "furnace", "battle_drill", "dragon_duke"):
        assert name in GRID_CHANNELS
    assert {"revive_spell", "angry_spell", "root_rider", "furnace", "battle_drill"} <= set(DEPLOY_TYPES)
    assert "firemite" not in DEPLOY_TYPES and "phoenix" not in DEPLOY_TYPES and "dragon_duke" in HERO_TYPES
    for army in (FULL_ARMIES[15], CHALLENGE_ARMIES[15]):
        assert stats.army_problems(army, 15) == []
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    # The Dragon Duke takes the phoenix (his wiki page's most common pet).
    assert env.world.pets == {"barbarian_king": "mighty_yak", "archer_queen": "unicorn",
                              "grand_warden": "electro_owl", "dragon_duke": "phoenix"}
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th15_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[15], 15, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[15], 15, "line", 0)
    assert world_digest(w1) == world_digest(w2)



# ------------------------------------------------------------ town hall 16

def th16_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 16 base: the town hall (with its Giga Inferno) and a plain
    builder hut out of the way, plus `extra`. No pets unless asked for."""
    kw.setdefault("pets", {})
    return World([Placement("town_hall", hall[0], hall[1], 16), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 16), **kw)


def test_town_hall_16_data():
    assert 16 in stats.th_levels()
    counts, traps = stats.building_counts(16), stats.trap_counts(16)
    assert [counts[n] for n in ("ricochet_cannon", "multi_archer_tower", "cannon", "archer_tower", "spell_tower",
                                "monolith", "wall")] == [2, 2, 3, 4, 2, 1, 325]
    assert traps == stats.trap_counts(15)
    assert (stats.camp_capacity(16), stats.spell_capacity(16), stats.hero_slots(16)) == (320, 11, 4)
    assert (stats.siege_capacity(16), stats.castle_capacity(16)) == (2, 50)
    names = ("thrower", "ruin_witch", "troop_launcher", "totem_spell", "barbarian_king", "archer_queen",
             "minion_prince", "grand_warden", "royal_champion", "dragon_duke", "pekka", "super_archer")
    assert [stats.troop_level_at_th(n, 16) for n in names] == [2, 2, 3, 2, 95, 95, 80, 70, 45, 15, 11, 12]
    assert [stats.troop_level_at_th(n, 15) for n in names[:4]] == [0] * 4
    assert [stats.pet_level_at_th(n, 16) for n in ("spirit_fox", "angry_jelly", "electro_owl", "phoenix")] == \
        [10, 10, 15, 10]
    assert [stats.pet_level_at_th(n, 15) for n in ("spirit_fox", "angry_jelly")] == [0, 0]
    th = stats.building("town_hall", 16)
    assert (th.hp, th.dps, th.death_damage, th.death_radius, th.death_poison, th.max_targets) == \
        (10000.0, 300.0, 1100.0, 4.5, 180.0, 4)
    rc = stats.building("ricochet_cannon", 1)
    assert (rc.hp, rc.damage_per_hit, rc.range, rc.attack_speed, rc.hits_air, rc.chain_targets, rc.chain_distance,
            rc.chain_decay, rc.size) == (5400.0, 288.0, 9.0, 0.8, False, 2, 3.5, 0.3, 3)
    ma = stats.building("multi_archer_tower", 2)
    assert (ma.hp, ma.damage_per_hit, ma.range, ma.attack_speed, ma.hits_air, ma.archers) == \
        (5200.0, 65.0, 10.0, 0.6, True, 3)
    th_ = stats.troop("thrower", 2)
    assert (th_.hp, th_.damage_per_hit, th_.range, th_.housing, th_.hits_air, th_.speed) == \
        (2350.0, 525.0, 6.0, 16, True, 2.0)
    rw = stats.troop("ruin_witch", 2)
    assert (rw.hp, rw.housing, rw.rubble_summons, rw.summon_level, rw.summon_max, rw.vacuum_time,
            rw.summon_delay) == (2550.0, 26, "ruin_knight", 2, 10, 4.0, 2.0)
    rk = stats.troop("ruin_knight", 2)
    assert (rk.hp, rk.dps, rk.housing, rk.wall_damage_mult) == (3200.0, 270.0, 18, 3.0)
    tl = stats.troop("troop_launcher", 3)
    assert (tl.hp, tl.lifetime, tl.barrels, tl.barrel_level, tl.decay, tl.siege) == (2400.0, 96.0, 6, 11, 25.0, True)
    assert tl.barrel == (("giant", 1), ("barbarian", 2), ("archer", 4), ("wall_breaker", 2))
    totem = stats.spell("totem_spell", 2)
    assert (totem.housing, totem.radius, totem.landing_stun, totem.eagle_weight, totem.lab) == (1, 5.0, 1.0, 5, 14)
    assert (stats.troop("totem", 2).hp, stats.troop("totem", 2).decay) == (11000.0, 334.0)
    fox, jelly = stats.troop("spirit_fox", 10), stats.troop("angry_jelly", 10)
    assert (fox.hp, fox.dps, fox.invisible, fox.invisible_every, fox.pet_rule, fox.pet_radius) == \
        (2800.0, 180.0, 4.0, 6.0, "near", 4.5)
    assert (jelly.hp, jelly.dps, jelly.brainwash, jelly.flying, jelly.pet_rule) == \
        (2125.0, 193.0, 35.0, True, "hero_target")
    # The other workstreams' units stay as they were below town hall 16.
    assert stats.troop("pekka", 10).hp == 7200.0 and stats.troop("pekka", 11).hp == 7700.0


def test_ricochet_cannon_bounces_to_the_unit_nearest_its_target():
    w = th16_world([Placement("ricochet_cannon", 20, 20, 1)], {"pekka": 3}, {"pekka": 10})
    a = pin(spawn(w, "pekka", 21.5, 27.0))
    b = pin(spawn(w, "pekka", 23.5, 27.0))         # 2 tiles from the target
    c = pin(spawn(w, "pekka", 21.5, 30.0))         # 3 tiles from it
    while a.hp == a.stats.hp:
        w.step()
    assert a.stats.hp - a.hp == 288.0
    assert b.stats.hp - b.hp == pytest.approx(201.6) and c.hp == c.stats.hp
    cannon = next(x for x in w.buildings if x.stats.name == "ricochet_cannon")
    assert w.ricochets == [(w._tick - 1, cannon.id, a.id, b.id)]
    # No second unit near enough: no bounce, and air units are never bounced to.
    w = th16_world([Placement("ricochet_cannon", 20, 20, 1)], {"pekka": 1, "balloon": 1}, {"pekka": 10})
    a = pin(spawn(w, "pekka", 21.5, 27.0))
    bal = pin(spawn(w, "balloon", 22.0, 27.5))
    while a.hp == a.stats.hp:
        w.step()
    assert bal.hp == bal.stats.hp and w.ricochets == []


def test_multi_archer_tower_spreads_its_archers():
    w = th16_world([Placement("multi_archer_tower", 20, 20, 1)], {"pekka": 4, "balloon": 1}, {"pekka": 10})
    units = [pin(spawn(w, "pekka", 21.5 + k, 26.0 + k)) for k in range(4)]
    bal = pin(spawn(w, "balloon", 21.5, 15.0))
    while w._shots_fired == 0:
        w.step()
    assert w._shots_fired == 3
    tower = next(x for x in w.buildings if x.stats.name == "multi_archer_tower")
    # The three nearest (the balloon is nearer than the far pekkas: it hits air too).
    assert sorted(t.id for t in tower.beams) == sorted([units[0].id, bal.id, units[1].id])
    w.run(0.5)
    hit = [t for t in units + [bal] if t.hp < t.stats.hp]
    assert len(hit) == 3 and all(t.stats.hp - t.hp == 60.0 for t in hit)


def test_ruin_witch_clears_rubble_and_raises_knights():
    w = th16_world([Placement("gold_mine", 20, 20, 17), Placement("elixir_collector", 30, 20, 17)],
                   {"ruin_witch": 2, "barbarian": 1}, {"ruin_witch": 1})
    mine = next(b for b in w.buildings if b.stats.name == "gold_mine")
    witch = spawn(w, "ruin_witch", 21.5, 26.0)
    w.run(2.0)
    assert witch.rubble is None and not w.knights          # nothing destroyed yet: she waits
    w._damage_building(mine, 1e9)
    while witch.vac_end == 0:
        w.step()
    assert witch.rubble is mine
    start = w._tick
    while not w.knights:
        w.step()
    tick, wid, kid = w.knights[0]
    assert wid == witch.id and w.troops[kid].stats.name == "ruin_knight" and w.troops[kid].stats.level == 1
    assert 59 <= tick - start <= 61                         # 4 s clearing and 2 s more
    # A rubble is cleared once: a second witch finds nothing more to clear.
    w2 = spawn(w, "ruin_witch", 22.0, 26.0)
    w.run(10.0)
    assert w2.rubble is None and len(w.knights) <= 2
    # She does not count toward destruction or hit anything.
    assert w.destroyed_scored == 1


def test_ruin_witch_is_gone_after_her_last_knight_and_skips_walled_rubble():
    shut = [Placement("wall", x, y, 1) for x in range(19, 24) for y in (19, 23)] + \
           [Placement("wall", x, y, 1) for y in range(20, 23) for x in (19, 23)]
    w = th16_world([Placement("gold_mine", 20, 20, 17), *shut, Placement("elixir_collector", 30, 20, 17)],
                   {"ruin_witch": 1, "barbarian": 1}, {"ruin_witch": 1})
    witch = spawn(w, "ruin_witch", 31.5, 27.0)
    w._damage_building(next(b for b in w.buildings if b.stats.name == "gold_mine"), 1e9)
    w.run(1.0)
    assert witch.rubble is None                              # walled in: not for her
    w._damage_building(next(b for b in w.buildings if b.stats.name == "elixir_collector"), 1e9)
    w.run(1.0)
    assert witch.rubble is not None and witch.rubble.stats.name == "elixir_collector"
    w = th16_world([Placement("gold_mine", 20, 20, 17)], {"ruin_witch": 1, "barbarian": 1},
                   {"ruin_witch": 1})
    witch = spawn(w, "ruin_witch", 21.5, 21.5)
    witch.stats = replace(witch.stats, summon_max=1)
    w._damage_building(w.buildings[-1], 1e9)
    w.run(5.0)
    assert witch.hp <= 0 and w.troops_lost == 0             # cleared her last rubble: gone, not lost
    w.run(2.0)
    assert len(w.knights) == 1                               # the knight still comes


def test_troop_launcher_waits_then_throws_barrels_at_the_biggest_group():
    w = th16_world([Placement("gold_storage", 30, 30, 17)], {"troop_launcher": 1, "giant": 3, "archer": 1},
                   {"troop_launcher": 1}, castle_troops=["pekka", "archer", "giant"], hall=(36, 36))
    tl = spawn(w, "troop_launcher", 5.0, 5.0)
    assert w.castle_carrier == tl.id
    spawn(w, "archer", 6.0, 6.0)                             # 1 housing space: not enough to start it
    w.run(1.0)
    assert w.barrels == []
    for k in range(3):
        pin(spawn(w, "giant", 12.0 + 0.3 * k, 12.0))
    w.step()
    w.step()
    assert len(w.barrels) == 1 and w.barrels[0][2:] == (12.0, 12.0, "troop_launcher")
    came = Counter(t.stats.name for t in w.troops[-8:])
    assert came == Counter({"barbarian": 2, "archer": 4, "giant": 1, "wall_breaker": 1})   # with the CC archer
    assert [st.name for st in w._castle_left] == ["pekka", "giant"]
    assert all(t.stats.level == 9 for t in w.troops[-8:-1])
    # Five barrels at level 1, one every 16 s; then it breaks and lets out the rest.
    w.run(70.0)
    assert len(w.barrels) == 5 and tl.hp <= 0 and w._castle_left == []
    assert w.siege_breaks[-1][1] == tl.id


def test_totem_stuns_and_draws_every_defense():
    w = th16_world([Placement("air_defense", 20, 20, 14), Placement("cannon", 26, 20, 21)],
                   {"totem_spell": 1, "pekka": 1}, {"pekka": 10})
    p = pin(spawn(w, "pekka", 27.5, 27.0))
    w.run(3.0)
    cannon = next(b for b in w.buildings if b.stats.name == "cannon")
    ad = next(b for b in w.buildings if b.stats.name == "air_defense")
    assert cannon.target is p and ad.target is None
    assert w.deploy("totem_spell", 24.0, 24.0)
    totem = w.troops[-1]
    assert totem.stats.name == "totem" and totem not in w._ground and totem not in w._air
    assert cannon.stun == 1.0 and ad.stun == 1.0 and cannon.target is None
    w.run(3.5)
    assert ad.target is totem                                # an air defense shoots it too
    assert totem.hp < totem.stats.hp - 3.5 * 334 - 1.0
    alive = w.troops_alive
    w._damage_troop(totem, 1e9)
    assert totem.hp == 0 and w.troops_alive == alive and w.troops_lost == 0


def test_spirit_fox_hides_itself_and_its_hero_again_and_again():
    w = th16_world([Placement("gold_mine", 20, 20, 17)], {"archer_queen": 1}, {"spirit_fox": 1},
                   pets={"archer_queen": "spirit_fox"}, hall=(36, 36))
    spawn(w, "archer_queen", 21.5, 30.0)
    q, fox = w._heroes["archer_queen"], w._pets_out["archer_queen"]
    w.run(12.5)
    assert [e[0] for e in w.fox_cloaks] == [0, 60, 120]
    assert all(e[1:] == (fox.id, q.id) for e in w.fox_cloaks)
    assert q.cloak == fox.cloak == 120 + 30


def test_angry_jelly_sends_its_hero_after_defenses():
    w = th16_world([Placement("gold_mine", 20, 30, 17), Placement("cannon", 20, 10, 21)],
                   {"barbarian_king": 1}, {"angry_jelly": 1}, pets={"barbarian_king": "angry_jelly"})
    spawn(w, "barbarian_king", 21.5, 34.0)
    king, jelly = w._heroes["barbarian_king"], w._pets_out["barbarian_king"]
    w.step()
    assert king.target.stats.name == "cannon"                # not the gold mine next to him
    assert king.washed_until == jelly.cloak == 250
    # Without the jelly he goes for the mine.
    w = th16_world([Placement("gold_mine", 20, 30, 17), Placement("cannon", 20, 10, 21)], {"barbarian_king": 1})
    spawn(w, "barbarian_king", 21.5, 34.0)
    w.step()
    assert w._heroes["barbarian_king"].target.stats.name == "gold_mine"
    # His fall ends the jelly's spell.
    w = th16_world([], {"barbarian_king": 1}, {"angry_jelly": 1}, pets={"barbarian_king": "angry_jelly"})
    spawn(w, "barbarian_king", 21.5, 34.0)
    king, jelly = w._heroes["barbarian_king"], w._pets_out["barbarian_king"]
    w._damage_troop(king, 1e9)
    assert jelly.cloak <= w._tick


def test_env_and_generator_at_town_hall_16():
    layout = generate_base(16, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert (names["ricochet_cannon"], names["multi_archer_tower"], names["cannon"], names["archer_tower"]) == \
        (2, 2, 3, 4)
    env = ClashAttackEnv(th_level=16, army=FULL_ARMIES[16], castle_troops=["pekka", "archer"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("ricochet_cannon_hp", "multi_archer_tower_hp", "thrower", "ruin_witch", "troop_launcher"):
        assert name in GRID_CHANNELS
    assert {"thrower", "ruin_witch", "troop_launcher", "totem_spell"} <= set(DEPLOY_TYPES)
    assert not {"ruin_knight", "totem", "spirit_fox", "angry_jelly"} & set(DEPLOY_TYPES)
    for army in (FULL_ARMIES[16], CHALLENGE_ARMIES[16]):
        assert stats.army_problems(army, 16) == []
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    assert env.world.pets == {"barbarian_king": "mighty_yak", "archer_queen": "unicorn",
                              "grand_warden": "electro_owl", "dragon_duke": "phoenix"}
    assert stats.default_pets(14, ["barbarian_king", "archer_queen", "grand_warden", "royal_champion"]) == \
        stats.default_pets(16, ["barbarian_king", "archer_queen", "grand_warden", "royal_champion"])
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th16_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[16], 16, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[16], 16, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------- town hall 17

def th17_world(extra, army, levels=None, hall=(2, 2), **kw):
    """A town hall 17 base: the town hall (with its Inferno Artillery) and a
    plain builder hut out of the way, plus `extra`. No pets unless asked for."""
    kw.setdefault("pets", {})
    return World([Placement("town_hall", hall[0], hall[1], 17), Placement("builder_hut", 40, 40), *extra],
                 army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 17), **kw)


def test_town_hall_17_data():
    assert 17 in stats.th_levels()
    counts, traps = stats.building_counts(17), stats.trap_counts(17)
    assert [counts.get(n, 0) for n in ("multi_gear_tower", "firespitter", "ricochet_cannon", "multi_archer_tower",
                                       "cannon", "archer_tower", "eagle_artillery", "wall")] == [1, 2, 3, 3, 0, 2, 0, 325]
    assert traps == {"bomb": 8, "spring_trap": 9, "air_bomb": 7, "giant_bomb": 8, "seeking_air_mine": 9,
                     "skeleton_trap": 4, "tornado_trap": 1, "giga_bomb": 1}
    assert (stats.camp_capacity(17), stats.spell_capacity(17), stats.hero_slots(17)) == (340, 11, 4)
    assert (stats.siege_capacity(17), stats.castle_capacity(17)) == (2, 55)
    names = ("meteor_golem", "sky_wagon", "heroic_spell", "barbarian_king", "archer_queen", "minion_prince",
             "grand_warden", "royal_champion", "dragon_duke", "pekka", "thrower", "troop_launcher")
    assert [stats.troop_level_at_th(n, 17) for n in names] == [2, 2, 2, 100, 100, 90, 75, 50, 20, 12, 3, 4]
    assert [stats.troop_level_at_th(n, 16) for n in names[:3]] == [0] * 3
    assert [stats.pet_level_at_th(n, 17) for n in ("sneezy", "unicorn", "frosty", "poison_lizard", "phoenix")] == \
        [10, 15, 15, 15, 10]
    assert stats.pet_level_at_th("sneezy", 16) == 0
    hall = stats.building("town_hall", 17)
    assert (hall.hp, hall.artillery, hall.multi, hall.max_targets, hall.damage_per_hit, hall.range,
            hall.attack_speed, hall.death_damage, hall.wake_at, hall.fire_dps, hall.fire_time) == \
        (10400.0, True, False, 4, 210.0, 12.0, 3.5, 0.0, 0.0, 75.0, 6.8)
    lr, fa = stats.building("multi_gear_tower", 1), stats.building("multi_gear_tower", 1, "fast_attack")
    assert (lr.mode, lr.hp, lr.range, lr.attack_speed, lr.damage_per_hit, lr.burst_shots) == \
        ("long_range", 4000.0, 12.0, 1.0, 350.0, 0)
    assert (fa.mode, fa.range, fa.attack_speed, fa.damage_per_hit, fa.dps, fa.burst_shots, fa.burst_pause) == \
        ("fast_attack", 8.0, 0.192, 156.0, 650.0, 4, 0.383)
    fs = stats.building("firespitter", 2)
    assert (fs.hp, fs.range, fs.damage_per_hit, fs.attack_speed, fs.burst_shots, fs.burst_pause, fs.line_targets,
            fs.arc, fs.hits_air) == (5000.0, 16.0, 49.05, 0.064, 20, 1.0167, 2, 150.0, True)
    gb = stats.building("giga_bomb", 3)
    assert (gb.damage, gb.trigger_radius, gb.splash_radius, gb.group_housing, gb.visible, gb.size, gb.hits_air) == \
        (1300.0, 3.5, 4.5, 18, True, 2, True)
    mg, mm = stats.troop("meteor_golem", 2), stats.troop("meteormite", 2)
    assert (mg.hp, mg.damage_per_hit, mg.housing, mg.range, mg.wall_damage_mult, mg.hurls, mg.speed) == \
        (16900.0, 530.0, 40, 5.0, 5.0, "meteormite", 1.5)
    assert (mm.hp, mm.damage_per_hit, mm.housing, mm.range, mm.jumps, mm.hits_air, mm.speed) == \
        (8450.0, 315.0, 20, 0.8, True, False, 2.0)
    sw = stats.troop("sky_wagon", 1)
    assert (sw.hp, sw.damage_per_hit, sw.throws, sw.siege, sw.flying, sw.targets, sw.range, sw.attack_speed) == \
        (3600.0, 8.0, 4, True, True, "defenses", 5.5, 8.0)
    assert sw.wagon == (("minion", 2, 10), ("balloon", 1, 9), ("baby_dragon", 1, 8))
    assert stats.troop("sky_wagon", 2).wagon == (("minion", 3, 11), ("balloon", 1, 10), ("baby_dragon", 1, 9))
    sn, bg = stats.troop("sneezy", 10), stats.troop("booger", 10)
    assert (sn.hp, sn.dps, sn.pet_rule, sn.flying, sn.boogers, sn.booger_every, sn.booger_max, sn.keep_away) == \
        (4650.0, 450.0, "sneezy", True, "booger", 10.0, 2, 5.5)
    assert (bg.hp, bg.dps, bg.housing, bg.triggers_traps, bg.flying, bg.hits_air) == (2000.0, 150.0, 4, False, True, True)
    hs = stats.spell("heroic_spell", 2)
    assert (hs.housing, hs.radius, hs.hero_time, hs.reduction, hs.hero_factor, hs.lab) == (2, 5.0, 10.75, 0.36, 0.5, 15)
    assert hs.speed_add == pytest.approx(6 * stats.SHOWN_SPEED_TO_TILES)
    # Everything else stays as it was below town hall 17.
    assert stats.building("town_hall", 16).artillery is False and stats.troop("pekka", 11).hp == 7700.0


def test_inferno_artillery_fires_volleys_of_four_from_the_start():
    w = th17_world([Placement("gold_mine", 36, 36, 17)], {"dragon": 1}, {"dragon": 12}, hall=(20, 20))
    hall = w._hall
    assert hall.awake and hall in w._defenses               # a defense from the start (DEF-33)
    a = pin(spawn(w, "dragon", 22.0, 31.0))                  # 9 tiles from its center; in the air: no pool burns it
    while w._shots_fired == 0:
        w.step()
    assert w._tick == 16                                     # one wind-up (1.5 s) after it sees it
    assert w._shots_fired == 4 and all(p.target is a for p in w.projectiles)
    w.run(1.5)
    assert a.stats.hp - a.hp == pytest.approx(4 * 210.0)
    assert len(w._pools) == 4 and w._pools[0][1:4] == [a.x, a.y, 2.25]
    # Three units: the nearest takes two fireballs.
    w = th17_world([Placement("gold_mine", 36, 36, 17)], {"pekka": 3}, {"pekka": 12}, hall=(20, 20))
    near = pin(spawn(w, "pekka", 22.0, 28.0))
    mid = pin(spawn(w, "pekka", 22.0, 30.0))
    far = pin(spawn(w, "pekka", 22.0, 32.0))
    while w._shots_fired == 0:
        w.step()
    assert Counter(p.target.id for p in w.projectiles) == {near.id: 2, mid.id: 1, far.id: 1}
    # The next volley 3.5 s later.
    shots = w._shots_fired
    w.run(3.4)
    assert w._shots_fired == shots
    w.run(0.2)
    assert w._shots_fired == shots + 4


def test_inferno_artillery_fire_pools_burn_ground_units_and_climb():
    w = th17_world([], {"pekka": 2, "balloon": 1}, {"pekka": 12})
    p = pin(spawn(w, "pekka", 30.0, 30.0))
    b = pin(spawn(w, "balloon", 30.0, 30.0))
    w._pools.append([w._tick + 68, 30.0, 30.0, 1.5 ** 2, 75.0, 2.0])
    w.run(3.0)
    # Each tick in fire adds 0.1 s of heat; full heat after 2 s.
    want = sum(75.0 * min(1.0, 0.1 * j / 2.0) * 0.1 for j in range(1, 31))
    assert p.stats.hp - p.hp == pytest.approx(want) == pytest.approx(153.75)
    assert b.hp == b.stats.hp                              # it burns on the ground only
    # Two pools do not add up: the heat only climbs twice as fast.
    w = th17_world([], {"pekka": 1}, {"pekka": 12})
    p = pin(spawn(w, "pekka", 30.0, 30.0))
    w._pools += [[w._tick + 68, 30.0, 30.0, 2.25, 75.0, 2.0], [w._tick + 68, 30.5, 30.0, 2.25, 75.0, 2.0]]
    w.run(3.0)
    assert p.stats.hp - p.hp == pytest.approx(sum(75.0 * min(1.0, 0.2 * j / 2.0) * 0.1 for j in range(1, 31)))
    # Out of the pool it cools down; the pools go out after 6.8 s.
    p.x = 35.0
    w.step()
    assert p.burn == 0.0
    w.run(4.0)
    assert w._pools == []


def test_inferno_artillery_is_a_target_for_troops_that_go_for_defenses():
    w = th17_world([Placement("gold_mine", 30, 30, 17)], {"hog_rider": 1}, hall=(20, 20))
    hog = spawn(w, "hog_rider", 31.0, 36.0)
    w.step()
    assert hog.target is w._hall


def test_multi_gear_tower_long_range_and_fast_attack():
    w = th17_world([Placement("multi_gear_tower", 20, 20, 1)], {"pekka": 1}, {"pekka": 12})
    a = pin(spawn(w, "pekka", 21.5, 32.5))                    # 11 tiles: only in long range
    w.run(8.0)
    tower = next(b for b in w.buildings if b.stats.name == "multi_gear_tower")
    assert tower.stats.mode == "long_range" and w._shots_fired == 7
    assert a.stats.hp - a.hp in (6 * 350.0, 7 * 350.0)
    w = th17_world([Placement("multi_gear_tower", 20, 20, 1, mode="fast_attack")], {"pekka": 2}, {"pekka": 12})
    far = pin(spawn(w, "pekka", 21.5, 32.5))
    near = pin(spawn(w, "pekka", 21.5, 28.0))                 # 6.5 tiles
    while w._shots_fired == 0:
        w.step()
    w.run(9.6)
    # Bursts of four 0.192 s apart, 0.959 s from burst to burst: 41 shots in 9.6 s after the first.
    assert w._shots_fired == 41
    assert far.hp == far.stats.hp


def test_firespitter_burns_the_first_two_units_on_its_line_within_its_arc():
    w = th17_world([Placement("firespitter", 20, 20, 1, facing=0)], {"pekka": 4}, {"pekka": 12})
    a = pin(spawn(w, "pekka", 27.5, 21.5))
    b = pin(spawn(w, "pekka", 30.5, 21.6))                    # behind it on the line
    c = pin(spawn(w, "pekka", 33.5, 21.5))                    # third on the line
    d = pin(spawn(w, "pekka", 21.5, 25.0))                    # nearer, but 90 degrees off
    while w._shots_fired == 0:
        w.step()
    spitter = next(x for x in w.buildings if x.stats.name == "firespitter")
    assert spitter.target is a
    assert a.stats.hp - a.hp == b.stats.hp - b.hp == pytest.approx(46.03)
    assert c.hp == c.stats.hp and d.hp == d.stats.hp
    # Twenty fireballs 0.064 s apart, then a 1.0167 s pause.
    w.run(1.2)
    assert w._shots_fired == 19                              # the 20th is due 1.216 s after the first
    w.step()
    assert w._shots_fired == 20 and a.stats.hp - a.hp == pytest.approx(20 * 46.03)
    w.run(0.9)
    assert w._shots_fired == 20
    # Facing the other way it never shoots at them.
    w = th17_world([Placement("firespitter", 20, 20, 1, facing=4)], {"pekka": 1}, {"pekka": 12})
    pin(spawn(w, "pekka", 27.5, 21.5))
    w.run(3.0)
    assert w._shots_fired == 0
    # An odd facing turns to the step below; left out, it faces away from the base.
    w = th17_world([Placement("firespitter", 20, 20, 1, facing=3), Placement("gold_mine", 10, 20, 17)], {})
    spitter = next(x for x in w.buildings if x.stats.name == "firespitter")
    assert spitter.facing == pytest.approx(np.pi / 2)
    w = th17_world([Placement("firespitter", 30, 20, 1), Placement("gold_mine", 10, 20, 17)], {})
    spitter = next(x for x in w.buildings if x.stats.name == "firespitter")
    assert spitter.facing == 0.0


def test_giga_bomb_waits_for_enough_housing_then_knocks_back():
    w = th17_world([Placement("giga_bomb", 30, 30, 1), Placement("gold_mine", 36, 36, 17)],
                   {"valkyrie": 3, "dragon": 1}, {"valkyrie": 11, "dragon": 12})
    bomb = w.traps[0]
    assert bomb.revealed                                      # the attacker sees it (TRAP-9)
    v1, v2 = pin(spawn(w, "valkyrie", 30.0, 31.0)), pin(spawn(w, "valkyrie", 32.0, 31.0))
    w._trip_traps(v1)
    w._trip_traps(v2)
    assert bomb.armed                                         # 16 housing space: not enough
    v3 = pin(spawn(w, "valkyrie", 31.0, 33.0))
    bal = pin(spawn(w, "dragon", 31.0, 29.0))
    w._trip_traps(v3)
    assert not bomb.armed
    w.step()
    w.run(1.0)
    assert [v.stats.hp - v.hp for v in (v1, v2, v3, bal)] == [1100.0] * 4
    assert (v1.x, v1.y) == pytest.approx((29.0, 31.0)) and (v2.x, v2.y) == pytest.approx((33.0, 31.0))
    assert (v3.x, v3.y) == pytest.approx((31.0, 34.0)) and (bal.x, bal.y) == pytest.approx((31.0, 28.0))
    # Set off before the first tick, it went off in the tenth (1 s later).
    assert w.knockbacks == [(9, bomb.id, [v1.id, v2.id, v3.id, bal.id])]


def test_meteor_golem_throws_comes_apart_and_joins_again():
    w = th17_world([Placement("gold_storage", 20, 20, 18)], {"meteor_golem": 1}, {"meteor_golem": 2})
    g = spawn(w, "meteor_golem", 27.0, 21.5)                 # 4 tiles from the storage
    store = next(b for b in w.buildings if b.stats.name == "gold_storage")
    while not w.hurls:
        w.step()
    assert w.hurls == [(w._tick - 1, g.id, 23.0, 21.5)] and g.hp == 0 and w.troops_lost == 0
    assert store.stats.hp - store.hp == 530.0
    thrown, stay = w.troops[-2:]
    assert thrown.stats.name == stay.stats.name == "meteormite" and thrown.stats.level == 2
    assert thrown.hp == stay.hp == g.stats.hp / 2
    assert (stay.x, stay.y) == (27.0, 21.5) and stay.rejoin and thrown.partner is stay
    assert 22.5 < thrown.x <= 23.0                             # on the near side of the storage
    w._damage_troop(stay, 1000.0)
    while w.troops[-1].stats.name != "meteor_golem":
        w.step()
    again = w.troops[-1]
    # Joined where the thrown one was, hit points added up, and no damage for 1 s.
    assert thrown.hp == 0 and stay.hp == 0 and w.troops_lost == 0
    assert again.hp == g.stats.hp - 1000.0 and (again.x, again.y) == (thrown.x, thrown.y)
    assert again.immune == w._tick + 5
    w._damage_troop(again, 500.0)
    assert again.hp == g.stats.hp - 1000.0
    # Next to its target it throws again one wind-up (1 s) later; the halves
    # are together again the tick after.
    before = len(w.hurls)
    w.run(1.1)
    assert len(w.hurls) == before + 1 and w.troops[-1].stats.name == "meteormite"
    w.step()
    assert w.troops[-1].stats.name == "meteor_golem"


def test_defenses_keep_the_meteor_golem_as_it_comes_apart_and_joins():
    w = th17_world([Placement("gold_storage", 20, 20, 18), Placement("cannon", 30, 18, 21)],
                   {"meteor_golem": 1}, {"meteor_golem": 2})
    g = spawn(w, "meteor_golem", 27.0, 21.5)
    cannon = next(b for b in w.buildings if b.stats.name == "cannon")
    while not w.hurls:
        w.step()
    thrown, stay = w.troops[-2:]
    assert cannon.target is stay and g.hp == 0
    while w.troops[-1].stats.name != "meteor_golem":
        w.step()
    assert cannon.target is w.troops[-1]


def test_meteormite_whose_partner_fell_fights_on():
    w = th17_world([Placement("gold_storage", 20, 20, 18)], {"meteor_golem": 1}, {"meteor_golem": 2})
    spawn(w, "meteor_golem", 27.0, 21.5)
    while not w.hurls:
        w.step()
    thrown, stay = w.troops[-2:]
    w._damage_troop(thrown, 1e9)
    w.step()
    assert not stay.rejoin and stay.partner is None
    assert w.troops_lost == 1
    w.run(3.0)
    assert stay.target is not None and stay.hp > 0


def test_sky_wagon_throws_barrels_then_breaks_apart():
    w = th17_world([Placement("mortar", 20, 20, 17), Placement("mortar", 26, 20, 17), Placement("mortar", 20, 26, 17)],
                   {"sky_wagon": 1}, {"sky_wagon": 1}, castle_troops=["pekka", "archer"], hall=(38, 2))
    wagon = spawn(w, "sky_wagon", 21.5, 30.0)
    mortars = [b for b in w.buildings if b.stats.name == "mortar"]
    while not w.barrels:
        w.step()
    assert wagon.target is mortars[2] and [m.stats.hp - m.hp for m in mortars] == [0.0, 0.0, 8.0]
    w.step()
    came = Counter((t.stats.name, t.stats.level) for t in w.troops[1:])
    assert came == {("minion", 10): 2, ("balloon", 9): 1, ("baby_dragon", 8): 1, ("archer", 13): 1}
    assert [st.name for st in w._castle_left] == ["pekka"]
    while wagon.hp > 0:
        w.step()
    # Four barrels (on the mortars, then on the town hall: a defense at town
    # hall 17), the pekka riding in the last; then it breaks apart.
    assert [b[2:] for b in w.barrels] == [(21.5, 29, "sky_wagon"), (21.5, 23, "sky_wagon"), (26, 23, "sky_wagon"),
                                         (38, 6, "sky_wagon")]
    assert w.siege_breaks[-1] == (w.barrels[-1][0], wagon.id)
    w.step()
    assert w._castle_left == [] and [t.stats.name for t in w.troops].count("pekka") == 1


def test_sneezy_follows_her_hero_and_sneezes_boogers():
    w = th17_world([Placement("gold_mine", 20, 20, 17), Placement("mortar", 30, 30, 17)],
                   {"barbarian_king": 1}, {"sneezy": 10, "barbarian_king": 100},
                   pets={"barbarian_king": "sneezy"}, hall=(40, 2))
    spawn(w, "barbarian_king", 21.5, 34.0)
    king, sn = w._heroes["barbarian_king"], w._pets_out["barbarian_king"]
    w.run(25.0)
    boogers = [t for t in w.troops if t.stats.name == "booger"]
    assert [round(t.deployed_at, 1) for t in boogers] == [10.0, 20.0]
    assert all(t.stats.level == 10 and t.stats.hp == 2000.0 for t in boogers)
    assert np.hypot(sn.x - king.x, sn.y - king.y) <= 5.5 + 3.0 * 0.1
    assert sn.target is None                                  # she does not fight while he is up
    # A third booger waits while two of hers are alive.
    w.run(10.0)
    assert all(t.hp > 0 for t in boogers) and sum(t.stats.name == "booger" for t in w.troops) == 2
    w._damage_troop(boogers[0], 1e9)
    w.run(10.0)
    assert sum(t.stats.name == "booger" for t in w.troops) == 3
    # Her hero down, she goes for defenses.
    w._damage_troop(king, 1e9)
    w.run(0.5)
    assert sn.target is not None and sn.target in w._defenses


def test_heroic_spell_lets_ground_units_walk_over_walls():
    def world():
        return th17_world([Placement("gold_mine", 20, 20, 17), *wall_ring(17, 17, 25, 25, 18)],
                          {"pekka": 1, "heroic_spell": 1}, {"pekka": 12, "heroic_spell": 1})
    w = world()
    p = spawn(w, "pekka", 30.0, 21.5)
    assert w.deploy("heroic_spell", 30.0, 21.5)
    assert p.heroic_until == w._tick + 98 and p.haste_add == pytest.approx(5 * stats.SHOWN_SPEED_TO_TILES)
    hp = p.hp
    w._damage_troop(p, 100.0)
    assert hp - p.hp == pytest.approx(66.0)                     # 34 % less
    w.run(6.0)
    walls = [b for b in w.buildings if b.is_wall]
    mine = next(b for b in w.buildings if b.stats.name == "gold_mine")
    assert all(b.hp == b.stats.hp for b in walls) and mine.hp < mine.stats.hp
    # Without it the pekka breaks a wall to get in.
    w = world()
    p = spawn(w, "pekka", 30.0, 21.5)
    w.run(6.0)
    assert any(b.hp < b.stats.hp for b in w.buildings if b.is_wall)


def test_env_and_generator_at_town_hall_17():
    layout = generate_base(17, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert (names["multi_gear_tower"], names["firespitter"], names["ricochet_cannon"], names["multi_archer_tower"],
            names["cannon"], names["archer_tower"], names["eagle_artillery"], names["giga_bomb"]) == \
        (1, 2, 3, 3, 0, 2, 0, 1)
    env = ClashAttackEnv(th_level=17, army=FULL_ARMIES[17], castle_troops=["pekka", "archer"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("multi_gear_tower_hp", "firespitter_hp", "meteor_golem", "sky_wagon"):
        assert name in GRID_CHANNELS
    assert {"meteor_golem", "sky_wagon", "heroic_spell"} <= set(DEPLOY_TYPES)
    assert not {"meteormite", "sneezy", "booger"} & set(DEPLOY_TYPES)
    for army in (FULL_ARMIES[17], CHALLENGE_ARMIES[17]):
        assert stats.army_problems(army, 17) == []
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    assert env.world.pets == {"barbarian_king": "mighty_yak", "archer_queen": "unicorn",
                              "grand_warden": "electro_owl", "dragon_duke": "phoenix"}
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th17_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[17], 17, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[17], 17, "line", 0)
    assert world_digest(w1) == world_digest(w2)



# ------------------------------------------------------------- town hall 18

def th18_world(extra, army, levels=None, hall=(2, 2), guardian=None, **kw):
    """A town hall 18 base: the town hall (its guardian at it: the longshot
    unless `guardian` names another) and a plain builder hut out of the way,
    plus `extra`. No pets unless asked for."""
    kw.setdefault("pets", {})
    return World([Placement("town_hall", hall[0], hall[1], 18, mode=guardian), Placement("builder_hut", 40, 40),
                  *extra], army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 18), **kw)


def test_town_hall_18_data():
    assert 18 in stats.th_levels()
    counts, traps = stats.building_counts(18), stats.trap_counts(18)
    assert [counts.get(n, 0) for n in ("revenge_tower", "super_wizard_tower", "wizard_tower", "multi_gear_tower",
                                       "firespitter", "cannon", "archer_tower", "wall")] == [1, 2, 2, 1, 2, 0, 2, 325]
    assert traps == {"bomb": 8, "spring_trap": 9, "air_bomb": 8, "giant_bomb": 8, "seeking_air_mine": 9,
                     "skeleton_trap": 4, "tornado_trap": 1, "giga_bomb": 1}
    assert (stats.camp_capacity(18), stats.spell_capacity(18), stats.hero_slots(18)) == (352, 11, 4)
    assert (stats.siege_capacity(18), stats.castle_capacity(18)) == (2, 55)
    names = ("meteor_golem", "sky_wagon", "heroic_spell", "barbarian_king", "archer_queen", "minion_prince",
             "grand_warden", "royal_champion", "dragon_duke", "pekka", "thrower", "troop_launcher")
    assert [stats.troop_level_at_th(n, 18) for n in names] == [3, 4, 3, 110, 110, 95, 85, 55, 25, 13, 4, 4]
    assert [stats.pet_level_at_th(n, 18) for n in ("greedy_raven", "sneezy", "diggy", "angry_jelly", "unicorn")] == \
        [10, 10, 15, 15, 15]
    assert stats.pet_level_at_th("greedy_raven", 17) == 0
    # The town hall: no weapon from level 18, a guardian instead (DEF-36).
    hall = stats.building("town_hall", 18)
    assert (hall.hp, hall.category, hall.is_defense, hall.artillery, hall.dps, hall.range, hall.guardians) == \
        (10800.0, "town_hall", False, False, 0.0, 0.0, ("longshot", "smasher", "logger"))
    assert stats.building("town_hall", 17).guardians == () and stats.building("town_hall", 17).artillery
    assert stats.guardian_names() == ["longshot", "smasher", "logger"]
    assert [stats.guardian_level_at_th(n, 18) for n in stats.guardian_names()] == [5, 5, 5]
    assert [stats.guardian_level_at_th(n, 17) for n in stats.guardian_names()] == [0, 0, 0]
    ls, sm, lg = stats.troop("longshot", 5), stats.troop("smasher", 5), stats.troop("logger", 5)
    assert (ls.hp, ls.damage_per_hit, ls.range, ls.attack_speed, ls.splash_radius, ls.patrol_radius, ls.death_damage,
            ls.death_radius, ls.death_air, ls.splash_both, ls.poison_share, ls.speed, ls.guardian, ls.hits_air) == \
        (11000.0, 810.0, 11.0, 1.8, 1.0, 17.0, 1000.0, 3.5, True, False, 0.3, 1.5, True, True)
    assert (sm.hp, sm.damage_per_hit, sm.range, sm.splash_radius, sm.splash_both, sm.patrol_radius, sm.speed,
            sm.hall_rage_mult, sm.hall_rage_speed, sm.death_rage_radius, sm.death_rage_time, sm.death_rage_boost) == \
        (16000.0, 1260.0, 1.25, 2.5, True, 12.0, 2.5, 1.6, 1.5, 5.0, 18.0, 0.6)
    assert (lg.hp, lg.damage_per_hit, lg.range, lg.attack_speed, lg.splash_radius, lg.patrol_radius, lg.pushback,
            lg.log_roll, lg.speed) == (12000.0, 875.0, 7.0, 2.5, 1.0, 14.0, 1.0, 6.0, 1.0)
    assert stats.troop("logger", 1).log_roll == 5.0 and stats.troop("smasher", 10).hp == 21000.0
    # The revenge tower (DEF-37): nothing before its first stage.
    rt = stats.building("revenge_tower", 2)
    assert (rt.hp, rt.dps, rt.range, rt.stage_at, rt.hits_air, rt.is_defense) == (6200.0, 0.0, 0.0, (5, 25, 50), True, True)
    stages = [stats.building("revenge_tower", 1, f"stage_{k}") for k in (1, 2, 3)]
    assert [(s.range, s.attack_speed, s.damage_per_hit, s.chain_targets, s.chain_decay, s.chain_distance)
            for s in stages] == [(11.0, 1.2, 450.0, 0, 0.0, 0.0), (11.0, 0.6, 225.0, 2, 0.4, 2.0),
                                 (11.0, 0.35, 225.0, 3, 0.4, 2.0)]
    with pytest.raises(ValueError):
        stats.building("revenge_tower", 1, "stage_4")
    sw = stats.building("super_wizard_tower", 2)
    assert (sw.hp, sw.damage_per_hit, sw.range, sw.attack_speed, sw.chain_targets, sw.chain_distance,
            sw.chain_decay, sw.chain_flat, sw.hits_air) == (6300.0, 416.0, 8.0, 1.3, 16, 4.0, 0.6, True, True)
    gr = stats.troop("greedy_raven", 10)
    assert (gr.hp, gr.damage_per_hit, gr.range, gr.attack_speed, gr.flying, gr.targets, gr.favorite_damage_mult,
            gr.pet_rule, gr.pet_radius, gr.pet) == (3500.0, 65.1, 8.0, 0.42, True, "resources", 5.0,
                                                    "resources_near", 7.0, True)
    # Everything else stays as it was below town hall 18.
    assert stats.building("wizard_tower", 17).hp == stats.building("wizard_tower", 17).hp
    assert stats.troop("pekka", 12).hp == 8200.0


def test_the_guardian_stands_at_the_town_hall_and_goes_for_attackers_near_it():
    w = th18_world([], {"pekka": 2, "dragon": 1}, {"pekka": 13, "dragon": 13}, hall=(20, 20))
    assert w._hall not in w._defenses                         # no weapon from level 18
    (g,) = w.defenders
    assert (g.stats.name, g.stats.level, g.hp, g.x, g.y, g.home) == ("longshot", 5, 11000.0, 22.0, 22.0, w._hall)
    a = pin(spawn(w, "pekka", 22.0, 34.0))                    # 12 tiles: inside its 17-tile patrol, out of range
    b = pin(spawn(w, "pekka", 22.5, 34.0))
    d = pin(spawn(w, "dragon", 22.0, 34.3))
    while a.hp == a.stats.hp:
        w.step()
    # One splash hit (810) on both pekkas; the dragon, in the other layer, is spared.
    assert (a.stats.hp - a.hp, b.stats.hp - b.hp, d.hp) == (810.0, 810.0, d.stats.hp)
    assert 22.5 < g.y < 24.0                                  # it walked into range (11 tiles)
    # When it falls it blows up: 1000 to the attacking units within 3.5 tiles, air too.
    g.x, g.y = 22.0, 33.0
    w._hurt(g, 1e9)
    assert (a.stats.hp - a.hp, d.stats.hp - d.hp) == (1810.0, 1000.0)


def test_a_guardian_takes_thirty_percent_of_a_poison():
    lost = []
    for share in (None, 1.0):
        w = th18_world([], {"poison_spell": 1, "goblin": 1}, {"poison_spell": 1}, hall=(20, 20))   # the goblin stays in hand
        (g,) = w.defenders
        g.stats = replace(g.stats, speed=0.0, **({} if share is None else {"poison_share": share}))
        assert w.deploy("poison_spell", g.x, g.y)
        w.run(4.0)
        lost.append(g.stats.hp - g.hp)
    assert lost[1] > 0 and lost[0] == pytest.approx(0.3 * lost[1])


def test_the_smasher_is_enraged_when_the_town_hall_falls_and_leaves_a_rage_when_he_does():
    w = th18_world([Placement("mortar", 26, 20, 18)], {"pekka": 1}, {"pekka": 13}, hall=(20, 20), guardian="smasher")
    (g,) = w.defenders
    assert (g.stats.name, g.damage_mult, g.haste_add) == ("smasher", 1.0, 0.0)
    w._damage_building(w._hall, 1e9)
    assert w.town_hall_destroyed and (g.damage_mult, g.haste_add) == (1.6, 1.5)
    mortar = next(b for b in w.buildings if b.stats.name == "mortar")
    g.x, g.y = 27.0, 23.0                                     # 1.5 tiles from the mortar's center
    w._hurt(g, 1e9)
    assert w._rages == [[w._tick + 180, 27.0, 23.0, 25.0, 0.6]]
    assert (mortar.raged_until, mortar.rage_boost) == (w._tick + 180, 0.6)


def test_the_smasher_splash_reaches_ground_and_air():
    w = th18_world([], {"pekka": 1, "dragon": 1}, {"pekka": 13, "dragon": 13}, hall=(20, 20), guardian="smasher")
    (g,) = w.defenders
    p = pin(spawn(w, "pekka", 22.0, 24.5))
    d = pin(spawn(w, "dragon", 23.0, 25.0))
    while p.hp == p.stats.hp:
        w.step()
    assert (p.stats.hp - p.hp, d.stats.hp - d.hp) == (1260.0, 1260.0)


def test_the_logger_log_rolls_on_and_knocks_units_back():
    w = th18_world([], {"pekka": 3, "dragon": 1}, {"pekka": 13, "dragon": 13}, hall=(20, 20), guardian="logger")
    (g,) = w.defenders
    ps = [pin(spawn(w, "pekka", 22.0, 30.0 + 2 * k)) for k in range(3)]
    d = pin(spawn(w, "dragon", 22.3, 33.0))
    while not w.guardian_logs:
        w.step()
    tick, gid, hit = w.guardian_logs[0]
    # It hit the nearest pekka 7 tiles off and every unit, ground or air,
    # within a tile of the 6 tiles it rolled on, 875 each, each pushed a tile along.
    assert gid == g.id and sorted(hit) == sorted(t.id for t in ps + [d])
    assert [t.stats.hp - t.hp for t in ps + [d]] == [875.0] * 4
    assert [(t.x, t.y) for t in ps + [d]] == [(22.0, 31.0), (22.0, 33.0), (22.0, 35.0), (22.3, 34.0)]


def test_the_revenge_tower_wakes_and_grows_with_the_buildings_destroyed():
    mines = [Placement("gold_mine", 3 + 4 * k, 36, 18) for k in range(8)]
    w = th18_world([Placement("revenge_tower", 20, 20, 1), *mines], {"pekka": 3}, {"pekka": 13}, hall=(36, 2))
    rt = next(b for b in w.buildings if b.stats.name == "revenge_tower")
    w.defenders[0].x = 99.0                                   # the longshot out of the way
    ps = [pin(spawn(w, "pekka", 21.5 + 0.8 * k, 28.0)) for k in range(3)]
    w.run(5.0)
    assert rt in w._defenses and rt.stage == 0 and all(t.hp == t.stats.hp for t in ps)
    for b in [b for b in w.buildings if b.stats.name == "gold_mine"][:5]:
        w._damage_building(b, 1e9)
    assert (w.destroyed_scored, rt.stage, rt.stats.attack_speed) == (5, 1, 1.2)
    while all(t.hp == t.stats.hp for t in ps):
        w.step()
    assert sorted(t.stats.hp - t.hp for t in ps) == [0.0, 0.0, 450.0] and not w.ricochets
    w.destroyed_scored = 25
    w._revenge_stage()
    assert (rt.stage, rt.stats.attack_speed, rt.stats.damage_per_hit) == (2, 0.6, 225.0)
    for t in ps:
        t.hp = t.stats.hp
    while not w.ricochets:
        w.step()
    assert [t.stats.hp - t.hp for t in ps] == [225.0, 135.0, 0.0]   # one bounce, 40 % less
    w.destroyed_scored = 50
    w._revenge_stage()
    for t in ps:
        t.hp = t.stats.hp
    del w.ricochets[:]
    while len(w.ricochets) < 2:
        w.step()
    assert rt.stage == 3 and [t.stats.hp - t.hp for t in ps] == [225.0, 135.0, 81.0]   # two bounces
    assert [r[2:] for r in w.ricochets] == [(ps[0].id, ps[1].id), (ps[1].id, ps[2].id)]
    assert w._revenge == []                                   # nothing left to wait for


def test_the_super_wizard_tower_bolt_chains_to_fifteen_more():
    w = th18_world([Placement("super_wizard_tower", 20, 20, 1)], {"pekka": 18, "dragon": 2},
                   {"pekka": 13, "dragon": 13}, hall=(36, 2))
    w.defenders[0].x = 99.0
    ps = [pin(spawn(w, "pekka", 21.5 + (k % 5) * 0.7, 27.0 + (k // 5) * 0.7)) for k in range(18)]
    near_dragon = pin(spawn(w, "dragon", 22.0, 27.5))
    far_dragon = pin(spawn(w, "dragon", 21.0, 40.0))
    while not w.zaps:
        w.step()
    _, tower, hit = w.zaps[0]
    target = next(t for t in ps + [near_dragon] if t.id == hit[0])
    others = [t for t in ps + [near_dragon] if t.id in hit[1:]]
    assert len(hit) == 16 and target.stats.hp - target.hp == 377.0
    assert all(t.stats.hp - t.hp == pytest.approx(150.8) for t in others)
    assert sum(t.hp < t.stats.hp for t in ps + [near_dragon, far_dragon]) == 16
    assert far_dragon.hp == far_dragon.stats.hp


def test_the_greedy_raven_goes_for_resources_near_its_hero_for_five_times_the_damage():
    lay = [Placement("mortar", 20, 20, 18), Placement("gold_storage", 26, 20, 19), Placement("gold_mine", 10, 30, 18)]
    w = th18_world(lay, {"barbarian_king": 1}, {"greedy_raven": 10}, hall=(36, 2),
                   pets={"barbarian_king": "greedy_raven"})
    w.defenders[0].x = 99.0
    assert w.deploy("barbarian_king", 21.5, 27.0)
    raven = w.troops[-1]
    store = next(b for b in w.buildings if b.stats.name == "gold_storage")
    while store.hp == store.stats.hp:
        w.step()
    assert raven.stats.name == "greedy_raven" and raven.target is store
    assert store.stats.hp - store.hp == pytest.approx(5 * 65.1)


def test_env_and_generator_at_town_hall_18():
    layout = generate_base(18, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert (names["revenge_tower"], names["super_wizard_tower"], names["wizard_tower"], names["air_bomb"],
            names["multi_gear_tower"]) == (1, 2, 2, 8, 1)
    env = ClashAttackEnv(th_level=18, army=FULL_ARMIES[18], castle_troops=["pekka", "archer"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("revenge_tower_hp", "super_wizard_tower_hp"):
        assert name in GRID_CHANNELS
    assert not {"longshot", "smasher", "logger", "greedy_raven"} & set(DEPLOY_TYPES)
    for army in (FULL_ARMIES[18], CHALLENGE_ARMIES[18]):
        assert stats.army_problems(army, 18) == []
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    assert [d.stats.name for d in env.world.defenders if d.stats.guardian] == ["longshot"]
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th18_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[18], 18, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[18], 18, "line", 0)
    assert world_digest(w1) == world_digest(w2)


# ------------------------------------------------------------- town hall 19

def th19_world(extra, army, levels=None, hall=(2, 2), troops=None, shrine=(40, 2), guardian=None, **kw):
    """A town hall 19 base: the town hall (its troops: barbarians unless
    `troops` names others), the guardian shrine at `shrine` (None: none; its
    guardian the longshot unless `guardian` names another) and a plain
    builder hut out of the way, plus `extra`. No pets unless asked for."""
    kw.setdefault("pets", {})
    posts = [Placement("guardian_shrine", shrine[0], shrine[1], 1, mode=guardian)] if shrine else []
    return World([Placement("town_hall", hall[0], hall[1], 19, mode=troops), Placement("builder_hut", 40, 40),
                  *posts, *extra], army, levels or {}, seed=0, attacker_th=kw.pop("attacker_th", 19), **kw)


def test_town_hall_19_data():
    assert max(stats.th_levels()) == 19
    counts, traps = stats.building_counts(19), stats.trap_counts(19)
    assert [counts.get(n, 0) for n in ("spiky_tower", "firecracker_tower", "guardian_shrine", "archer_tower",
                                       "scattershot", "air_defense", "revenge_tower", "super_wizard_tower",
                                       "wall")] == [2, 2, 1, 0, 0, 5, 1, 2, 350]
    assert traps == {"bomb": 8, "spring_trap": 10, "air_bomb": 8, "giant_bomb": 8, "seeking_air_mine": 9,
                     "skeleton_trap": 4, "tornado_trap": 1, "giga_bomb": 1}
    assert (stats.camp_capacity(19), stats.spell_capacity(19), stats.hero_slots(19)) == (352, 11, 4)
    assert (stats.siege_capacity(19), stats.castle_capacity(19)) == (2, 60)
    names = ("meteor_golem", "sky_wagon", "heroic_spell", "barbarian_king", "archer_queen", "minion_prince",
             "grand_warden", "royal_champion", "dragon_duke", "pekka", "barbarian", "archer", "wizard")
    assert [stats.troop_level_at_th(n, 19) for n in names] == [4, 4, 4, 115, 115, 100, 90, 60, 30, 14, 14, 15, 15]
    assert [stats.guardian_level_at_th(n, 19) for n in stats.guardian_names()] == [5, 10, 5]
    hall = stats.building("town_hall", 19)
    assert (hall.hp, hall.is_defense, hall.guardians, hall.trigger_radius, hall.hall_default) == \
        (11200.0, False, (), 13.0, "barbarian")
    assert hall.hall_troops == (("barbarian", 15, 3, 1), ("archer", 15, 4, 15), ("wizard", 4, 1, 15))
    assert stats.building("town_hall", 18).hall_troops == () and stats.building("town_hall", 18).trigger_radius == 0
    shrine = stats.building("guardian_shrine", 1)
    assert (shrine.hp, shrine.size, shrine.category, shrine.guardians) == (2000.0, 3, "other",
                                                                           ("longshot", "smasher", "logger"))
    sp = [stats.building("spiky_tower", k) for k in (1, 2)]
    assert [(s.hp, s.retaliate, s.range, s.spin_up, s.dps, s.is_defense) for s in sp] == \
        [(5959.0, 0.06, 11.0, 1.0, 0.0, True), (6363.0, 0.09, 11.0, 1.0, 0.0, True)]
    fc = stats.building("firecracker_tower", 2)
    assert (fc.hp, fc.range, fc.min_range, fc.attack_speed, fc.damage_per_hit, fc.inner_min, fc.outer_max,
            fc.outer_min, fc.scatter_cone, fc.scatter_both, fc.projectile_speed) == \
        (6700.0, 10.0, 0.0, 1.792, 555.52, 385.0, 385.0, 200.0, 90.0, True, 5.0)
    assert stats.building("scattershot", 7).scatter_both is False


def test_the_guardian_stands_on_the_shrine_from_town_hall_19():
    w = th19_world([], {"pekka": 1}, {"pekka": 14}, shrine=(20, 20), guardian="smasher")
    (g,) = w.defenders
    shrine = next(b for b in w.buildings if b.stats.name == "guardian_shrine")
    assert (g.stats.name, g.stats.level, g.hp, g.home, g.x, g.y) == ("smasher", 10, 21000.0, shrine, 21.5, 21.5)
    assert th19_world([], {"pekka": 1}, shrine=None).defenders == []      # no shrine, no guardian


def test_town_hall_troops_come_out_in_groups():
    w = th19_world([], {"pekka": 1}, {"pekka": 14}, hall=(20, 20), shrine=None)
    hall = w._hall
    assert len(hall.garrison) == 15 and {(u.name, u.level) for u in hall.garrison} == {("barbarian", 14)}
    p = pin(spawn(w, "pekka", 22.0, 36.0))                     # 14 tiles from its center: too far
    w.run(1.0)
    assert w.defenders == []
    p.y = 34.5                                                 # 12.5 tiles: inside its 13
    w.step()
    assert [d.stats.name for d in w.defenders] == ["barbarian"] * 3
    w.run(0.3)
    assert len(w.defenders) == 3                               # the next group 0.32 s later
    w.run(0.1)
    assert len(w.defenders) == 6
    archers = th19_world([], {}, troops="archer", shrine=None)._hall
    assert (len(archers.garrison), archers.release_group, archers.garrison[0].level) == (15, 4, 15)
    with pytest.raises(ValueError):
        th19_world([], {}, troops="pekka", shrine=None)


def test_the_spiky_tower_answers_hits_once_awake():
    w = th19_world([Placement("spiky_tower", 20, 20, 2)], {"pekka": 1, "electro_dragon": 1},
                   {"pekka": 14, "electro_dragon": 10}, shrine=None, hall=(36, 2))
    spiky = next(b for b in w.buildings if b.stats.name == "spiky_tower")
    p = spawn(w, "pekka", 21.5, 25.0)
    w.run(6.0)
    assert spiky.spiky_from >= 0
    assert w.spikes and all(s[1:3] == (spiky.id, p.id) for s in w.spikes)
    assert all(s[3] == pytest.approx(0.09 * p.stats.hp) for s in w.spikes)
    assert p.stats.hp - p.hp == pytest.approx(len(w.spikes) * 0.09 * p.stats.hp)
    # Before it wakes it answers nothing; a chain is never answered.
    w2 = th19_world([Placement("spiky_tower", 20, 20, 1)], {"electro_dragon": 1}, {"electro_dragon": 10},
                    shrine=None, hall=(36, 2))
    e = spawn(w2, "electro_dragon", 21.5, 25.0)
    w2.run(8.0)
    spiky2 = next(b for b in w2.buildings if b.stats.name == "spiky_tower")
    assert spiky2.hp < spiky2.stats.hp and w2.spikes == [] and e.hp == e.stats.hp


def test_the_spiky_tower_does_not_answer_the_hit_that_destroys_it():
    w = th19_world([Placement("spiky_tower", 20, 20, 1)], {"pekka": 1}, {"pekka": 14}, shrine=None, hall=(36, 2))
    spiky = next(b for b in w.buildings if b.stats.name == "spiky_tower")
    spawn(w, "pekka", 21.5, 25.0)
    while not w.spikes:
        w.step()
    spiky.hp = 1.0                                             # the next hit destroys it
    while spiky.hp > 0:
        w.step()
    assert len(w.spikes) == 1


def test_the_firecracker_tower_cone_reaches_both_layers():
    w = th19_world([Placement("firecracker_tower", 20, 20, 1)], {"pekka": 1, "dragon": 1},
                   {"pekka": 14, "dragon": 14}, shrine=None, hall=(36, 2))
    p = pin(spawn(w, "pekka", 21.5, 28.0))
    d = pin(spawn(w, "dragon", 21.5, 30.5))                    # 2.5 tiles behind it, in the air
    while p.hp == p.stats.hp:
        w.step()
    assert p.stats.hp - p.hp == pytest.approx(537.6)
    assert d.stats.hp - d.hp == pytest.approx(365 + (190 - 365) * 1.5 / 4)


def test_env_and_generator_at_town_hall_19():
    layout = generate_base(19, np.random.default_rng(1))
    names = Counter(p.name for p in layout)
    assert (names["spiky_tower"], names["firecracker_tower"], names["guardian_shrine"], names["archer_tower"],
            names["scattershot"], names["air_defense"]) == (2, 2, 1, 0, 0, 5)
    env = ClashAttackEnv(th_level=19, army=FULL_ARMIES[19], castle_troops=["pekka", "archer"])
    check_env(env, skip_render_check=True)
    assert env.observation_space["grid"].shape == (len(GRID_CHANNELS), 44, 44)
    assert env.action_space.n == 1 + len(DEPLOY_TYPES) * 22 * 22
    for name in ("spiky_tower_hp", "firecracker_tower_hp"):
        assert name in GRID_CHANNELS
    for army in (FULL_ARMIES[19], CHALLENGE_ARMIES[19]):
        assert stats.army_problems(army, 19) == []
    for agent in (RandomAgent(seed=0), FunnelAgent()):
        run_episode(env, agent, seed=0)
        assert env.world.destroyed_scored > 0
    assert [d.stats.name for d in env.world.defenders if d.stats.guardian] == ["longshot"]
    bases = sorted(Path(__file__).resolve().parents[1].glob("bases/th19_*.json"))
    assert len(bases) == 6
    w1 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[19], 19, "line", 0)
    w2 = scripted_attack(load_layout(bases[0]), FULL_ARMIES[19], 19, "line", 0)
    assert world_digest(w1) == world_digest(w2)

if __name__ == "__main__":
    import sys
    if "--record" in sys.argv:
        for key in RECORDED_ATTACKS:
            print(f'    "{key}": {recorded_attack(key)!r},')


def test_every_summoned_unit_has_a_row_for_every_level_it_is_summoned_at():
    """`stats.troop` takes the last row for a level past it, so a missing row
    would go unnoticed (henchmen stopped at level 5 of 7)."""
    troops, spells, gear = (stats._load(f"{f}.toml") for f in ("troops", "spells", "equipment"))
    for source in (troops, spells, gear):
        for name, raw in source.items():
            unit = raw.get("summons")
            asked = [row["summon_level"] for row in raw.get("levels", []) if "summon_level" in row]
            if isinstance(unit, str) and asked:
                assert max(asked) <= len(troops[unit]["levels"]), (name, unit)
    rows = [(stats.troop("henchman", lv).hp, stats.troop("henchman", lv).dps) for lv in range(1, 8)]
    assert rows == [(1600, 102), (1700, 110), (1750, 118), (1800, 126), (1950, 134), (2100, 142), (2500, 150)]
    assert [stats.troop("totem", lv).hp for lv in range(1, 6)] == \
        [row["totem_hp"] for row in spells["totem_spell"]["levels"]]
