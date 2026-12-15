"""Flow-field pathfinding on the tile grid (ground troops only; air troops fly
straight and never use this).

For each target building we run one reverse Dijkstra from its footprint
outward. Every troop heading to that building then just walks "downhill" on
the resulting distance map, so 30 barbarians on one target cost one search.

Tile rules (an approximation of how Clash troops path):
  * empty tiles / rubble:  walkable, cost 1 (1.414 diagonal)
  * live walls:            walkable at an extra cost; a troop that steps into
                           one stops and attacks it. The extra cost is why
                           troops walk around a wall ring if there is a gap
                           nearby, but break through if the detour is long.
  * other live buildings:  impassable
  * diagonal steps:        always allowed when the destination is walkable.
                           In the real game troops slip between two walls that
                           only touch at a corner, so a diagonal line of walls
                           does not close a compartment.

The hot loops work on a flat, padded copy of the grid: index
`(x + 1) * STRIDE + (y + 1)`, with a border of BLOCKED tiles so no bounds
checks are needed. The numpy functions at the bottom wrap them.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

FREE = 0
WALL = 1
BLOCKED = 2

# Extra cost (in tiles) of going through a wall instead of around it.
# ASSUMPTION: calibrate against real troop behavior around wall gaps.
WALL_PENALTY = 10.0

SQRT2 = math.sqrt(2.0)
NEIGHBORS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2),
]
INF = math.inf


def stride(height: int) -> int:
    return height + 2


def pad(terrain: np.ndarray) -> list[int]:
    """Flat padded copy of a [x, y] terrain grid."""
    w, h = terrain.shape
    out = np.full((w + 2, h + 2), BLOCKED, dtype=np.int8)
    out[1:-1, 1:-1] = terrain
    return out.ravel().tolist()


def flat_neighbors(s: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(orthogonal offsets, diagonal offsets) for a padded grid of stride `s`."""
    return (s, -s, 1, -1), (s + 1, s - 1, -s + 1, -s - 1)


def flow_field_flat(terr: list[int], s: int, goals: list[int]) -> list[float]:
    """dist[i] = path cost from padded tile i to the nearest goal tile.

    Goal tiles (the target's footprint) have cost 0 even though they are
    occupied by the building.
    """
    dist = [INF] * len(terr)
    heap = []
    for g in goals:
        dist[g] = 0.0
        heap.append((0.0, g))
    heapq.heapify(heap)
    pop, push = heapq.heappop, heapq.heappush
    orth, diag = flat_neighbors(s)
    penalty = WALL_PENALTY

    while heap:
        cost, i = pop(heap)
        if cost > dist[i]:
            continue
        # Cost of a troop stepping INTO tile i from a neighbor.
        if terr[i] == 1:
            cost += penalty
        c = cost + 1.0
        for off in orth:
            j = i + off
            if c < dist[j] and terr[j] != 2:
                dist[j] = c
                push(heap, (c, j))
        c = cost + SQRT2
        for off in diag:
            j = i + off
            if c < dist[j] and terr[j] != 2:
                dist[j] = c
                push(heap, (c, j))
    return dist


def next_index(dist: list[float], terr: list[int], s: int, i: int) -> int:
    """The padded neighbor a troop on tile i should step to next, or -1."""
    best = -1
    best_cost = INF
    for off in (s, -s, 1, -1):
        j = i + off
        t = terr[j]
        d = dist[j]
        if t == 2 and d != 0.0:
            continue
        c = d + 1.0 if t != 1 else d + 1.0 + WALL_PENALTY
        if c < best_cost:
            best_cost = c
            best = j
    for off in (s + 1, s - 1, -s + 1, -s - 1):
        j = i + off
        t = terr[j]
        d = dist[j]
        if t == 2 and d != 0.0:
            continue
        c = d + SQRT2 if t != 1 else d + SQRT2 + WALL_PENALTY
        if c < best_cost:
            best_cost = c
            best = j
    return best


def reach_flat(terr: list[int], s: int, start: int) -> tuple[list[float], list[bool]]:
    """Walk outward from padded tile `start` with the same costs as the flow field.

    Returns (cost, breaks_wall): the cheapest cost to stand on each tile, and
    whether that cheapest route goes through a wall. Wall breakers use it to
    find the buildings that walls are in the way of.
    """
    n = len(terr)
    dist = [INF] * n
    through = [False] * n
    dist[start] = 0.0
    heap = [(0.0, start)]
    pop, push = heapq.heappop, heapq.heappush
    steps = [(off, 1.0) for off in (s, -s, 1, -1)] + \
            [(off, SQRT2) for off in (s + 1, s - 1, -s + 1, -s - 1)]
    while heap:
        cost, i = pop(heap)
        if cost > dist[i]:
            continue
        via = through[i]
        for off, step in steps:
            j = i + off
            t = terr[j]
            if t == 2:
                continue
            c = cost + step if t == 0 else cost + step + WALL_PENALTY
            if c < dist[j]:
                dist[j] = c
                through[j] = via or t == 1
                push(heap, (c, j))
    return dist, through


# ----------------------------------------------------------- numpy wrappers


def compute_flow_field(terrain: np.ndarray, goal_tiles: list[tuple[int, int]]) -> np.ndarray:
    """Return dist[x, y] = path cost from tile (x, y) to the goal.

    `terrain` holds FREE / WALL / BLOCKED per tile.
    """
    w, h = terrain.shape
    s = stride(h)
    goals = [(gx + 1) * s + gy + 1 for gx, gy in goal_tiles]
    dist = flow_field_flat(pad(terrain), s, goals)
    return np.array(dist).reshape(w + 2, h + 2)[1:-1, 1:-1].copy()


def next_tile(dist: np.ndarray, terrain: np.ndarray, x: int, y: int) -> tuple[int, int] | None:
    """The neighbor a troop at tile (x, y) should step to next, or None."""
    w, h = dist.shape
    s = stride(h)
    padded = np.full((w + 2, h + 2), INF)
    padded[1:-1, 1:-1] = dist
    j = next_index(padded.ravel().tolist(), pad(terrain), s, (x + 1) * s + y + 1)
    if j < 0:
        return None
    return j // s - 1, j % s - 1
