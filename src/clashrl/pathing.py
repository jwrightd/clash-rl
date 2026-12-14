"""Flow-field pathfinding on the tile grid.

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


def compute_flow_field(terrain: np.ndarray, goal_tiles: list[tuple[int, int]]) -> np.ndarray:
    """Return dist[x, y] = path cost from tile (x, y) to the goal.

    `terrain` holds FREE / WALL / BLOCKED per tile. Goal tiles (the target's
    footprint) have cost 0 even though they are occupied by the building.
    """
    w, h = terrain.shape
    dist = np.full((w, h), np.inf)
    heap: list[tuple[float, int, int]] = []
    for gx, gy in goal_tiles:
        dist[gx, gy] = 0.0
        heap.append((0.0, gx, gy))
    heapq.heapify(heap)

    # Plain lists are much faster than numpy element access in this hot loop.
    terr = terrain.tolist()
    d = dist.tolist()

    while heap:
        cost, x, y = heapq.heappop(heap)
        if cost > d[x][y]:
            continue
        # Cost of a troop stepping INTO (x, y) from a neighbor.
        enter_extra = WALL_PENALTY if terr[x][y] == WALL else 0.0
        for dx, dy, step in NEIGHBORS:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                continue
            if terr[nx][ny] == BLOCKED:
                continue
            # No cutting corners: both tiles beside a diagonal step must be free.
            if dx and dy and not (terr[nx][y] == FREE and terr[x][ny] == FREE):
                continue
            new_cost = cost + step + enter_extra
            if new_cost < d[nx][ny]:
                d[nx][ny] = new_cost
                heapq.heappush(heap, (new_cost, nx, ny))

    return np.array(d)


def next_tile(dist: np.ndarray, terrain: np.ndarray, x: int, y: int) -> tuple[int, int] | None:
    """The neighbor a troop at tile (x, y) should step to next, or None."""
    w, h = dist.shape
    best = None
    best_cost = math.inf
    for dx, dy, step in NEIGHBORS:
        nx, ny = x + dx, y + dy
        if nx < 0 or ny < 0 or nx >= w or ny >= h:
            continue
        if terrain[nx, ny] == BLOCKED and dist[nx, ny] != 0.0:
            continue
        if dx and dy and not (
            terrain[x + dx, y] == FREE and terrain[x, y + dy] == FREE
        ):
            continue
        c = dist[nx, ny] + step + (WALL_PENALTY if terrain[nx, ny] == WALL else 0.0)
        if c < best_cost:
            best_cost = c
            best = (nx, ny)
    return best if best_cost < math.inf else None
