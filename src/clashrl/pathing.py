"""Path search for ground troops (air troops fly straight and never use this).

The search runs on a grid of cells. For each target building there is one
`Field`: a reverse Dijkstra from the target outward, so every troop heading
for that building shares one search. A field is filled lazily: `settle` runs
the search only until the cell that was asked about is final, and picks up
where it stopped when a farther cell is asked about later. Most questions come
from troops standing close to the building, so most fields stay small.

Cell rules:
  * free cells:      cost of the step (STEP straight, DIAG diagonal)
  * wall cells:      walkable for the search at an extra cost (`extra[cell]`).
                     A path that crosses one means "break this wall". The cost
                     is why troops walk around a wall when a gap is near and
                     go through when the detour is long.
  * blocked cells:   never entered (buildings, the map border)
  * diagonal steps:  always allowed when the destination can be entered. In the
                     real game troops slip between two walls that only touch at
                     a corner, so a diagonal line of walls closes nothing.

Grids are flat lists with a one-cell border of blocked cells, so the loops need
no bounds checks: index `(cx + 1) * stride + (cy + 1)`.
"""

from __future__ import annotations

import heapq
import math

FREE = 0
WALL = 1
BLOCKED = 2

SUB = 1                 # cells per tile side
STEP = 1.0 / SUB        # length of a straight step, in tiles
DIAG = STEP * math.sqrt(2.0)
INF = math.inf
NO_ENTRY = -1.0         # value of a blocked cell in a distance list


def stride(cells: int) -> int:
    return cells + 2


class Field:
    """Walking cost from every cell to one building, filled on demand.

    dist[i]    cost from cell i to the building (INF = not reached yet,
               NO_ENTRY = blocked). The building's own cells are 0.
    parent[i]  the next cell on the cheapest way from i to the building.
    plans      scratch space for the caller: results already worked out from
               this field, by start cell.
    """

    __slots__ = ("dist", "parent", "heap", "plans")

    def __init__(self, template: list[float], goals: list[int]):
        self.dist = dist = template[:]
        self.parent = [-1] * len(dist)
        for g in goals:
            dist[g] = 0.0
        self.heap = [(0.0, g) for g in goals]
        self.plans: dict = {}


def settle(field: Field, extra: list[float], s: int, q: int) -> float:
    """Run the search until the cost of cell `q` is final, and return it
    (INF if there is no way, NO_ENTRY if `q` itself is blocked)."""
    dist, parent, heap = field.dist, field.parent, field.heap
    pop, push = heapq.heappop, heapq.heappush
    step, diag = STEP, DIAG
    orth = (s, -s, 1, -1)
    diags = (s + 1, s - 1, -s + 1, -s - 1)
    while heap and heap[0][0] < dist[q]:
        cost, i = pop(heap)
        if cost > dist[i]:
            continue
        # A troop coming the other way steps INTO cell i: breaking a wall
        # there is paid on top of the step.
        cost += extra[i]
        c = cost + step
        for off in orth:
            j = i + off
            if c < dist[j]:
                dist[j] = c
                parent[j] = i
                push(heap, (c, j))
        c = cost + diag
        for off in diags:
            j = i + off
            if c < dist[j]:
                dist[j] = c
                parent[j] = i
                push(heap, (c, j))
    return dist[q]


def reach_flat(terr: list[int], s: int, start: int, penalty: float) -> tuple[list[float], list[bool]]:
    """Walk outward from cell `start`, paying `penalty` to enter a wall cell.

    Returns (cost, breaks_wall): the cheapest cost to stand on each cell, and
    whether that cheapest route goes through a wall. Wall breakers use it to
    find the buildings that walls are in the way of.
    """
    n = len(terr)
    dist = [INF] * n
    through = [False] * n
    dist[start] = 0.0
    heap = [(0.0, start)]
    pop, push = heapq.heappop, heapq.heappush
    steps = [(off, STEP) for off in (s, -s, 1, -1)] + \
            [(off, DIAG) for off in (s + 1, s - 1, -s + 1, -s - 1)]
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
            c = cost + step if t == 0 else cost + step + penalty
            if c < dist[j]:
                dist[j] = c
                through[j] = via or t == 1
                push(heap, (c, j))
    return dist, through
