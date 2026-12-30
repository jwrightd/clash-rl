"""Path search for ground troops (air troops fly straight and never use this).

The search runs on a grid of half-tile cells, because only the core of a
building is solid (its footprint less a half-tile rim) while walls fill their
whole tile. For each target building there is one
`Field`: a search from the target outward, so every troop heading for that
building shares one search. A field is filled lazily: `settle` runs the search
(A*, aimed at the cell that was asked about) only until that cell is final,
and picks up where it stopped when another cell is asked about later. Troops
of a group ask from the same side, so most fields stay small.

Cell rules:
  * free cells:      cost of the step (STEP straight, DIAG diagonal)
  * wall cells:      walkable for the search at an extra cost (`extra[cell]`).
                     A path that crosses one means "break this wall". The cost
                     is why troops walk around a wall when a gap is near and
                     go through when the detour is long.
  * blocked cells:   never entered (building cores, the map border)
  * diagonal steps:  always allowed when the destination can be entered. In the
                     real game troops slip between two walls that only touch at
                     a corner, so a diagonal line of walls closes nothing.

Fields are kept when the map changes. Everything that happens in a battle
makes walking cheaper (a building or wall is destroyed, a wall is damaged or
chosen by a troop), and a search that is already under way can take a cheaper
cell in by looking at its neighbors again; `catch_up` does that. Only a wall
getting more expensive again needs fresh fields.

Grids are flat lists with a one-cell border of blocked cells, so the loops need
no bounds checks: index `(cx + 1) * stride + (cy + 1)`.
"""

from __future__ import annotations

import heapq
import math

from .core import core

FREE = 0
WALL = 1
BLOCKED = 2

SUB = 2                 # cells per tile side
STEP = 1.0 / SUB        # length of a straight step, in tiles
DIAG = STEP * math.sqrt(2.0)
INF = math.inf
NO_ENTRY = -1.0         # value of a blocked cell in a distance list


def stride(cells: int) -> int:
    return cells + 2


# How far (in cells) a question may be from the point a field's search is
# aimed at before the search is aimed again.
REFOCUS = 2 * SUB

_COORDS: dict[int, tuple[list[int], list[int]]] = {}


def coords(s: int) -> tuple[list[int], list[int]]:
    """(cell x, cell y) of every flat index of a grid with stride `s`."""
    if s not in _COORDS:
        _COORDS[s] = ([i // s for i in range(s * s)], [i % s for i in range(s * s)])
    return _COORDS[s]


_ESTIMATES: dict[int, tuple[list[float], list[int], int, int]] = {}


def estimates(s: int) -> tuple[list[float], list[int], int, int]:
    """Lookup tables for the estimate of the rest of the way between two cells
    of a grid with stride `s` (the walk with no obstacles: straight steps plus
    diagonal ones).

    Returns (table, wide, w, bias): `wide[i]` is cell i renumbered on a grid
    `w` wide, wide enough that the difference of two numbers names one offset
    (dx, dy), and the estimate from cell i to cell j is
    `table[wide[i] - wide[j] + bias]`. One subtraction and two lookups in the
    search loop, where working it out from the coordinates takes a dozen steps.
    """
    if s not in _ESTIMATES:
        w = 2 * s
        bias = (s - 1) * (w + 1)
        k = DIAG - STEP
        table = [0.0] * ((2 * s - 1) * w)
        for dx in range(-(s - 1), s):
            ax = abs(dx)
            for dy in range(-(s - 1), s):
                ay = abs(dy)
                table[dx * w + dy + bias] = ax * STEP + ay * k if ax > ay else ay * STEP + ax * k
        wide = [(i // s) * w + i % s for i in range(s * s)]
        _ESTIMATES[s] = (table, wide, w, bias)
    return _ESTIMATES[s]


class Field:
    """Walking cost from every cell to one building, filled on demand.

    dist[i]    cost from cell i to the building (INF = not reached yet,
               NO_ENTRY = blocked). The building's own cells are 0.
    parent[i]  the next cell on the cheapest way from i to the building.
    heap       cells still to look at, as (cost + estimate of the rest of the
               way to the focus, cost, cell).
    focus      the cell the search is aimed at (fx, fy are its coordinates).
    plans      scratch space for the caller: results already worked out from
               this field, by start cell.
    seen       how many entries of the caller's change log are worked in.
    """

    __slots__ = ("dist", "parent", "heap", "plans", "seen", "goals", "fx", "fy")

    def __init__(self, template: list[float], goals: list[int], seen: int = 0):
        self.seen = seen
        self.dist = dist = template[:]
        self.parent = [-1] * len(dist)
        for g in goals:
            dist[g] = 0.0
        self.goals = goals
        self.heap: list[tuple[float, float, int]] = []
        self.fx = self.fy = -1
        self.plans: dict = {}


def _aim(field: Field, s: int, qx: int, qy: int) -> None:
    """Point the search of a field at cell (qx, qy): re-sort what is still to
    look at by how promising it is for getting there."""
    est, wide, w, bias = estimates(s)
    wq = qx * w + qy - bias
    if field.fx < 0:
        heap = [(est[wide[i] - wq], 0.0, i) for i in field.goals]
    else:
        # Entries that a cheaper way to their cell has overtaken are dropped.
        dist = field.dist
        heap = [(g + est[wide[i] - wq], g, i) for _, g, i in field.heap if g <= dist[i]]
    heapq.heapify(heap)
    field.heap = heap
    field.fx, field.fy = qx, qy


def settle(field: Field, extra: list[float], s: int, q: int) -> float:
    """Run the search until the cost of cell `q` is final, and return it
    (INF if there is no way, NO_ENTRY if `q` itself is blocked).

    The search is A*: it works toward the field's focus first, so a question
    from one side of the map does not fill in the other side. A question near
    the focus reuses it with some slack in the stopping rule; one farther away
    moves the focus.
    """
    dist = field.dist
    if dist[q] < 0.0:
        return dist[q]
    xs, ys = coords(s)
    qx, qy = xs[q], ys[q]
    step, diag = STEP, DIAG
    k = diag - step
    fx, fy = field.fx, field.fy
    dx = qx - fx if qx > fx else fx - qx
    dy = qy - fy if qy > fy else fy - qy
    if fx < 0 or dx > REFOCUS or dy > REFOCUS:
        _aim(field, s, qx, qy)
        fx, fy = qx, qy
        slack = 0.0
    else:
        # Estimates are for the focus; for q they can be off by the distance
        # between the two.
        slack = dx * step + dy * k if dx > dy else dy * step + dx * k
    parent, heap = field.parent, field.heap
    pop, push = heapq.heappop, heapq.heappush
    est, wide, w, bias = estimates(s)
    wf = fx * w + fy - bias
    sp, sm, wp, wm = s + 1, s - 1, w + 1, w - 1
    while heap and heap[0][0] < dist[q] + slack:
        _, cost, i = pop(heap)
        if cost > dist[i]:
            continue
        # A troop coming the other way steps INTO cell i: breaking a wall
        # there is paid on top of the step.
        cost += extra[i]
        # The eight neighbors, written out: this loop is the hottest code of
        # the simulator. `e` finds a neighbor's estimate of the rest of the
        # way to the focus (see `estimates`).
        e = wide[i] - wf
        c = cost + step
        j = i + s
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e + w], c, j))
        j = i - s
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e - w], c, j))
        j = i + 1
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e + 1], c, j))
        j = i - 1
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e - 1], c, j))
        c = cost + diag
        j = i + sp
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e + wp], c, j))
        j = i + sm
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e + wm], c, j))
        j = i - sm
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e - wm], c, j))
        j = i - sp
        if c < dist[j]:
            dist[j] = c
            parent[j] = i
            push(heap, (c + est[e - wp], c, j))
    return dist[q]


def trace(field: Field, extra: list[float], terr: list[int], occ: list[int], s: int, q: int, r: float,
          pad: int, sub: int, x0: float, x1: float, y0: float, y1: float) -> tuple | None:
    """The walk from cell `q` to the field's building, or None if there is
    none: (tiles walked, wall pieces crossed, id of the first of them or -1,
    the cells up to that wall or to the building).

    A troop with a range `r` of more than a step stops where it can shoot
    from: at the first cell whose center is nearer than `r` to the core
    [x0, x1] x [y0, y1]. `terr` and `occ` say what is in each cell and which
    building; cell 0 of the map is `pad` cells in, a tile is `sub` cells."""
    d = python["settle"](field, extra, s, q)
    if d == INF or d < 0.0:
        return None
    ranged = r > STEP
    dist, parent = field.dist, field.parent
    length = 0.0
    walls = 0
    last = first = -1
    path = []
    r2 = r * r
    i = q
    while True:
        j = parent[i]
        if j < 0:
            break
        off = j - i
        length += STEP if off in (1, -1, s, -s) else DIAG
        if dist[j] == 0.0:
            break                   # the next step is the building itself
        if terr[j] == WALL:
            wid = occ[j]
            if wid != last:
                walls += 1
                last = wid
                if first < 0:
                    first = wid
        else:
            last = -1
            if first < 0:
                path.append(j)
            if ranged:
                # Center of cell j: can the troop shoot from there?
                cx = (j // s - pad + 0.5) / sub
                cy = (j % s - pad + 0.5) / sub
                dx = x0 - cx
                if dx < 0.0:
                    dx = cx - x1
                    if dx < 0.0:
                        dx = 0.0
                dy = y0 - cy
                if dy < 0.0:
                    dy = cy - y1
                    if dy < 0.0:
                        dy = 0.0
                if dx * dx + dy * dy < r2:
                    break
        i = j
    return length, walls, first, path


OPENED = 0    # change log: cells that were blocked can now be walked through
CHEAPER = 1   # change log: wall cells that cost less than before (or nothing)


def catch_up(field: Field, log: list[tuple[int, list[int]]], s: int) -> None:
    """Work the map changes since `field.seen` into a field. The cells whose
    surroundings got cheaper go back on the heap; the next `settle` spreads
    the improvement as far as it reaches."""
    dist = field.dist
    again = []
    around = (s, -s, 1, -1, s + 1, s - 1, -s + 1, -s - 1)
    for kind, cells in log[field.seen:]:
        if kind == OPENED:
            for i in cells:
                if dist[i] < 0.0:
                    dist[i] = INF
            for i in cells:
                for off in around:
                    j = i + off
                    if 0.0 <= dist[j] < INF:
                        again.append(j)
        else:
            for i in cells:
                if 0.0 <= dist[i] < INF:
                    again.append(i)
    field.seen = len(log)
    field.plans.clear()
    if again and field.fx >= 0:
        est, wide, w, bias = estimates(s)
        wf = field.fx * w + field.fy - bias
        heap = field.heap
        push = heapq.heappush
        for i in again:
            g = dist[i]
            push(heap, (g + est[wide[i] - wf], g, i))


def line_clear(terr: list[int], s: int, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Is the straight line between two points free of walls and blocked cells?

    Coordinates are in cells, counted from the first cell inside the border
    (not negative). Every cell the line
    passes through is looked at except the one it starts in. A line through
    the exact corner where two cells meet also looks at one of the two cells
    beside the corner, so it errs on the side of "not clear".
    """
    ix, iy = int(x0), int(y0)
    n = abs(int(x1) - ix) + abs(int(y1) - iy)
    if n == 0:
        return True
    dx, dy = x1 - x0, y1 - y0
    if dx > 0.0:
        step_x, t_x, d_x = s, (ix + 1 - x0) / dx, 1.0 / dx
    elif dx < 0.0:
        step_x, t_x, d_x = -s, (ix - x0) / dx, -1.0 / dx
    else:
        step_x, t_x, d_x = 0, INF, 0.0
    if dy > 0.0:
        step_y, t_y, d_y = 1, (iy + 1 - y0) / dy, 1.0 / dy
    elif dy < 0.0:
        step_y, t_y, d_y = -1, (iy - y0) / dy, -1.0 / dy
    else:
        step_y, t_y, d_y = 0, INF, 0.0
    i = (ix + 1) * s + iy + 1
    for _ in range(n):
        if t_x < t_y:
            t_x += d_x
            i += step_x
        else:
            t_y += d_y
            i += step_y
        if terr[i]:
            return False
    return True


# The same in C where it could be compiled (see core.py); the Python versions
# above say what it does. A field belongs to the functions of its own kind.
python = {"Field": Field, "settle": settle, "catch_up": catch_up, "trace": trace, "line_clear": line_clear}
if core is not None:
    Field, settle, catch_up, trace, line_clear = core.Field, core.settle, core.catch_up, core.trace, core.line_clear
