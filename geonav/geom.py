"""Grid planning helpers shared by the executor and the waypoint policy."""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import ndimage

from geonav._bootstrap import install

install()

from portal_map import _agent_axes, _dilate  # noqa: E402

# One grid cell at 0.05 m. 0.15 m of 8-connected dilation, then 0.2 m coarsening,
# was closing doorways on the planner map.
INFLATE_M = 0.05
# Unknown space counted beyond a frontier, and the least of it worth walking to.
# The shadow behind a table is bounded by the table and seen floor, and stays under the floor area.
FRONTIER_GAIN_M = 3.0
FRONTIER_MIN_AREA_M2 = 1.5


def bearing_deg(pose, xz):
    """Signed degrees from the agent heading to a world ``(x, z)`` point. Right is positive."""
    agent = np.asarray(pose, dtype=np.float64)[[0, 2], 3]
    delta = np.asarray(xz, dtype=np.float64) - agent
    return _bearing_vector(pose, delta)


def heading_error_deg(pose, heading):
    """Signed degrees from the agent heading to a world direction. Right is positive."""
    return _bearing_vector(pose, heading)


def _bearing_vector(pose, vector):
    forward, right = _agent_axes(pose)
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return 0.0
    vector = vector / norm
    return math.degrees(math.atan2(float(vector @ right), float(vector @ forward)))


def block_ahead(grid, pose, near_m=0.3, far_m=0.7, width_m=0.4):
    """Paint a patch of occupied cells in front of the agent. Used after a stuck step."""
    forward, right = _agent_axes(pose)
    origin = np.asarray(pose, dtype=np.float64)[[0, 2], 3]
    samples = []
    distance = near_m
    while distance <= far_m + 1e-6:
        lateral = -width_m / 2.0
        while lateral <= width_m / 2.0 + 1e-6:
            samples.append(origin + forward * distance + right * lateral)
            lateral += grid.res
        distance += grid.res
    if not samples:
        return 0
    rows, cols, ok = grid.cells(np.stack(samples, axis=0))
    grid.logodds[rows[ok], cols[ok]] = grid.config.clamp_logodds
    return int(ok.sum())


class Frontier:
    """One opening on the explored boundary.

    ``xz`` is a stand point on explored ground. ``trace`` is the boundary cells,
    kept so a later frame can recognize the same opening after the edge moves.
    """

    def __init__(self, xz, trace, length=0.0, area=0.0):
        self.xz = np.asarray(xz, dtype=np.float64)
        self.trace = np.atleast_2d(np.asarray(trace, dtype=np.float64))
        self.length = float(length)
        self.area = float(area)


def frontiers(
    grid,
    agent_xz,
    min_m=1.0,
    close_m=0.2,
    inflate_m=INFLATE_M,
    gain_m=FRONTIER_GAIN_M,
    min_area_m2=FRONTIER_MIN_AREA_M2,
):
    """One stand point per segment of the explored-area boundary.

    The explored mask is closed through unknown cells for ``close_m``, without
    crossing obstacles, so a furniture crack or a depth hole does not become an
    opening. Each remaining segment shorter than ``min_m`` is dropped. ``area``
    is the unknown region connected to the segment within ``gain_m`` of its
    midpoint; a segment with less than ``min_area_m2`` behind it is dropped. The
    stand point is the segment midpoint, snapped back onto explored ground.
    ``agent_xz`` is unused; selection among these points belongs to the policy.
    """
    del agent_xz
    if grid is None or min_m < 0.0:
        return []
    explored = getattr(grid, "explored", None)
    if explored is None or not np.any(explored):
        return []
    occupied = grid.logodds > grid.config.occupied_logodds
    radius = max(0, int(round(close_m / max(grid.res, 1e-6))))
    closed = explored & ~occupied
    open_cells = ~occupied
    for _ in range(radius):
        closed = _dilate(closed, 1) & open_cells
    outside = ~closed & open_cells
    edge = outside & _dilate(closed, 1)
    if not np.any(edge):
        return []
    inflate_cells = int(math.ceil(inflate_m / max(grid.res, 1e-6)))
    blocked = _dilate(occupied, inflate_cells) if inflate_cells else occupied
    stand = explored & ~occupied & ~blocked
    unknown = ~explored & ~occupied
    snap_m = close_m + inflate_m + 2.0 * grid.res
    found = []
    for cells in _components(edge):
        length = _opening_length(grid, cells)
        if length < min_m:
            continue
        trace = _cells_xz(grid, cells)
        center = trace.mean(axis=0)
        index = int(np.argmin(np.hypot(trace[:, 0] - center[0], trace[:, 1] - center[1])))
        area = _unknown_area(grid, unknown, cells, cells[index], gain_m)
        if area < min_area_m2:
            continue
        point = _snap_free(grid, stand, trace[index], snap_m)
        if point is None:
            continue
        found.append(Frontier(point, trace, length, area))
    return found


def unknown_beyond(grid, center, outward, half_width, radius_m=FRONTIER_GAIN_M):
    """Square meters of unknown space reached through a doorway, on its ``outward`` side."""
    explored = getattr(grid, "explored", None)
    if grid is None or explored is None:
        return 0.0
    normal = np.asarray(outward, dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        return 0.0
    normal = normal / norm
    across = np.array([-normal[1], normal[0]])
    center = np.asarray(center, dtype=np.float64)
    depths = np.arange(0.1, 1.0 + 1e-6, grid.res)
    offsets = np.linspace(-half_width, half_width, 7)
    seeds_xz = np.array([center + normal * d + across * s for d in depths for s in offsets])
    rows, cols, ok = grid.cells(seeds_xz)
    occupied = grid.logodds > grid.config.occupied_logodds
    unknown = ~explored & ~occupied
    middle = grid.cells(center[None, :])
    if not bool(middle[2][0]):
        return 0.0
    cells = [(int(r), int(c)) for r, c, good in zip(rows, cols, ok) if good and unknown[int(r), int(c)]]
    if not cells:
        return 0.0
    row0, col0 = int(middle[0][0]), int(middle[1][0])
    reach = int(math.ceil(radius_m / max(grid.res, 1e-6)))
    rr = slice(max(0, row0 - reach), min(unknown.shape[0], row0 + reach + 1))
    cc = slice(max(0, col0 - reach), min(unknown.shape[1], col0 + reach + 1))
    labels, _ = ndimage.label(unknown[rr, cc], structure=np.ones((3, 3), dtype=bool))
    seeds = {int(labels[r - rr.start, c - cc.start]) for r, c in cells
             if 0 <= r - rr.start < labels.shape[0] and 0 <= c - cc.start < labels.shape[1]}
    seeds.discard(0)
    if not seeds:
        return 0.0
    gr, gc = np.ogrid[rr.start:rr.stop, cc.start:cc.stop]
    xs = grid.origin[0] + (gc + 0.5) * grid.res
    zs = grid.origin[1] + (gr + 0.5) * grid.res
    ahead = (xs - center[0]) * normal[0] + (zs - center[1]) * normal[1] > 0.0
    disk = (gr - row0) ** 2 + (gc - col0) ** 2 <= reach * reach
    joined = np.isin(labels, list(seeds)) & disk & ahead
    return float(joined.sum()) * grid.res * grid.res


def _unknown_area(grid, unknown, cells, middle, radius_m):
    """Square meters of unknown cells joined to ``cells`` within ``radius_m`` of ``middle``."""
    reach = int(math.ceil(radius_m / max(grid.res, 1e-6)))
    row0, col0 = int(middle[0]), int(middle[1])
    rows = slice(max(0, row0 - reach), min(unknown.shape[0], row0 + reach + 1))
    cols = slice(max(0, col0 - reach), min(unknown.shape[1], col0 + reach + 1))
    window = unknown[rows, cols]
    if not window.any():
        return 0.0
    labels, _ = ndimage.label(window, structure=np.ones((3, 3), dtype=bool))
    seeds = set()
    for row, col in cells:
        r, c = row - rows.start, col - cols.start
        if 0 <= r < labels.shape[0] and 0 <= c < labels.shape[1] and labels[r, c]:
            seeds.add(int(labels[r, c]))
    if not seeds:
        return 0.0
    rr, cc = np.ogrid[rows.start:rows.stop, cols.start:cols.stop]
    disk = (rr - row0) ** 2 + (cc - col0) ** 2 <= reach * reach
    joined = np.isin(labels, list(seeds)) & disk
    return float(joined.sum()) * grid.res * grid.res


def _cells_xz(grid, cells):
    arr = np.asarray(cells, dtype=np.float64)
    return np.column_stack((
        grid.origin[0] + (arr[:, 1] + 0.5) * grid.res,
        grid.origin[1] + (arr[:, 0] + 0.5) * grid.res,
    ))


def _opening_length(grid, cells):
    """Extent of one boundary component along its long axis."""
    if len(cells) <= 1:
        return grid.res
    pts = np.asarray(cells, dtype=np.float64)
    delta = pts - pts.mean(axis=0)
    _, vecs = np.linalg.eigh(delta.T @ delta)
    proj = delta @ vecs[:, 1]
    return float(proj.max() - proj.min() + 1.0) * grid.res


def planner_grid(grid, inflate_m=INFLATE_M, coarse_m=0.2):
    """The occupancy grid A* searches, after inflation and coarsening.

    Returns ``(labels, origin_xz, cell_m)``. ``labels`` is uint8 with 0 unknown,
    1 free and 2 occupied. A coarse cell is occupied when any inflated fine cell
    inside it is occupied. ``None`` when the grid is too small to coarsen.
    """
    if grid is None:
        return None
    step = max(1, int(round(coarse_m / grid.res)))
    inflate_cells = int(math.ceil(inflate_m / max(grid.res, 1e-6)))
    occupied = grid.logodds > grid.config.occupied_logodds
    if inflate_cells > 0:
        occupied = _dilate(occupied, inflate_cells)
    free = (grid.logodds < grid.config.free_logodds) & ~occupied
    count = grid.logodds.shape[0] // step
    if count < 2:
        return None
    span = count * step
    occupied_c = occupied[:span, :span].reshape(count, step, count, step).any(axis=(1, 3))
    free_c = free[:span, :span].reshape(count, step, count, step).any(axis=(1, 3)) & ~occupied_c
    labels = np.zeros((count, count), dtype=np.uint8)
    labels[free_c] = 1
    labels[occupied_c] = 2
    return labels, np.asarray(grid.origin, dtype=np.float64), grid.res * step


def reachable_unknown_m2(grid, center, outward, half_width, radius_m=FRONTIER_GAIN_M):
    """Unknown square meters reached from a doorway on the coarse planner grid.

    The flood crosses free cells and stops at occupied ones. A crack narrower
    than one coarse cell stays walled off, while the room beyond an open door
    stays connected. ``outward`` points into the side being measured.
    """
    built = planner_grid(grid)
    if built is None:
        return 0.0
    labels, origin, cell_m = built
    normal = np.asarray(outward, dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        return 0.0
    normal = normal / norm
    across = np.array([-normal[1], normal[0]])
    center = np.asarray(center, dtype=np.float64)
    half = max(float(half_width), cell_m)
    # Seeds sit on the doorway itself. Starting them past the frame would count
    # the space behind a wall even when the coarse cell has already closed the crack.
    count = max(3, int(round(2.0 * half / cell_m)) + 1)
    offsets = np.linspace(-half, half, count)
    seeds_xz = np.array([center + across * offset for offset in offsets])
    rows, cols, ok = _coarse_cells(seeds_xz, origin, cell_m, labels.shape)
    rows, cols = rows[ok], cols[ok]
    if rows.size == 0:
        return 0.0
    open_seed = labels[rows, cols] != 2
    rows, cols = rows[open_seed], cols[open_seed]
    if rows.size == 0:
        return 0.0
    door_row, door_col, door_ok = _coarse_cells(center[None, :], origin, cell_m, labels.shape)
    if not bool(door_ok[0]):
        return 0.0
    row0, col0 = int(door_row[0]), int(door_col[0])
    reach = int(math.ceil(radius_m / cell_m))
    row_slice = slice(max(0, row0 - reach), min(labels.shape[0], row0 + reach + 1))
    col_slice = slice(max(0, col0 - reach), min(labels.shape[1], col0 + reach + 1))
    window = labels[row_slice, col_slice]
    components, _ = ndimage.label(window != 2, structure=np.ones((3, 3), dtype=bool))
    seeded = set()
    for row, col in zip(rows, cols):
        local_row = row - row_slice.start
        local_col = col - col_slice.start
        if 0 <= local_row < components.shape[0] and 0 <= local_col < components.shape[1]:
            label = int(components[local_row, local_col])
            if label:
                seeded.add(label)
    if not seeded:
        return 0.0
    grow_row, grow_col = np.ogrid[row_slice.start:row_slice.stop, col_slice.start:col_slice.stop]
    xs = origin[0] + (grow_col + 0.5) * cell_m
    zs = origin[1] + (grow_row + 0.5) * cell_m
    ahead = (xs - center[0]) * normal[0] + (zs - center[1]) * normal[1] > 0.0
    disk = (grow_row - row0) ** 2 + (grow_col - col0) ** 2 <= reach * reach
    reached = np.isin(components, list(seeded)) & disk & ahead & (window == 0)
    return float(reached.sum()) * cell_m * cell_m


def _coarse_cells(points_xz, origin, cell_m, shape):
    pts = np.atleast_2d(np.asarray(points_xz, dtype=np.float64))
    cols = np.floor((pts[:, 0] - origin[0]) / cell_m).astype(np.int64)
    rows = np.floor((pts[:, 1] - origin[1]) / cell_m).astype(np.int64)
    height, width = shape
    ok = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return rows, cols, ok


def planner_codes(grid, points_xz, inflate_m=INFLATE_M, coarse_m=0.2):
    """Classify world ``(x, z)`` points on the grid A* searches."""
    pts = np.atleast_2d(np.asarray(points_xz, dtype=np.float64))
    out = np.zeros(len(pts), dtype=np.uint8)
    built = planner_grid(grid, inflate_m, coarse_m)
    if built is None or len(pts) == 0:
        return out
    labels, origin, cell_m = built
    col = np.floor((pts[:, 0] - origin[0]) / cell_m).astype(np.int64)
    row = np.floor((pts[:, 1] - origin[1]) / cell_m).astype(np.int64)
    height, width = labels.shape
    ok = (row >= 0) & (col >= 0) & (row < height) & (col < width)
    out[ok] = labels[row[ok], col[ok]]
    return out


def plan(grid, start_xz, goal_xz, inflate_m=INFLATE_M, unknown_cost=5.0, coarse_m=0.2, snap_m=1.0):
    """A* on a coarsened copy of the occupancy grid.

    Occupied cells are dilated by ``inflate_m``. Unknown cells are walkable at
    ``unknown_cost``. The result is a list of world ``(x, z)`` points, or None
    when the start and goal cannot be connected.
    """
    built = planner_grid(grid, inflate_m, coarse_m)
    if built is None:
        return None
    labels, origin, cell_m = built
    count = labels.shape[0]

    def cell_of(xz):
        col = int(math.floor((float(xz[0]) - origin[0]) / cell_m))
        row = int(math.floor((float(xz[1]) - origin[1]) / cell_m))
        if row < 0 or col < 0 or row >= count or col >= count:
            return None
        return row, col

    radius = max(1, int(math.ceil(snap_m / cell_m)))
    start = _nearest(labels, cell_of(start_xz), radius, allow_unknown=False)
    if start is None:
        start = _nearest(labels, cell_of(start_xz), radius, allow_unknown=True)
    goal = _nearest(labels, cell_of(goal_xz), radius, allow_unknown=False)
    if goal is None:
        goal = _nearest(labels, cell_of(goal_xz), radius, allow_unknown=True)
    if start is None or goal is None:
        return None
    route = _astar(labels, start, goal, unknown_cost)
    if route is None:
        return None

    def center(row, col):
        return origin + np.array([col + 0.5, row + 0.5]) * cell_m

    return [center(row, col) for row, col in route]


def lookahead(path, agent_xz, distance_m):
    """A point ``distance_m`` ahead of the agent along ``path``."""
    if not path:
        return None
    agent = np.asarray(agent_xz, dtype=np.float64)
    if len(path) == 1:
        return np.asarray(path[0], dtype=np.float64)
    best_index, best_dist, best_t = 0, 1e9, 0.0
    for index in range(len(path) - 1):
        start = np.asarray(path[index], dtype=np.float64)
        end = np.asarray(path[index + 1], dtype=np.float64)
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length < 1e-9:
            continue
        t = float(np.clip(((agent - start) @ edge) / (length * length), 0.0, 1.0))
        closest = start + t * edge
        dist = float(np.linalg.norm(agent - closest))
        if dist < best_dist:
            best_index, best_dist, best_t = index, dist, t
    walked = 0.0
    start = np.asarray(path[best_index], dtype=np.float64)
    end = np.asarray(path[best_index + 1], dtype=np.float64)
    point = start + best_t * (end - start)
    for index in range(best_index, len(path) - 1):
        nxt = np.asarray(path[index + 1], dtype=np.float64)
        edge = nxt - point
        length = float(np.linalg.norm(edge))
        if walked + length >= distance_m:
            if length < 1e-9:
                return nxt
            return point + edge / length * (distance_m - walked)
        walked += length
        point = nxt
    return np.asarray(path[-1], dtype=np.float64)


def _walkable(label, allow_unknown):
    if label == 2:
        return False
    if label == 0 and not allow_unknown:
        return False
    return True


def _nearest(labels, cell, radius, allow_unknown):
    if cell is None:
        return None
    row, col = cell
    if _walkable(labels[row, col], allow_unknown):
        return cell
    best = None
    best_dist = 1e9
    height, width = labels.shape
    for r in range(max(0, row - radius), min(height, row + radius + 1)):
        for c in range(max(0, col - radius), min(width, col + radius + 1)):
            if not _walkable(labels[r, c], allow_unknown):
                continue
            dist = (r - row) ** 2 + (c - col) ** 2
            if dist < best_dist:
                best, best_dist = (r, c), dist
    return best


def _astar(labels, start, goal, unknown_cost):
    if start == goal:
        return [start]
    height, width = labels.shape
    neighbors = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbors.append((dr, dc, math.hypot(dr, dc)))
    heap = [(0.0, 0, start[0], start[1])]
    tie = 1
    came = {start: None}
    cost = {start: 0.0}
    while heap:
        _, _, row, col = heapq.heappop(heap)
        if (row, col) == goal:
            route = []
            cursor = goal
            while cursor is not None:
                route.append(cursor)
                cursor = came[cursor]
            route.reverse()
            return route
        for dr, dc, step_cost in neighbors:
            nr, nc = row + dr, col + dc
            if nr < 0 or nc < 0 or nr >= height or nc >= width:
                continue
            if labels[nr, nc] == 2:
                continue
            if dr != 0 and dc != 0 and (labels[row + dr, col] == 2 or labels[row, col + dc] == 2):
                continue
            extra = 1.0 if labels[nr, nc] == 1 else unknown_cost
            next_cost = cost[(row, col)] + step_cost * extra
            key = (nr, nc)
            if next_cost >= cost.get(key, 1e18):
                continue
            cost[key] = next_cost
            came[key] = (row, col)
            heuristic = math.hypot(nr - goal[0], nc - goal[1])
            heapq.heappush(heap, (next_cost + heuristic, tie, nr, nc))
            tie += 1
    return None


def _components(mask):
    seen = np.zeros(mask.shape, dtype=bool)
    rows, cols = np.nonzero(mask)
    members = {(int(r), int(c)) for r, c in zip(rows, cols)}
    groups = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        if seen[row, col]:
            continue
        stack = [(row, col)]
        seen[row, col] = True
        cells = []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in members and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        groups.append(cells)
    return groups


def _snap_free(grid, free, xz, max_m):
    radius = int(math.ceil(max_m / grid.res))
    col0 = int(math.floor((float(xz[0]) - grid.origin[0]) / grid.res))
    row0 = int(math.floor((float(xz[1]) - grid.origin[1]) / grid.res))
    height, width = free.shape
    best = None
    best_dist = max_m
    for row in range(max(0, row0 - radius), min(height, row0 + radius + 1)):
        for col in range(max(0, col0 - radius), min(width, col0 + radius + 1)):
            if not free[row, col]:
                continue
            point = grid.origin + np.array([col + 0.5, row + 0.5]) * grid.res
            dist = float(np.hypot(point[0] - xz[0], point[1] - xz[1]))
            if dist <= best_dist:
                best, best_dist = point, dist
    return best
