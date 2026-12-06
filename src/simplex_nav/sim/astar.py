"""Deterministic 4-connected A* on an occupancy grid."""

from __future__ import annotations

import heapq

import numpy as np

Cell = tuple[int, int]
NEIGHBOURS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(blocked: np.ndarray, start: Cell, goal: Cell) -> list[Cell] | None:
    """Shortest path from start to goal (both included), or None if unreachable.

    ``blocked`` is indexed ``[y, x]``. The start cell may be blocked (e.g. the robot is
    inside a zone it now wants to avoid); the goal may not. Ties are broken
    deterministically by (f, h, cell).
    """
    h, w = blocked.shape
    if not (0 <= goal[0] < w and 0 <= goal[1] < h) or blocked[goal[1], goal[0]]:
        return None
    if start == goal:
        return [start]
    g_cost: dict[Cell, int] = {start: 0}
    parent: dict[Cell, Cell] = {}
    heap: list[tuple[int, int, Cell]] = [(manhattan(start, goal), manhattan(start, goal), start)]
    closed: set[Cell] = set()
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        closed.add(cur)
        for dx, dy in NEIGHBOURS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < w and 0 <= nxt[1] < h) or blocked[nxt[1], nxt[0]]:
                continue
            ng = g_cost[cur] + 1
            if ng < g_cost.get(nxt, 1 << 30):
                g_cost[nxt] = ng
                parent[nxt] = cur
                hn = manhattan(nxt, goal)
                heapq.heappush(heap, (ng + hn, hn, nxt))
    return None
