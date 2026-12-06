import numpy as np

from simplex_nav.sim.astar import astar


def test_straight_line_is_optimal():
    grid = np.zeros((5, 5), dtype=bool)
    path = astar(grid, (0, 0), (4, 0))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


def test_detour_around_wall_has_optimal_length():
    grid = np.zeros((5, 5), dtype=bool)
    grid[0:4, 2] = True  # wall at x=2 with a gap at y=4
    path = astar(grid, (0, 0), (4, 0))
    assert path is not None
    assert len(path) - 1 == 4 + 2 * 4
    assert all(not grid[y, x] for x, y in path)


def test_unreachable_returns_none():
    grid = np.zeros((3, 3), dtype=bool)
    grid[:, 1] = True
    assert astar(grid, (0, 0), (2, 2)) is None


def test_blocked_goal_returns_none_but_blocked_start_is_allowed():
    grid = np.zeros((3, 3), dtype=bool)
    grid[0, 0] = True
    assert astar(grid, (1, 1), (0, 0)) is None
    assert astar(grid, (0, 0), (2, 0)) == [(0, 0), (1, 0), (2, 0)]


def test_deterministic_tie_breaking():
    grid = np.zeros((6, 6), dtype=bool)
    assert astar(grid, (0, 0), (5, 5)) == astar(grid, (0, 0), (5, 5))
