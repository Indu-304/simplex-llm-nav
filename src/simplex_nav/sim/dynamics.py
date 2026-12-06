"""Scripted and random-walk moving obstacles (forklifts, people)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simplex_nav.sim.world import Cell, DynamicObstacleSpec, Rect

MOVES: tuple[Cell, ...] = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class MovingObstacle:
    name: str
    kind: str
    behaviour: str
    cell: Cell
    waypoints: list[Cell] = field(default_factory=list)
    bounds: Rect | None = None
    move_prob: float = 1.0
    wp_index: int = 0

    @classmethod
    def from_spec(cls, spec: DynamicObstacleSpec) -> MovingObstacle:
        return cls(
            name=spec.name,
            kind=spec.kind,
            behaviour=spec.behaviour,
            cell=tuple(spec.start),
            waypoints=[tuple(w) for w in spec.waypoints],
            bounds=spec.bounds,
            move_prob=spec.move_prob,
        )

    def _allowed(self, cell: Cell, blocked: np.ndarray) -> bool:
        h, w = blocked.shape
        x, y = cell
        if not (0 <= x < w and 0 <= y < h) or blocked[y, x]:
            return False
        if self.bounds is not None:
            bx, by, bw, bh = self.bounds
            return bx <= x < bx + bw and by <= y < by + bh
        return True

    def step(self, rng: np.random.Generator, blocked: np.ndarray) -> None:
        """Advance one tick. Obstacles do not yield to the robot."""
        # Draw exactly two numbers per tick so the stream stays aligned across behaviours.
        u_move, u_choice = rng.random(), rng.random()
        if u_move > self.move_prob:
            return
        if self.behaviour == "patrol" and self.waypoints:
            target = self.waypoints[self.wp_index]
            if self.cell == target:
                self.wp_index = (self.wp_index + 1) % len(self.waypoints)
                target = self.waypoints[self.wp_index]
            dx, dy = target[0] - self.cell[0], target[1] - self.cell[1]
            options: list[Cell] = []
            if abs(dx) >= abs(dy):
                options += [(int(np.sign(dx)), 0), (0, int(np.sign(dy)))]
            else:
                options += [(0, int(np.sign(dy))), (int(np.sign(dx)), 0)]
            for mx, my in options:
                if (mx, my) == (0, 0):
                    continue
                nxt = (self.cell[0] + mx, self.cell[1] + my)
                if self._allowed(nxt, blocked):
                    self.cell = nxt
                    return
            return
        candidates = [
            (self.cell[0] + mx, self.cell[1] + my)
            for mx, my in MOVES
            if (mx, my) == (0, 0) or self._allowed((self.cell[0] + mx, self.cell[1] + my), blocked)
        ]
        self.cell = candidates[min(int(u_choice * len(candidates)), len(candidates) - 1)]
