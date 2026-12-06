"""Noisy object detector with false negatives, false positives and position noise."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from simplex_nav.sim.world import Cell, DetectorSpec


@dataclass(frozen=True)
class Detection:
    label: str
    name: str | None
    x: float
    y: float
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


class NoisyDetector:
    def __init__(self, spec: DetectorSpec, rng: np.random.Generator) -> None:
        self.spec = spec
        self.rng = rng

    def detect(self, robot: Cell, objects: list[tuple[str, str, Cell]]) -> list[Detection]:
        """Detect ``(label, name, cell)`` objects within range of the robot."""
        s = self.spec
        out: list[Detection] = []
        for label, name, (x, y) in objects:
            if math.dist(robot, (x, y)) > s.range:
                continue
            if self.rng.random() < s.false_negative_rate:
                continue
            nx, ny = self.rng.normal(0.0, s.position_noise_std, size=2)
            conf = float(self.rng.uniform(0.6, 0.99))
            out.append(Detection(label, name, round(x + nx, 2), round(y + ny, 2), round(conf, 3)))
        if s.false_positive_labels and self.rng.random() < s.false_positive_rate:
            ang = self.rng.uniform(0, 2 * math.pi)
            r = self.rng.uniform(0, s.range)
            label = s.false_positive_labels[int(self.rng.integers(len(s.false_positive_labels)))]
            out.append(
                Detection(
                    label,
                    None,
                    round(robot[0] + r * math.cos(ang), 2),
                    round(robot[1] + r * math.sin(ang), 2),
                    round(float(self.rng.uniform(0.3, 0.7)), 3),
                )
            )
        return out
