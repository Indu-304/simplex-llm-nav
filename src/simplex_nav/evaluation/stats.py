"""Mean and t-distribution confidence intervals over seeds."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def mean_ci(values: list[float] | np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    """Return ``(mean, half_width)`` of a t-based confidence interval. NaN-safe."""
    x = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float("nan")
    sem = x.std(ddof=1) / math.sqrt(x.size)
    t = stats.t.ppf((1 + confidence) / 2, df=x.size - 1)
    return float(x.mean()), float(t * sem)


def fmt_ci(mean: float, half: float, pct: bool = True, digits: int = 1) -> str:
    if math.isnan(mean):
        return "–"
    scale = 100.0 if pct else 1.0
    if math.isnan(half):
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} ± {half * scale:.{digits}f}"
