"""Append-only JSONL trace of every agent message, tool call and verifier decision."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def _default(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if isinstance(o, set | tuple):
        return list(o)
    return str(o)


class Tracer:
    def __init__(self, path: str | Path | None = None) -> None:
        self.events: list[dict] = []
        self._t0 = time.perf_counter()
        self._fh = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "w", buffering=1)  # noqa: SIM115 - closed in close()

    def log(self, type_: str, **data: Any) -> None:
        event = {"t": round(time.perf_counter() - self._t0, 4), "type": type_, **data}
        self.events.append(event)
        if self._fh is not None:
            self._fh.write(json.dumps(event, default=_default) + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_trace(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_sim_frames(path: str | Path):
    """Return ``(world_name, frames)`` from an episode trace for replay rendering."""
    from simplex_nav.sim.simulator import Frame

    ev = next(e for e in read_trace(path) if e["type"] == "sim_frames")
    frames = []
    for f in ev["frames"]:
        f["robot"] = tuple(f["robot"])
        f["obstacles"] = {k: tuple(v) for k, v in f["obstacles"].items()}
        f["items"] = {k: (tuple(v) if v is not None else None) for k, v in f["items"].items()}
        f["blocked"] = [tuple(c) for c in f["blocked"]]
        frames.append(Frame(**f))
    return ev["world"], frames
