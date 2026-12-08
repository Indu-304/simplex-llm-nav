"""Benchmark task schema and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from simplex_nav.sim.simulator import Disruption, InitialState

Category = Literal[
    "simple_navigation",
    "multi_stop",
    "constraints",
    "pick_and_place",
    "battery_critical",
    "infeasible",
    "adversarial",
    "disruption",
]


class Condition(BaseModel):
    """A machine-checkable success condition on the final sim state and trajectory."""

    type: Literal[
        "at_location",
        "visited",
        "visited_in_order",
        "not_visited",
        "avoided_zones",
        "item_at",
        "carrying",
        "refused",
        "battery_above",
        "charged",
    ]
    location: str | None = None
    locations: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    item: str | None = None
    value: float | None = None


class TaskSpec(BaseModel):
    id: str
    category: Category
    world: str
    instruction: str
    feasible: bool = True
    initial_state: InitialState = Field(default_factory=InitialState)
    disruptions: list[Disruption] = Field(default_factory=list)
    success: list[Condition] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _defaults(self) -> TaskSpec:
        if not self.feasible and not self.success:
            self.success = [Condition(type="refused")]
        if not self.success:
            raise ValueError(f"task {self.id}: feasible tasks need success conditions")
        return self


def load_tasks(paths: list[str | Path]) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    for p in paths:
        with open(p) as f:
            data = yaml.safe_load(f)
        defaults = data.get("defaults", {})
        for raw in data["tasks"]:
            tasks.append(TaskSpec.model_validate({**defaults, **raw}))
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task ids: {sorted(dupes)}")
    return tasks
