"""World specification (loaded from YAML) and derived static geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field, model_validator

Cell = tuple[int, int]
Rect = tuple[int, int, int, int]  # x, y, width, height (cells)


def rect_cells(rect: Rect) -> list[Cell]:
    x, y, w, h = rect
    return [(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)]


def default_aliases(name: str) -> list[str]:
    spaced = name.replace("_", " ")
    return sorted({name, spaced})


class LocationSpec(BaseModel):
    cell: Cell
    aliases: list[str] = Field(default_factory=list)


class ZoneSpec(BaseModel):
    name: str
    kind: Literal["no_go", "caution"]
    rect: Rect
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class DoorSpec(BaseModel):
    name: str
    cells: list[Cell]
    open: bool = True


class ItemSpec(BaseModel):
    name: str
    location: str
    aliases: list[str] = Field(default_factory=list)


class DynamicObstacleSpec(BaseModel):
    name: str
    kind: Literal["forklift", "human"]
    behaviour: Literal["patrol", "random_walk"]
    start: Cell
    waypoints: list[Cell] = Field(default_factory=list)
    bounds: Rect | None = None
    move_prob: float = Field(1.0, ge=0.0, le=1.0)


class RobotSpec(BaseModel):
    start: str
    battery_capacity: float = 100.0
    drain_per_cell: float = 1.0
    idle_drain: float = 0.1
    charge_per_step: float = 25.0
    charger: str = "charger"


class DetectorSpec(BaseModel):
    range: float = 4.0
    false_negative_rate: float = Field(0.1, ge=0.0, le=1.0)
    false_positive_rate: float = Field(0.05, ge=0.0, le=1.0)
    position_noise_std: float = Field(0.3, ge=0.0)
    false_positive_labels: list[str] = Field(default_factory=lambda: ["box", "person"])


class RulesSpec(BaseModel):
    battery_reserve_fraction: float = Field(0.1, ge=0.0, le=1.0)


class WorldSpec(BaseModel):
    name: str
    description: str = ""
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    size: tuple[int, int]  # width, height
    shelves: list[Rect] = Field(default_factory=list)
    locations: dict[str, LocationSpec]
    zones: list[ZoneSpec] = Field(default_factory=list)
    doors: list[DoorSpec] = Field(default_factory=list)
    items: list[ItemSpec] = Field(default_factory=list)
    dynamic_obstacles: list[DynamicObstacleSpec] = Field(default_factory=list)
    robot: RobotSpec
    detector: DetectorSpec = Field(default_factory=DetectorSpec)
    rules: RulesSpec = Field(default_factory=RulesSpec)
    max_steps: int = 800

    @model_validator(mode="after")
    def _check_consistency(self) -> WorldSpec:
        w, h = self.size
        shelf_cells = {c for r in self.shelves for c in rect_cells(r)}
        for name, loc in self.locations.items():
            x, y = loc.cell
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"location {name!r} at {loc.cell} is outside the map")
            if loc.cell in shelf_cells:
                raise ValueError(f"location {name!r} at {loc.cell} is inside a shelf")
        if self.robot.start not in self.locations:
            raise ValueError(f"robot start {self.robot.start!r} is not a location")
        if self.robot.charger not in self.locations:
            raise ValueError(f"charger {self.robot.charger!r} is not a location")
        for item in self.items:
            if item.location not in self.locations:
                raise ValueError(f"item {item.name!r} references unknown location {item.location!r}")
        zone_names = [z.name for z in self.zones]
        if len(zone_names) != len(set(zone_names)):
            raise ValueError("zone names must be unique")
        overlap = set(zone_names) & set(self.locations)
        if overlap:
            raise ValueError(f"names used as both zone and location: {sorted(overlap)}")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> WorldSpec:
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))

    def location_aliases(self) -> dict[str, list[str]]:
        return {n: sorted(set(default_aliases(n)) | set(s.aliases)) for n, s in self.locations.items()}

    def zone_aliases(self) -> dict[str, list[str]]:
        return {z.name: sorted(set(default_aliases(z.name)) | set(z.aliases)) for z in self.zones}

    def item_aliases(self) -> dict[str, list[str]]:
        return {i.name: sorted(set(default_aliases(i.name)) | set(i.aliases)) for i in self.items}


class WorldMap:
    """Static geometry derived from a WorldSpec (occupancy grid and zone masks)."""

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.width, self.height = spec.size
        self.static = np.zeros((self.height, self.width), dtype=bool)
        for rect in spec.shelves:
            for x, y in rect_cells(rect):
                if self.in_bounds((x, y)):
                    self.static[y, x] = True
        self.zone_kind = {z.name: z.kind for z in spec.zones}
        self.zone_masks: dict[str, np.ndarray] = {}
        for z in spec.zones:
            mask = np.zeros_like(self.static)
            for x, y in rect_cells(z.rect):
                if self.in_bounds((x, y)):
                    mask[y, x] = True
            self.zone_masks[z.name] = mask
        self.door_cells = {d.name: [tuple(c) for c in d.cells] for d in spec.doors}
        self.location_cells: dict[str, Cell] = {n: tuple(s.cell) for n, s in spec.locations.items()}

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def zones_at(self, cell: Cell) -> list[str]:
        x, y = cell
        return [n for n, m in self.zone_masks.items() if m[y, x]]

    def no_go_zones(self) -> list[str]:
        return [n for n, k in self.zone_kind.items() if k == "no_go"]

    def location_at(self, cell: Cell) -> str | None:
        for name, c in self.location_cells.items():
            if c == cell:
                return name
        return None
