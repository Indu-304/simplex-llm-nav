"""Backend-agnostic robot interface and its simulator implementation.

Agents and the MCP server only talk to :class:`RobotBackend`, so a ROS 2 / Nav2 backend can
be added later without touching them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

from simplex_nav.sim.simulator import SimError, WarehouseSim
from simplex_nav.sim.world import Cell


class BackendError(Exception):
    """A structured, machine-readable failure of a robot command."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, **self.details}


@dataclass
class RobotState:
    location: str | None
    pose: tuple[float, float]
    battery: float
    battery_capacity: float
    carrying: str | None
    step: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PathQuery:
    reachable: bool
    distance_m: float
    zones_crossed: list[str]
    path: list[Cell]


@dataclass
class BatteryModel:
    capacity: float
    drain_per_m: float
    reserve_fraction: float
    charger: str

    @property
    def reserve(self) -> float:
        return self.capacity * self.reserve_fraction


Target = str | tuple[int, int]


class RobotBackend(ABC):
    # ---- read-only queries
    @abstractmethod
    def list_locations(self) -> dict[str, tuple[float, float]]: ...

    @abstractmethod
    def list_zones(self) -> list[dict]: ...

    @abstractmethod
    def list_items(self) -> dict[str, str | None]:
        """Inventory record: item -> location name (None when carried)."""

    @abstractmethod
    def aliases(self) -> dict[str, dict[str, list[str]]]:
        """Human-readable names: {"locations": {...}, "zones": {...}, "items": {...}}."""

    @abstractmethod
    def get_state(self) -> RobotState: ...

    @abstractmethod
    def battery_model(self) -> BatteryModel: ...

    @abstractmethod
    def query_path(
        self, target: Target, avoid_zones: list[str] = (), start: Target | None = None
    ) -> PathQuery: ...

    # ---- actions
    @abstractmethod
    def navigate_to(self, target: Target, avoid_zones: list[str] = ()) -> dict: ...

    @abstractmethod
    def detect_objects(self) -> list[dict]: ...

    @abstractmethod
    def pick(self, item: str) -> dict: ...

    @abstractmethod
    def place(self, location: str | None = None) -> dict: ...

    @abstractmethod
    def dock(self) -> dict: ...

    def set_status(self, text: str) -> None:  # noqa: B027 - optional hook
        """Optional: show the current agent activity (used for replays)."""


class SimBackend(RobotBackend):
    def __init__(self, sim: WarehouseSim) -> None:
        self.sim = sim

    # ---- helpers
    def _cell(self, target: Target) -> Cell:
        if isinstance(target, str):
            cells = self.sim.map.location_cells
            if target not in cells:
                raise BackendError(
                    "UNKNOWN_LOCATION", f"unknown location {target!r}", valid=sorted(cells)
                )
            return cells[target]
        cell = (int(target[0]), int(target[1]))
        if not self.sim.map.in_bounds(cell):
            raise BackendError("INVALID_POSE", f"pose {cell} is outside the map")
        return cell

    def _check_zones(self, zones: list[str]) -> list[str]:
        known = self.sim.map.zone_masks
        unknown = [z for z in zones if z not in known]
        if unknown:
            raise BackendError(
                "UNKNOWN_ZONE", f"unknown zone(s) {unknown}", valid=sorted(known)
            )
        return list(dict.fromkeys(zones))

    @staticmethod
    def _wrap(err: SimError) -> BackendError:
        return BackendError(err.code, err.message, **err.details)

    # ---- read-only
    def list_locations(self) -> dict[str, tuple[float, float]]:
        return {n: (float(c[0]), float(c[1])) for n, c in self.sim.map.location_cells.items()}

    def list_zones(self) -> list[dict]:
        return [
            {"name": z.name, "kind": z.kind, "rect": list(z.rect), "description": z.description}
            for z in self.sim.spec.zones
        ]

    def list_items(self) -> dict[str, str | None]:
        return dict(self.sim.inventory)

    def aliases(self) -> dict[str, dict[str, list[str]]]:
        s = self.sim.spec
        return {"locations": s.location_aliases(), "zones": s.zone_aliases(), "items": s.item_aliases()}

    def get_state(self) -> RobotState:
        sim = self.sim
        return RobotState(
            location=sim.map.location_at(sim.robot),
            pose=(float(sim.robot[0]), float(sim.robot[1])),
            battery=round(sim.battery, 2),
            battery_capacity=sim.spec.robot.battery_capacity,
            carrying=sim.carrying,
            step=sim.step_count,
        )

    def battery_model(self) -> BatteryModel:
        r = self.sim.spec.robot
        return BatteryModel(
            r.battery_capacity, r.drain_per_cell, self.sim.spec.rules.battery_reserve_fraction,
            r.charger,
        )

    def query_path(
        self, target: Target, avoid_zones: list[str] = (), start: Target | None = None
    ) -> PathQuery:
        goal = self._cell(target)
        src = self.sim.robot if start is None else self._cell(start)
        info = self.sim.path_info(src, goal, self._check_zones(list(avoid_zones)))
        return PathQuery(info.reachable, float(info.distance), info.zones_crossed, info.path)

    # ---- actions
    def navigate_to(self, target: Target, avoid_zones: list[str] = ()) -> dict:
        goal = self._cell(target)
        zones = self._check_zones(list(avoid_zones))
        entered_before = len(self.sim.zones_entered)
        try:
            res = self.sim.navigate(goal, zones)
        except SimError as e:
            raise self._wrap(e) from None
        res["zones_entered"] = list(dict.fromkeys(self.sim.zones_entered[entered_before:]))
        return res

    def detect_objects(self) -> list[dict]:
        try:
            return [d.to_dict() for d in self.sim.detect()]
        except SimError as e:
            raise self._wrap(e) from None

    def pick(self, item: str) -> dict:
        try:
            self.sim.pick(item)
        except SimError as e:
            raise self._wrap(e) from None
        return {"carrying": item}

    def place(self, location: str | None = None) -> dict:
        try:
            at = self.sim.place(location)
        except SimError as e:
            raise self._wrap(e) from None
        return {"placed_at": at}

    def dock(self) -> dict:
        try:
            battery = self.sim.dock_and_charge()
        except SimError as e:
            raise self._wrap(e) from None
        return {"battery": battery}

    def set_status(self, text: str) -> None:
        self.sim.annotate(text)
