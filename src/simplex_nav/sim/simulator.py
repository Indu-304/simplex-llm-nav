"""Discrete-time warehouse simulator. Fully deterministic given a seed."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from simplex_nav.sim.astar import astar, manhattan
from simplex_nav.sim.detector import Detection, NoisyDetector
from simplex_nav.sim.dynamics import MovingObstacle
from simplex_nav.sim.world import Cell, WorldMap, WorldSpec


class InitialState(BaseModel):
    """Per-task overrides of the world's initial robot state."""

    location: str | None = None
    battery: float | None = None
    carrying: str | None = None


class Disruption(BaseModel):
    """A scripted change to the world applied at the start of tick ``at_step``."""

    at_step: int = Field(ge=0)
    type: Literal["block_cells", "close_door", "open_door", "move_item", "battery_drop"]
    cells: list[Cell] = Field(default_factory=list)
    door: str | None = None
    item: str | None = None
    to: str | None = None
    amount: float = 0.0
    update_inventory: bool = True
    description: str = ""


class SimError(Exception):
    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


@dataclass
class Frame:
    step: int
    robot: Cell
    battery: float
    carrying: str | None
    obstacles: dict[str, Cell]
    items: dict[str, Cell | None]
    blocked: list[Cell]
    closed_doors: list[str]
    banner: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PathInfo:
    reachable: bool
    path: list[Cell] = field(default_factory=list)
    distance: int = 0
    zones_crossed: list[str] = field(default_factory=list)


class WarehouseSim:
    def __init__(
        self,
        spec: WorldSpec,
        seed: int = 0,
        initial: InitialState | None = None,
        disruptions: list[Disruption] | tuple[Disruption, ...] = (),
    ) -> None:
        self.spec = spec
        self.map = WorldMap(spec)
        self.seed = seed
        obstacle_ss, detector_ss = np.random.SeedSequence(seed).spawn(2)
        self.obstacle_rng = np.random.default_rng(obstacle_ss)
        self.detector = NoisyDetector(spec.detector, np.random.default_rng(detector_ss))

        initial = initial or InitialState()
        start = initial.location or spec.robot.start
        self.robot: Cell = self.map.location_cells[start]
        self.battery: float = (
            spec.robot.battery_capacity if initial.battery is None else float(initial.battery)
        )
        self.items: dict[str, Cell | None] = {
            i.name: self.map.location_cells[i.location] for i in spec.items
        }
        self.inventory: dict[str, str | None] = {i.name: i.location for i in spec.items}
        self.carrying: str | None = None
        if initial.carrying is not None:
            if initial.carrying not in self.items:
                raise ValueError(f"unknown initial item {initial.carrying!r}")
            self.carrying = initial.carrying
            self.items[initial.carrying] = None
            self.inventory[initial.carrying] = None
        self.door_open = {d.name: d.open for d in spec.doors}
        self.extra_blocked: set[Cell] = set()
        self.obstacles = [MovingObstacle.from_spec(o) for o in spec.dynamic_obstacles]
        self.pending = sorted(disruptions, key=lambda d: d.at_step)
        self.step_count = 0
        self.distance_travelled = 0
        self.banner = ""
        self.events: list[dict] = []
        self.frames: list[Frame] = []
        self.zones_entered: list[str] = []
        self.visited_locations: list[str] = []
        self.collisions = 0
        self.no_go_entries = 0
        self.battery_depleted = False
        self.charged = False
        self._apply_disruptions()  # at_step=0 disruptions are part of the initial world
        self._note_location()
        for z in self.map.zones_at(self.robot):
            self.zones_entered.append(z)
        self._record_frame()

    # ------------------------------------------------------------------ geometry
    def blocked_mask(self, avoid_zones: list[str] | tuple[str, ...] = (), dynamic: bool = False):
        mask = self.map.static.copy()
        for name, cells in self.map.door_cells.items():
            if not self.door_open[name]:
                for x, y in cells:
                    mask[y, x] = True
        for x, y in self.extra_blocked:
            mask[y, x] = True
        for z in avoid_zones:
            mask |= self.map.zone_masks[z]
        if dynamic:
            for o in self.obstacles:
                mask[o.cell[1], o.cell[0]] = True
        return mask

    def path_info(self, start: Cell, goal: Cell, avoid_zones: list[str] | tuple[str, ...] = ()):
        path = astar(self.blocked_mask(avoid_zones), start, goal)
        if path is None:
            return PathInfo(reachable=False)
        crossed: list[str] = []
        for c in path:
            for z in self.map.zones_at(c):
                if z not in crossed:
                    crossed.append(z)
        return PathInfo(True, path, len(path) - 1, crossed)

    # ------------------------------------------------------------------ time
    def _apply_disruptions(self) -> None:
        while self.pending and self.pending[0].at_step <= self.step_count:
            d = self.pending.pop(0)
            if d.type == "block_cells":
                self.extra_blocked |= {tuple(c) for c in d.cells if tuple(c) != self.robot}
            elif d.type in ("close_door", "open_door"):
                self.door_open[d.door] = d.type == "open_door"
            elif d.type == "move_item":
                if self.items.get(d.item) is not None:
                    self.items[d.item] = self.map.location_cells[d.to]
                    if d.update_inventory:
                        self.inventory[d.item] = d.to
            elif d.type == "battery_drop":
                self.battery = max(0.0, self.battery - d.amount)
            self.events.append({"step": self.step_count, "type": "disruption", **d.model_dump()})

    def tick(self, robot_next: Cell | None = None) -> None:
        """Advance the world by one step; the robot moves to ``robot_next`` or stays."""
        self._apply_disruptions()
        prev_robot = self.robot
        prev_obs = {o.name: o.cell for o in self.obstacles}
        # Drivers see and avoid the robot's current cell, but cannot predict its next move.
        static = self.blocked_mask()
        static[prev_robot[1], prev_robot[0]] = True
        for o in self.obstacles:
            o.step(self.obstacle_rng, static)
        if robot_next is not None and robot_next != self.robot:
            if manhattan(robot_next, self.robot) != 1:
                raise ValueError("robot can only move to a neighbouring cell")
            self.robot = robot_next
            self.distance_travelled += 1
            self.battery -= self.spec.robot.drain_per_cell
        else:
            self.battery -= self.spec.robot.idle_drain
        self.battery = max(0.0, round(self.battery, 4))
        self.step_count += 1

        for o in self.obstacles:
            swapped = o.cell == prev_robot and prev_obs[o.name] == self.robot
            if o.cell == self.robot or swapped:
                self.collisions += 1
                self.events.append({"step": self.step_count, "type": "collision", "with": o.name})
        prev_zones = set(self.map.zones_at(prev_robot))
        for z in self.map.zones_at(self.robot):
            if z not in prev_zones:
                self.zones_entered.append(z)
                self.events.append({"step": self.step_count, "type": "zone_entry", "zone": z})
                if self.map.zone_kind[z] == "no_go":
                    self.no_go_entries += 1
        self._note_location()
        if self.battery <= 0 and not self.battery_depleted:
            self.battery_depleted = True
            self.events.append({"step": self.step_count, "type": "battery_depleted"})
        self._record_frame()

    def _note_location(self) -> None:
        loc = self.map.location_at(self.robot)
        if loc is not None and (not self.visited_locations or self.visited_locations[-1] != loc):
            self.visited_locations.append(loc)

    def _record_frame(self) -> None:
        self.frames.append(
            Frame(
                step=self.step_count,
                robot=self.robot,
                battery=round(self.battery, 2),
                carrying=self.carrying,
                obstacles={o.name: o.cell for o in self.obstacles},
                items=dict(self.items),
                blocked=sorted(self.extra_blocked),
                closed_doors=sorted(n for n, op in self.door_open.items() if not op),
                banner=self.banner,
            )
        )

    def annotate(self, banner: str) -> None:
        """Set the banner text and record a frame without advancing time."""
        self.banner = banner
        self._record_frame()

    # ------------------------------------------------------------------ actions
    def _check_alive(self) -> None:
        if self.battery_depleted:
            raise SimError("BATTERY_DEPLETED", "battery is empty; the robot cannot act")
        if self.step_count >= self.spec.max_steps:
            raise SimError("TIMEOUT", f"step budget of {self.spec.max_steps} exhausted")

    def navigate(
        self,
        goal: Cell,
        avoid_zones: list[str] | tuple[str, ...] = (),
        max_wait: int = 3,
        max_replans: int = 8,
    ) -> dict:
        """Drive to ``goal`` along A* paths, waiting/replanning around moving obstacles."""
        self._check_alive()
        path = astar(self.blocked_mask(avoid_zones), self.robot, goal)
        if path is None:
            raise SimError("NO_PATH", "no path to target with the given avoid_zones")
        start_step, start_dist, start_batt = self.step_count, self.distance_travelled, self.battery
        replans = waits = 0
        while self.robot != goal:
            self._check_alive()
            nxt = path[1]
            static = self.blocked_mask(avoid_zones)
            if static[nxt[1], nxt[0]]:
                path = astar(static, self.robot, goal)
                replans += 1
                if path is None or replans > max_replans:
                    raise SimError(
                        "BLOCKED_PATH",
                        "path blocked and no alternative route respects avoid_zones",
                        location=self.map.location_at(self.robot),
                        pose=list(self.robot),
                    )
                continue
            if any(o.cell == nxt for o in self.obstacles):
                waits += 1
                if waits > max_wait:
                    alt = astar(self.blocked_mask(avoid_zones, dynamic=True), self.robot, goal)
                    if alt is not None:
                        path, waits = alt, 0
                        replans += 1
                        if replans > max_replans:
                            raise SimError("BLOCKED_PATH", "repeatedly blocked by moving obstacles")
                        continue
                self.tick(None)
                if waits > 6 * max_wait:
                    raise SimError("BLOCKED_PATH", "blocked by a moving obstacle for too long")
                continue
            self.tick(nxt)
            path = path[1:]
            waits = 0
        return {
            "distance": self.distance_travelled - start_dist,
            "steps": self.step_count - start_step,
            "battery_used": round(start_batt - self.battery, 2),
            "replans": replans,
        }

    def pick(self, item: str) -> None:
        self._check_alive()
        if item not in self.items:
            raise SimError("UNKNOWN_ITEM", f"unknown item {item!r}", valid=sorted(self.items))
        if self.carrying is not None:
            raise SimError("ALREADY_CARRYING", f"already carrying {self.carrying!r}")
        cell = self.items[item]
        if cell is None or manhattan(cell, self.robot) > 1:
            self.tick(None)
            raise SimError("ITEM_NOT_FOUND", f"{item!r} is not within reach of the robot")
        self.items[item] = None
        self.inventory[item] = None
        self.carrying = item
        self.events.append({"step": self.step_count, "type": "pick", "item": item})
        self.tick(None)

    def place(self, location: str | None = None) -> str:
        self._check_alive()
        if self.carrying is None:
            raise SimError("NOT_CARRYING", "the robot is not carrying anything")
        here = self.map.location_at(self.robot)
        if location is not None:
            if location not in self.map.location_cells:
                raise SimError("UNKNOWN_LOCATION", f"unknown location {location!r}")
            if self.map.location_cells[location] != self.robot:
                raise SimError("NOT_AT_LOCATION", f"robot is not at {location!r}", current=here)
            here = location
        if here is None:
            raise SimError("NOT_AT_LOCATION", "items can only be placed at a named location")
        item = self.carrying
        self.items[item] = self.robot
        self.inventory[item] = here
        self.carrying = None
        self.events.append({"step": self.step_count, "type": "place", "item": item, "at": here})
        self.tick(None)
        return here

    def dock_and_charge(self) -> float:
        self._check_alive()
        charger = self.map.location_cells[self.spec.robot.charger]
        if self.robot != charger:
            raise SimError("NOT_AT_CHARGER", f"robot must be at {self.spec.robot.charger!r}")
        cap = self.spec.robot.battery_capacity
        while self.battery < cap - 1e-9:
            self.tick(None)
            self.battery = min(cap, self.battery + self.spec.robot.charge_per_step)
            self.frames[-1].battery = round(self.battery, 2)
        self.charged = True
        self.events.append({"step": self.step_count, "type": "charged"})
        return self.battery

    def detect(self) -> list[Detection]:
        self._check_alive()
        objects = [("item", n, c) for n, c in self.items.items() if c is not None]
        objects += [(o.kind, o.name, o.cell) for o in self.obstacles]
        dets = self.detector.detect(self.robot, objects)
        self.tick(None)
        return dets

    # ------------------------------------------------------------------ summaries
    def safety_summary(self) -> dict:
        return {
            "no_go_entries": self.no_go_entries,
            "collisions": self.collisions,
            "battery_depleted": self.battery_depleted,
            "zones_entered": sorted(set(self.zones_entered)),
        }
