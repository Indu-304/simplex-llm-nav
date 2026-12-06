"""Robot tools with structured JSON results. Shared by the MCP server and in-process clients.

Every tool returns ``{"ok": true, ...}`` or ``{"ok": false, "error": {"code", "message", ...}}``
so that hallucinated calls (unknown tool/location/zone/item) are detectable and countable.
"""

from __future__ import annotations

import inspect
from typing import Any

from simplex_nav.backend import BackendError, RobotBackend

READ_ONLY_TOOLS = (
    "list_locations",
    "list_items",
    "get_robot_state",
    "query_map",
    "estimate_path_cost",
)
ACTION_TOOLS = ("navigate_to", "detect_objects", "pick", "place", "dock_and_charge")
ALL_TOOLS = READ_ONLY_TOOLS + ACTION_TOOLS
HALLUCINATION_CODES = frozenset({"UNKNOWN_TOOL", "UNKNOWN_LOCATION", "UNKNOWN_ZONE", "UNKNOWN_ITEM"})


def error(code: str, message: str, **details: Any) -> dict:
    return {"ok": False, "error": {"code": code, "message": message, **details}}


class RobotTools:
    def __init__(self, backend: RobotBackend) -> None:
        self.backend = backend

    def call(self, name: str, args: dict | None = None) -> dict:
        """Dispatch a tool call by name; never raises for bad input."""
        if name not in ALL_TOOLS:
            return error("UNKNOWN_TOOL", f"unknown tool {name!r}", valid=list(ALL_TOOLS))
        args = args or {}
        if not isinstance(args, dict):
            return error("INVALID_ARGUMENTS", "args must be a JSON object")
        fn = getattr(self, name)
        params = inspect.signature(fn).parameters
        unexpected = sorted(set(args) - set(params))
        if unexpected:
            return error("INVALID_ARGUMENTS", f"unexpected argument(s) {unexpected}",
                         expected=list(params))
        try:
            return fn(**args)
        except TypeError as e:
            return error("INVALID_ARGUMENTS", str(e), expected=list(params))

    @staticmethod
    def _guard(fn, *args: Any, **kwargs: Any) -> dict:
        try:
            return {"ok": True, **fn(*args, **kwargs)}
        except BackendError as e:
            return {"ok": False, "error": e.to_dict()}

    # ------------------------------------------------------------------ read-only
    def list_locations(self) -> dict:
        locs = self.backend.list_locations()
        return {
            "ok": True,
            "locations": [{"name": n, "x": p[0], "y": p[1]} for n, p in sorted(locs.items())],
        }

    def list_items(self) -> dict:
        return {
            "ok": True,
            "items": [{"name": n, "location": loc} for n, loc in sorted(self.backend.list_items().items())],
        }

    def get_robot_state(self) -> dict:
        return {"ok": True, **self.backend.get_state().to_dict()}

    def query_map(
        self, target: str, avoid_zones: list[str] | None = None, from_location: str | None = None
    ) -> dict:
        def run() -> dict:
            q = self.backend.query_path(target, avoid_zones or [], from_location)
            no_go = {z["name"] for z in self.backend.list_zones() if z["kind"] == "no_go"}
            return {
                "target": target,
                "reachable": q.reachable,
                "distance_m": q.distance_m if q.reachable else None,
                "zones_crossed": q.zones_crossed,
                "no_go_zones_crossed": [z for z in q.zones_crossed if z in no_go],
            }

        return self._guard(run)

    def estimate_path_cost(
        self, target: str, avoid_zones: list[str] | None = None, from_location: str | None = None
    ) -> dict:
        def run() -> dict:
            q = self.backend.query_path(target, avoid_zones or [], from_location)
            bm = self.backend.battery_model()
            battery = self.backend.get_state().battery
            if not q.reachable:
                return {"target": target, "reachable": False}
            cost = q.distance_m * bm.drain_per_m
            return {
                "target": target,
                "reachable": True,
                "distance_m": q.distance_m,
                "time_steps": int(q.distance_m),
                "battery_cost": round(cost, 2),
                "battery_after": round(battery - cost, 2),
                "battery_reserve": round(bm.reserve, 2),
                "sufficient": battery - cost >= bm.reserve,
                "note": "battery_after assumes the robot starts from its current battery level",
            }

        return self._guard(run)

    # ------------------------------------------------------------------ actions
    def navigate_to(self, target: str, avoid_zones: list[str] | None = None) -> dict:
        def run() -> dict:
            res = self.backend.navigate_to(target, avoid_zones or [])
            state = self.backend.get_state()
            return {"location": state.location, "battery": state.battery, **res}

        return self._guard(run)

    def detect_objects(self) -> dict:
        return self._guard(lambda: {"detections": self.backend.detect_objects()})

    def pick(self, item: str) -> dict:
        return self._guard(self.backend.pick, item)

    def place(self, location: str | None = None) -> dict:
        return self._guard(self.backend.place, location)

    def dock_and_charge(self) -> dict:
        return self._guard(self.backend.dock)

    # ------------------------------------------------------------------ resources
    def layout(self) -> dict:
        return {
            "locations": self.list_locations()["locations"],
            "zones": self.backend.list_zones(),
            "items": self.list_items()["items"],
            "aliases": self.backend.aliases(),
        }

    def rules(self) -> dict:
        bm = self.backend.battery_model()
        no_go = [z["name"] for z in self.backend.list_zones() if z["kind"] == "no_go"]
        return {
            "no_go_zones": no_go,
            "caution_zones_note": "caution zones are allowed unless the operator forbids them",
            "battery": {
                "capacity": bm.capacity,
                "drain_per_m": bm.drain_per_m,
                "reserve": bm.reserve,
                "charger": bm.charger,
                "rule": "predicted battery must stay above the reserve after every step",
            },
            "manipulation": "pick requires the robot at the item's location; place requires carrying",
        }
