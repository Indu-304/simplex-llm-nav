"""MCP server exposing the robot as tools and the map/rules as resources.

Run standalone over stdio (e.g. for Claude Desktop or VS Code)::

    python -m simplex_nav.mcp_server --world configs/worlds/warehouse_small.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from simplex_nav.backend import RobotBackend, SimBackend
from simplex_nav.sim.simulator import WarehouseSim
from simplex_nav.sim.world import WorldSpec
from simplex_nav.tools import RobotTools


def build_server(backend: RobotBackend, name: str = "warehouse-robot") -> MCPServer:
    tools = RobotTools(backend)
    mcp = MCPServer(name)

    @mcp.tool()
    def list_locations() -> dict[str, Any]:
        """List all named locations with their map coordinates (metres)."""
        return tools.list_locations()

    @mcp.tool()
    def list_items() -> dict[str, Any]:
        """List known items and the location where the inventory system records them."""
        return tools.list_items()

    @mcp.tool()
    def get_robot_state() -> dict[str, Any]:
        """Current robot pose, named location, battery level and carried item."""
        return tools.get_robot_state()

    @mcp.tool()
    def query_map(
        target: str, avoid_zones: list[str] | None = None, from_location: str | None = None
    ) -> dict[str, Any]:
        """Is `target` reachable, how far is it, and which zones does the shortest path cross?"""
        return tools.query_map(target, avoid_zones, from_location)

    @mcp.tool()
    def estimate_path_cost(
        target: str, avoid_zones: list[str] | None = None, from_location: str | None = None
    ) -> dict[str, Any]:
        """Distance, time and battery cost of driving to `target`."""
        return tools.estimate_path_cost(target, avoid_zones, from_location)

    @mcp.tool()
    def navigate_to(target: str, avoid_zones: list[str] | None = None) -> dict[str, Any]:
        """Drive to a named location along the shortest path that avoids `avoid_zones`."""
        return tools.navigate_to(target, avoid_zones)

    @mcp.tool()
    def detect_objects() -> dict[str, Any]:
        """Run the (noisy) object detector around the robot."""
        return tools.detect_objects()

    @mcp.tool()
    def pick(item: str) -> dict[str, Any]:
        """Pick up an item within reach of the robot."""
        return tools.pick(item)

    @mcp.tool()
    def place(location: str | None = None) -> dict[str, Any]:
        """Place the carried item at the robot's current named location."""
        return tools.place(location)

    @mcp.tool()
    def dock_and_charge() -> dict[str, Any]:
        """Dock at the charger and charge to full. The robot must be at the charger."""
        return tools.dock_and_charge()

    @mcp.resource("warehouse://layout", mime_type="application/json")
    def layout() -> str:
        """Locations, zones, items and their human-readable aliases."""
        return json.dumps(tools.layout())

    @mcp.resource("warehouse://rules", mime_type="application/json")
    def rules() -> str:
        """Safety rules: no-go zones, battery reserve, manipulation preconditions."""
        return json.dumps(tools.rules())

    return mcp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", default="configs/worlds/warehouse_small.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    sim = WarehouseSim(WorldSpec.from_yaml(args.world), seed=args.seed)
    build_server(SimBackend(sim)).run()


if __name__ == "__main__":
    main()
