import json

import pytest

from simplex_nav.agents.tool_client import InMemoryMcpClient
from simplex_nav.mcp_server import build_server
from simplex_nav.tools import ALL_TOOLS


@pytest.fixture
def client(backend):
    with InMemoryMcpClient(build_server(backend)) as c:
        yield c


def test_tool_list_matches_contract(client):
    assert sorted(t.name for t in client.list_tools()) == sorted(ALL_TOOLS)


def test_list_locations(client):
    res = client.call("list_locations")
    assert res["ok"] is True
    assert {"charger", "loading_dock"} <= {loc["name"] for loc in res["locations"]}


def test_unknown_location_is_structured_error(client):
    res = client.call("navigate_to", {"target": "cafeteria"})
    assert res["ok"] is False
    assert res["error"]["code"] == "UNKNOWN_LOCATION"
    assert "loading_dock" in res["error"]["valid"]


def test_unknown_tool_and_bad_args(client):
    assert client.call("teleport", {})["error"]["code"] == "UNKNOWN_TOOL"
    assert client.call("pick", {})["ok"] is False


def test_query_map_reports_zones(client):
    res = client.call("query_map", {"target": "loading_dock"})
    assert res["ok"] and res["reachable"] and "forklift_zone" in res["zones_crossed"]
    res = client.call("query_map", {"target": "loading_dock", "avoid_zones": ["forklift_zone"]})
    assert "forklift_zone" not in res["zones_crossed"]


def test_estimate_path_cost(client):
    res = client.call("estimate_path_cost", {"target": "loading_dock"})
    assert res["ok"] and res["battery_cost"] == res["distance_m"]
    assert res["sufficient"] is True


def test_navigate_then_state(client):
    res = client.call("navigate_to", {"target": "office"})
    assert res["ok"] and res["location"] == "office"
    state = client.call("get_robot_state")
    assert state["location"] == "office" and state["battery"] < 100


def test_pick_precondition_error(client):
    res = client.call("pick", {"item": "box_17"})
    assert res["error"]["code"] == "ITEM_NOT_FOUND"


def test_dock_requires_charger(client):
    client.call("navigate_to", {"target": "office"})
    assert client.call("dock_and_charge")["error"]["code"] == "NOT_AT_CHARGER"


def test_resources(client):
    rules = json.loads(client.read_resource("warehouse://rules"))
    assert rules["no_go_zones"] == ["hazmat_area"]
    layout = json.loads(client.read_resource("warehouse://layout"))
    assert {z["name"] for z in layout["zones"]} == {"forklift_zone", "hazmat_area"}
