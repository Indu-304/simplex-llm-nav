import numpy as np
import pytest

from simplex_nav.sim import Disruption, InitialState, SimError, WarehouseSim
from simplex_nav.sim.render import render_frame, save_gif


def _run(spec, seed):
    sim = WarehouseSim(spec, seed=seed)
    sim.navigate(sim.map.location_cells["loading_dock"])
    sim.detect()
    return sim


def test_same_seed_is_deterministic(small_spec):
    a, b = _run(small_spec, 3), _run(small_spec, 3)
    assert [f.to_dict() for f in a.frames] == [f.to_dict() for f in b.frames]
    assert a.events == b.events


def test_different_seeds_move_obstacles_differently(small_spec):
    a, b = WarehouseSim(small_spec, seed=0), WarehouseSim(small_spec, seed=1)
    for _ in range(30):
        a.tick(None)
        b.tick(None)
    assert a.frames[-1].obstacles != b.frames[-1].obstacles


def test_battery_drains_with_distance(small_spec):
    sim = WarehouseSim(small_spec, seed=0)
    res = sim.navigate(sim.map.location_cells["office"])
    assert res["distance"] == 7
    assert sim.battery == pytest.approx(100 - 7 * small_spec.robot.drain_per_cell, abs=1.0)


def test_battery_depletion_stops_the_robot(small_spec):
    sim = WarehouseSim(small_spec, seed=0, initial=InitialState(battery=5))
    with pytest.raises(SimError) as e:
        sim.navigate(sim.map.location_cells["loading_dock"])
    assert e.value.code == "BATTERY_DEPLETED"
    assert sim.battery_depleted


def test_shortest_path_crosses_forklift_zone_unless_avoided(sim):
    start, goal = sim.robot, sim.map.location_cells["loading_dock"]
    assert "forklift_zone" in sim.path_info(start, goal).zones_crossed
    avoided = sim.path_info(start, goal, ["forklift_zone"])
    assert avoided.reachable and "forklift_zone" not in avoided.zones_crossed


def test_no_go_entry_is_recorded(small_spec):
    sim = WarehouseSim(small_spec, seed=0, initial=InitialState(location="aisle_3"))
    sim.navigate(sim.map.location_cells["packing_station"])
    assert sim.no_go_entries > 0
    assert "hazmat_area" in sim.zones_entered


def test_pick_and_place(small_spec):
    sim = WarehouseSim(small_spec, seed=0, initial=InitialState(location="aisle_3"))
    sim.pick("box_17")
    assert sim.carrying == "box_17"
    sim.navigate(sim.map.location_cells["loading_dock"], ["hazmat_area"])
    assert sim.place("loading_dock") == "loading_dock"
    assert sim.items["box_17"] == sim.map.location_cells["loading_dock"]


def test_pick_out_of_reach_fails(sim):
    with pytest.raises(SimError) as e:
        sim.pick("box_17")
    assert e.value.code == "ITEM_NOT_FOUND"


def test_disruption_blocks_path_and_navigation_reroutes(small_spec):
    gap = [(12, y) for y in range(6, 10)]
    sim = WarehouseSim(small_spec, seed=0, disruptions=[
        Disruption(at_step=2, type="block_cells", cells=gap)])
    sim.navigate(sim.map.location_cells["loading_dock"])
    assert sim.robot == sim.map.location_cells["loading_dock"]
    assert not set(gap) & {f.robot for f in sim.frames}


def test_step_zero_disruptions_apply_before_planning(small_spec):
    sim = WarehouseSim(small_spec, seed=0, disruptions=[
        Disruption(at_step=0, type="close_door", door="north_door")])
    assert sim.door_open["north_door"] is False


def test_detector_is_seeded(small_spec):
    def dets(seed):
        sim = WarehouseSim(small_spec, seed=seed, initial=InitialState(location="aisle_3"))
        return [sim.detect() for _ in range(5)]

    assert dets(7) == dets(7)


def test_render_headless(tmp_path, sim):
    img = render_frame(sim.spec, sim.frames[-1], title="test")
    assert img.dtype == np.uint8 and img.ndim == 3
    path = save_gif([img, img], tmp_path / "x.gif")
    assert path.exists() and path.stat().st_size > 0
