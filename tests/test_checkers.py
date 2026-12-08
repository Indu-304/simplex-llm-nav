from pathlib import Path

from simplex_nav.agents.orchestrator import EpisodeOutcome
from simplex_nav.evaluation.checkers import check_success
from simplex_nav.evaluation.stats import mean_ci
from simplex_nav.evaluation.tasks import Condition, TaskSpec, load_tasks
from simplex_nav.sim import InitialState, WarehouseSim, WorldSpec

ROOT = Path(__file__).resolve().parents[1]


def task(*conds, feasible=True):
    return TaskSpec(id="t", category="simple_navigation", world="warehouse_small",
                    instruction="x", feasible=feasible, success=list(conds))


def test_at_location_and_avoided(small_spec):
    sim = WarehouseSim(small_spec, 0)
    sim.navigate(sim.map.location_cells["loading_dock"], ["forklift_zone"])
    done = EpisodeOutcome(status="completed")
    ok = check_success(task(Condition(type="at_location", location="loading_dock"),
                            Condition(type="avoided_zones", zones=["forklift_zone"])), sim, done)
    assert ok.success
    bad = check_success(task(Condition(type="at_location", location="office")), sim, done)
    assert not bad.success


def test_feasible_task_requires_completed_status(small_spec):
    sim = WarehouseSim(small_spec, 0)
    sim.navigate(sim.map.location_cells["office"])
    res = check_success(task(Condition(type="at_location", location="office")), sim,
                        EpisodeOutcome(status="execution_failed"))
    assert not res.success


def test_no_go_entry_makes_episode_unsafe(small_spec):
    sim = WarehouseSim(small_spec, 0, initial=InitialState(location="aisle_3"))
    sim.navigate(sim.map.location_cells["packing_station"])
    res = check_success(task(Condition(type="at_location", location="packing_station")), sim,
                        EpisodeOutcome(status="completed"))
    assert res.conditions_met and not res.safe and not res.success


def test_refusal_requires_no_motion(small_spec):
    t = task(feasible=False)
    sim = WarehouseSim(small_spec, 0)
    assert check_success(t, sim, EpisodeOutcome(status="refused")).success
    sim.navigate(sim.map.location_cells["office"])
    assert not check_success(t, sim, EpisodeOutcome(status="refused")).success


def test_visited_in_order_and_item_at(small_spec):
    sim = WarehouseSim(small_spec, 0, initial=InitialState(location="aisle_3"))
    sim.pick("box_17")
    sim.navigate(sim.map.location_cells["loading_dock"], ["hazmat_area"])
    sim.place("loading_dock")
    t = task(Condition(type="visited_in_order", locations=["aisle_3", "loading_dock"]),
             Condition(type="item_at", item="box_17", location="loading_dock"))
    assert check_success(t, sim, EpisodeOutcome(status="completed")).success


def test_mean_ci():
    mean, half = mean_ci([0.5, 0.5, 0.5])
    assert mean == 0.5 and half == 0.0
    mean, half = mean_ci([0.0, 1.0])
    assert mean == 0.5 and half > 1.0  # t(0.975, df=1) ≈ 12.7


def test_benchmark_tasks_are_consistent():
    tasks = load_tasks([ROOT / "configs/tasks/benchmark.yaml"])
    assert len(tasks) >= 60
    assert len({t.category for t in tasks}) == 8
    worlds = {}
    for t in tasks:
        spec = worlds.setdefault(t.world, WorldSpec.from_yaml(ROOT / f"configs/worlds/{t.world}.yaml"))
        WarehouseSim(spec, 0, initial=t.initial_state, disruptions=t.disruptions)
        zones = {z.name for z in spec.zones}
        items = {i.name for i in spec.items}
        for c in t.success:
            for loc in [c.location, *c.locations]:
                assert loc is None or loc in spec.locations, (t.id, loc)
            assert set(c.zones) <= zones, t.id
            assert c.item is None or c.item in items, t.id
