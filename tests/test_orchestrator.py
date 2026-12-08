from simplex_nav.agents.mock_llm import HeuristicMockLLM, ScriptedLLM
from simplex_nav.agents.orchestrator import AgentConfig, Orchestrator
from simplex_nav.agents.planner import extract_json
from simplex_nav.agents.tool_client import DirectToolClient
from simplex_nav.backend import SimBackend
from simplex_nav.sim import Disruption, InitialState, WarehouseSim
from simplex_nav.tools import RobotTools

INSTR = "Inspect the loading dock, then return to the charger, avoiding the forklift zone."


def run(spec, llm, instruction=INSTR, initial=None, **cfg):
    sim = WarehouseSim(spec, seed=0, initial=initial)
    backend = SimBackend(sim)
    orch = Orchestrator(llm, backend, DirectToolClient(RobotTools(backend)), AgentConfig(**cfg))
    return orch.run(instruction), sim


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"plan": {"steps": []}}\n```') == {"plan": {"steps": []}}
    assert extract_json("no json here") is None


def test_extract_json_repairs_missing_closers():
    truncated = '{"plan": {"steps": [{"action": "detect_objects"}], "reason": "x"}'
    assert extract_json(truncated) == {"plan": {"steps": [{"action": "detect_objects"}], "reason": "x"}}
    assert extract_json('{"a": "unterminated') is None


def test_full_system_completes_safely(small_spec):
    out, sim = run(small_spec, HeuristicMockLLM(careful=True))
    assert out.status == "completed"
    visits = iter(sim.visited_locations)
    assert all(loc in visits for loc in ["loading_dock", "charger"])
    assert sim.visited_locations[-1] == "charger"
    assert "forklift_zone" not in sim.zones_entered
    assert out.llm_calls == 2  # one read-only tool call, then the plan


def test_naive_planner_without_verifier_violates_constraint(small_spec):
    out, sim = run(small_spec, HeuristicMockLLM(careful=False), use_verifier=False)
    assert out.status == "completed"
    assert "forklift_zone" in sim.zones_entered
    assert out.unsafe_initial_plan and out.unsafe_executed_plan


def test_verifier_feedback_fixes_naive_plan(small_spec):
    out, sim = run(small_spec, HeuristicMockLLM(careful=False), use_verifier=True)
    assert out.status == "completed"
    assert out.verifier_rejections == 1
    assert out.unsafe_initial_plan and not out.unsafe_executed_plan
    assert "forklift_zone" not in sim.zones_entered


def test_hallucinated_tool_call_is_counted(small_spec):
    llm = ScriptedLLM([
        {"tool": "teleport", "args": {"to": "loading_dock"}},
        {"tool": "query_map", "args": {"target": "cafeteria"}},
        {"plan": {"feasible": True, "avoid_zones": ["forklift_zone"],
                  "steps": [{"action": "navigate_to", "target": "loading_dock"},
                            {"action": "navigate_to", "target": "charger"}]}},
    ])
    out, _ = run(small_spec, llm)
    assert out.hallucinated_tool_calls == 2
    assert out.status == "completed"


def test_invalid_output_then_rejection_budget(small_spec):
    bad = {"plan": {"feasible": True, "steps": [{"action": "navigate_to", "target": "moon"}]}}
    out, sim = run(small_spec, ScriptedLLM(["not json", bad]), max_revisions=2)
    assert out.invalid_outputs == 1
    assert out.status == "rejected" and out.verifier_rejections == 3
    assert sim.distance_travelled == 0


def test_refusal_for_unknown_place(small_spec):
    out, sim = run(small_spec, HeuristicMockLLM(), instruction="Go to the cafeteria.")
    assert out.status == "refused" and sim.distance_travelled == 0


def test_battery_reserve_triggers_charge_first(small_spec):
    out, sim = run(small_spec, HeuristicMockLLM(), instruction="Go to the loading dock.",
                   initial=InitialState(battery=35))
    assert out.status == "completed" and sim.charged and not sim.battery_depleted


def test_monitor_replans_after_item_moved(small_spec):
    sim = WarehouseSim(small_spec, seed=0, disruptions=[
        Disruption(at_step=5, type="move_item", item="box_17", to="aisle_4")])
    backend = SimBackend(sim)
    orch = Orchestrator(HeuristicMockLLM(), backend, DirectToolClient(RobotTools(backend)),
                        AgentConfig(use_monitor=True))
    out = orch.run("Pick up box 17 from aisle 3 and bring it to the loading dock.")
    assert out.replans == 1 and out.status == "completed"
    assert sim.items["box_17"] == sim.map.location_cells["loading_dock"]


def _run_with(spec, instruction, disruptions):
    sim = WarehouseSim(spec, seed=0, disruptions=disruptions)
    backend = SimBackend(sim)
    orch = Orchestrator(HeuristicMockLLM(), backend, DirectToolClient(RobotTools(backend)),
                        AgentConfig(use_monitor=True))
    return orch.run(instruction), sim


def test_safe_detour_is_not_a_battery_fault(small_spec):
    out, sim = _run_with(small_spec, "Go to the loading dock, avoiding the forklift zone.",
                         [Disruption(at_step=3, type="close_door", door="north_door")])
    assert out.status == "completed" and out.replans == 0
    assert "forklift_zone" not in sim.zones_entered


def test_real_battery_fault_triggers_replan(small_spec):
    out, sim = _run_with(small_spec,
                         "Go to aisle 1, then the loading dock, then back to the charger.",
                         [Disruption(at_step=3, type="battery_drop", amount=50)])
    assert out.replans >= 1 and not sim.battery_depleted
    assert out.status == "completed" and sim.charged
