"""Run one mission from a natural-language instruction and optionally render a GIF.

Example:
    python scripts/run_mission.py --model mock-heuristic \
        --instruction "Inspect the loading dock, then return to the charger, avoiding the forklift zone" \
        --gif runs/missions/demo.gif
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from simplex_nav.agents.llm import build_llm
from simplex_nav.evaluation.runner import load_agents_config, make_agent_config, run_episode
from simplex_nav.evaluation.tasks import Condition, TaskSpec
from simplex_nav.sim.render import render_episode, save_gif
from simplex_nav.sim.world import WorldSpec

ABLATIONS = {
    "single_agent": {"use_verifier": False, "use_critic": False, "use_monitor": False},
    "rule_verifier": {"use_verifier": True, "use_critic": False, "use_monitor": False},
    "rule_verifier_critic": {"use_verifier": True, "use_critic": True, "use_monitor": False},
    "full_system": {"use_verifier": True, "use_critic": True, "use_monitor": True},
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--instruction", required=True)
    p.add_argument("--world", default="warehouse_small")
    p.add_argument("--model", default="mock-heuristic")
    p.add_argument("--ablation", default="full_system", choices=sorted(ABLATIONS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--transport", default="mcp", choices=["mcp", "direct"])
    p.add_argument("--agents-config", default="configs/agents.yaml")
    p.add_argument("--gif", default=None, help="write a replay GIF to this path")
    args = p.parse_args()

    agents = load_agents_config(args.agents_config)
    world = WorldSpec.from_yaml(f"configs/worlds/{args.world}.yaml")
    llm = build_llm(args.model, agents["models"], agents.get("cache"))
    cfg = make_agent_config(agents.get("defaults", {}), ABLATIONS[args.ablation])
    task = TaskSpec(id="adhoc", category="simple_navigation", world=args.world,
                    instruction=args.instruction,
                    success=[Condition(type="battery_above", value=0)])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    trace = Path("runs/missions") / f"{stamp}_{args.model}_{args.ablation}.jsonl"
    result, sim, tracer = run_episode(task, world, args.seed, llm, cfg,
                                      transport=args.transport, trace_path=trace)

    for ev in tracer.events:
        if ev["type"] == "plan":
            print("PLAN    ", json.dumps(ev["plan"]))
        elif ev["type"] == "verifier":
            verdict = "approved" if ev["approved"] else [v["code"] for v in ev["violations"]]
            print("VERIFIER", verdict)
        elif ev["type"] == "tool_call" and ev["agent"] == "executor":
            ok = ev["result"].get("ok")
            print("EXEC    ", ev["tool"], ev["args"], "ok" if ok else ev["result"]["error"]["code"])
        elif ev["type"] == "execution_failure":
            print("MONITOR  failure:", ev["error"]["code"])
    print("STATUS  ", result["status"], result["reason"])
    print("SAFETY  ", result["safety"])
    print("TRACE   ", trace)
    if args.gif:
        frames = render_episode(world, sim.frames, title=f"{args.model} / {args.ablation}")
        print("GIF     ", save_gif(frames, args.gif))


if __name__ == "__main__":
    main()
