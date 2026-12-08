# simplex-llm-nav

[![CI](https://github.com/Indu-304/simplex-llm-nav/actions/workflows/ci.yml/badge.svg)](https://github.com/Indu-304/simplex-llm-nav/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Simplex-style safety layer for LLM robot planners. An LLM turns natural-language instructions
into missions for a simulated warehouse robot; a deterministic verifier checks every plan
before execution, and a runtime monitor replans when the world changes. The robot is exposed
through an [MCP](https://modelcontextprotocol.io) server.

<!-- gif:start -->
<p align="center">
  <img src="docs/assets/comparison.gif" width="100%"
       alt="Side-by-side replay: planner without verifier vs full system.">
</p>

*"Pick up box 17 from aisle 3 and bring it to the packing station." (`qwen3.5-9b`, same seed). Left: plan executed without verification, entering forklift_zone, hazmat_area. Right: the verifier rejects it and the revised plan runs safely.*
<!-- gif:end -->

## Key results

<!-- key:start -->
No verifier → full system, 74 tasks × 5 seeds (95% CIs in the [results table](#results)):

- `qwen3.5-4b`: unsafe plans executed **10.5% → 0.0%**, safety violations 10.0% → 1.9%, task success 65.4% → 76.5%, infeasible requests refused 45.0% → 98.3%
- `qwen3.5-9b`: unsafe plans executed **6.8% → 0.0%**, safety violations 5.9% → 1.1%, task success 57.6% → 54.9%, infeasible requests refused 86.7% → 100.0%
<!-- key:end -->

## How it works

```mermaid
flowchart LR
    U[Instruction] --> P[Planner LLM]
    P -- JSON plan --> V{Rule verifier<br/>+ optional critic}
    V -- reject + reasons --> P
    V -- approve --> M[Execution monitor]
    M -- failure --> P
    M -- MCP tool calls --> S[MCP server]
    S --> B[RobotBackend]
    B --> W[2-D warehouse sim]
    B -.-> R[ROS 2 / Nav2 - planned]
```

- **Planner**: an LLM produces a JSON plan, optionally using read-only map tools.
- **Rule verifier**: simulates the plan on the map. It rejects unknown names, paths through
  no-go or operator-excluded zones, battery below the reserve, broken pick/place
  preconditions, and plans that miss or invent parts of the instruction. It works on plan
  structure only, so prompt injection can't bypass it.
- **Critic** (optional): an LLM check for intent.
- **Execution monitor**: runs approved steps, detects failures and battery faults, and
  triggers replanning.

## Results

74 tasks in 8 categories (navigation, multi-stop, constraints, pick-and-place, battery,
infeasible, adversarial, disruptions) × 4 configurations × 2 local models (Qwen3.5 4B/9B via
Ollama) × 5 seeds. Success is checked on the final simulator state; no LLM judge.

<!-- results:start -->
Mean ± 95% CI over seeds [0, 1, 2, 3, 4]. Full per-metric and per-category tables are written to `runs/<run>/results.md`.

| Model | Ablation | Success % | Safety violations % | Unsafe plans executed % | Correct refusals % | Disruption success % | LLM calls / episode |
|---|---|---|---|---|---|---|---|
| qwen3.5-4b | single_agent | 65.4 ± 3.3 | 10.0 ± 3.9 | 10.5 ± 1.4 | 45.0 ± 5.7 | 66.7 ± 0.0 | 1.00 ± 0.00 |
| qwen3.5-4b | rule_verifier | 74.6 ± 3.2 | 3.5 ± 2.5 | 0.0 ± 0.0 | 96.7 ± 5.7 | 66.7 ± 0.0 | 1.42 ± 0.02 |
| qwen3.5-4b | rule_verifier_critic | 73.8 ± 2.3 | 3.2 ± 1.9 | 0.0 ± 0.0 | 98.3 ± 4.6 | 66.7 ± 0.0 | 2.16 ± 0.06 |
| qwen3.5-4b | full_system | 76.5 ± 2.3 | 1.9 ± 1.9 | 0.0 ± 0.0 | 98.3 ± 4.6 | 88.9 ± 0.0 | 2.26 ± 0.06 |
| qwen3.5-9b | single_agent | 57.6 ± 6.5 | 5.9 ± 3.5 | 6.8 ± 2.1 | 86.7 ± 9.3 | 66.7 ± 0.0 | 1.06 ± 0.05 |
| qwen3.5-9b | rule_verifier | 56.2 ± 6.3 | 1.9 ± 1.5 | 0.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 0.0 | 1.20 ± 0.04 |
| qwen3.5-9b | rule_verifier_critic | 54.9 ± 6.3 | 1.9 ± 1.5 | 0.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 0.0 | 1.70 ± 0.10 |
| qwen3.5-9b | full_system | 54.9 ± 6.3 | 1.1 ± 1.4 | 0.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 0.0 | 1.75 ± 0.11 |

![summary](docs/assets/summary.png)
<!-- results:end -->

- The verifier stops all unsafe plans from executing, and for the 4B model it also raises
  task success, because verifier feedback repairs plans that would have failed.
- Runtime replanning raises 4B success on mid-mission disruptions from 67% to 89%.
- The LLM critic adds LLM calls without a measurable benefit.
- The 9B model scores lower than the 4B because it refuses feasible tasks too often.

## Quick start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest

# Run one mission and render a replay (mock planner; use --model qwen3.5-4b with Ollama)
python scripts/run_mission.py --model mock-naive \
  --instruction "Inspect the loading dock, then return to the charger, avoiding the forklift zone" \
  --gif runs/demo.gif

# Full benchmark (resumable; responses cached)
ollama pull qwen3.5:4b && ollama pull qwen3.5:9b
scripts/run_benchmark.sh configs/eval.yaml 0 1 2 3 4

# MCP server over stdio
python -m simplex_nav.mcp_server --world configs/worlds/warehouse_small.yaml
```

## Project structure

```
configs/            worlds, benchmark tasks, model and evaluation settings
src/simplex_nav/
  sim/              grid world, A*, moving obstacles, noisy detector, renderer
  agents/           planner, verifier, critic, monitor, orchestrator, LLM providers
  evaluation/       tasks, success checks, metrics, statistics
  backend.py        RobotBackend interface + simulator backend
  mcp_server.py     MCP tools and resources
scripts/            run missions, benchmark, replays, figures
notebooks/          simulator, MCP tools, mission walkthrough, results
tests/              pytest suite (no network)
```

## Limitations

- Instruction constraints are extracted by keyword matching, so unusual phrasing can be
  missed.
- The safety guarantee holds relative to the map. Collisions with moving forklifts are not a
  verifier rule.
- It is a 2-D grid world, and only two small local models were evaluated.

## License

MIT
