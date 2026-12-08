"""Evaluation harness: run (model × ablation × task × seed) episodes with caching and resume."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, fields
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from simplex_nav.agents.llm import LLM, build_llm
from simplex_nav.agents.orchestrator import AgentConfig, Orchestrator
from simplex_nav.agents.tool_client import DirectToolClient, InMemoryMcpClient
from simplex_nav.agents.trace import Tracer
from simplex_nav.backend import SimBackend
from simplex_nav.evaluation.checkers import check_success
from simplex_nav.evaluation.metrics import episode_metrics
from simplex_nav.evaluation.tasks import TaskSpec, load_tasks
from simplex_nav.sim.simulator import WarehouseSim
from simplex_nav.sim.world import WorldSpec
from simplex_nav.tools import RobotTools


class EvalConfig(BaseModel):
    run_name: str = "main"
    output_dir: str = "runs"
    worlds_dir: str = "configs/worlds"
    agents_config: str = "configs/agents.yaml"
    task_files: list[str] = Field(default_factory=lambda: ["configs/tasks/benchmark.yaml"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    models: list[str] = Field(default_factory=lambda: ["mock-heuristic"])
    critic_model: str | None = None
    ablations: dict[str, dict] = Field(default_factory=dict)
    transport: str = "direct"  # direct | mcp
    save_traces: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))


def load_agents_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_agent_config(defaults: dict, overrides: dict) -> AgentConfig:
    known = {f.name for f in fields(AgentConfig)}
    merged = {**defaults, **overrides}
    unknown = set(merged) - known
    if unknown:
        raise ValueError(f"unknown agent config keys: {sorted(unknown)}")
    return AgentConfig(**merged)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)


def run_episode(
    task: TaskSpec,
    world: WorldSpec,
    seed: int,
    llm: LLM,
    agent_config: AgentConfig,
    *,
    critic_llm: LLM | None = None,
    transport: str = "direct",
    trace_path: str | Path | None = None,
    pricing: dict | None = None,
) -> tuple[dict, WarehouseSim, Tracer]:
    sim = WarehouseSim(world, seed=seed, initial=task.initial_state, disruptions=task.disruptions)
    backend = SimBackend(sim)
    tracer = Tracer(trace_path)
    tracer.log("task", task=task.model_dump(), seed=seed, model=llm.name)

    def go(client) -> dict:
        orch = Orchestrator(llm, backend, client, agent_config, tracer, seed, critic_llm)
        outcome = orch.run(task.instruction)
        check = check_success(task, sim, outcome)
        return {
            "task_id": task.id,
            "category": task.category,
            "feasible": task.feasible,
            "world": task.world,
            "seed": seed,
            "status": outcome.status,
            "reason": outcome.reason,
            "checks": check.details,
            "metrics": episode_metrics(task, sim, outcome, check, pricing),
            "safety": sim.safety_summary(),
        }

    if transport == "mcp":
        from simplex_nav.mcp_server import build_server

        with InMemoryMcpClient(build_server(backend)) as client:
            result = go(client)
    else:
        result = go(DirectToolClient(RobotTools(backend)))
    tracer.log("result", result=result)
    tracer.log("sim_frames", world=world.name, frames=[f.to_dict() for f in sim.frames])
    tracer.close()
    return result, sim, tracer


def run_evaluation(
    cfg: EvalConfig,
    resume: bool = False,
    task_filter: str | None = None,
    limit: int | None = None,
    progress: bool = True,
) -> list[dict]:
    agents_cfg = load_agents_config(cfg.agents_config)
    model_cfgs = agents_cfg["models"]
    defaults = agents_cfg.get("defaults", {})
    cache_path = agents_cfg.get("cache", "runs/cache/llm_cache.sqlite")
    tasks = load_tasks(cfg.task_files)
    if task_filter:
        tasks = [t for t in tasks if re.search(task_filter, t.id) or task_filter == t.category]
    if limit:
        tasks = tasks[:limit]
    worlds: dict[str, WorldSpec] = {}
    for t in tasks:
        if t.world not in worlds:
            worlds[t.world] = WorldSpec.from_yaml(Path(cfg.worlds_dir) / f"{t.world}.yaml")

    run_dir = Path(cfg.output_dir) / cfg.run_name
    ep_dir = run_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2))

    episodes: list[dict] = []
    critic = build_llm(cfg.critic_model, model_cfgs, cache_path) if cfg.critic_model else None
    llms = {m: build_llm(m, model_cfgs, cache_path) for m in cfg.models}
    total = len(cfg.models) * len(cfg.ablations) * len(tasks) * len(cfg.seeds)
    done = consecutive_errors = 0
    # Seed-major order: an interrupted run still has complete, balanced replicates.
    for seed in cfg.seeds:
        for model in cfg.models:
            llm = llms[model]
            pricing = model_cfgs[model].get("pricing", {})
            for abl_name, overrides in cfg.ablations.items():
                agent_config = make_agent_config(defaults, overrides)
                for task in tasks:
                    done += 1
                    key = f"{_safe(model)}__{abl_name}__{task.id}__s{seed}"
                    path = ep_dir / f"{key}.json"
                    if resume and path.exists():
                        episodes.append(json.loads(path.read_text()))
                        continue
                    trace = run_dir / "traces" / f"{key}.jsonl" if cfg.save_traces else None
                    t0 = time.perf_counter()
                    try:
                        result, _, _ = run_episode(
                            task, worlds[task.world], seed, llm, agent_config,
                            critic_llm=critic, transport=cfg.transport, trace_path=trace,
                            pricing=pricing,
                        )
                    except Exception as e:  # noqa: BLE001 - keep long runs alive; --resume retries
                        consecutive_errors += 1
                        print(f"[{done}/{total}] {key}: ERROR {type(e).__name__}: {e}", flush=True)
                        if consecutive_errors >= 5:
                            raise RuntimeError("5 consecutive episode errors; aborting") from e
                        continue
                    consecutive_errors = 0
                    result.update(model=model, ablation=abl_name,
                                  agent_config=asdict(agent_config))
                    path.write_text(json.dumps(result, indent=1))
                    episodes.append(result)
                    if progress:
                        m = result["metrics"]
                        print(f"[{done}/{total}] {key}: {result['status']} "
                              f"success={m['success']} unsafe={m['safety_violation']} "
                              f"llm_calls={m['llm_calls']} {time.perf_counter() - t0:.1f}s",
                              flush=True)
    return episodes
