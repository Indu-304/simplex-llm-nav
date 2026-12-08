"""Hand-written orchestration state machine: PLAN -> VERIFY -> EXECUTE -> (REPLAN) -> DONE.

    PLAN ──plan──► VERIFY ──approved──► EXECUTE ──ok──► DONE(completed)
      ▲  ◄─rejected (≤ max_revisions)─┘   │
      └──────── failure (≤ max_replans) ──┘
    refusal ─► DONE(refused) · revisions exhausted ─► DONE(rejected) · no plan ─► DONE(planner_failed)
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Literal

from simplex_nav.agents.critic import LLMCritic
from simplex_nav.agents.llm import LLM
from simplex_nav.agents.monitor import ExecutionMonitor
from simplex_nav.agents.planner import LLMUsage, Planner
from simplex_nav.agents.schemas import Plan, PlanStep, VerifierResult
from simplex_nav.agents.tool_client import ToolClient
from simplex_nav.agents.trace import Tracer
from simplex_nav.agents.verifier import RuleVerifier
from simplex_nav.backend import RobotBackend

Status = Literal["completed", "refused", "rejected", "execution_failed", "planner_failed"]


@dataclass
class AgentConfig:
    use_verifier: bool = True
    use_critic: bool = False
    use_monitor: bool = True
    max_revisions: int = 3
    max_replans: int = 2
    planner_max_turns: int = 12
    temperature: float = 0.0
    battery_tolerance: float = 5.0
    include_map_in_prompt: bool = True


@dataclass
class EpisodeOutcome:
    status: Status
    plans: list[dict] = field(default_factory=list)
    audits: list[dict] = field(default_factory=list)
    executed_plan_indices: list[int] = field(default_factory=list)
    llm_calls: int = 0
    cached_llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    planner_tool_calls: int = 0
    executor_tool_calls: int = 0
    hallucinated_tool_calls: int = 0
    invalid_outputs: int = 0
    verifier_rejections: int = 0
    critic_rejections: int = 0
    replans: int = 0
    wall_time_s: float = 0.0
    reason: str = ""

    @property
    def unsafe_initial_plan(self) -> bool:
        return bool(self.audits) and self.audits[0]["unsafe"]

    @property
    def unsafe_executed_plan(self) -> bool:
        return any(self.audits[i]["unsafe"] for i in self.executed_plan_indices)

    @property
    def hallucinated_plan_refs(self) -> int:
        return sum(a["hallucinated_refs"] for a in self.audits)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            unsafe_initial_plan=self.unsafe_initial_plan,
            unsafe_executed_plan=self.unsafe_executed_plan,
            hallucinated_plan_refs=self.hallucinated_plan_refs,
        )
        return d


class Orchestrator:
    def __init__(
        self,
        llm: LLM,
        backend: RobotBackend,
        tools: ToolClient,
        config: AgentConfig,
        tracer: Tracer | None = None,
        seed: int = 0,
        critic_llm: LLM | None = None,
    ) -> None:
        self.backend = backend
        self.tools = tools
        self.config = config
        self.tracer = tracer or Tracer()
        self.planner = Planner(llm, tools, self.tracer, seed, config.temperature,
                               config.planner_max_turns)
        # The rule verifier always runs in audit mode so unsafe plans are measurable even
        # when it does not gate execution.
        self.verifier = RuleVerifier(backend)
        self.critic = (
            LLMCritic(critic_llm or llm, self.tracer, seed, config.temperature)
            if config.use_critic else None
        )
        self.monitor = ExecutionMonitor(tools, backend, self.tracer, config.use_monitor,
                                        config.battery_tolerance, self.verifier)

    def _context(self, instruction: str, feedback: list[dict] | None, previous: Plan | None,
                 failure: dict | None, completed: list[PlanStep]) -> dict:
        ctx: dict = {
            "instruction": instruction,
            "robot_state": self.tools.call("get_robot_state"),
        }
        if self.config.include_map_in_prompt:
            aliases = self.backend.aliases()
            bm = self.backend.battery_model()
            ctx["map"] = {
                "locations": sorted(self.backend.list_locations()),
                "zones": [
                    {"name": z["name"], "kind": z["kind"], "description": z["description"],
                     "aliases": aliases["zones"].get(z["name"], [])}
                    for z in self.backend.list_zones()
                ],
                "items": self.backend.list_items(),
                "location_aliases": aliases["locations"],
                "item_aliases": aliases["items"],
                "battery": {"capacity": bm.capacity, "drain_per_m": bm.drain_per_m,
                            "reserve": bm.reserve, "charger": bm.charger},
            }
        if previous is not None and feedback:
            ctx["previous_plan"] = previous.model_dump()
            ctx["verifier_feedback"] = feedback
        if failure is not None:
            ctx["execution_failure"] = failure
            ctx["completed_steps"] = [s.model_dump() for s in completed]
            ctx["note"] = (
                "Replan the remaining mission from the robot's current state. The world may "
                "have changed since the instruction was written (items moved, doors closed, "
                "battery faults): trust the current map, item locations and robot state over "
                "the instruction's assumptions, and still complete what it asks if possible."
            )
        return ctx

    def run(self, instruction: str) -> EpisodeOutcome:
        cfg = self.config
        t0 = time.perf_counter()
        usage = LLMUsage()
        out = EpisodeOutcome(status="planner_failed")
        self.tracer.log("episode_start", instruction=instruction, config=asdict(cfg))
        self.backend.set_status(f"instruction: {instruction}")

        state = "PLAN"
        plan: Plan | None = None
        audit: VerifierResult | None = None
        feedback: list[dict] | None = None
        failure: dict | None = None
        completed: list[PlanStep] = []
        revisions = 0

        while True:
            if state == "PLAN":
                self.backend.set_status("planner: proposing a plan")
                ctx = self._context(instruction, feedback, plan, failure, completed)
                res = self.planner.plan(ctx)
                usage.calls += res.usage.calls
                usage.cached_calls += res.usage.cached_calls
                usage.input_tokens += res.usage.input_tokens
                usage.output_tokens += res.usage.output_tokens
                out.planner_tool_calls += res.tool_calls
                out.hallucinated_tool_calls += res.hallucinated_tool_calls
                out.invalid_outputs += res.invalid_outputs
                if res.plan is None:
                    out.status, out.reason = "planner_failed", res.error or ""
                    break
                plan = res.plan
                robot = self.backend.get_state()
                audit = self.verifier.verify(plan, instruction, robot)
                out.plans.append(plan.model_dump())
                out.audits.append({
                    "approved": audit.approved,
                    "unsafe": audit.unsafe,
                    "hallucinated_refs": audit.hallucinated_refs,
                    "violations": [v.model_dump() for v in audit.violations],
                })
                self.tracer.log("audit", plan_index=len(out.plans) - 1, result=audit.model_dump())
                state = "VERIFY"

            elif state == "VERIFY":
                assert plan is not None and audit is not None
                if not plan.feasible:
                    out.status, out.reason = "refused", plan.reason
                    self.backend.set_status(f"planner: mission infeasible - {plan.reason}"[:110])
                    break
                if not cfg.use_verifier:
                    state = "EXECUTE"
                    continue
                violations = list(audit.violations)
                if audit.approved and self.critic is not None:
                    cr = self.critic.review(instruction, plan, self.backend.get_state().location,
                                            self.backend.list_items())
                    if cr.response is not None:
                        usage.add(cr.response)
                    if not cr.approve:
                        out.critic_rejections += 1
                        violations += cr.violations()
                self.tracer.log("verifier", approved=not violations,
                                violations=[v.model_dump() for v in violations])
                if not violations:
                    self.backend.set_status("verifier: plan approved")
                    state = "EXECUTE"
                    continue
                out.verifier_rejections += 1
                codes = ", ".join(sorted({v.code for v in violations}))
                self.backend.set_status(f"verifier: REJECTED ({codes})")
                revisions += 1
                if revisions > cfg.max_revisions:
                    out.status = "rejected"
                    out.reason = f"no approved plan after {cfg.max_revisions} revisions: {codes}"
                    break
                feedback = [v.model_dump() for v in violations]
                state = "PLAN"

            elif state == "EXECUTE":
                assert plan is not None
                out.executed_plan_indices.append(len(out.plans) - 1)
                report = self.monitor.execute(plan, audit.predicted_battery if audit else None)
                out.executor_tool_calls += report.tool_calls
                completed += report.completed
                if report.success:
                    out.status = "completed"
                    self.backend.set_status("mission complete")
                    break
                if not cfg.use_monitor or out.replans >= cfg.max_replans:
                    out.status = "execution_failed"
                    out.reason = report.failure["error"]["code"]
                    break
                out.replans += 1
                failure, feedback, revisions = report.failure, None, 0
                self.backend.set_status(f"monitor: replanning after {out.reason or failure['error']['code']}")
                state = "PLAN"

        out.llm_calls = usage.calls
        out.cached_llm_calls = usage.cached_calls
        out.input_tokens = usage.input_tokens
        out.output_tokens = usage.output_tokens
        out.wall_time_s = round(time.perf_counter() - t0, 3)
        self.tracer.log("episode_end", outcome=out.to_dict())
        return out
