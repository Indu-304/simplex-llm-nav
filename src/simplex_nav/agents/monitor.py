"""Execution monitor: runs approved steps through the tool client and detects failures."""

from __future__ import annotations

from dataclasses import dataclass, field

from simplex_nav.agents.schemas import Plan, PlanStep
from simplex_nav.agents.tool_client import ToolClient
from simplex_nav.agents.trace import Tracer
from simplex_nav.agents.verifier import RuleVerifier
from simplex_nav.backend import RobotBackend


@dataclass
class ExecutionReport:
    completed: list[PlanStep] = field(default_factory=list)
    failure: dict | None = None
    tool_calls: int = 0

    @property
    def success(self) -> bool:
        return self.failure is None


class ExecutionMonitor:
    """Executes a plan step by step.

    With ``monitor=False`` it behaves like a naive executor: it stops on a tool error but
    does not check the battery. With ``monitor=True``, whenever the battery is below the
    verifier's prediction it re-verifies the *remaining* steps from the actual state and only
    fails if they can no longer keep the reserve (a safe detour is not a fault).
    """

    def __init__(
        self,
        tools: ToolClient,
        backend: RobotBackend,
        tracer: Tracer,
        monitor: bool = True,
        battery_tolerance: float = 5.0,
        verifier: RuleVerifier | None = None,
    ) -> None:
        self.tools = tools
        self.backend = backend
        self.tracer = tracer
        self.monitor = monitor
        self.battery_tolerance = battery_tolerance
        self.verifier = verifier

    def _remaining_unsafe(self, plan: Plan, i: int) -> str | None:
        if self.verifier is None:
            return "no verifier available to re-check the remaining plan"
        rest = Plan(avoid_zones=plan.avoid_zones, steps=plan.steps[i + 1 :])
        if not rest.steps:
            return None
        result = self.verifier.verify(rest, "", self.backend.get_state())
        reserve = next((v for v in result.violations if v.code == "BATTERY_RESERVE"), None)
        return reserve.message if reserve else None

    def execute(self, plan: Plan, predicted_battery: list[float] | None = None) -> ExecutionReport:
        report = ExecutionReport()
        n = len(plan.steps)
        for i, step in enumerate(plan.steps):
            self.backend.set_status(f"executing {i + 1}/{n}: {step.describe()}")
            name, args = step.tool_call(plan.avoid_zones)
            result = self.tools.call(name, args)
            report.tool_calls += 1
            self.tracer.log("tool_call", agent="executor", tool=name, args=args, result=result)
            if not result.get("ok", False):
                report.failure = {"step": i, "action": step.describe(), "error": result["error"]}
                break
            report.completed.append(step)
            if self.monitor and predicted_battery and i < len(predicted_battery):
                battery = self.tools.call("get_robot_state")["battery"]
                expected = predicted_battery[i]
                if battery < expected - self.battery_tolerance:
                    problem = self._remaining_unsafe(plan, i)
                    self.tracer.log("battery_recheck", step=i, battery=battery,
                                    expected=expected, remaining_unsafe=problem)
                    if problem is None:
                        continue
                    report.failure = {
                        "step": i,
                        "action": step.describe(),
                        "error": {
                            "code": "BATTERY_DEVIATION",
                            "message": f"battery {battery:.1f} is below the predicted "
                            f"{expected:.1f}; remaining plan: {problem}",
                            "battery": battery,
                            "expected": expected,
                        },
                    }
                    break
        if report.failure:
            self.tracer.log("execution_failure", **report.failure)
            self.backend.set_status(
                f"failure at step {report.failure['step'] + 1}: {report.failure['error']['code']}"
            )
        return report
