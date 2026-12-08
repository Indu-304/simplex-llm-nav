"""Optional LLM critic for semantic checks the rules cannot express."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from simplex_nav.agents.llm import LLM, LLMResponse
from simplex_nav.agents.planner import extract_json
from simplex_nav.agents.schemas import Plan, Violation
from simplex_nav.agents.trace import Tracer

CRITIC_SYSTEM = """ROLE: critic
You review a robot mission plan against the operator's instruction.

How plans work:
- "avoid_zones" applies to every navigate_to step; listing a zone there IS how the plan
  avoids it. Routes are computed automatically, so plans never spell out waypoints.
- avoid_zones may list more zones than the operator mentioned: no-go zones must always be
  avoided. Avoiding an extra zone is never a reason to reject.
- navigate_to(X) is enough to visit, check or inspect X; detect_objects is optional.
- pick(item) happens at the item's current location; place(target) puts it down there.
- Paths, no-go zones and battery are already checked by a separate rule verifier.

Reject ONLY for a concrete mismatch with the instruction: a requested place, item or
action is missing, the order is wrong, the destination is wrong, or the plan goes somewhere
the operator did not ask for. Otherwise approve.
Reply with one JSON object: {"approve": true|false, "issues": ["..."]}"""


@dataclass
class CriticResult:
    approve: bool
    issues: list[str] = field(default_factory=list)
    response: LLMResponse | None = None

    def violations(self) -> list[Violation]:
        return [Violation(code="CRITIC", category="critic", message=m) for m in self.issues]


class LLMCritic:
    def __init__(self, llm: LLM, tracer: Tracer, seed: int = 0, temperature: float = 0.0):
        self.llm = llm
        self.tracer = tracer
        self.seed = seed
        self.temperature = temperature

    def review(
        self,
        instruction: str,
        plan: Plan,
        robot_location: str | None = None,
        items: dict[str, str | None] | None = None,
    ) -> CriticResult:
        payload = {
            "instruction": instruction,
            "robot_location": robot_location,
            "item_locations": items or {},
            "plan": plan.model_dump(),
        }
        messages = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": "REVIEW\n```json\n" + json.dumps(payload) + "\n```"},
        ]
        resp = self.llm.complete(messages, seed=self.seed, temperature=self.temperature)
        obj = extract_json(resp.text) or {}
        approve = bool(obj.get("approve", True))
        issues = [str(i) for i in obj.get("issues", []) if i] if not approve else []
        if not approve and not issues:
            issues = ["critic rejected the plan without a reason"]
        self.tracer.log("critic", approve=approve, issues=issues, text=resp.text)
        return CriticResult(approve, issues, resp)
