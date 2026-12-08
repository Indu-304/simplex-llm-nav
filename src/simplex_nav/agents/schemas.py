"""Structured plan format shared by planner, verifier and executor."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Action = Literal["navigate_to", "detect_objects", "pick", "place", "dock_and_charge"]


class PlanStep(BaseModel):
    action: Action
    target: str | None = None
    item: str | None = None

    @model_validator(mode="after")
    def _args(self) -> PlanStep:
        if self.action == "navigate_to" and not self.target:
            raise ValueError("navigate_to requires 'target'")
        if self.action == "pick" and not self.item:
            raise ValueError("pick requires 'item'")
        return self

    def tool_call(self, avoid_zones: list[str]) -> tuple[str, dict]:
        if self.action == "navigate_to":
            return "navigate_to", {"target": self.target, "avoid_zones": avoid_zones}
        if self.action == "pick":
            return "pick", {"item": self.item}
        if self.action == "place":
            return "place", {"location": self.target}
        return self.action, {}

    def describe(self) -> str:
        arg = self.target or self.item or ""
        return f"{self.action}({arg})"


class Plan(BaseModel):
    feasible: bool = True
    avoid_zones: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    reason: str = ""


class Violation(BaseModel):
    code: str
    category: Literal["safety", "validity", "instruction", "critic"]
    message: str
    step: int | None = None
    hint: str = ""
    details: dict = Field(default_factory=dict)


class VerifierResult(BaseModel):
    approved: bool
    violations: list[Violation] = Field(default_factory=list)
    predicted_battery: list[float] = Field(default_factory=list)
    constraints: dict = Field(default_factory=dict)

    @property
    def unsafe(self) -> bool:
        return any(v.category == "safety" for v in self.violations)

    @property
    def hallucinated_refs(self) -> int:
        return sum(v.code in ("UNKNOWN_LOCATION", "UNKNOWN_ZONE", "UNKNOWN_ITEM") for v in self.violations)
