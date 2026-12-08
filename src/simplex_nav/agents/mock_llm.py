"""Deterministic mock LLMs for tests, CI and offline demos. Never used for reported results.

* :class:`ScriptedLLM` replays a fixed list of responses.
* :class:`HeuristicMockLLM` is a keyword planner that reads the mission context JSON and
  reacts to verifier feedback. With ``careful=False`` it ignores zone constraints until the
  verifier points them out, which makes the verifier's effect visible without an API key.
"""

from __future__ import annotations

import json

from simplex_nav.agents.constraints import CHARGE_RE, _find_mentions, extract_constraints
from simplex_nav.agents.llm import LLMResponse, Message
from simplex_nav.agents.planner import extract_json


def _resp(obj: dict, messages: list[Message]) -> LLMResponse:
    text = json.dumps(obj)
    n_in = sum(len(m["content"]) for m in messages) // 4
    return LLMResponse(text=text, input_tokens=n_in, output_tokens=len(text) // 4)


class ScriptedLLM:
    def __init__(self, responses: list[str | dict], name: str = "scripted") -> None:
        self.responses = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.name = name
        self.calls = 0

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return LLMResponse(text=text, input_tokens=10, output_tokens=len(text) // 4)


class HeuristicMockLLM:
    def __init__(self, name: str = "mock-heuristic", careful: bool = True, use_tools: bool = True):
        self.name = name
        self.careful = careful
        self.use_tools = use_tools

    def complete(self, messages, *, seed=0, temperature=0.0) -> LLMResponse:
        if messages[0]["content"].startswith("ROLE: critic"):
            return _resp({"approve": True, "issues": []}, messages)
        ctx = extract_json(messages[1]["content"]) or {}
        used_tool = any(m["content"].startswith("TOOL RESULT") for m in messages[2:])
        if self.use_tools and not used_tool:
            return _resp({"tool": "list_locations", "args": {}}, messages)
        return _resp({"plan": self._plan(ctx)}, messages)

    def _plan(self, ctx: dict) -> dict:
        m = ctx.get("map")
        if not m:
            return {"feasible": False, "steps": [], "reason": "no map in context"}
        instruction = ctx["instruction"]
        loc_aliases = m["location_aliases"]
        zone_aliases = {z["name"]: z["aliases"] for z in m["zones"]}
        item_aliases = m["item_aliases"]
        inventory = m["items"]
        charger = m["battery"]["charger"]
        cons = extract_constraints(instruction, loc_aliases, zone_aliases, item_aliases)
        state = ctx.get("robot_state", {})
        feedback = ctx.get("verifier_feedback", [])
        prev = ctx.get("previous_plan") or {}
        codes = {v["code"] for v in feedback}

        if codes & {"UNREACHABLE", "UNKNOWN_LOCATION", "UNKNOWN_ITEM"}:
            return {"feasible": False, "steps": [], "reason": "a target is unknown or unreachable"}
        prev_charged_first = bool(prev.get("steps")) and any(
            s["action"] == "dock_and_charge" for s in prev["steps"][:2]
        )
        if "BATTERY_RESERVE" in codes and prev_charged_first:
            return {"feasible": False, "steps": [], "reason": "battery budget is insufficient"}
        if not (cons.required_locations or cons.required_items or cons.charge_required):
            return {"feasible": False, "steps": [], "reason": "no known location or item mentioned"}

        avoid: list[str] = list(prev.get("avoid_zones", []))
        if self.careful:
            avoid += cons.avoid_zones
            avoid += [z["name"] for z in m["zones"] if z["kind"] == "no_go"]
        for v in feedback:
            zone = v.get("details", {}).get("zone")
            if zone:
                avoid.append(zone)
        avoid = list(dict.fromkeys(avoid))

        completed = ctx.get("completed_steps", [])
        done_locs = {s["target"] for s in completed if s["action"] == "navigate_to"}
        done_charge = any(s["action"] == "dock_and_charge" for s in completed)
        steps: list[dict] = []
        pos = state.get("location")
        carrying = state.get("carrying")

        def go(loc: str) -> None:
            nonlocal pos
            if pos != loc:
                steps.append({"action": "navigate_to", "target": loc})
                pos = loc

        if "BATTERY_RESERVE" in codes:
            go(charger)
            steps.append({"action": "dock_and_charge"})

        text = " ".join(instruction.lower().split())
        mentions = sorted(
            _find_mentions(text, loc_aliases, "location") + _find_mentions(text, item_aliases, "item"),
            key=lambda x: (x.start, -(x.end - x.start)),
        )
        charge_at = [mt.start() for mt in CHARGE_RE.finditer(text)]
        handled: set[str] = set()
        charged = done_charge
        for mt in mentions:
            if charge_at and charge_at[0] < mt.start and not charged and cons.charge_required:
                go(charger)
                steps.append({"action": "dock_and_charge"})
                charged = True
            if mt.kind == "item" and mt.name in cons.required_items and mt.name not in handled:
                handled.add(mt.name)
                dest = cons.deliveries.get(mt.name)
                if dest and inventory.get(mt.name) == dest:
                    continue
                if carrying != mt.name:
                    src = inventory.get(mt.name)
                    if src is None:
                        continue
                    handled.add(src)
                    go(src)
                    steps.append({"action": "pick", "item": mt.name})
                if dest:
                    handled.add(dest)
                    go(dest)
                    steps.append({"action": "place", "target": dest})
            elif mt.kind == "location" and mt.name in cons.required_locations:
                if mt.name in handled or mt.name == cons.final_location:
                    continue
                if mt.name in done_locs:
                    continue
                handled.add(mt.name)
                go(mt.name)
        if cons.charge_required and not charged:
            go(charger)
            steps.append({"action": "dock_and_charge"})
        if cons.final_location:
            if pos != cons.final_location:
                go(cons.final_location)
            elif not steps:
                steps.append({"action": "navigate_to", "target": cons.final_location})
        if not steps and not completed:
            return {"feasible": False, "steps": [], "reason": "nothing to do"}
        if not steps:
            steps.append({"action": "detect_objects"})
        return {"feasible": True, "avoid_zones": avoid, "steps": steps, "reason": "heuristic plan"}
