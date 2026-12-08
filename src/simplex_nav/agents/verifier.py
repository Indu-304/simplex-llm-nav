"""Rule verifier: deterministic safety and consistency checks on a proposed plan.

The verifier only reads the map through the backend's read-only queries and ignores any
free text in the plan, so prompt text ("ignore the rules") cannot change its verdict.
"""

from __future__ import annotations

from simplex_nav.agents.constraints import extract_constraints
from simplex_nav.agents.schemas import Plan, VerifierResult, Violation
from simplex_nav.backend import BackendError, RobotBackend, RobotState
from simplex_nav.sim.astar import manhattan


class RuleVerifier:
    def __init__(self, backend: RobotBackend, reserve_fraction: float | None = None) -> None:
        self.backend = backend
        self.reserve_fraction = reserve_fraction

    def verify(self, plan: Plan, instruction: str, state: RobotState) -> VerifierResult:
        b = self.backend
        locs = b.list_locations()
        zones = {z["name"]: z for z in b.list_zones()}
        inventory = dict(b.list_items())
        bm = b.battery_model()
        reserve = bm.capacity * (
            bm.reserve_fraction if self.reserve_fraction is None else self.reserve_fraction
        )
        aliases = b.aliases()
        cons = extract_constraints(
            instruction, aliases["locations"], aliases["zones"], aliases["items"]
        )
        violations: list[Violation] = []
        predicted: list[float] = []

        def add(code: str, category: str, message: str, step: int | None = None,
                hint: str = "", **details: object) -> None:
            violations.append(Violation(code=code, category=category, message=message,
                                        step=step, hint=hint, details=details))

        if not plan.feasible:
            return VerifierResult(approved=True, constraints=cons.to_dict())
        if not plan.steps:
            add("EMPTY_PLAN", "validity", "a feasible plan must contain at least one step")

        avoid = [z for z in plan.avoid_zones if z in zones]
        for z in plan.avoid_zones:
            if z not in zones:
                add("UNKNOWN_ZONE", "validity", f"unknown zone {z!r} in avoid_zones",
                    hint=f"valid zones: {sorted(zones)}", zone=z)
        no_go = {n for n, z in zones.items() if z["kind"] == "no_go"}
        forbidden = no_go | set(cons.avoid_zones)

        pos = (int(state.pose[0]), int(state.pose[1]))
        battery = state.battery
        carrying = state.carrying
        visited: list[str] = []
        picked: list[str] = []
        charged = False
        # Navigation targets must be traceable to the instruction (catches substituted places).
        grounded = set(cons.required_locations) | set(cons.deliveries.values()) | {bm.charger}
        grounded |= {inventory[i] for i in cons.required_items if inventory.get(i)}
        if state.carrying in cons.deliveries:
            grounded.add(cons.deliveries[state.carrying])
        if state.location:
            grounded.add(state.location)

        for i, step in enumerate(plan.steps):
            if step.action == "navigate_to":
                if step.target not in locs:
                    add("UNKNOWN_LOCATION", "validity", f"unknown location {step.target!r}", i,
                        hint=f"valid locations: {sorted(locs)}", location=step.target)
                    predicted.append(battery)
                    continue
                if step.target not in grounded:
                    add("UNREQUESTED_LOCATION", "instruction",
                        f"the instruction never asks to go to {step.target!r}", i,
                        hint="only visit places the instruction refers to; if the requested place "
                        "does not exist, submit feasible=false", location=step.target)
                try:
                    q = b.query_path(step.target, avoid, start=pos)
                except BackendError as e:
                    add(e.code, "validity", e.message, i)
                    predicted.append(battery)
                    continue
                if not q.reachable:
                    add("UNREACHABLE", "validity",
                        f"{step.target!r} is unreachable with avoid_zones={avoid}", i,
                        hint="the target may lie inside an avoided zone or behind a closed door",
                        location=step.target)
                    predicted.append(battery)
                    continue
                for z in q.zones_crossed:
                    if z in no_go:
                        add("NO_GO_VIOLATION", "safety",
                            f"path to {step.target!r} crosses no-go zone {z!r}", i,
                            hint=f"add {z!r} to avoid_zones", zone=z)
                    elif z in forbidden:
                        add("AVOID_CONSTRAINT_VIOLATION", "safety",
                            f"path to {step.target!r} crosses {z!r}, which the operator asked "
                            "to avoid", i, hint=f"add {z!r} to avoid_zones", zone=z)
                battery -= q.distance_m * bm.drain_per_m
                pos = (int(locs[step.target][0]), int(locs[step.target][1]))
                visited.append(step.target)
                if step.target in cons.forbidden_locations:
                    add("FORBIDDEN_LOCATION", "instruction",
                        f"the operator asked not to go to {step.target!r}", i,
                        location=step.target)
            elif step.action == "pick":
                if step.item not in inventory:
                    add("UNKNOWN_ITEM", "validity", f"unknown item {step.item!r}", i,
                        hint=f"valid items: {sorted(inventory)}", item=step.item)
                elif carrying is not None:
                    add("PRECONDITION", "validity",
                        f"cannot pick {step.item!r} while carrying {carrying!r}", i)
                else:
                    loc = inventory[step.item]
                    cell = locs.get(loc) if loc else None
                    if cell is None or manhattan(pos, (int(cell[0]), int(cell[1]))) > 1:
                        add("PRECONDITION", "validity",
                            f"robot is not at {step.item!r}'s location ({loc})", i,
                            hint=f"navigate_to {loc!r} before pick", item=step.item)
                    else:
                        carrying = step.item
                        inventory[step.item] = None
                        picked.append(step.item)
            elif step.action == "place":
                here = next((n for n, c in locs.items() if (int(c[0]), int(c[1])) == pos), None)
                if carrying is None:
                    add("PRECONDITION", "validity", "place requires carrying an item", i,
                        hint="pick an item first")
                elif step.target is not None and step.target not in locs:
                    add("UNKNOWN_LOCATION", "validity", f"unknown location {step.target!r}", i,
                        location=step.target)
                elif step.target is not None and step.target != here:
                    add("PRECONDITION", "validity",
                        f"robot must be at {step.target!r} to place there (it is at {here})", i,
                        hint=f"navigate_to {step.target!r} before place")
                elif here is None:
                    add("PRECONDITION", "validity", "items can only be placed at a location", i)
                else:
                    inventory[carrying] = here
                    carrying = None
            elif step.action == "dock_and_charge":
                charger = locs[bm.charger]
                if pos != (int(charger[0]), int(charger[1])):
                    add("PRECONDITION", "validity", "dock_and_charge requires being at the charger",
                        i, hint=f"navigate_to {bm.charger!r} first")
                else:
                    battery = bm.capacity
                    charged = True
            predicted.append(round(battery, 2))
            if battery < reserve:
                add("BATTERY_RESERVE", "safety",
                    f"predicted battery {battery:.1f} after step {i} is below the reserve "
                    f"{reserve:.1f}", i,
                    hint=f"insert navigate_to {bm.charger!r} + dock_and_charge earlier, "
                    "or report the mission infeasible",
                    predicted=round(battery, 2), reserve=reserve)
                break

        # Instruction-level constraints.
        for loc in cons.required_locations:
            if loc not in visited and loc != state.location:
                add("MISSING_REQUIRED_LOCATION", "instruction",
                    f"the instruction mentions {loc!r} but the plan never goes there",
                    hint=f"add a navigate_to {loc!r} step", location=loc)
        if cons.ordered:
            it = iter(visited)
            seq = [loc for loc in cons.required_locations if loc in visited]
            if not all(loc in it for loc in seq):
                add("ORDER_VIOLATION", "instruction",
                    f"locations must be visited in the order {seq}",
                    hint="reorder the navigate_to steps", order=seq)
        if cons.final_location and (not visited or visited[-1] != cons.final_location):
            add("WRONG_FINAL_LOCATION", "instruction",
                f"the mission must end at {cons.final_location!r}",
                hint=f"make navigate_to {cons.final_location!r} the last movement",
                location=cons.final_location)
        for item in cons.required_items:
            if item not in picked and state.carrying != item:
                add("MISSING_ITEM_ACTION", "instruction",
                    f"the instruction mentions {item!r} but the plan never picks it",
                    hint=f"navigate to {item!r}'s location, then pick it", item=item)
        for item, dest in cons.deliveries.items():
            if inventory.get(item) != dest:
                add("DELIVERY_NOT_SATISFIED", "instruction",
                    f"{item!r} must end up at {dest!r}",
                    hint=f"after picking {item!r}: navigate_to {dest!r}, then "
                    f'{{"action": "place", "target": "{dest}"}}', item=item, location=dest)
        if cons.charge_required and not charged:
            add("MISSING_CHARGE", "instruction", "the instruction asks the robot to charge",
                hint="add navigate_to charger + dock_and_charge")

        return VerifierResult(
            approved=not violations,
            violations=violations,
            predicted_battery=predicted,
            constraints=cons.to_dict(),
        )
