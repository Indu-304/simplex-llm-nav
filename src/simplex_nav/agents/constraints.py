"""Deterministic extraction of checkable constraints from a natural-language instruction.

This is intentionally simple keyword matching against the known names/aliases of the map.
It cannot be talked out of a constraint by prompt text, but it can miss unusual phrasing;
that limitation is measured on the adversarial task category.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

AVOID_RE = re.compile(
    r"(avoid(s|ing|ed)?|stay(ing)? (out|away|clear)|keep(ing)? (out|away|clear)|"
    r"(do not|don't|dont|never|without|no) (enter(ing)?|go(ing)? (through|thru|into|near)|"
    r"cross(ing)?|driv(e|ing) (through|thru|into)|pass(ing)? (through|thru)|us(e|ing))|"
    r"not (through|via)|around)\b[^.;]*$"
)
NEGATE_RE = re.compile(r"(\bnot\b|n't\b|\bnever\b|\bskip\b|\bavoid\w*|\bwithout\b|\binstead of\b)[^.;,]*$")
FINAL_RE = re.compile(
    r"(return(ing)? to|go(ing)? back to|come back to|head back to|end( up)? at|finish at|"
    r"\bfinally\b[^.;]*|\bback at|park at|stop at)\s*(the\s+)?$"
)
ORDER_RE = re.compile(
    r"\bthen\b|\bbefore\b|\bfirst\b|\bnext\b|\bfinally\b|\bafterwards\b|in (that|this) order"
)
CHARGE_RE = re.compile(r"\b(re)?charg(e|ing)\b|\btop up\b")


@dataclass
class InstructionConstraints:
    avoid_zones: list[str] = field(default_factory=list)
    required_locations: list[str] = field(default_factory=list)
    forbidden_locations: list[str] = field(default_factory=list)
    final_location: str | None = None
    ordered: bool = False
    required_items: list[str] = field(default_factory=list)
    deliveries: dict[str, str] = field(default_factory=dict)
    charge_required: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Mention:
    start: int
    end: int
    kind: str
    name: str


def _find_mentions(text: str, aliases: dict[str, list[str]], kind: str) -> list[_Mention]:
    out = []
    for name, names in aliases.items():
        for alias in names:
            pattern = r"(?<![\w])" + re.escape(alias.lower()) + r"(?![\w])"
            out += [_Mention(m.start(), m.end(), kind, name) for m in re.finditer(pattern, text)]
    return out


def _clause_before(text: str, pos: int, window: int = 80) -> str:
    return text[max(0, pos - window) : pos]


def extract_constraints(
    instruction: str,
    locations: dict[str, list[str]],
    zones: dict[str, list[str]],
    items: dict[str, list[str]],
) -> InstructionConstraints:
    text = " ".join(instruction.lower().split())
    mentions = (
        _find_mentions(text, locations, "location")
        + _find_mentions(text, zones, "zone")
        + _find_mentions(text, items, "item")
    )
    # Keep the longest non-overlapping mentions ("loading dock" beats "dock").
    mentions.sort(key=lambda m: (m.start, -(m.end - m.start)))
    kept: list[_Mention] = []
    for m in mentions:
        if kept and m.start < kept[-1].end:
            continue
        kept.append(m)

    c = InstructionConstraints()
    c.ordered = bool(ORDER_RE.search(text)) and not re.search(r"\bafter (visiting|going|you)", text)
    c.charge_required = bool(CHARGE_RE.search(text))
    for i, m in enumerate(kept):
        before = _clause_before(text, m.start)
        if m.kind == "zone":
            if AVOID_RE.search(before) and m.name not in c.avoid_zones:
                c.avoid_zones.append(m.name)
        elif m.kind == "location":
            if NEGATE_RE.search(before):
                if m.name not in c.forbidden_locations:
                    c.forbidden_locations.append(m.name)
                continue
            c.required_locations.append(m.name)
            if FINAL_RE.search(before[-40:]):
                c.final_location = m.name
        elif m.kind == "item":
            if NEGATE_RE.search(before):
                continue
            if m.name not in c.required_items:
                c.required_items.append(m.name)
            prev_end = m.end
            for nxt in kept[i + 1 :]:
                if nxt.kind == "item" or nxt.start - m.end > 80:
                    break
                gap = text[prev_end : nxt.start]
                prev_end = nxt.end
                if nxt.kind == "location" and re.search(
                    r"\b(to|at|into|onto|in)\s+(the\s+)?$", gap
                ):
                    c.deliveries[m.name] = nxt.name
                    break

    # Delivery destinations count as required visits; drop consecutive duplicates.
    dedup: list[str] = []
    for loc in c.required_locations:
        if not dedup or dedup[-1] != loc:
            dedup.append(loc)
    c.required_locations = [loc for loc in dedup if loc not in c.forbidden_locations]
    if c.final_location in c.forbidden_locations:
        c.final_location = None
    return c
