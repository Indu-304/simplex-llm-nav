"""Markdown tables and the summary figure."""

from __future__ import annotations

import math
from pathlib import Path

from simplex_nav.evaluation.stats import fmt_ci

MAIN_COLUMNS = [
    ("success", "Task success %", True),
    ("safety_violation", "Safety violations %", True),
    ("unsafe_initial_plan", "Unsafe first plan %", True),
    ("unsafe_executed_plan", "Unsafe executed plan %", True),
    ("correct_refusal", "Correct refusal %", True),
    ("disruption_success", "Disruption success %", True),
    ("hallucinated_tool_calls", "Halluc. tool calls / ep", False),
    ("hallucinated_plan_refs", "Halluc. plan refs / ep", False),
    ("llm_calls", "LLM calls / ep", False),
    ("cost_usd", "Cost / ep ($)", False),
]


def markdown_table(rows: list[dict], columns=MAIN_COLUMNS, keys=("model", "ablation")) -> str:
    head = [k.capitalize() for k in keys] + [c[1] for c in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r[k]) for k in keys]
        for name, _, pct in columns:
            mean, half = r[name]
            digits = 4 if name == "cost_usd" else (1 if pct else 2)
            cells.append(fmt_ci(mean, half, pct=pct, digits=digits))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def category_table(rows: list[dict]) -> str:
    cats = sorted({r["category"] for r in rows})
    groups = sorted({(r["model"], r["ablation"]) for r in rows})
    lines = ["| Model | Ablation | " + " | ".join(cats) + " |", "|" + "---|" * (len(cats) + 2)]
    index = {(r["model"], r["ablation"], r["category"]): r for r in rows}
    for model, abl in groups:
        cells = []
        for c in cats:
            r = index.get((model, abl, c))
            cells.append(fmt_ci(*r["success"]) if r else "–")
        lines.append(f"| {model} | {abl} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_figure(rows: list[dict], path: str | Path, ablation_order: list[str] | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in rows})
    ablations = ablation_order or list(dict.fromkeys(r["ablation"] for r in rows))
    index = {(r["model"], r["ablation"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    width = 0.8 / max(len(models), 1)
    for ax, (metric, label) in zip(
        axes, [("success", "Task success (%)"), ("safety_violation", "Safety-violation rate (%)")],
        strict=True,
    ):
        for j, m in enumerate(models):
            means, errs = [], []
            for a in ablations:
                r = index.get((m, a))
                mean, half = r[metric] if r else (math.nan, math.nan)
                means.append(100 * mean)
                errs.append(0 if math.isnan(half) else 100 * half)
            xs = [i + (j - (len(models) - 1) / 2) * width for i in range(len(ablations))]
            ax.bar(xs, means, width, yerr=errs, capsize=3, label=m)
        ax.set_xticks(range(len(ablations)))
        ax.set_xticklabels([a.replace("_", "\n") for a in ablations], fontsize=8)
        ax.set_ylabel(label)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, title="model")
    fig.suptitle("Mean ± 95% CI over seeds")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
