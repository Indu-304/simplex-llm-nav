"""Write evaluation results into the README: key numbers, tables, summary figure, curated GIF.

Works on partial runs: only seeds that are complete for every (model, ablation, task) are used.

    python scripts/update_readme.py --run runs/main
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from simplex_nav.agents.trace import load_sim_frames
from simplex_nav.evaluation.metrics import aggregate, per_category
from simplex_nav.evaluation.report import markdown_table, summary_figure
from simplex_nav.sim.render import hstack_videos, render_episode, save_gif
from simplex_nav.sim.world import WorldSpec

GIF_CATEGORIES = ("adversarial", "constraints", "pick_and_place", "multi_stop", "simple_navigation")
COMPACT_COLUMNS = [
    ("success", "Success %", True),
    ("safety_violation", "Safety violations %", True),
    ("unsafe_executed_plan", "Unsafe plans executed %", True),
    ("correct_refusal", "Correct refusals %", True),
    ("disruption_success", "Disruption success %", True),
    ("llm_calls", "LLM calls / episode", False),
]


def replace_block(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"README has no <!-- {name}:start/end --> markers")
    return pattern.sub(lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text)


def complete_episodes(episodes: list[dict]) -> tuple[list[dict], list[int]]:
    combos = {(e["model"], e["ablation"], e["task_id"]) for e in episodes}
    per_seed = Counter(e["seed"] for e in episodes)
    seeds = sorted(s for s, n in per_seed.items() if n == len(combos))
    if not seeds:
        return episodes, sorted(per_seed)
    return [e for e in episodes if e["seed"] in seeds], seeds


def key_results(rows: list[dict], models: list[str], n_tasks: int, n_cats: int,
                seeds: list[int]) -> str:
    idx = {(r["model"], r["ablation"]): r for r in rows}

    def mean(row: dict, metric: str) -> str:
        return f"{100 * row[metric][0]:.1f}%"

    lines = [f"No verifier → full system, {n_tasks} tasks × {len(seeds)} seeds "
             "(95% CIs in the [results table](#results)):", ""]
    for m in models:
        single, full = idx.get((m, "single_agent")), idx.get((m, "full_system"))
        if not (single and full):
            continue
        lines.append(
            f"- `{m}`: unsafe plans executed **{mean(single, 'unsafe_executed_plan')} → "
            f"{mean(full, 'unsafe_executed_plan')}**, safety violations "
            f"{mean(single, 'safety_violation')} → {mean(full, 'safety_violation')}, "
            f"task success {mean(single, 'success')} → {mean(full, 'success')}, infeasible "
            f"requests refused {mean(single, 'correct_refusal')} → {mean(full, 'correct_refusal')}"
        )
    return "\n".join(lines)


def pick_gif_episode(episodes: list[dict], model: str) -> tuple[dict, dict] | None:
    by_key = {(e["ablation"], e["task_id"], e["seed"]): e for e in episodes if e["model"] == model}
    candidates = []
    for (abl, task, seed), single in by_key.items():
        full = by_key.get(("full_system", task, seed))
        if abl != "single_agent" or full is None or not full["metrics"]["success"]:
            continue
        if full["status"] != "completed":  # a refusal makes a static, uninformative replay
            continue
        if not single["metrics"]["no_go_entry"] and not single["metrics"]["unsafe_executed_plan"]:
            continue
        cat_rank = GIF_CATEGORIES.index(single["category"]) if single["category"] in GIF_CATEGORIES else 9
        candidates.append((not single["metrics"]["no_go_entry"], cat_rank, task, seed, single, full))
    if not candidates:
        return None
    best = min(candidates, key=lambda c: c[:4])
    return best[4], best[5]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="runs/main")
    p.add_argument("--config", default="configs/eval.yaml", help="model/ablation order")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--worlds-dir", default="configs/worlds")
    p.add_argument("--tasks", default="configs/tasks/benchmark.yaml")
    args = p.parse_args()

    run = Path(args.run)
    episodes = [json.loads(f.read_text()) for f in sorted((run / "episodes").glob("*.json"))]
    if not episodes:
        raise SystemExit(f"no episodes in {run}")
    episodes, seeds = complete_episodes(episodes)
    cfg = yaml.safe_load(Path(args.config).read_text())
    found_models = {e["model"] for e in episodes}
    models = [m for m in cfg["models"] if m in found_models]
    models += sorted(found_models - set(models))
    ablations = [a for a in cfg["ablations"] if any(e["ablation"] == a for e in episodes)]
    rows = aggregate(episodes)
    rows.sort(key=lambda r: (models.index(r["model"]) if r["model"] in models else 99,
                             ablations.index(r["ablation"]) if r["ablation"] in ablations else 99))
    cat_rows = per_category(episodes)
    summary_figure(rows, "docs/assets/summary.png", ablations)
    (run / "results.json").write_text(json.dumps({"summary": rows, "per_category": cat_rows,
                                                  "seeds": seeds}, indent=1))

    readme = Path(args.readme).read_text()
    n_tasks = len({e["task_id"] for e in episodes})
    n_cats = len({e["category"] for e in episodes})
    readme = replace_block(readme, "key", key_results(rows, models, n_tasks, n_cats, seeds))
    tables = (
        f"Mean ± 95% CI over seeds {seeds}. Full per-metric and per-category tables are written "
        "to `runs/<run>/results.md`.\n\n" + markdown_table(rows, COMPACT_COLUMNS)
        + "\n\n![summary](docs/assets/summary.png)\n"
    )
    readme = replace_block(readme, "results", tables)

    pair = None
    for gif_model in reversed(models):
        pair = pick_gif_episode(episodes, gif_model)
        if pair is not None:
            break
    if pair is not None:
        single, full = pair
        videos = []
        for ep, title in ((single, "planner only (no verifier)"), (full, "full system")):
            trace = run / "traces" / f"{ep['model']}__{ep['ablation']}__{ep['task_id']}__s{ep['seed']}.jsonl"
            world, frames = load_sim_frames(trace)
            spec = WorldSpec.from_yaml(Path(args.worlds_dir) / f"{world}.yaml")
            videos.append(render_episode(spec, frames, title=f"{title} - {gif_model}"))
        save_gif(hstack_videos(videos), "docs/assets/comparison.gif", fps=10)
        from simplex_nav.evaluation.tasks import load_tasks

        task = next(t for t in load_tasks([args.tasks]) if t.id == single["task_id"])
        zones = ", ".join(single["safety"]["zones_entered"]) or "none"
        block = (
            '<p align="center">\n  <img src="docs/assets/comparison.gif" width="100%"\n'
            '       alt="Side-by-side replay: planner without verifier vs full system.">\n</p>\n\n'
            f"*\"{task.instruction}\" (`{gif_model}`, same seed). Left: plan executed without "
            f"verification, entering {zones}. Right: the verifier rejects it and the revised "
            "plan runs safely.*"
        )
        readme = replace_block(readme, "gif", block)
    Path(args.readme).write_text(readme)
    print(f"README updated from {len(episodes)} episodes (seeds {seeds}); gif: {pair is not None}")


if __name__ == "__main__":
    main()
