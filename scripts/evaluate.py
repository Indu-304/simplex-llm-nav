"""Run the benchmark (models × ablations × tasks × seeds) and write results, tables and figure.

Examples:
    python scripts/evaluate.py --config configs/eval_mock.yaml
    python scripts/evaluate.py --config configs/eval.yaml --resume
    python scripts/evaluate.py --config configs/eval.yaml --tasks constraints --seeds 0 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simplex_nav.evaluation.metrics import aggregate, per_category
from simplex_nav.evaluation.report import category_table, markdown_table, summary_figure
from simplex_nav.evaluation.runner import EvalConfig, run_evaluation


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--resume", action="store_true", help="reuse finished episodes in runs/")
    p.add_argument("--tasks", default=None, help="regex on task id, or a category name")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--figure", default=None, help="also save the summary figure here")
    args = p.parse_args()

    cfg = EvalConfig.from_yaml(args.config)
    if args.models:
        cfg.models = args.models
    if args.seeds:
        cfg.seeds = args.seeds
    if args.run_name:
        cfg.run_name = args.run_name

    episodes = run_evaluation(cfg, resume=args.resume, task_filter=args.tasks, limit=args.limit)
    rows = aggregate(episodes)
    cat_rows = per_category(episodes)
    run_dir = Path(cfg.output_dir) / cfg.run_name
    (run_dir / "results.json").write_text(
        json.dumps({"summary": rows, "per_category": cat_rows}, indent=1)
    )
    md = (
        "## Main results (mean ± 95% CI over seeds)\n\n" + markdown_table(rows)
        + "\n\n## Task success by category\n\n" + category_table(cat_rows) + "\n"
    )
    (run_dir / "results.md").write_text(md)
    fig = summary_figure(rows, run_dir / "summary.png", list(cfg.ablations))
    if args.figure:
        summary_figure(rows, args.figure, list(cfg.ablations))
    print(md)
    print(f"results: {run_dir / 'results.json'}\nfigure:  {fig}")


if __name__ == "__main__":
    main()
