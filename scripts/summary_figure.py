"""Regenerate the summary figure from a results.json file.

    python scripts/summary_figure.py runs/main/results.json --out docs/assets/summary.png
"""

from __future__ import annotations

import argparse
import json

from simplex_nav.evaluation.report import summary_figure


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results")
    p.add_argument("--out", default="docs/assets/summary.png")
    p.add_argument("--ablations", nargs="*", default=None, help="x-axis order")
    args = p.parse_args()
    with open(args.results) as f:
        rows = json.load(f)["summary"]
    for r in rows:
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 2:
                r[k] = tuple(v)
    print(summary_figure(rows, args.out, args.ablations))


if __name__ == "__main__":
    main()
