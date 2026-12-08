#!/usr/bin/env bash
# Run the benchmark one seed at a time and refresh README results after each seed,
# so an interrupted run still leaves complete, balanced replicates. Safe to re-run (resumes).
#
#   scripts/run_benchmark.sh [config] [seeds...]
#   caffeinate -dims scripts/run_benchmark.sh configs/eval.yaml 0 1 2 3 4
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/eval.yaml}"
shift || true
SEEDS="${*:-0 1 2 3 4}"
PY=.venv/bin/python

read -r RUN_NAME MODELS < <($PY - "$CONFIG" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
models = yaml.safe_load(open(cfg.get("agents_config", "configs/agents.yaml")))["models"]
pairs = [f"{m}={models[m].get('model', '') if models[m]['provider'] == 'ollama' else ''}"
         for m in cfg["models"]]
print(cfg["run_name"], " ".join(pairs))
EOF
)

for seed in $SEEDS; do
  echo "=== seed $seed ($(date)) ==="
  for pair in $MODELS; do
    name="${pair%%=*}"
    tag="${pair#*=}"
    # Returns immediately if present; otherwise waits for the download.
    [ -n "$tag" ] && ollama pull "$tag" >/dev/null
    $PY scripts/evaluate.py --config "$CONFIG" --models "$name" --seeds "$seed" --resume
  done
  $PY scripts/update_readme.py --run "runs/$RUN_NAME" --config "$CONFIG" || echo "README update skipped"
done
echo "=== done ($(date)) ==="
