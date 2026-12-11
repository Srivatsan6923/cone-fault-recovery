#!/usr/bin/env bash
# Re-execute the results CONE reused in the main W2 runs, to check that they stay valid.
#
#   bash scripts/run_reuse.sh            (server from: bash scripts/serve_llamacpp.sh qwen7b 16)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${CFG:-configs/qwen2.5-7b-q4km.json}
mkdir -p results
[ -f results/reuse_jobs.json ] || python -m cone.check_reuse jobs --runs runs/w2-eval --out results/reuse_jobs.json
for pass in 1 2; do   # the second pass retries failed calls
  python -m cone.check_reuse run --config "$CFG" --jobs results/reuse_jobs.json \
    --out results/reuse_outputs.jsonl --workers 16
done
python -m cone.check_reuse report --jobs results/reuse_jobs.json \
  --outputs results/reuse_outputs.jsonl --out results/reuse_check.json
