#!/usr/bin/env bash
# Recovery cost against workflow width: W2 with 3, 6, 12 and 24 workers, faults at a worker.
# Width 3 is the task file of the main experiment.
#
#   bash scripts/run_width.sh            (server from: bash scripts/serve_llamacpp.sh qwen7b 32)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
CFG=${CFG:-configs/qwen2.5-7b-q4km.json}
SHARDS=${SHARDS:-8}

for w in 3 6 12 24; do
  [ -f data/w2_tasks_w$w.json ] || python -m cone.workflows.w2 data/w2_tasks_w$w.json --width $w
done

for pass in 1 2; do
  for w in 3 6 12 24; do
    for k in $(seq 0 $((SHARDS - 1))); do
      python -m cone.run_w2 --config "$CFG" --tasks data/w2_tasks_w$w.json --split eval --seeds 0 1 2 \
        --faults none wrong_fact:worker timeout:worker stale:worker injection:worker \
        --recover restart checkpoint-saga cone-syn cone --shard $k/$SHARDS \
        --out runs/width-w$w-shard$k > runs/width-w$w-shard$k.log 2>&1 &
    done
  done
  wait
  if [ $pass = 1 ]; then drop_failed "width-w*-shard*"; fi
done
bash scripts/merge_shards.sh width-w3 width-w6 width-w12 width-w24
