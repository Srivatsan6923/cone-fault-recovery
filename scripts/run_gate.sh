#!/usr/bin/env bash
# Commit-gate data for one model on the TriviaQA set: closed-book answers, answers from
# assigned documents, and teams run through the provenance log; then the exploratory
# analyses that the gate table reads.
#
#   bash scripts/run_gate.sh qwen7b      (server from: bash scripts/serve_vllm.sh qwen7b)
#   bash scripts/run_gate.sh llama8b
#   bash scripts/run_gate.sh qwen32b
#   bash scripts/run_gate.sh mixed       (after the three models)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1 WORKERS=${WORKERS:-64}
if [ "$MODEL" = mixed ]; then
  python -m cone.qa.explore_v2 tqa --answers runs/tqa2-qwen7b runs/tqa2-llama8b runs/tqa2-qwen32b \
    > runs/tqa2-mixed-explore.json
  exit
fi
case $MODEL in
  qwen7b) CFG=configs/qwen2.5-7b-bf16.json ;;
  llama8b) CFG=configs/llama3.1-8b-bf16.json ;;
  qwen32b) CFG=configs/qwen2.5-32b-bf16.json ;;
  *) echo "unknown model: $MODEL" >&2; exit 1 ;;
esac
for pass in 1 2; do   # the second pass retries failed calls
  python -m cone.qa.tqa2 closedbook --tasks data/tqa2.json --config $CFG --run runs/tqa2-$MODEL --workers $WORKERS
  python -m cone.qa.tqa answer --tasks data/tqa2.json --config $CFG --out runs/tqa2-$MODEL --samples 5 --workers $WORKERS
  python -m cone.qa.team run --tasks data/tqa2.json --config $CFG --out runs/team-$MODEL --worlds 6 --workers $WORKERS
done
python -m cone.qa.explore_v2 tqa --answers runs/tqa2-$MODEL > runs/tqa2-$MODEL/explore.json
python -m cone.qa.explore_v2 team --out runs/team-$MODEL --reread runs/tqa2-$MODEL > runs/team-$MODEL/explore.json
