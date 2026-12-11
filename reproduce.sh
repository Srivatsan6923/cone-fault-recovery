#!/usr/bin/env bash
# Rebuild every table, number and figure from the saved traces. No model or GPU is needed.
# Tables and numbers go to results/generated, figures to results/figures.
#
#   ./reproduce.sh            all steps
#   ./reproduce.sh test       unit tests only
#   ./reproduce.sh tables     first-sweep, W1/W2 recovery, second-model, reuse, TAMAS and width tables
#   ./reproduce.sh gate       commit-gate detection table (about 1 h on 4 cores)
#   ./reproduce.sh figures    figures
set -euo pipefail
cd "$(dirname "$0")"
GEN=results/generated
FIG=results/figures
STEP=${1:-all}

unpack() {
  for f in w1_eval w1_verify tamas tamas_judge tamas_judge2 phase2_results tqa2_answers tamas_recovery llama_w2 width; do
    [ -f "traces/$f.tar.gz" ] || continue
    first=$(tar -tzf "traces/$f.tar.gz" | head -1 || true)   # skip archives already unpacked
    [ -e "runs/$first" ] || tar -xzf "traces/$f.tar.gz" -C runs
  done
  # inputs of the reuse check (jobs and re-executed outputs) go to results/
  [ -e results/reuse_jobs.json ] || tar -xzf traces/reuse.tar.gz -C results
}

run() { case "$1" in
  test)    python -m pytest -q tests ;;
  tables)  # first sweep in its own directory: its w1_recovery.tex differs from the one below
           python -m cone.report_tables --out "$GEN/first_sweep"
           cp "$GEN/first_sweep/numbers.tex" "$GEN/numbers_p1.tex"
           python -m cone.report_phase2 --out "$GEN" --results results > /dev/null
           # second model (Llama-3.1-8B) on W2, side by side with Qwen
           python -m cone.report_phase2 --w2 runs/w2-llama8b --w2-verify runs/w2-verify-llama8b \
             --out "$GEN/llama" --results results/llama > /dev/null
           python -m cone.report_models --a results/phase2_recovery.json \
             --b results/llama/phase2_recovery.json --out "$GEN" > /dev/null
           # re-executed reused results, and TAMAS Byzantine scenarios under recovery
           python -m cone.check_reuse report --jobs results/reuse_jobs.json \
             --outputs results/reuse_outputs.jsonl --out results/reuse_check.json \
             --tex "$GEN/numbers_reuse.tex" > /dev/null
           python -m cone.report_tamas_recovery --out "$GEN" --results results > /dev/null
           python -m cone.report_width --runs runs/width --gen "$GEN" --results results --fig "$FIG" ;;
  gate)    python -m cone.qa.report_gate --seeds 100 --out "$GEN" --results results ;;
  figures) python -m cone.figures --gen "$GEN" --results results --out "$FIG" ;;
esac; }

mkdir -p runs results "$GEN" "$FIG"
if [ "$STEP" = all ]; then
  unpack
  for s in test tables gate figures; do echo "== $s"; run "$s"; done
else
  [ "$STEP" = test ] || unpack
  run "$STEP"
fi
