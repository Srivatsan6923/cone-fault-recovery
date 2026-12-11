#!/usr/bin/env bash
# Main recovery experiment on the held-out tasks: W2 (procurement) with every fault and
# recovery method, CONE on the W1 faulted runs, and always-verify on W2.
# Finished runs are skipped, so the script can be stopped and restarted.
#
#   bash scripts/run_recovery.sh                        # one process
#   SHARD=0/4 bash scripts/run_recovery.sh              # every 4th task; then merge_shards.sh
#   CFG=configs/llama3.1-8b-q4km.json TAG=-llama8b bash scripts/run_recovery.sh
#
# The W1 part starts from the faulted runs in runs/eval (tar -xzf traces/w1_eval.tar.gz -C runs).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
CFG=${CFG:-configs/qwen2.5-7b-q4km.json}
TAG=${TAG:-}
SHARD=${SHARD:-0/1}
SFX=""; [ "$SHARD" != 0/1 ] && SFX="-shard${SHARD%%/*}"
EVAL=w2-eval; [ -n "$TAG" ] && EVAL=w2$TAG       # the Llama runs are runs/w2-llama8b
EVAL=$EVAL$SFX VERIFY=w2-verify$TAG$SFX W1=w1-cone$SFX
W2=(--config "$CFG" --tasks data/w2_tasks.json --split eval --seeds 0 1 2 --shard "$SHARD")

for pass in 1 2; do
  python -m cone.run_w2 "${W2[@]}" --faults none $W2_FAULTS \
    --recover restart checkpoint rollback cone cone-syn --out "runs/$EVAL"
  python -m cone.run_w2 "${W2[@]}" --faults none $W2_FAULTS --verify --out "runs/$VERIFY"
  if [ -d runs/eval ] && [ -z "$TAG" ]; then
    python - "runs/$W1" <<'PY'
import shutil, sys
from pathlib import Path
src, dst = Path("runs/eval"), Path(sys.argv[1])
for meta in src.glob("*/*/s[0-9]/meta.json"):
    d = dst / meta.parent.relative_to(src)
    if not (d / "meta.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        for f in ("meta.json", "cache.json"):
            if (meta.parent / f).exists():
                shutil.copy2(meta.parent / f, d / f)
PY
    python -m cone.run_w1 --config "$CFG" --tasks data/w1_tasks.json --split eval --seeds 0 1 2 \
      --shard "$SHARD" --faults $W1_FAULTS --recover checkpoint cone cone-syn --out "runs/$W1"
  fi
  if [ $pass = 1 ]; then drop_failed "$EVAL" "$VERIFY" "$W1"; fi
done

# The two effect-handling baselines send the same prompts as rollback and checkpoint,
# so they are replayed from the logged outputs instead of run against the model.
# With shards, run this after merge_shards.sh.
if [ "$SHARD" = 0/1 ]; then
  python -m cone.replay_baselines --tasks data/w2_tasks.json --split eval --seeds 0 1 2 --out "runs/$EVAL"
fi
echo done
