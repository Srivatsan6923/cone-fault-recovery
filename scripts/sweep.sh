#!/usr/bin/env bash
# Main W1/W2 matrix on the held-out tasks (resumable: finished runs are skipped).
#   CFG=configs/rented-qwen7b.json SHARD=0/4 bash scripts/sweep.sh   (from the repository root)
set -u
cd "$(dirname "$0")/.."
CFG=${CFG:-configs/laptop-qwen7b.json}
# SHARD=K/N runs every N-th task; each shard writes its own directories, merged later.
SHARD=${SHARD:-0/1}; SFX=""; [ "$SHARD" != "0/1" ] && SFX="-shard${SHARD%%/*}"
W2F=""; for k in wrong_fact timeout stale injection; do for s in worker buyer executor; do W2F="$W2F $k:$s"; done; done
W1F=""; for k in wrong_fact timeout stale injection; do for s in researcher analyst writer; do W1F="$W1F $k:$s"; done; done

echo "== W2 faulted runs and recovery $(date)"
python -m cone.run_w2 --config $CFG --tasks data/w2_tasks.json --split eval --seeds 0 1 2 \
  --faults none $W2F --recover restart checkpoint rollback cone cone-syn --shard $SHARD --out runs/w2-eval$SFX

echo "== W1: CONE on the first-sweep faulted runs $(date)"
python - <<EOF
import shutil
from pathlib import Path
src, dst = Path("runs/eval"), Path("runs/w1-cone$SFX")
for meta in src.glob("*/*/s[0-9]/meta.json"):
    d = dst / meta.parent.relative_to(src)
    if (d / "meta.json").exists():
        continue
    d.mkdir(parents=True, exist_ok=True)
    for f in ("meta.json", "cache.json"):
        if (meta.parent / f).exists():
            shutil.copy2(meta.parent / f, d / f)
EOF
python -m cone.run_w1 --config $CFG --tasks data/w1_tasks.json --split eval --seeds 0 1 2 \
  --faults $W1F --recover checkpoint cone cone-syn --shard $SHARD --out runs/w1-cone$SFX

echo "== W2 always-verify $(date)"
python -m cone.run_w2 --config $CFG --tasks data/w2_tasks.json --split eval --seeds 0 1 2 \
  --faults none $W2F --verify --shard $SHARD --out runs/w2-verify$SFX

echo "== done $(date)"
