# Shared helpers, sourced by the run scripts.

W2_FAULTS=""; for k in wrong_fact timeout stale injection; do for s in worker buyer executor; do W2_FAULTS="$W2_FAULTS $k:$s"; done; done
W1_FAULTS=""; for k in wrong_fact timeout stale injection; do for s in researcher analyst writer; do W1_FAULTS="$W1_FAULTS $k:$s"; done; done

# Remove runs whose model call failed, so that the next pass retries them.
# Arguments are glob patterns of run directories under runs/.
drop_failed() {
  python - "$@" <<'PY'
import json, shutil, sys
from pathlib import Path
gone = 0
for pattern in sys.argv[1:]:
    for meta in Path("runs").glob(f"{pattern}/**/meta.json"):
        if json.loads(meta.read_text(encoding="utf-8")).get("status") == "error":
            shutil.rmtree(meta.parent)
            gone += 1
print(f"removed {gone} failed runs")
PY
}
