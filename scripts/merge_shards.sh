#!/usr/bin/env bash
# Fold runs/<name>-shardK back into runs/<name>: run directories, then result rows.
#   bash scripts/merge_shards.sh [name ...]     (from the repository root)
# Rows already in runs/<name>/results.jsonl (e.g. replayed baselines) are kept; the file
# ends with one row per run (the last one written), with dir pointing into runs/<name>.
set -eu
cd "$(dirname "$0")/.."
for name in ${@:-w2-eval w1-cone w2-verify}; do
  shards=(runs/$name-shard*/)
  [ -d "${shards[0]}" ] || continue
  mkdir -p runs/$name
  for s in "${shards[@]}"; do
    (cd "$s" && find . -mindepth 1 -maxdepth 1 ! -name results.jsonl -exec cp -rn {} "../$name/" \;)
  done
  python - "$name" "${shards[@]}" <<'EOF'
import json, re, sys
from pathlib import Path
name, shards = sys.argv[1], sys.argv[2:]
out = Path("runs") / name / "results.jsonl"
rows = {}
for f in [out] + [Path(s) / "results.jsonl" for s in shards]:
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["dir"] = re.sub(rf"runs[\\/]{name}-shard\d+", f"runs/{name}", r["dir"])
            rows[(r["task"], r["fault"], r["seed"], r.get("method"))] = r
out.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8", newline="\n")
print(name, len(rows), "runs")
EOF
done
