#!/usr/bin/env bash
# Second model for recovery: the main W2 matrix with Llama-3.1-8B-Instruct (Q4_K_M,
# pinned file and sha256) on llama.cpp b11669, the runtime and quantization of the Qwen
# runs, 8192 tokens of context per slot. One sweep shard per eval task; each pass skips
# finished runs, and failed model calls are removed between passes so they are retried.
#   bash scripts/remote_llama_w2.sh [N]       (from the repository root, on the GPU machine)
set -eu
cd "$(dirname "$0")/.."
N=${1:-20}
RT=/workspace/cone-runtime; mkdir -p $RT/models runs
UV=$(command -v uv || echo $HOME/.local/bin/uv)
[ -d .venv ] || $UV venv -q -p 3.12 .venv
$UV pip install -q -p .venv/bin/python openai==2.44.0 httpx
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH

F=Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
REV=bf5b95e96dac0462e2a09145ec66cae9a3f12067
[ -f $RT/models/$F ] || curl -fL -o $RT/models/$F \
  https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/$REV/$F
echo "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c  $RT/models/$F" | sha256sum -c -

if [ ! -x $RT/llama.cpp/build/bin/llama-server ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp $RT/llama.cpp
  # a shallow clone reports build number 1; pin the web UI assets to the tag
  HF_UI_VERSION=b11669 cmake -S $RT/llama.cpp -B $RT/llama.cpp/build -DGGML_CUDA=ON > $RT/cmake.log
  cmake --build $RT/llama.cpp/build -j 64 --target llama-server > $RT/build.log
fi
if ! curl -sf http://127.0.0.1:18081/health > /dev/null; then
  nohup $RT/llama.cpp/build/bin/llama-server -m $RT/models/$F -ngl 99 -c $((8192 * N)) \
    --parallel $N --host 127.0.0.1 --port 18081 > $RT/server.log 2>&1 &
  until curl -sf http://127.0.0.1:18081/health > /dev/null; do sleep 5; done
fi

python3 - "$N" <<'EOF'
import json, subprocess, sys
n = int(sys.argv[1])
c = json.load(open("configs/rented-llama8b.json"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
c.update(name="rented-llama8b-a100", hardware=gpu,
         server=f"llama-server -m <file> -ngl 99 -c {8192 * n} --parallel {n} --port 18081")
json.dump(c, open("configs/rented-llama8b-a100.json", "w"), indent=2)
EOF
CFG=configs/rented-llama8b-a100.json

W2F=""; for k in wrong_fact timeout stale injection; do for s in worker buyer executor; do W2F="$W2F $k:$s"; done; done
drop_errors() {   # remove runs whose model call failed so the next pass retries them
  python3 - "$@" <<'EOF'
import json, shutil, sys
from pathlib import Path
gone = 0
for root in sys.argv[1:]:
    for m in Path("runs").glob(f"{root}-shard*/**/meta.json"):
        if json.loads(m.read_text(encoding="utf-8")).get("status") == "error":
            shutil.rmtree(m.parent); gone += 1
print("removed", gone, "failed runs")
EOF
}
for pass in 1 2; do
  for k in $(seq 0 $((N - 1))); do
    (python -m cone.run_w2 --config $CFG --tasks data/w2_tasks.json --split eval --seeds 0 1 2 \
       --faults none $W2F --recover restart checkpoint rollback cone cone-syn \
       --shard $k/$N --out runs/w2-llama8b-shard$k
     python -m cone.run_w2 --config $CFG --tasks data/w2_tasks.json --split eval --seeds 0 1 2 \
       --faults none $W2F --verify --shard $k/$N --out runs/w2-verify-llama8b-shard$k
    ) > runs/llama-shard$k.log 2>&1 &
  done
  wait
  [ $pass = 1 ] && drop_errors w2-llama8b w2-verify-llama8b
done
echo done > runs/llama-w2.done
