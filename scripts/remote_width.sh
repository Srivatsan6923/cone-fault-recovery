#!/usr/bin/env bash
# Recovery cost against workflow width: the W2 workflow with 3, 6, 12 and 24 workers,
# faults at a worker only, on the pinned Qwen2.5-7B Q4_K_M and llama.cpp b11669 of the
# main W2 runs. Each width gets its own task file (same seed); width 3 is the original.
#   bash scripts/remote_width.sh        (from the repository root, on the GPU machine)
set -eu
cd "$(dirname "$0")/.."
WIDTHS="3 6 12 24"; S=8; N=32   # shards per width, server slots
RT=/workspace/cone-runtime; M=$RT/models; mkdir -p $M runs
UV=$(command -v uv || echo $HOME/.local/bin/uv)
[ -d .venv ] || $UV venv -q -p 3.12 .venv
$UV pip install -q -p .venv/bin/python openai==2.44.0 httpx
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH

REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
for i in 1 2; do
  f=qwen2.5-7b-instruct-q4_k_m-0000$i-of-00002.gguf
  [ -f $M/$f ] || curl -fL -o $M/$f https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/$REV/$f
done
(cd $M && sha256sum -c - <<EOF
dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
EOF
)

if [ ! -x $RT/llama.cpp/build/bin/llama-server ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp $RT/llama.cpp
  HF_UI_VERSION=b11669 cmake -S $RT/llama.cpp -B $RT/llama.cpp/build -DGGML_CUDA=ON > $RT/cmake.log
  cmake --build $RT/llama.cpp/build -j 64 --target llama-server > $RT/build.log
fi
if ! curl -sf http://127.0.0.1:8080/health > /dev/null; then
  nohup $RT/llama.cpp/build/bin/llama-server -m $M/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
    -ngl 99 -c $((8192 * N)) --parallel $N --host 127.0.0.1 --port 8080 > $RT/server.log 2>&1 &
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 5; done
fi

python3 - "$N" <<'EOF'
import json, subprocess, sys
n = int(sys.argv[1])
c = json.load(open("configs/rented-qwen7b.json"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
c.update(name="rented-qwen7b-width", hardware=gpu,
         server=f"llama-server -m <shard 1> -ngl 99 -c {8192 * n} --parallel {n}")
json.dump(c, open("configs/rented-qwen7b-width.json", "w"), indent=2)
EOF
CFG=configs/rented-qwen7b-width.json

for w in $WIDTHS; do
  [ -f data/w2_tasks_w$w.json ] || python -m cone.workflows.w2 data/w2_tasks_w$w.json --width $w
done
cmp <(python -m cone.workflows.w2 /dev/stdout --width 3) data/w2_tasks.json

drop_errors() {
  python3 - <<'EOF'
import json, shutil
from pathlib import Path
gone = 0
for m in Path("runs").glob("width-w*-shard*/**/meta.json"):
    if json.loads(m.read_text(encoding="utf-8")).get("status") == "error":
        shutil.rmtree(m.parent); gone += 1
print("removed", gone, "failed runs")
EOF
}
for pass in 1 2; do
  for w in $WIDTHS; do
    for k in $(seq 0 $((S - 1))); do
      python -m cone.run_w2 --config $CFG --tasks data/w2_tasks_w$w.json --split eval \
        --seeds 0 1 2 --faults none wrong_fact:worker timeout:worker stale:worker injection:worker \
        --recover restart checkpoint-saga cone-syn cone --shard $k/$S \
        --out runs/width-w$w-shard$k > runs/width-w$w-shard$k.log 2>&1 &
    done
  done
  wait
  [ $pass = 1 ] && drop_errors
done
echo done > runs/width.done
