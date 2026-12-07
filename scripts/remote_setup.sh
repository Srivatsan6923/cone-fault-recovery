#!/usr/bin/env bash
# Set up a Linux GPU machine for the main sweep: same llama.cpp tag, same
# pinned weights, one server with N slots, one sweep shard per slot.
#   bash scripts/remote_setup.sh [N]    (from the repository root; needs git, cmake, CUDA, python>=3.12)
set -eu
N=${1:-4}
cd "$(dirname "$0")/.."
RT=$HOME/cone-runtime; mkdir -p $RT/models
# the code needs Python 3.12 and the openai client; GPU images often ship 3.10/3.11
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
UV=$(command -v uv || echo $HOME/.local/bin/uv)
[ -d .venv ] || $UV venv -q -p 3.12 .venv
$UV pip install -q -p .venv/bin/python openai==2.44.0
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH
REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
for i in 1 2; do
  f=qwen2.5-7b-instruct-q4_k_m-0000$i-of-00002.gguf
  [ -f $RT/models/$f ] || curl -L -o $RT/models/$f \
    https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/$REV/$f
done
(cd $RT/models && sha256sum -c - <<EOF
dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
EOF
)
if [ ! -x $RT/llama.cpp/build/bin/llama-server ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp $RT/llama.cpp
  # a shallow clone reports build number 1; pin the web UI assets to the tag
  HF_UI_VERSION=b11669 cmake -S $RT/llama.cpp -B $RT/llama.cpp/build -DGGML_CUDA=ON
  cmake --build $RT/llama.cpp/build -j 32 --target llama-server
fi

# each slot gets the 8192-token context of the single-GPU runs
nohup $RT/llama.cpp/build/bin/llama-server -m $RT/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  -ngl 99 -c $((8192 * N)) --parallel $N --host 127.0.0.1 --port 8080 > $RT/server.log 2>&1 &
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 5; done

python3 - "$N" <<'EOF'
import json, subprocess, sys
c = json.load(open("configs/laptop-qwen7b.json"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
c.update(name="rented-qwen7b", runtime="llama.cpp b11669, built from source with CUDA",
         server=f"llama-server -m <shard 1> -ngl 99 -c {8192 * int(sys.argv[1])} --parallel {sys.argv[1]}",
         hardware=gpu)
json.dump(c, open("configs/rented-qwen7b.json", "w"), indent=2)
EOF

mkdir -p runs
for k in $(seq 0 $((N - 1))); do
  # start each shard from the finished local runs so they are skipped
  for d in w2-eval w1-cone w2-verify; do
    [ -d runs/$d ] && [ ! -d runs/$d-shard$k ] && cp -r runs/$d runs/$d-shard$k
  done
  CFG=configs/rented-qwen7b.json SHARD=$k/$N nohup bash scripts/sweep.sh > runs/sweep-shard$k.log 2>&1 &
done
echo "started $N shards; watch: tail -f runs/sweep-shard*.log"
