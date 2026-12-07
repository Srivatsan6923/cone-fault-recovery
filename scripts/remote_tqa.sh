#!/usr/bin/env bash
# TriviaQA agreement pilot on a Linux GPU machine: Qwen2.5-32B-Instruct q4_k_m (pinned),
# llama.cpp b11669, N slots; answers every (question, document, version, sample) of
# data/tqa.json into runs/tqa-qwen32b. Needs data/tqa.json copied over first.
#   bash scripts/remote_tqa.sh [N]      (from the repository root; needs git, cmake, CUDA)
set -eu
N=${1:-8}
cd "$(dirname "$0")/.."
RT=$HOME/cone-runtime; mkdir -p $RT/models
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
UV=$(command -v uv || echo $HOME/.local/bin/uv)
[ -d .venv ] || $UV venv -q -p 3.12 .venv
$UV pip install -q -p .venv/bin/python openai==2.44.0
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH

REV=a15e3cc10f8bbb2c0af6f8f1f34a32e3b060c09d
SUMS="403434e5c845452c013661d586b97d5a53cf207462d180a07c301eafa9390d05
7371e5c5d717a8c20f526dbfce5d3f201dc3f02140d1c836314cd0756e02e8d7
f023ccc294c3bd3b2eac5b2dd40dea3aa4ca1d06c7460ead67c36386cd62e8fc
05fe76d941454390cd7aa0de3b342f83a1d1226a959479af85bbfae7cd93e771
8c2e8ecc686129c37821bd9f3b3e251e6ae80deadd3d3348f7e3e84492a63c24"
i=0
for sum in $SUMS; do
  i=$((i + 1)); f=qwen2.5-32b-instruct-q4_k_m-0000$i-of-00005.gguf
  [ -f $RT/models/$f ] || curl -L -o $RT/models/$f \
    https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/resolve/$REV/$f
  echo "$sum  $RT/models/$f" | sha256sum -c -
done

if [ ! -x $RT/llama.cpp/build/bin/llama-server ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp $RT/llama.cpp
  HF_UI_VERSION=b11669 cmake -S $RT/llama.cpp -B $RT/llama.cpp/build -DGGML_CUDA=ON
  cmake --build $RT/llama.cpp/build -j 32 --target llama-server
fi
nohup $RT/llama.cpp/build/bin/llama-server -m $RT/models/qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf \
  -ngl 99 -c $((4096 * N)) --parallel $N --host 127.0.0.1 --port 8080 > $RT/server-32b.log 2>&1 &
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 5; done

python3 - "$N" "$REV" <<'EOF'
import json, subprocess, sys
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
json.dump({"name": "rented-qwen32b", "base_url": "http://127.0.0.1:8080/v1",
           "model": "qwen2.5-32b-instruct-q4_k_m",
           "runtime": "llama.cpp b11669, built from source with CUDA",
           "weights": f"Qwen/Qwen2.5-32B-Instruct-GGUF@{sys.argv[2]} qwen2.5-32b-instruct-q4_k_m-0000{{1..5}}-of-00005.gguf",
           "server": f"llama-server -m <shard 1> -ngl 99 -c {4096 * int(sys.argv[1])} --parallel {sys.argv[1]}",
           "hardware": gpu, "params": {"temperature": 0.7, "max_tokens": 512}},
          open("configs/rented-qwen32b.json", "w"), indent=2)
EOF
mkdir -p runs/tqa-qwen32b
nohup python -m cone.qa.tqa answer --tasks data/tqa.json --config configs/rented-qwen32b.json \
  --out runs/tqa-qwen32b --samples 5 --workers $N > runs/tqa-qwen32b/answer.log 2>&1 &
echo "started; progress: wc -l runs/tqa-qwen32b/answers.jsonl (target 20000)"
