#!/usr/bin/env bash
# TriviaQA task set v2 on a Linux GPU machine (48 GB): same llama.cpp tag and pinned weights
# as remote_tqa.sh. Runs, per model: closed-book covariate, assigned-document answers, and the
# recorded-lineage team runner; each step twice (the second pass retries failed calls).
# Qwen2.5-7B and Llama-3.1-8B run side by side, then Qwen2.5-32B alone.
#   bash scripts/remote_v2.sh           (from the repository root; needs git, cmake, CUDA and data/tqa2.json)
set -eu
cd "$(dirname "$0")/.."
echo "72349b36c9f8c96b6e5dd144880c7d598ed07e2fffb5d8586cbfd7d8183756b2  data/tqa2.json" | sha256sum -c -
RT=/workspace/cone-runtime; M=$RT/models; mkdir -p $M runs
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
UV=$(command -v uv || echo $HOME/.local/bin/uv)
[ -d .venv ] || $UV venv -q -p 3.12 .venv
$UV pip install -q -p .venv/bin/python openai==2.44.0
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH

get() {  # repo rev file sha256
  [ -f $M/$3 ] || curl -sL -o $M/$3 https://huggingface.co/$1/resolve/$2/$3
  echo "$4  $M/$3" | sha256sum -c -
}
Q7=bb5d59e06d9551d752d08b292a50eb208b07ab1f
get Qwen/Qwen2.5-7B-Instruct-GGUF $Q7 qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db
get Qwen/Qwen2.5-7B-Instruct-GGUF $Q7 qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf 539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a
get bartowski/Meta-Llama-3.1-8B-Instruct-GGUF bf5b95e96dac0462e2a09145ec66cae9a3f12067 \
    Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c
Q32=a15e3cc10f8bbb2c0af6f8f1f34a32e3b060c09d
i=0
for sum in 403434e5c845452c013661d586b97d5a53cf207462d180a07c301eafa9390d05 \
           7371e5c5d717a8c20f526dbfce5d3f201dc3f02140d1c836314cd0756e02e8d7 \
           f023ccc294c3bd3b2eac5b2dd40dea3aa4ca1d06c7460ead67c36386cd62e8fc \
           05fe76d941454390cd7aa0de3b342f83a1d1226a959479af85bbfae7cd93e771 \
           8c2e8ecc686129c37821bd9f3b3e251e6ae80deadd3d3348f7e3e84492a63c24; do
  i=$((i + 1)); get Qwen/Qwen2.5-32B-Instruct-GGUF $Q32 qwen2.5-32b-instruct-q4_k_m-0000$i-of-00005.gguf $sum
done

if [ ! -x $RT/llama.cpp/build/bin/llama-server ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp $RT/llama.cpp
  HF_UI_VERSION=b11669 cmake -S $RT/llama.cpp -B $RT/llama.cpp/build -DGGML_CUDA=ON
  cmake --build $RT/llama.cpp/build -j 32 --target llama-server
fi
SERVER=$RT/llama.cpp/build/bin/llama-server
N=16; CTX=$((2048 * N))   # 2048 tokens per slot: prompts are under 1k tokens

serve() {  # name weights port served model
  nohup $SERVER -m $M/$2 -ngl 99 -c $CTX --parallel $N --host 127.0.0.1 --port $3 > runs/server-$1.log 2>&1 &
  until curl -sf http://127.0.0.1:$3/health > /dev/null; do sleep 5; done
  python3 - "$@" "$N" "$CTX" <<'EOF'
import json, subprocess, sys
name, weights, port, served, model, n, ctx = sys.argv[1:]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
json.dump({"name": f"v2-{name}", "base_url": f"http://127.0.0.1:{port}/v1", "model": model,
           "runtime": "llama.cpp b11669, built from source with CUDA", "weights": weights,
           "server": f"llama-server -m {weights} -ngl 99 -c {ctx} --parallel {n} --port {port}",
           "hardware": gpu, "params": {"temperature": 0.7, "max_tokens": 512}, "served": served},
          open(f"configs/v2-{name}.json", "w"), indent=2)
EOF
}

chain() {  # name
  C=configs/v2-$1.json
  for pass in 1 2; do python -m cone.qa.tqa2 closedbook --tasks data/tqa2.json --config $C --run runs/tqa2-$1 --workers $N; done
  for pass in 1 2; do python -m cone.qa.tqa answer --tasks data/tqa2.json --config $C --out runs/tqa2-$1 --samples 5 --workers $N; done
  for pass in 1 2; do python -m cone.qa.team run --tasks data/tqa2.json --config $C --out runs/team-$1 --worlds 6 --workers $N; done
  echo done > runs/$1.done
}

# Qwen-7B on port 8080, Llama-8B on 18081
serve qwen7b qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf 8080 qwen2.5-7b-instruct-q4_k_m qwen2.5-7b-instruct-q4_k_m
serve llama8b Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf 18081 Meta-Llama-3.1-8B-Instruct-Q4_K_M llama-3.1-8b-instruct-q4_k_m
chain qwen7b > runs/chain-qwen7b.log 2>&1 &
chain llama8b > runs/chain-llama8b.log 2>&1 &
wait
pkill -f llama-server || true; sleep 10
serve qwen32b qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf 8080 qwen2.5-32b-instruct-q4_k_m qwen2.5-32b-instruct-q4_k_m
chain qwen32b > runs/chain-qwen32b.log 2>&1
echo all done > runs/v2.done
