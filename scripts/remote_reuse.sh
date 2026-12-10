#!/usr/bin/env bash
# Reuse check on the GPU machine: serve the pinned Qwen2.5-7B Q4_K_M (the model of the W2
# runs) on its own port with the llama.cpp build of remote_llama_w2.sh, then re-execute
# the reused results listed in results/reuse_jobs.json (two passes: the second retries).
#   bash scripts/remote_reuse.sh      (from the repository root, after remote_llama_w2.sh has built llama.cpp)
set -eu
cd "$(dirname "$0")/.."
RT=/workspace/cone-runtime; M=$RT/models; mkdir -p $M results
REV=bb5d59e06d9551d752d08b292a50eb208b07ab1f
for i in 1 2; do
  f=qwen2.5-7b-instruct-q4_k_m-0000$i-of-00002.gguf
  [ -f $M/$f ] || curl -sfL -o $M/$f https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/$REV/$f
done
(cd $M && sha256sum -c - <<EOF
dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
EOF
)
until [ -x $RT/llama.cpp/build/bin/llama-server ]; do sleep 20; done
N=16
if ! curl -sf http://127.0.0.1:18080/health > /dev/null; then
  nohup $RT/llama.cpp/build/bin/llama-server -m $M/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
    -ngl 99 -c $((8192 * N)) --parallel $N --host 127.0.0.1 --port 18080 > $RT/server-qwen.log 2>&1 &
  until curl -sf http://127.0.0.1:18080/health > /dev/null; do sleep 5; done
fi
python3 - "$N" <<'EOF'
import json, subprocess, sys
n = int(sys.argv[1])
c = json.load(open("configs/rented-qwen7b.json"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
c.update(name="rented-qwen7b-a100", base_url="http://127.0.0.1:18080/v1", hardware=gpu,
         server=f"llama-server -m <shard 1> -ngl 99 -c {8192 * n} --parallel {n} --port 18080")
json.dump(c, open("configs/rented-qwen7b-a100.json", "w"), indent=2)
EOF
export PATH=$PWD/.venv/bin:$PATH
for pass in 1 2; do
  python -m cone.check_reuse run --config configs/rented-qwen7b-a100.json \
    --jobs results/reuse_jobs.json --out results/reuse_outputs.jsonl --workers $N
done
echo done > results/reuse.done
