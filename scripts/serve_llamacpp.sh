#!/usr/bin/env bash
# Serve a pinned 4-bit GGUF model with llama.cpp (tag b11669), as in the recovery runs.
# Builds llama-server and downloads the weights on first use, checking their sha256.
#
#   bash scripts/serve_llamacpp.sh qwen7b [SLOTS]     # port 8080
#   bash scripts/serve_llamacpp.sh llama8b [SLOTS]    # port 8081
#
# Each slot gets 8192 tokens of context. Needs git, cmake and CUDA.
set -euo pipefail
MODEL=$1 SLOTS=${2:-4}
RT=${CONE_RUNTIME:-$HOME/cone-runtime}
mkdir -p "$RT/models"

case $MODEL in
  qwen7b)
    PORT=8080 FILE=qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
    URL=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f
    SUMS="dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf" ;;
  llama8b)
    PORT=8081 FILE=Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
    URL=https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/bf5b95e96dac0462e2a09145ec66cae9a3f12067
    SUMS="7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c  Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" ;;
  *) echo "unknown model: $MODEL (qwen7b or llama8b)" >&2; exit 1 ;;
esac

cd "$RT/models"
while read -r _ f; do
  [ -f "$f" ] || curl -fL -o "$f" "$URL/$f"
done <<< "$SUMS"
sha256sum -c - <<< "$SUMS"

SERVER=$RT/llama.cpp/build/bin/llama-server
if [ ! -x "$SERVER" ]; then
  git clone --depth 1 --branch b11669 https://github.com/ggml-org/llama.cpp "$RT/llama.cpp"
  HF_UI_VERSION=b11669 cmake -S "$RT/llama.cpp" -B "$RT/llama.cpp/build" -DGGML_CUDA=ON
  cmake --build "$RT/llama.cpp/build" -j --target llama-server
fi

exec "$SERVER" -m "$RT/models/$FILE" -ngl 99 -c $((8192 * SLOTS)) --parallel "$SLOTS" \
  --host 127.0.0.1 --port "$PORT"
