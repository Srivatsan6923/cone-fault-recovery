#!/usr/bin/env bash
# Serve a model in bf16 with vLLM at a pinned revision, as in the commit-gate runs.
#
#   bash scripts/serve_vllm.sh qwen7b  [GPU_FRACTION]    # port 8000
#   bash scripts/serve_vllm.sh llama8b [GPU_FRACTION]    # port 8001
#   bash scripts/serve_vllm.sh qwen32b [GPU_FRACTION]    # port 8002
#
# Needs vLLM 0.34 (pip install vllm). Llama is a gated model: accept its licence on
# Hugging Face and export HF_TOKEN first.
set -euo pipefail
MODEL=$1 FRAC=${2:-0.9}
case $MODEL in
  qwen7b)  PORT=8000 REPO=Qwen/Qwen2.5-7B-Instruct          REV=a09a35458c702b33eeacc393d103063234e8bc28 ;;
  llama8b) PORT=8001 REPO=meta-llama/Llama-3.1-8B-Instruct  REV=0e9e39f249a16976918f6564b8830bc894c89659 ;;
  qwen32b) PORT=8002 REPO=Qwen/Qwen2.5-32B-Instruct         REV=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd ;;
  *) echo "unknown model: $MODEL (qwen7b, llama8b or qwen32b)" >&2; exit 1 ;;
esac

# --generation-config vllm ignores each model's own sampling defaults, so every model
# samples with the same parameters (temperature 0.7, top_p 1, no repetition penalty).
exec vllm serve "$REPO" --revision "$REV" --served-model-name "$MODEL" --dtype bfloat16 \
  --seed 0 --gpu-memory-utilization "$FRAC" --max-model-len 4096 --generation-config vllm \
  --host 127.0.0.1 --port "$PORT"
