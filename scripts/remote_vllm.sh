#!/usr/bin/env bash
# TriviaQA task set v2 with vLLM and official full-precision (bf16) weights. One model per call;
# serves it, writes its config, then runs closed-book, assigned-document answers and the
# recorded-lineage team runner, each twice (the second pass retries failed calls).
#   bash scripts/remote_vllm.sh NAME REPO REV PORT GPU_FRACTION     (from the repository root)
# Weights are fetched at the pinned revision; each safetensors file is checked against
# the sha256 Hugging Face reports for it. Gated repos read the token from /workspace/.hf_token.
set -eu
cd "$(dirname "$0")/.."
NAME=$1 REPO=$2 REV=$3 PORT=$4 FRAC=$5
W=64
echo "72349b36c9f8c96b6e5dd144880c7d598ed07e2fffb5d8586cbfd7d8183756b2  data/tqa2.json" | sha256sum -c -
V=/workspace/vllm-venv/bin; D=/workspace/hf/$NAME; mkdir -p $D runs
export PATH=$PWD/.venv/bin:$PATH     # client venv (python 3.12, openai)
AUTH=(); [ -f /workspace/.hf_token ] && AUTH=(-H "Authorization: Bearer $(cat /workspace/.hf_token)")
API=https://huggingface.co/api/models/$REPO/revision/$REV
for f in $(curl -sf "${AUTH[@]}" $API | python3 -c "import json,sys; print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))"); do
  case $f in *.safetensors|*.json|*.txt|*.model|LICENSE*) ;; *) continue ;; esac
  mkdir -p $D/$(dirname $f)
  [ -f $D/$f ] || curl -sfL "${AUTH[@]}" -o $D/$f https://huggingface.co/$REPO/resolve/$REV/$f
  case $f in *.safetensors)
    want=$(curl -sI "${AUTH[@]}" https://huggingface.co/$REPO/resolve/$REV/$f | grep -i '^x-linked-etag' | tr -d '\r"' | cut -d' ' -f2)
    echo "$want  $D/$f" | sha256sum -c - ;;
  esac
done

# --generation-config vllm: ignore each model's own sampling defaults, so every model
# samples with the same parameters (temperature 0.7, top_p 1, no repetition penalty)
nohup $V/vllm serve $D --served-model-name $NAME --dtype bfloat16 --seed 0 \
  --gpu-memory-utilization $FRAC --max-model-len 4096 --generation-config vllm \
  --host 127.0.0.1 --port $PORT > runs/server-$NAME.log 2>&1 &
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do sleep 5; done
$V/python - "$NAME" "$REPO" "$REV" "$PORT" "$FRAC" <<'EOF'
import json, subprocess, sys, vllm, torch
name, repo, rev, port, frac = sys.argv[1:]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
json.dump({"name": f"v2-{name}", "base_url": f"http://127.0.0.1:{port}/v1", "model": name,
           "runtime": f"vLLM {vllm.__version__}, torch {torch.__version__}",
           "weights": f"{repo}@{rev} (bf16 safetensors, sha256 checked)",
           "server": f"vllm serve --dtype bfloat16 --seed 0 --gpu-memory-utilization {frac} "
                     "--max-model-len 4096 --generation-config vllm",
           "hardware": gpu, "params": {"temperature": 0.7, "max_tokens": 512}, "served": name},
          open(f"configs/v2-{name}.json", "w"), indent=2)
EOF
curl -s http://127.0.0.1:$PORT/v1/models | grep -q "\"$NAME\""
C=configs/v2-$NAME.json
for pass in 1 2; do python -m cone.qa.tqa2 closedbook --tasks data/tqa2.json --config $C --run runs/tqa2-$NAME --workers $W; done
for pass in 1 2; do python -m cone.qa.tqa answer --tasks data/tqa2.json --config $C --out runs/tqa2-$NAME --samples 5 --workers $W; done
for pass in 1 2; do python -m cone.qa.team run --tasks data/tqa2.json --config $C --out runs/team-$NAME --worlds 6 --workers $W; done
echo done > runs/$NAME.done
