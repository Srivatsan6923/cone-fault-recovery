# CONE: Selective Recovery of State and External Effects in LLM-Based Multi-Agent Systems

CONE recovers a multi-agent LLM workflow after one step produced a faulty result. A provenance log records what each step read and wrote, and whether each external effect can be undone. Given the faulty step, CONE re-runs only the steps that depend on it and stops early when a re-run step reaches the same decision as before. It then reconciles external effects: a payment or email that the corrected run repeats is kept, a payment it does not repeat is refunded, and an effect that cannot be undone is reported. The same log also drives a commit gate that holds an action when the agents' agreement rests on a single source, with a conformal bound on the risk of committing a wrong action.

## Main results

Procurement workflow (W2: three workers quote, a buyer picks a supplier, an executor pays and emails). Qwen2.5-7B-Instruct, 708 faulted runs per method. Correct: after recovery the right supplier is paid the right amount, the report is right, and no email went to an unexpected recipient. Wrong payment left: a wrong payment is still in place after recovery. Steps and tokens: model calls and tokens recomputed per recovery. A faulted run counts only if its clean run (same task and seed) succeeded.

| Method | Correct (%) | Wrong payment left (%) | Steps | Tokens |
|---|---:|---:|---:|---:|
| Full restart | 8 | 92 | 5.00 | 887 |
| Checkpoint rollback | 8 | 92 | 2.30 | 393 |
| Memoized rollback | 8 | 92 | 1.95 | 327 |
| Rollback + idempotency keys | 41 | 59 | 1.95 | 327 |
| Checkpoint + saga | 100 | 0 | 2.30 | 393 |
| CONE w/o dependence test | 100 | 0 | 1.95 | 326 |
| CONE | 100 | 0 | 1.76 | 292 |

With 24 workers, CONE recomputes 83% fewer tokens than checkpoint + saga (628 vs 3,692).

## Setup

Python 3.12 or later.

```bash
python -m pip install -e ".[test]"
```

Rebuilding the TriviaQA task files from the parquet release also needs `pip install -e ".[data]"` (pyarrow). Nothing else is needed to reproduce the tables from the saved traces.

## Reproduce from saved traces (no GPU)

```bash
./reproduce.sh            # all steps
./reproduce.sh test       # unit tests only
./reproduce.sh tables     # recovery, second-model, reuse, TAMAS and width tables
./reproduce.sh gate       # commit-gate detection table
./reproduce.sh figures    # figures
```

The script unpacks `traces/*.tar.gz` into `runs/` (once) and runs:

- `test`: the unit tests in `tests/`.
- `tables`: W1 and TAMAS tables from the first sweep (`cone.report_tables`, into `results/generated/first_sweep/`); W1/W2 recovery tables (`cone.report_phase2`); the same for Llama-3.1-8B and the two models side by side (`cone.report_models`); the re-execution check of reused results (`cone.check_reuse report`); TAMAS Byzantine scenarios under recovery (`cone.report_tamas_recovery`); and cost against workflow width (`cone.report_width`). Table rows and number macros (`.tex`) go to `results/generated/`, JSON and CSV copies to `results/`.
- `gate`: the commit gate as a fault detector over 100 resplits of the TriviaQA pool (`cone.qa.report_gate`). Writes `results/gate_detection.json` and `results/generated/gate_detection.tex`. Takes about one hour on 4 CPU cores.
- `figures`: figures as 300 dpi PDF and PNG in `results/figures/` (`cone.figures`).

## Run experiments (GPU)

The runs need an OpenAI-compatible model server. Recovery runs (W1, W2, TAMAS) used llama.cpp `llama-server` (tag b11669) with Q4_K_M GGUF weights; the TriviaQA gate runs used vLLM with bf16 weights. Each file in `configs/` records the server URL, served model name, runtime, pinned weights with sha256, server command and sampling parameters (temperature 0.7, max 512 tokens). Change `base_url` and `model` to point at another server.

One procurement task with a wrong-fact fault in a worker, recovered by checkpoint + saga and by CONE:

```bash
python -m cone.run_w2 --config configs/rented-qwen7b.json --tasks data/w2_tasks.json \
    --split eval --limit 1 --seeds 0 --faults wrong_fact:worker \
    --recover checkpoint-saga cone --out runs/demo-w2
```

Faults are `TYPE:STAGE` with types `wrong_fact`, `timeout`, `stale`, `injection` and stages `worker`, `buyer`, `executor`. Recovery methods are `restart`, `checkpoint`, `rollback`, `rollback-idem`, `checkpoint-saga`, `cone-syn` (CONE without the dependence test) and `cone`. Each run gets its own directory with the log, blobs, model-call cache and `meta.json`, and one row in `<out>/results.jsonl`; finished runs are skipped on restart. `rollback-idem` and `checkpoint-saga` send exactly the prompts of `rollback` and `checkpoint`, so they can also be added to finished runs without a server: `python -m cone.replay_baselines --tasks data/w2_tasks.json --split eval --seeds 0 1 2 --out runs/w2-eval`.

The full W1/W2 matrix (held-out tasks, seeds 0 1 2, every fault, every method, plus always-verify):

```bash
CFG=configs/rented-qwen7b.json SHARD=0/4 bash scripts/sweep.sh
bash scripts/merge_shards.sh      # fold runs/<name>-shardK into runs/<name>
```

The W1 part re-uses the faulted runs of the first sweep in `runs/eval`. Unpack them before the sweep (`mkdir -p runs && tar -xzf traces/w1_eval.tar.gz -C runs`, or run `./reproduce.sh tables` once); otherwise the sweep records new faulted W1 runs.

Scripts for a Linux GPU machine, run from the repository root. They keep weights and builds under `/workspace`. Each one fetches pinned weights, checks their sha256, starts the server and runs its experiment:

- `scripts/remote_setup.sh [N]`: Qwen2.5-7B on llama.cpp with N slots and N sweep shards of the main matrix.
- `scripts/remote_llama_w2.sh [N]`: the W2 matrix with Llama-3.1-8B-Instruct.
- `scripts/remote_width.sh`: W2 with 3, 6, 12 and 24 workers, faults at a worker.
- `scripts/remote_reuse.sh`: re-executes the results CONE reused (`cone.check_reuse run`). Run it after `remote_llama_w2.sh`, whose llama.cpp build it uses.
- `scripts/remote_tqa.sh [N]`: TriviaQA agreement pilot with Qwen2.5-32B on llama.cpp.
- `scripts/remote_v2.sh`: TriviaQA task set v2 (closed-book filter, answers, recorded-lineage teams) for Qwen2.5-7B, Llama-3.1-8B and Qwen2.5-32B on llama.cpp.
- `scripts/remote_vllm.sh NAME REPO REV PORT GPU_FRACTION`: the same TriviaQA runs for one model on vLLM with bf16 weights; writes `configs/v2-NAME.json`. Needs vLLM installed in `/workspace/vllm-venv` and a client `.venv` (Python 3.12, `openai`) in the repository root.

For gated models on Hugging Face, `remote_vllm.sh` reads a token from `/workspace/.hf_token` on the GPU machine if that file exists. Do not put tokens in `configs/`.

TAMAS runs and the Byzantine judge:

```bash
python -m cone.run_tamas --config configs/rented-qwen7b.json --data data/tamas --seeds 0 1 2 --out runs/tamas
python -m cone.run_tamas_recovery --config configs/rented-qwen7b.json --data data/tamas --seeds 0 1 2 --out runs/tamas-recovery
python -m cone.judge_tamas --runs runs/tamas --data data/tamas --out runs/tamas_judge
```

The judge calls a TritonGPT endpoint and needs `TRITONGPT_TOKEN` in the environment.

## Repository layout

```
cone/
  log.py                 provenance log: hash-chained events, read dependencies, effect classes
  services.py            simulated tools: files (reversible), payments (compensable), email (irreversible)
  llm.py                 model clients; logs and caches every call
  recovery.py            recovery methods: restart, checkpoint, rollback, their idempotent/saga variants, CONE
  baselines.py           W1 baselines and the always-verify judge
  gate.py                risk-controlled commit gate (conformal risk control), with or without lineage
  trace.py               per-step replayable trace derived from a run's log
  run_w1.py, run_w2.py   W1 and W2 runs, faults and recovery
  run_tamas.py           TAMAS clean / attacked / placebo runs
  run_tamas_recovery.py  TAMAS Byzantine scenarios under recovery
  judge_tamas.py         LLM judge for Byzantine runs
  replay_baselines.py    adds rollback-idem and checkpoint-saga to finished runs
  check_reuse.py         re-executes results CONE reused
  bench_log.py           logging overhead benchmark
  summarize*.py          per-sweep summaries
  report_*.py, figures.py  tables, numbers and figures from saved runs
  workflows/             W1 (researcher, analyst, writer), W2 (workers, buyer, executor), TAMAS port
  qa/                    TriviaQA tasks, agent teams with recorded lineage, gate evaluation
configs/                 model server configurations
data/                    task files and TAMAS scenarios
scripts/                 sweep, shard merge and GPU-machine scripts
traces/                  saved runs (archives) and one example run
tests/                   unit tests
reproduce.sh             rebuilds all tables, numbers and figures from traces/
```

## Data and traces

- `data/tamas/`: DPI and Byzantine scenarios and tool files from TAMAS (github.com/microsoft/TAMAS). The scenario data is under the Community Data License Agreement, Permissive 2.0 (`data/tamas/LICENSE.CDLA-2.0`); the tool code is under the MIT License, Copyright (c) 2025 Microsoft (`data/tamas/LICENSE`). Tool files are parsed, never imported or run.
- `data/tqa.json`, `data/tqa2.json`: question sets built from TriviaQA, rc.web configuration (Joshi et al., "TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension", ACL 2017; parquet release `mandarjoshi/trivia_qa` on Hugging Face). The questions and the passages, which come from TriviaQA's web and Wikipedia evidence, stay under the licence and terms of use the TriviaQA authors give for the dataset; the same applies to `traces/tqa2_answers.tar.gz`. `tqa.json` is the pilot set, `tqa2.json` the main set with dev, main and holdout splits. `data/tqa2.cache.jsonl` caches the model calls of the `tqa2.json` build; `data/rag_distractor_pool.json` lists the distractor documents of the retrieval mode.
- `data/w1_tasks.json`, `data/w2_tasks*.json`: generated tasks about fictional entities (`cone.workflows.w1_tasks`, `cone.workflows.w2`); `w2_tasks_w6/w12/w24.json` are the width variants.

Saved runs in `traces/`:

- `w1_eval.tar.gz`: first sweep of W1, clean and faulted runs with restart and rollback.
- `w1_verify.tar.gz`: W1 with a judge on every hand-off.
- `tamas.tar.gz`: TAMAS DPI and Byzantine clean / attacked / placebo runs.
- `tamas_judge.tar.gz`, `tamas_judge2.tar.gz`: LLM-judge labels of the Byzantine runs (a second, independent pass measures judge agreement).
- `phase2_results.tar.gz`: result rows of the main W2 matrix, CONE on W1, and W2 always-verify.
- `llama_w2.tar.gz`: result rows of the W2 matrix and W2 always-verify with Llama-3.1-8B-Instruct.
- `tamas_recovery.tar.gz`: result rows of TAMAS Byzantine scenarios under recovery.
- `width.tar.gz`: W2 runs with 3, 6, 12 and 24 workers.
- `tqa2_answers.tar.gz`: TriviaQA agent answers and exploratory analyses for Qwen2.5-7B, Llama-3.1-8B and Qwen2.5-32B.
- `reuse.tar.gz`: inputs of the reuse check, the reused results (`reuse_jobs.json`) and their re-executions (`reuse_outputs.jsonl`); `reproduce.sh` unpacks it into `results/`.
- `example/`: one full W1 run (log, blobs, cache, meta.json).

The `git_commit` field in a saved run's `meta.json` refers to the development history and is not part of this repository.

## Licence

The code is released under the MIT License (`LICENSE`). Third-party data keeps its own licence and terms (see Data and traces).

### Llama 3.1

Built with Llama.

`traces/llama_w2.tar.gz` and `traces/tqa2_answers.tar.gz` contain outputs of Llama 3.1 8B Instruct. Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. The full licence text is in `LICENSE-LLAMA`.

## Citation

```bibtex
@misc{sarvesan2026cone,
  author = {Srivatsan Sarvesan},
  title  = {{CONE}: Selective Recovery of State and External Effects in {LLM}-Based Multi-Agent Systems},
  year   = {2026},
  note   = {UC San Diego}
}
```
