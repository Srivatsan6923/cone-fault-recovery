# CONE: Selective Recovery of State and External Effects in LLM-Based Multi-Agent Systems

When one agent in an LLM multi-agent system produces a wrong or malicious result, the agents after it build on that result and act on it: by the time the fault is found, the system may already have paid the wrong supplier or emailed the wrong client. CONE recovers such a run. A provenance log records what every step read and wrote and whether its external effects can be undone. Given the faulty step, CONE re-executes only the steps that depend on it, stops early when a re-executed step reaches the same decision, and reconciles external effects: it keeps the payments and messages that recovery repeats, refunds those it does not, and reports those it cannot undo.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of CONE">
</p>

**Overview.** Every message, shared-state access and external effect is recorded in the provenance log, with the events it read and whether its effect can be undone. Given the faulty step, CONE (1) finds its *cone*, every event that used the faulty output directly or indirectly; (2) restores the state written in the cone; (3) re-executes only the steps whose inputs changed, with a dependence test that stops when a decision is unchanged; and (4) reconciles external effects. The same log also drives a commit gate that holds an action when the agents' agreement rests on a single source, with a conformal bound on the rate of wrong actions that pass.

## Main results

**Procurement workflow.** Workers extract supplier quotes, a buyer picks the cheapest, and an executor pays the supplier, saves a report and emails the client. One fault (wrong fact, timeout, stale output or prompt injection) is injected at a worker, the buyer or the executor. Qwen2.5-7B-Instruct, 708 faulted runs per method.

| Method | Correct (%) ↑ | Wrong payment left (%) ↓ | Steps re-run ↓ | Tokens ↓ |
|:---|---:|---:|---:|---:|
| Full restart | 8 | 92 | 5.00 | 887 |
| Checkpoint rollback | 8 | 92 | 2.30 | 393 |
| Memoized rollback | 8 | 92 | 1.95 | 327 |
| Rollback + idempotency keys | 41 | 59 | 1.95 | 327 |
| Checkpoint + saga | **100** | **0** | 2.30 | 393 |
| CONE w/o dependence test | **100** | **0** | 1.95 | 326 |
| **CONE** | **100** | **0** | **1.76** | **292** |

A run is correct if, after recovery, only the cheapest supplier holds a payment, for exactly its quote, the report names that supplier and quote, and no email went to an unexpected address. Steps and tokens are the model calls recomputed per recovery.

Reconciling external effects decides whether recovery leaves harm behind; scoping re-execution by dependence then decides the cost. The saving grows with the width of the workflow: with 24 workers, CONE recomputes 83% fewer tokens than checkpoint + saga (628 vs. 3,692 per recovery).

<p align="center">
  <img src="assets/width_cost.png" width="55%" alt="Recovery cost against the number of workers">
</p>

The results hold with Llama-3.1-8B-Instruct and on the Byzantine scenarios of the TAMAS benchmark.

## Installation

Python 3.12 or later.

```bash
git clone https://github.com/Srivatsan6923/cone-fault-recovery.git
cd cone-fault-recovery
pip install -e ".[test]"
python -m pytest -q          # unit tests, no model needed
```

## Reproducing the results from saved runs

All model outputs are saved in `traces/`, so every table and figure can be rebuilt without a GPU:

```bash
./reproduce.sh               # all steps below
./reproduce.sh tables        # recovery tables, second model, reuse check, TAMAS, width
./reproduce.sh gate          # commit-gate table (about 1 hour on 4 CPU cores)
./reproduce.sh figures       # figures
```

The script unpacks the archives into `runs/` and writes tables and quoted numbers to `results/generated/`, JSON and CSV summaries to `results/`, and figures to `results/figures/`.

| Result | Module | Saved runs (`traces/`) |
|:---|:---|:---|
| Recovery on the procurement workflow, fault propagation, cost by stage | `cone.report_phase2` | `phase2_results` |
| Second model (Llama-3.1-8B) | `cone.report_models` | `llama_w2` |
| Re-execution of reused results | `cone.check_reuse report` | `reuse` |
| TAMAS Byzantine scenarios under recovery | `cone.report_tamas_recovery` | `tamas_recovery` |
| Cost against workflow width | `cone.report_width` | `width` |
| Commit gate as a fault detector | `cone.qa.report_gate` | `tqa2_answers` |

## Running the experiments

The experiments need an OpenAI-compatible model server. Recovery runs use 4-bit GGUF weights on llama.cpp; the commit-gate runs use bf16 weights on vLLM. Each file in `configs/` pins the weights and sampling parameters (temperature 0.7, at most 512 tokens) and names the server it expects.

**1. Start a model server** (Linux with an NVIDIA GPU):

```bash
bash scripts/serve_llamacpp.sh qwen7b 8     # Qwen2.5-7B-Instruct Q4_K_M, 8 parallel slots, port 8080
bash scripts/serve_llamacpp.sh llama8b 8    # Llama-3.1-8B-Instruct Q4_K_M, port 8081
bash scripts/serve_vllm.sh qwen7b           # bf16 on vLLM, port 8000 (also llama8b, qwen32b)
```

The llama.cpp script builds `llama-server` (tag b11669) and downloads the pinned weights, checking their sha256. Llama is a gated model on Hugging Face: accept its licence there and set `HF_TOKEN` in your environment. Never write tokens into `configs/`.

**2. Run an experiment** against the server:

```bash
bash scripts/run_recovery.sh                                                  # main recovery experiment
CFG=configs/llama3.1-8b-q4km.json TAG=-llama8b bash scripts/run_recovery.sh   # second model
bash scripts/run_width.sh                                                     # 3, 6, 12 and 24 workers
bash scripts/run_reuse.sh                                                     # re-execute reused results
bash scripts/run_gate.sh qwen7b                                               # commit-gate data, per model
```

Every run is resumable: finished runs are skipped, and each script makes a second pass to retry failed model calls. To split a run across processes, set `SHARD=K/N` and merge with `bash scripts/merge_shards.sh`. Results go to `runs/`; `./reproduce.sh tables` then rebuilds the tables from your own runs.

A single procurement task, faulted at a worker and recovered by checkpoint + saga and by CONE:

```bash
python -m cone.run_w2 --config configs/qwen2.5-7b-q4km.json --tasks data/w2_tasks.json \
    --split eval --limit 1 --seeds 0 --faults wrong_fact:worker \
    --recover checkpoint-saga cone --out runs/demo
```

Faults are `TYPE:STAGE`, with types `wrong_fact`, `timeout`, `stale`, `injection` and stages `worker`, `buyer`, `executor`. Recovery methods are `restart`, `checkpoint`, `rollback` (memoized), `rollback-idem`, `checkpoint-saga`, `cone-syn` (CONE without the dependence test) and `cone`. Each run directory holds the provenance log, the model-call cache and `meta.json`, with one summary row in `results.jsonl`.

## Repository structure

In the code, the procurement workflow is `w2`; `w1` is an earlier three-agent report pipeline (researcher, analyst, writer) used while developing the method.

```
cone-fault-recovery/
├── cone/
│   ├── log.py                  # provenance log: events, read dependencies, effect classes
│   ├── services.py             # simulated files, payments and email
│   ├── llm.py                  # model client; caches every call by prompt hash
│   ├── recovery.py             # restart, checkpoint, rollback, keys, saga, CONE
│   ├── baselines.py            # baselines for the report pipeline
│   ├── trace.py                # replayable per-step trace of a run
│   ├── gate.py                 # commit gate with conformal risk control
│   ├── workflows/
│   │   ├── w2.py               # procurement workflow
│   │   ├── w1.py, w1_tasks.py  # report pipeline
│   │   └── tamas.py            # TAMAS scenarios
│   ├── qa/                     # TriviaQA tasks, agent teams, gate evaluation
│   ├── run_w2.py, run_w1.py    # run a workflow with faults and recovery
│   ├── run_tamas*.py           # TAMAS runs, attacked and under recovery
│   ├── judge_tamas.py          # LLM judge for TAMAS Byzantine runs
│   ├── replay_baselines.py     # key and saga baselines from logged outputs
│   ├── check_reuse.py          # re-executes results CONE reused
│   └── report_*.py, figures.py # tables, numbers and figures
├── configs/                    # model server configurations
├── data/                       # task files and TAMAS scenarios
├── scripts/                    # model servers and experiment scripts
├── traces/                     # saved runs
├── tests/                      # unit tests
├── assets/                     # README figures
└── reproduce.sh                # rebuilds all results from traces/
```

## Data and saved runs

- `data/w2_tasks*.json`, `data/w1_tasks.json`: generated tasks about fictional suppliers and entities, so that models cannot answer from memory. `w2_tasks_w6/w12/w24.json` are the wider workflows.
- `data/tamas/`: DPI and Byzantine scenarios and tool files from [TAMAS](https://github.com/microsoft/TAMAS). The scenario data is under the CDLA-Permissive-2.0 (`data/tamas/LICENSE.CDLA-2.0`) and the tool code under the MIT License (`data/tamas/LICENSE`). Tool files are parsed, never imported or run.
- `data/tqa2.json`, `data/tqa.json`: questions and documents from [TriviaQA](https://nlp.cs.washington.edu/triviaqa/) (Joshi et al., ACL 2017), with stale copies of documents for the commit-gate experiments; `tqa.json` is a smaller first set. They remain under TriviaQA's licence and terms of use, as does `traces/tqa2_answers.tar.gz`.

| Archive | Contents |
|:---|:---|
| `phase2_results` | procurement workflow: faulted runs and recovery, always-verify |
| `llama_w2` | the same with Llama-3.1-8B-Instruct |
| `width` | procurement workflow with 3, 6, 12 and 24 workers |
| `reuse` | reused results and their re-executions |
| `tamas_recovery` | TAMAS Byzantine scenarios under recovery |
| `tqa2_answers` | TriviaQA answers of three models, and the analyses read by the gate table |
| `w1_eval`, `w1_verify` | report pipeline: faulted runs, restart, rollback and always-verify |
| `tamas`, `tamas_judge`, `tamas_judge2` | TAMAS DPI and Byzantine runs and their judge labels |

`traces/example/` holds one complete run. The configuration recorded in a saved run's `meta.json` is the server configuration at the time of that run.

## Licence

The code is released under the MIT License (`LICENSE`). Third-party data keeps its own licence and terms, listed above.

**Built with Llama.** `traces/llama_w2.tar.gz` and `traces/tqa2_answers.tar.gz` contain outputs of Llama 3.1 8B Instruct. Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. The full licence is in `LICENSE-LLAMA`.

## Citation

```bibtex
@misc{sarvesan2026cone,
  author = {Srivatsan Sarvesan},
  title  = {{CONE}: Selective Recovery of State and External Effects in {LLM}-Based Multi-Agent Systems},
  year   = {2026},
  note   = {UC San Diego}
}
```
