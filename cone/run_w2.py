"""Run the procurement workflow (W2) over a task split, clean or with faults, then
recover with each method.

    python -m cone.run_w2 --config CONFIG --tasks data/w2_tasks.json \
        --split eval --seeds 0 1 2 --faults none wrong_fact:worker ... --out runs/w2 \
        [--verify] [--recover restart checkpoint rollback cone cone-syn]

Faults are TYPE:STAGE with STAGE worker, buyer or executor ("worker" is the
task's target worker). Layout and resuming are as in cone.run_w1: one directory
per run, one row per run in <out>/results.jsonl. Each recovery replays the
faulted run from its saved cache (no model calls), then recovers in that world.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from .baselines import make_verifier
from .llm import LoggedLLM, backend_from, load_cache
from .recovery import METHODS, recover
from .run_w1 import fresh, record
from .services import World
from .workflows import w2


def save(path, result, task, llm, extra) -> None:
    fields = {k: result[k] for k in ("fault", "fault_seq", "emit", "recipients", "score",
                                     "checks", "stats")}
    Path(path, "meta.json").write_text(
        json.dumps({**fields, "model": llm.backend.model, "params": llm.params, **extra},
                   indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def run_faulted(task, fault, backend, params, verify, log):
    llm = LoggedLLM(backend, log, params)
    result = w2.run_w2(task, llm, World(log), fault, make_verifier(llm) if verify else None)
    return result, llm, {"score": result["score"], "stats": result["stats"],
                         "checks": result["checks"], "outputs": result["outputs"]}


def run_recovery(task, fault, backend, params, method, cache_path, log):
    cache = load_cache(cache_path)
    world = World(log)
    llm = LoggedLLM(backend, log, params, cache=dict(cache))
    result = w2.run_w2(task, llm, world, fault)
    rec = recover(method, task, world, backend, params, cache, result, w2.agents(task),
                  lambda l, w: w2.run_w2(task, l, w))
    after = w2.score(task, rec.pop("result"), world)
    return result, llm, {"score": result["score"], "recovery": {**rec, "score": after}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--faults", nargs="+", default=["none"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="K/N: run tasks with index %% N == K")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--recover", nargs="*", default=[], choices=METHODS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in data["tasks"]}
    tasks = [by_id[i] for i in data[a.split]][:a.limit]
    backend = backend_from(config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    k, n = map(int, a.shard.split("/"))
    for i, task in enumerate(tasks):
        if i % n != k:  # prev=tasks[i - 1] still comes from the full list
            continue
        for spec in a.faults:
            fault = None
            if spec != "none":
                kind, stage = spec.split(":")
                fault = w2.make_fault(task, kind, stage, prev=tasks[i - 1])
            for seed in a.seeds:
                params = {**config["params"], "seed": seed}
                base = out / task["id"] / spec.replace(":", "-") / f"s{seed}"
                extra = {"config": config, "split": a.split, "seed": seed, "fault_spec": spec,
                         "verify": a.verify, "task": task}
                row = {"task": task["id"], "fault": spec, "seed": seed, "verify": a.verify,
                       "flips": task["flips"], "dir": str(base)}
                if fresh(base):
                    record(out, base, task, row, extra,
                           partial(run_faulted, task, fault, backend, params, a.verify), save)
                if not fault or not (base / "cache.json").exists():
                    continue
                for method in a.recover:
                    rdir = base.with_name(f"{base.name}-{method}")
                    if fresh(rdir):
                        record(out, rdir, task, {**row, "method": method, "dir": str(rdir)},
                               extra, partial(run_recovery, task, fault, backend, params,
                                              method, base / "cache.json"), save)


if __name__ == "__main__":
    main()
