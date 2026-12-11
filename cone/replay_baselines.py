"""Run rollback-idem and checkpoint-saga on finished procurement-workflow runs,
without a model server.

    python -m cone.replay_baselines --tasks data/w2_tasks.json --split eval \
        --seeds 0 1 2 --out runs/w2-eval

Each new method sends exactly the prompts of an existing recovery (rollback-idem those
of rollback, checkpoint-saga those of checkpoint): the wrappers change which effects
are issued, never a prompt. So its model outputs are read back from that recovery's
log. They still count as recomputed calls with their logged token counts; latency is
the sibling's by construction. A prompt the sibling never sent is an error row.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from .llm import Completion, LoggedLLM, load_cache
from .log import Kind, Log, canonical, sha256
from .recovery import recover
from .run_w1 import fresh, record
from .run_w2 import save
from .services import World
from .workflows import w2

SIBLING = {"rollback-idem": "rollback", "checkpoint-saga": "checkpoint"}


class ReplayBackend:
    """Answers a prompt with the output logged for it in another run."""

    def __init__(self, model: str, logged: dict[str, dict]):
        self.model, self.logged = model, logged

    def complete(self, messages, params) -> Completion:
        key = sha256(canonical({"model": self.model, "messages": messages, "params": params}))
        if key not in self.logged:
            raise KeyError(f"prompt not in the sibling's log: {key[:12]}")
        return Completion(**self.logged[key])


def logged_outputs(run_dir: Path) -> dict[str, dict]:
    log = Log.load(run_dir)
    out = {}
    for ev in log.events:
        if ev.kind is Kind.LLM_CALL:
            p = log.payload(ev)
            if "output" in p and not p.get("cached"):
                out[p["key"]] = {"text": p["output"], **p["usage"]}
    return out


def run(task, fault, model, params, method, base: Path, log):
    cache = load_cache(base / "cache.json")
    backend = ReplayBackend(model, logged_outputs(base.with_name(f"{base.name}-{SIBLING[method]}")))
    world = World(log)
    llm = LoggedLLM(backend, log, params, cache=dict(cache))
    result = w2.run_w2(task, llm, world, fault)
    rec = recover(method, task, world, backend, params, cache, result, w2.agents(task),
                  lambda l, w: w2.run_w2(task, l, w))
    after = w2.score(task, rec.pop("result"), world)
    return result, llm, {"score": result["score"], "recovery": {**rec, "score": after},
                         "replayed_from": SIBLING[method]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=list(SIBLING), choices=list(SIBLING))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in data["tasks"]}
    tasks = [by_id[i] for i in data[a.split]]
    out = Path(a.out)
    for i, task in enumerate(tasks):
        for kind in ("wrong_fact", "timeout", "stale", "injection"):
            for stage in w2.STAGES:
                spec = f"{kind}:{stage}"
                fault = w2.make_fault(task, kind, stage, prev=tasks[i - 1])
                for seed in a.seeds:
                    base = out / task["id"] / spec.replace(":", "-") / f"s{seed}"
                    if not (base / "meta.json").exists():
                        continue
                    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
                    row = {"task": task["id"], "fault": spec, "seed": seed, "verify": False,
                           "flips": task["flips"]}
                    for method in a.methods:
                        rdir = base.with_name(f"{base.name}-{method}")
                        sib = base.with_name(f"{base.name}-{SIBLING[method]}")
                        if not (sib / "meta.json").exists() or not fresh(rdir):
                            continue
                        record(out, rdir, task, {**row, "method": method, "dir": str(rdir)},
                               {"seed": seed, "fault_spec": spec, "task": task},
                               partial(run, task, fault, meta["model"], meta["params"],
                                       method, base), save)


if __name__ == "__main__":
    main()
