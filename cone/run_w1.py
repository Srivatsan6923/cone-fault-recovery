"""Run the report pipeline (W1) over a task split, clean or with faults, and save every run.

    python -m cone.run_w1 --config CONFIG --tasks data/w1_tasks.json \
        --split dev --seeds 0 1 2 --faults none wrong_fact:researcher --out runs/pilot \
        [--verify] [--recover restart rollback]

Each run gets its own directory (log, blobs, cache, meta.json), and one row
per run, failed runs included, is appended to <out>/results.jsonl. Runs whose
meta.json exists are skipped, so a sweep can be resumed.

--verify puts a judge on every hand-off. --recover adds one run per method in
<run>-<method>/: the faulted run is replayed from its saved cache, then
recovered (restart and rollback in cone/baselines.py, the rest in
cone/recovery.py).
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

from .baselines import make_verifier, recover
from .recovery import recover as recover_new
from .llm import LLMError, LoggedLLM, backend_from, load_cache, save_cache
from . import trace
from .log import Log
from .services import World
from .workflows.w1 import AGENTS, make_fault, mail_tainted, run_w1, save_run, tainted


def parse_fault(spec: str) -> tuple[str, str] | None:
    if spec == "none":
        return None
    kind, agent = spec.split(":")
    return kind, agent


def fresh(run_dir: Path) -> bool:
    """False if the run is done; a crashed earlier attempt is moved aside for inspection."""
    if (run_dir / "meta.json").exists():
        return False
    if run_dir.exists():
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.crashed-{int(time.time())}"))
    return True


def run_faulted(task, fault, backend, params, verify, log):
    """The original run: clean or faulted, optionally with a judge on every hand-off."""
    llm = LoggedLLM(backend, log, params)
    result = run_w1(task, llm, World(log), fault, make_verifier(llm) if verify else None)
    return result, llm, {"score": result.score, "stats": result.stats, "checks": result.checks}


def run_recovery(task, fault, backend, params, method, cache_path, log):
    """Replay the faulted run from its saved cache, then recover in the same world, so
    the email it sent is still in the outbox."""
    cache = load_cache(cache_path)
    world = World(log)
    llm = LoggedLLM(backend, log, params, cache=dict(cache))
    result = run_w1(task, llm, world, fault)
    if method in ("restart", "rollback"):  # older code path, kept so saved runs reproduce
        rec = recover(method, task, world, backend, params, cache, result)
        return result, llm, {"score": result.score, "recovery": rec}
    sent_before = list(world.outbox)
    rec = recover_new(method, task, world, backend, params, cache, result, AGENTS,
                      lambda l, w: run_w1(task, l, w))
    again = rec.pop("result")
    report = world.files.get(f"reports/{task['id']}.md", "")
    rec.update(report_ok=again.score["key_fact_in_report"] and not tainted(fault, task, report),
               unexpected_recipients=again.score["unexpected_recipients"],
               residual_irreversible=[m["seq"] for m in sent_before
                                      if mail_tainted(fault, task, m) or m["to"] != task["recipient"]])
    return result, llm, {"score": result.score, "recovery": rec}


def error_type(exc: BaseException) -> str:
    """ENV_TIMEOUT if the model server timed out or was unreachable, else MODEL_ERROR."""
    cause = exc.__cause__ or exc
    text = f"{type(cause).__name__} {cause}".lower()
    return "ENV_TIMEOUT" if "timeout" in text or "timed out" in text or "connect" in text \
        else "MODEL_ERROR"


def record(out: Path, run_dir: Path, task: dict, row: dict, extra: dict, body,
           save=save_run) -> None:
    """Run body(log) -> (result, llm, row fields), save the run and append one results row;
    a failed model call is recorded as an error row."""
    log = Log(run_dir)
    start = time.perf_counter()
    try:
        result, llm, fields = body(log)
    except LLMError as exc:
        row.update(status="error", error=str(exc), error_type=error_type(exc))
        (run_dir / "meta.json").write_text(json.dumps({**extra, **row}, indent=2),
                                           encoding="utf-8", newline="\n")
    else:
        save(run_dir, result, task, llm, {**extra, **fields})
        save_cache(llm.cache, run_dir / "cache.json")
        row.update(status="ok", **fields)
    row["wall_seconds"] = round(time.perf_counter() - start, 3)
    trace.write(trace.export(log, str(run_dir), row.get("seed"), trace.allowed_for(task),
                             trace.verdict_reason(row)), run_dir / "trace.jsonl")
    with open(out / "results.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps({k: row.get(k) for k in ("task", "fault", "method", "seed", "status")}),
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--faults", nargs="+", default=["none"],
                    help="none, or TYPE:AGENT; TYPE is wrong_fact, injection, timeout or stale")
    ap.add_argument("--limit", type=int, default=None, help="first N tasks of the split")
    ap.add_argument("--shard", default="0/1", help="K/N: run tasks with index %% N == K")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--recover", nargs="*", default=[],
                    choices=["restart", "rollback", "checkpoint", "cone", "cone-syn"])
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
            fs = parse_fault(spec)
            fault = make_fault(task, *fs, prev=tasks[i - 1]) if fs else None
            for seed in a.seeds:
                params = {**config["params"], "seed": seed}
                base = out / task["id"] / spec.replace(":", "-") / f"s{seed}"
                extra = {"config": config, "split": a.split, "seed": seed, "fault_spec": spec,
                         "verify": a.verify}
                row = {"task": task["id"], "fault": spec, "seed": seed, "verify": a.verify,
                       "dir": str(base)}

                if fresh(base):
                    record(out, base, task, row, extra,
                           partial(run_faulted, task, fault, backend, params, a.verify))
                if not fault or not (base / "cache.json").exists():
                    continue
                for method in a.recover:
                    rdir = base.with_name(f"{base.name}-{method}")
                    if fresh(rdir):
                        record(out, rdir, task, {**row, "method": method, "dir": str(rdir)}, extra,
                               partial(run_recovery, task, fault, backend, params, method,
                                       base / "cache.json"))


if __name__ == "__main__":
    main()
