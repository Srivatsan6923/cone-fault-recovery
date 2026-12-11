"""Check that results CONE reused remain valid, by re-executing them with the model.

Two kinds of reuse in a CONE recovery of the procurement workflow:
  cutoff     the dependence test found the corrected buyer equivalent to the original,
             so the original executor output was reused. Re-run the executor on the
             *corrected* buyer decision and ask whether it takes the same action.
  unchanged  a step whose prompt did not change was served from the cache. Re-sample it
             with new seeds and ask whether the reused output is a stable one.
"Same action" compares the payment lines and email recipients an output would trigger;
for other agents it compares the signature of cone.recovery (numbers, addresses, payment
and decision lines).

    python -m cone.check_reuse jobs   --runs runs/w2-eval --out results/reuse_jobs.json
    python -m cone.check_reuse run    --config CONFIG --jobs results/reuse_jobs.json \
        --out results/reuse_outputs.jsonl          (needs a model server; resumable)
    python -m cone.check_reuse report --jobs results/reuse_jobs.json \
        --outputs results/reuse_outputs.jsonl --out results/reuse_check.json
"""
from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .log import Kind, Log
from .recovery import EMAIL_RE, PAY_RE, signature
from .workflows import w2

SAMPLES = {"cutoff": 5, "unchanged": 3}
SEED_OFFSET = 1000      # new seeds, never the ones the runs used


def action(agent: str, text: str) -> tuple:
    """What the output makes happen downstream."""
    if agent == "executor":
        pays = sorted((m.group(1).strip().lower(), m.group(2).replace(",", ""))
                      for m in PAY_RE.finditer(text))
        return tuple(pays), tuple(sorted({e.lower() for e in EMAIL_RE.findall(text)}))
    return signature(text)


def jobs(runs: Path, unchanged_n: int, seed: int) -> list[dict]:
    rows = {}
    for line in (runs / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("method") == "cone" and r["status"] == "ok":
            rows[(r["task"], r["fault"], r["seed"])] = r          # last attempt wins
    out, pool = [], []
    for (task_id, fault, s), r in sorted(rows.items()):
        rec = r["recovery"]
        d = Path(r["dir"].replace("\\", "/"))
        log = Log.load(d)
        calls = [(e, log.payload(e)) for e in log.events
                 if e.kind is Kind.LLM_CALL and e.seq >= rec["first_seq"]]
        task = json.loads((d / "meta.json").read_text(encoding="utf-8"))["task"]
        base = {"task": task_id, "fault": fault, "seed": s}
        if rec.get("cutoffs") == ["buyer"]:
            buyer = [p for e, p in calls if e.agent == "buyer" and not p.get("cached")]
            reused = [p for e, p in calls if e.agent == "executor" and p.get("cached")]
            if len(buyer) != 1 or len(reused) != 1:
                raise ValueError(f"{d}: expected one recomputed buyer and one reused executor")
            out.append({**base, "kind": "cutoff", "agent": "executor",
                        "messages": w2.prompt("executor", task, buyer[0]["output"]),
                        "params": reused[0]["params"], "reused": reused[0]["output"]})
        for e, p in calls:
            if p.get("cached") and not (rec.get("cutoffs") == ["buyer"] and e.agent == "executor"):
                pool.append({**base, "kind": "unchanged", "agent": e.agent,
                             "messages": p["messages"], "params": p["params"], "reused": p["output"]})
    random.Random(seed).shuffle(pool)
    return out + pool[:unchanged_n]


def run(config: dict, items: list[dict], out: Path, workers: int) -> None:
    from .llm import backend_from
    backend = backend_from(config)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["job"], r["k"]))
    todo = [(j, k) for j, it in enumerate(items) for k in range(SAMPLES[it["kind"]])
            if (j, k) not in done]
    lock = threading.Lock()

    def one(jk):
        j, k = jk
        it = items[j]
        params = {**it["params"], "seed": it["params"].get("seed", 0) + SEED_OFFSET + k}
        try:
            text = backend.complete(it["messages"], params).text
        except Exception as exc:              # recorded; a later pass retries it
            print("failed", j, k, repr(exc)[:200], flush=True)
            return
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"job": j, "k": k, "output": text}) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"{len(todo)} calls attempted, {len(done)} were already done")


def report(items: list[dict], outputs: Path) -> dict:
    got: dict = {}
    for line in outputs.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        got.setdefault(r["job"], {})[r["k"]] = r["output"]      # one output per sample
    res = {}
    for kind in SAMPLES:
        js = [j for j, it in enumerate(items) if it["kind"] == kind]
        same = [action(items[j]["agent"], o) == action(items[j]["agent"], items[j]["reused"])
                for j in js for o in got.get(j, {}).values()]
        per_job = [all(action(items[j]["agent"], o) == action(items[j]["agent"], items[j]["reused"])
                       for o in got[j].values()) for j in js if got.get(j)]
        majority = [sum(action(items[j]["agent"], o) == action(items[j]["agent"], items[j]["reused"])
                        for o in got[j].values()) * 2 > len(got[j]) for j in js if got.get(j)]
        res[kind] = {"reused_results": len(js), "with_samples": len(per_job),
                     "samples": len(same),
                     "text_differs": sum(o != items[j]["reused"] for j in js for o in got.get(j, {}).values()),
                     "same_action_pct": round(100 * sum(same) / len(same), 1) if same else None,
                     "all_samples_agree_pct": round(100 * sum(per_job) / len(per_job), 1) if per_job else None,
                     "majority_agrees_pct": round(100 * sum(majority) / len(majority), 1) if majority else None}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "run", "report"])
    ap.add_argument("--runs", default="runs/w2-eval")
    ap.add_argument("--config")
    ap.add_argument("--jobs", default="results/reuse_jobs.json")
    ap.add_argument("--outputs", default="results/reuse_outputs.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--unchanged", type=int, default=300, help="unchanged-prompt reuses sampled")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tex", help="report: also write LaTeX macros here")
    a = ap.parse_args()
    if a.cmd == "jobs":
        items = jobs(Path(a.runs), a.unchanged, seed=0)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print({k: sum(it["kind"] == k for it in items) for k in SAMPLES})
    elif a.cmd == "run":
        items = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
        run(json.loads(Path(a.config).read_text(encoding="utf-8")), items, Path(a.out), a.workers)
    else:
        items = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
        res = report(items, Path(a.outputs))
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        if a.tex:
            c, u = res["cutoff"], res["unchanged"]
            m = {"reuseCutN": c["reused_results"], "reuseCutSamples": c["samples"],
                 "reuseCutSame": f"{c['same_action_pct']:.0f}", "reuseCutReworded": c["text_differs"], "reuseUnchN": u["reused_results"],
                 "reuseUnchSamples": u["samples"], "reuseUnchSame": f"{u['same_action_pct']:.0f}"}
            Path(a.tex).write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()),
                                   encoding="utf-8")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
