"""Exploratory (post hoc) analyses of the main split of data/tqa2.json.

(a) cross-task null: a task's lineage is replaced by that of another task with the same
    team size from the same split, so the score sees real lineage structures that carry
    no information about this task's documents;
(b) multi-document stratum: train, calibration and test restricted to tasks whose agents
    read >= 2 distinct documents (calibrated separately, so valid within the stratum);
(c) paired per-split differences in commit rate, 2.5-97.5 percentile intervals.

    python -m cone.qa.explore_v2 tqa  --answers runs/tqa2-qwen7b [more dirs = mixed team]
    python -m cone.qa.explore_v2 team --out runs/team-qwen7b --reread runs/tqa2-qwen7b

The saved outputs are runs/tqa2-<model>/explore.json and runs/tqa2-mixed-explore.json
in traces/tqa2_answers.tar.gz; cone.qa.report_gate reads them.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .. import gate as G
from . import team, tqa

ALPHAS = (0.05, 0.1)
PAIRS = [("lineage score, blind checks", "lineage-blind gate", 0),
         ("lineage score, blind checks", "random lineage (null)", 0),
         ("lineage score, blind checks", "cross-task null", 0),
         ("lineage-aware gate", "lineage-blind gate + refresh", 1),
         ("lineage-aware gate", "lineage score, blind checks", 1),
         ("lineage-aware gate", "cross-task null", 1)]


def cross_task_features(task: dict, done: list[str]) -> tuple:
    return G.lineage_features({**task, "roots": task["xroots"]}, done)


def gates(b: int) -> list:
    return tqa.gates(b) + [G.Gate("cross-task null", G.blind_order, cross_task_features, b)]


def documents(task: dict) -> int:
    return G.independent_sources(task["roots"])


def donate(tasks: list[dict], rng: random.Random) -> list[dict]:
    """Give each task the roots of another task with the same team size (a derangement
    within each size group; a group of one keeps its own)."""
    by_n = defaultdict(list)
    for k, t in enumerate(tasks):
        by_n[t["n"]].append(k)
    out = list(tasks)
    for ks in by_n.values():
        perm = list(range(len(ks)))
        rng.shuffle(perm)
        order = [ks[i] for i in perm]
        donors = order[1:] + order[:1] if len(order) > 1 else order
        for k, d in zip(order, donors):
            out[k] = {**tasks[k], "xroots": tasks[d]["roots"]}
    return out


def analyze(splits, seeds: int) -> dict:
    """splits(seed) -> (train, cal, test). Returns per stratum: per-gate means and paired
    differences."""
    commits: dict = defaultdict(list)       # (stratum, gate, budget, alpha) -> per split
    invalid: dict = defaultdict(list)
    sizes: dict = defaultdict(list)
    for seed in range(seeds):
        rng = random.Random(10_000 + seed)
        parts = [donate(p, rng) for p in splits(seed)]
        for stratum, keep in (("all", lambda t: True), ("multi-document", lambda t: documents(t) >= 2)):
            tr, ca, te = ([t for t in p if keep(t)] for p in parts)
            sizes[stratum].append(len(te))
            for b in (0, 1):
                for g in gates(b):
                    for a in ALPHAS:
                        r = G.evaluate(g, tr, ca, te, a, seed=seed)
                        commits[(stratum, g.name, b, a)].append(r["commit"])
                        invalid[(stratum, g.name, b, a)].append(r["invalid_commit"])
    pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    out: dict = {}
    for stratum in ("all", "multi-document"):
        s = out[stratum] = {"test tasks per split": round(statistics.mean(sizes[stratum])), "gates": {}, "differences": {}}
        for (st, name, b, a), xs in commits.items():
            if st == stratum:
                inv = invalid[(st, name, b, a)]
                s["gates"][f"{name} | b{b} | a{a}"] = {
                    "commit%": round(100 * statistics.mean(xs), 1),
                    "invalid%": round(100 * statistics.mean(inv), 2),
                    ">alpha%": round(100 * sum(x > a for x in inv) / len(inv))}
        for x, y, b in PAIRS:
            for a in ALPHAS:
                d = [p - q for p, q in zip(commits[(stratum, x, b, a)], commits[(stratum, y, b, a)])]
                s["differences"][f"{x} - {y} | b{b} | a{a}"] = {
                    "mean": round(100 * statistics.mean(d), 1),
                    "interval": [round(100 * pct(d, 0.025), 1), round(100 * pct(d, 0.975), 1)]}
    return out


def tqa_splits(data: dict, ans: dict):
    def f(seed):
        rng = random.Random(seed)                         # the same tasks as tqa.report
        d = tqa.resplit(data, rng)
        return [tqa.tasks_for(d, ans, s, 30, rng, "model") for s in ("train", "cal", "test")]
    return f


def team_splits(data: dict, ts: list[dict]):
    by_q: dict = {}
    for t in ts:
        by_q.setdefault(t["q"], []).append(t)
    def f(seed):
        rng = random.Random(seed)                         # the same splits as team.report
        d = tqa.resplit({**data, "questions": [q for q in data["questions"] if q["id"] in by_q]}, rng)
        return [[t for qid in d["split"][s] for t in by_q[qid]] for s in ("train", "cal", "test")]
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tier", choices=["tqa", "team"])
    ap.add_argument("--tasks", default="data/tqa2.json")
    ap.add_argument("--answers", nargs="*", default=[])
    ap.add_argument("--out", help="team: run dir")
    ap.add_argument("--reread", help="team: assigned-document answers dir")
    ap.add_argument("--seeds", type=int, default=100)
    a = ap.parse_args()
    data = tqa.usable(json.loads(Path(a.tasks).read_text(encoding="utf-8")))
    if a.tier == "tqa":
        ans: dict = {}
        for d in a.answers:
            for k, v in tqa.load_answers(data, Path(d)).items():
                ans.setdefault(k, []).extend(v)
        splits = tqa_splits(data, ans)
    else:
        rows = [json.loads(l) for l in (Path(a.out) / "worlds.jsonl").read_text(encoding="utf-8").splitlines()]
        reread = tqa.load_answers(data, Path(a.reread))
        main_ids = {q["id"] for q in data["questions"]}
        ts = [t for t in team.tasks(data, rows, reread) if t["q"] in main_ids]
        splits = team_splits(data, ts)
    print(json.dumps(analyze(splits, a.seeds), indent=1))


if __name__ == "__main__":
    main()
