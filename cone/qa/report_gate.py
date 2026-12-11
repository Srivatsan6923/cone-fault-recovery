"""The commit gate as a fault detector.

For each model (and the mixed team), over resplits of the main pool at alpha = 0.05: the share of proposals
that are invalid, and for majority vote and three gates the share of invalid proposals
committed (missed faults) and of valid proposals held (false holds). The gain column
(lineage minus blind commit rate at budget 0, paired intervals) is read from the saved
cone.qa.explore_v2 output (explore.json, in traces/tqa2_answers.tar.gz).

    python -m cone.qa.report_gate --seeds 100 --out results/generated

Writes gate_detection.json to results/ and the table rows to <out>/gate_detection.tex.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import gate as G
from . import tqa

ALPHA = 0.05
RUNS = {"Qwen 7B": (["runs/tqa2-qwen7b"], "runs/tqa2-qwen7b/explore.json"),
        "Llama 8B": (["runs/tqa2-llama8b"], "runs/tqa2-llama8b/explore.json"),
        "Qwen 32B": (["runs/tqa2-qwen32b"], "runs/tqa2-qwen32b/explore.json"),
        "Mixed": (["runs/tqa2-qwen7b", "runs/tqa2-llama8b", "runs/tqa2-qwen32b"],
                  "runs/tqa2-mixed-explore.json")}
COLUMNS = [("majority vote", None), ("lineage-blind gate", 0),
           ("lineage-aware gate", 0), ("lineage-aware gate", 1)]


def commits(gate: G.Gate, train, cal, test, seed: int) -> list[bool]:
    """Per-task commit decisions, with the same fit, jitter and calibration as
    gate.evaluate (which returns only rates)."""
    score = G.fit(gate, train)
    rng = random.Random(seed)
    def tr(t):
        u = G.TIE * rng.random()
        return [x + u for x in G.trace(gate, score, t)]
    groups = [t.get("q", i) for i, t in enumerate(cal)]
    lam = G.calibrate([tr(t) for t in cal], [t["invalid"] for t in cal], ALPHA, groups)
    return [G.run(tr(t), lam)[0] for t in test]


def one_run(name: str, seeds: int, tasks: str) -> dict:
    dirs, _ = RUNS[name]
    data = tqa.usable(json.loads(Path(tasks).read_text(encoding="utf-8")))
    ans: dict = {}
    for d in dirs:
        for k, v in tqa.load_answers(data, Path(d)).items():
            ans.setdefault(k, []).extend(v)
    base, cells = [], {c: [] for c in COLUMNS}
    for seed in range(seeds):
        rng = random.Random(seed)                         # the same tasks as tqa.report
        d = tqa.resplit(data, rng)
        tr, ca, te = [tqa.tasks_for(d, ans, s, 30, rng, "model") for s in ("train", "cal", "test")]
        bad = [t["invalid"] for t in te]
        nb, ng = sum(bad), len(bad) - sum(bad)
        base.append(nb / len(bad))
        gates = {(g.name, b): g for b in (0, 1) for g in tqa.gates(b)}
        for col in COLUMNS:
            c = ([len(t["support"]) > 0.5 * t["n"] for t in te] if col[1] is None
                 else commits(gates[col], tr, ca, te, seed))
            cells[col].append((sum(x and y for x, y in zip(c, bad)) / nb,
                               sum(not x and not y for x, y in zip(c, bad)) / ng))
    m = lambda xs: round(100 * statistics.mean(xs), 1)
    return {"faulty%": m(base), "splits": seeds,
            "cells": {f"{g} | b{b}": {"missed%": m(x[0] for x in v), "false_hold%": m(x[1] for x in v)}
                      for (g, b), v in cells.items()}}


def table_cells(cells: dict) -> str:
    """missed / false holds per method; the fewest false holds among the gates is bold
    (majority vote holds less only because it lets most faults through)."""
    best = min((c["false_hold%"] for k, c in cells.items() if not k.startswith("majority")))
    out = []
    for k, c in cells.items():
        fh = f"{c['false_hold%']:.1f}"
        if not k.startswith("majority") and fh == f"{best:.1f}":
            fh = f"\\textbf{{{fh}}}"
        out.append(f"{c['missed%']:.1f}\\,/\\,{fh}")
    return " & ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--tasks", default="data/tqa2.json")
    ap.add_argument("--out", default="results/generated")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    with ProcessPoolExecutor(len(RUNS)) as ex:
        res = dict(zip(RUNS, ex.map(one_run, RUNS, [a.seeds] * len(RUNS), [a.tasks] * len(RUNS))))
    rows = []
    for name, r in res.items():
        gain = json.loads(Path(RUNS[name][1]).read_text(encoding="utf-8"))["all"]["differences"][
            f"lineage score, blind checks - lineage-blind gate | b0 | a{ALPHA}"]
        r["gain_b0"] = gain
        cells = table_cells(r["cells"])
        lo, hi = gain["interval"]
        rows.append(f"{name} & {r['faulty%']:.1f} & {cells} & "
                    f"\\makecell{{{gain['mean']:.1f}\\\\{{[}}{lo:.1f}, {hi:.1f}{{]}}}} \\\\")
    Path(a.results).mkdir(parents=True, exist_ok=True)
    Path(a.results, "gate_detection.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "gate_detection.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
