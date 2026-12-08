"""Sampled lineage world for the commit gate.

Each task: n agents each read one visible source; sources may mirror a hidden upstream
record (they are then stale together). Every hidden record is stale with probability p
(p varies by task). An agent repeats its source's value: a stale source gives that
record's own wrong value, so agents that share a stale record agree on the same wrong
answer. Agents also err on their own (eps, a random wrong value) and, rarely, all share
a model error (q, one common wrong value) that lineage cannot see. The proposal is the
plurality answer; it is invalid if it is not the truth.

Checks: refresh a visible source (reveals whether its record is current) or an
independent re-derivation (a new agent on a fresh record; agrees or not).

    python -m cone.qa.gate_sim [--seeds 5]
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections import Counter

from .. import gate as G

PS = (0.05, 0.1, 0.2, 0.3)


def make_task(rng: random.Random, n: int | None = None, p: float | None = None,
              eps: float = 0.05, q: float = 0.01, hidden: float = 0.0,
              missing: float = 0.0, rederives: int = 2) -> dict:
    n = n or rng.choice((3, 5))
    p = p if p is not None else rng.choice(PS)
    d = rng.randint(1, n)                                  # distinct visible sources
    src = list(range(d)) + [rng.randrange(d) for _ in range(n - d)]
    rng.shuffle(src)
    record = {s: ("U" if rng.random() < hidden else s) for s in range(d)}
    stale = {r: rng.random() < p for r in set(record.values())}
    model_err = rng.random() < q

    def answer(rec_stale: bool, rec, tag) -> str:
        if model_err:
            return "M"
        if rec_stale:
            return f"S{rec}"
        return f"N{tag}" if rng.random() < eps else "T"

    answers = [answer(stale[record[s]], record[s], i) for i, s in enumerate(src)]
    proposal, _ = Counter(answers).most_common(1)[0]
    checks = {f"refresh:{s}": not stale[record[s]] for s in range(d)}
    for j in range(rederives):
        checks[f"rederive:{j}"] = answer(rng.random() < p, f"r{j}", f"r{j}") == proposal
    return {"n": n, "support": [i for i, a in enumerate(answers) if a == proposal],
            "roots": [None if rng.random() < missing else s for s in src],
            "checks": checks, "invalid": proposal != "T", "p": p}


def gates(budget: int) -> list[G.Gate]:
    return [G.Gate("lineage-blind gate", G.blind_order, G.blind_features, budget),
            G.Gate("lineage-blind gate + refresh", G.blind_refresh_order, G.blind_features, budget),
            G.Gate("lineage score, blind checks", G.blind_order, G.lineage_features, budget),
            G.Gate("lineage-aware gate", G.lineage_order, G.lineage_features, budget)]


def experiment(seed: int, alphas=(0.01, 0.02, 0.05, 0.1), budgets=(0, 1, 2),
               n_train=20000, n_cal=5000, n_test=20000, **world) -> list[dict]:
    rng = random.Random(seed)
    train, cal, test = ([make_task(rng, **world) for _ in range(k)] for k in (n_train, n_cal, n_test))
    rows = [{**G.unguarded(test), "seed": seed}]
    for b in budgets:
        for g in gates(b):
            rows += [{**G.evaluate(g, train, cal, test, a), "seed": seed} for a in alphas]
    return rows


def summarize(rows: list[dict]) -> list[str]:
    keys = sorted({(r["gate"], r["budget"], r["alpha"]) for r in rows},
                  key=lambda k: (k[2] or 0, k[1], k[0]))
    out = [f"{'gate':<30}{'budget':>7}{'alpha':>7}{'invalid%':>10}{'>alpha':>8}{'max%':>7}"
           f"{'commit%':>9}{'checks':>8}{'chk/commit':>11}{'1src-inv%':>10}"]
    for k in keys:
        sel = [r for r in rows if (r["gate"], r["budget"], r["alpha"]) == k]
        def m(f):  # mean over splits, skipping splits where the rate is undefined
            v = [r[f] for r in sel if f in r and r[f] == r[f]]
            return statistics.fmean(v) if v else float("nan")
        over = sum(r["invalid_commit"] > k[2] for r in sel) / len(sel) if k[2] else float("nan")
        worst = max(r["invalid_commit"] for r in sel)
        out.append(f"{k[0]:<30}{k[1]:>7}{str(k[2]):>7}{100 * m('invalid_commit'):>10.2f}"
                   f"{100 * over:>8.0f}{100 * worst:>7.1f}"
                   f"{100 * m('commit'):>9.1f}{m('checks'):>8.2f}{m('checks_per_commit'):>11.2f}"
                   f"{100 * m('single_source_invalid'):>10.1f}")
    out.append("invalid%, commit%: mean over splits; >alpha: % of splits whose invalid-commit "
               "rate exceeds alpha; max%: worst split; chk/commit skips splits with no commits; "
               "1src-inv%: invalid share of commits resting on one source")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--hidden", type=float, default=0.0)
    ap.add_argument("--missing", type=float, default=0.0)
    a = ap.parse_args()
    rows = [r for s in range(a.seeds) for r in experiment(s, hidden=a.hidden, missing=a.missing)]
    print("\n".join(summarize(rows)))


if __name__ == "__main__":
    main()
