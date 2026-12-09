"""Risk-controlled commit gate over agent agreement, with or without lineage.

A task record (from cone.qa.gate_sim or the TriviaQA teams in cone.qa) is a dict:
    n        number of agents
    support  indices of the agents that agree with the proposed action
    roots    per agent, the source its answer rests on as the lineage shows it
             (None where lineage is missing)
    checks   outcome of every check that could be bought, precomputed:
             "refresh:<root>" -> True if that source was current
             "rederive:<i>"   -> True if the i-th independent re-derivation agreed
    invalid  ground truth: committing the proposal would be wrong

A gate is a check order, a feature map, a score fitted on training tasks, and a
threshold set by conformal risk control on calibration tasks. It buys checks in order
until its score is at most the threshold (commit) or the budget is spent (defer). A
task is committed iff the minimum of its scores over the stages it may reach is at
most the threshold, so the loss 1[commit and invalid] is monotone in the threshold
and conformal risk control (Angelopoulos et al., ICLR 2024) gives
E[1(commit and invalid)] <= alpha for exchangeable tasks, whatever the score.
"""
from __future__ import annotations

import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable

PESSIMISTIC, OPTIMISTIC = "pessimistic", "optimistic"


def support_roots(task: dict, completion: str = PESSIMISTIC) -> list:
    """Roots of the supporting agents. Missing lineage is completed pessimistically
    (all unknown agents share one source) or optimistically (each has its own)."""
    out = []
    for i in task["support"]:
        r = task["roots"][i]
        out.append(r if r is not None else ("?" if completion == PESSIMISTIC else f"?{i}"))
    return out


def blind_order(task: dict) -> list[str]:
    """Without lineage the only targeted check is an independent re-derivation."""
    return sorted((c for c in task["checks"] if c.startswith("rederive:")),
                  key=lambda c: int(c.split(":")[1]))


def blind_refresh_order(task: dict) -> list[str]:
    """A fair lineage-blind baseline: it may refresh the sources the agents used, but
    without knowing who read what it orders them arbitrarily (a fixed hash), then
    re-derives."""
    roots = {str(e) for r in task["roots"] if r is not None for e in as_set(r)}
    refresh = sorted((f"refresh:{r}" for r in roots if f"refresh:{r}" in task["checks"]),
                     key=lambda c: zlib.crc32(f"{task.get('q', '')}|{c}".encode()))
    return refresh + blind_order(task)


def lineage_order(task: dict) -> list[str]:
    """Refresh the sources behind the agreement, most-shared first; then re-derive."""
    counts = Counter(e for r in support_roots(task) if r != "?" for e in as_set(r))
    refresh = [f"refresh:{r}" for r, _ in sorted(counts.items(), key=lambda x: (-x[1], str(x[0])))
               if f"refresh:{r}" in task["checks"]]
    return refresh + blind_order(task)


def independent_order(task: dict) -> list[str]:
    """Refresh sources the agreement does not rest on first (a re-read of a supporting
    source can repeat that source's error), then the supporting sources, most-shared
    last; then re-derive. Like the other orders, it does not depend on the threshold and
    only observes (a check never changes the proposal)."""
    counts = Counter(e for r in support_roots(task) if r != "?" for e in as_set(r))
    used = {e for r in task["roots"] if r is not None for e in as_set(r)}
    outside = sorted((e for e in used if e not in counts), key=str)
    inside = [r for r, _ in sorted(counts.items(), key=lambda x: (x[1], str(x[0])))]
    refresh = [f"refresh:{r}" for r in outside + inside if f"refresh:{r}" in task["checks"]]
    return refresh + blind_order(task)


def _outcomes(task: dict, done: list[str]) -> tuple:
    ok = Counter((c.split(":")[0], task["checks"][c]) for c in done)
    return (ok[("refresh", True)], ok[("refresh", False)],
            ok[("rederive", True)], ok[("rederive", False)])


def shuffled_roots(task: dict) -> dict:
    """Null control: the same multiset of roots, assigned to agents at random (fixed per
    task), so the score sees lineage-shaped features that carry no information."""
    import random
    roots = list(task["roots"])
    random.Random(zlib.crc32(f"{task.get('q', '')}|{roots}|{task['support']}".encode())).shuffle(roots)
    return {**task, "roots": roots}


def random_lineage_features(task: dict, done: list[str]) -> tuple:
    return lineage_features(shuffled_roots(task), done)


def independent_features(task: dict, done: list[str]) -> tuple:
    """Lineage features plus the outcomes of refreshes of sources outside the agreement,
    which are independent of it and so carry more evidence than a supporting re-read."""
    sup = {str(e) for r in support_roots(task) if r != "?" for e in as_set(r)}
    out = Counter(task["checks"][c] for c in done
                  if c.startswith("refresh:") and c.split(":", 1)[1] not in sup)
    return lineage_features(task, done) + (out[True], out[False])


def blind_features(task: dict, done: list[str]) -> tuple:
    return (len(task["support"]), task["n"]) + _outcomes(task, done)


def as_set(r) -> frozenset:
    """A root is one source id, or a set of them when the log shows an answer resting on
    several sources (e.g. a relay of a relay, or an agent that saw its peers)."""
    return frozenset(r) if isinstance(r, (set, frozenset, list, tuple)) else frozenset([r])


def independent_sources(roots: list) -> int:
    """Connected components of the supporters' root sets: two answers that share any
    source are not independent evidence."""
    comps: list[set] = []
    for r in map(as_set, roots):
        hit = [c for c in comps if c & r]
        merged = set(r).union(*hit)
        comps = [c for c in comps if not c & r] + [merged]
    return len(comps)


def lineage_features(task: dict, done: list[str], completion: str = PESSIMISTIC) -> tuple:
    roots = support_roots(task, completion)
    known = [r for r in roots if r != "?"]
    # pessimistic: an unknown root may be one of the known ones, so it adds no source
    # (never over-count independence), but nothing verifies it either
    sources = max(1, independent_sources(known)) if "?" in roots else independent_sources(roots)
    fresh = {c.split(":", 1)[1] for c in done if c.startswith("refresh:") and task["checks"][c]}
    unverified = len({e for r in roots for e in as_set(r) if str(e) not in fresh})
    return (len(task["support"]), task["n"], sources, unverified) + _outcomes(task, done)


@dataclass
class Gate:
    name: str
    order: Callable[[dict], list[str]]
    features: Callable[[dict, list[str]], tuple]
    budget: int = 1

    def stages(self, task: dict) -> list[tuple]:
        """Feature vectors at 0, 1, ... checks (as far as the budget and checks allow)."""
        plan = self.order(task)[: self.budget]
        return [self.features(task, plan[:t]) for t in range(len(plan) + 1)]


class CellScore:
    """P(invalid | feature cell), estimated on training tasks; an unseen cell backs
    off to its prefix cells and finally to the base rate (shrinkage weight m)."""

    def __init__(self, m: float = 5.0):
        self.m, self.n, self.k = m, defaultdict(int), defaultdict(int)

    def fit(self, rows: list[tuple[tuple, bool]]) -> "CellScore":
        for x, y in rows:
            for j in range(len(x) + 1):
                self.n[x[:j]] += 1
                self.k[x[:j]] += y
        return self

    def __call__(self, x: tuple) -> float:
        est = self.k[()] / max(self.n[()], 1)
        for j in range(1, len(x) + 1):
            n = self.n.get(x[:j], 0)
            if n == 0:
                break
            est = (self.k[x[:j]] + self.m * est) / (n + self.m)
        return est


def fit(gate: Gate, train: list[dict], score=None) -> Callable[[tuple], float]:
    score = score or CellScore()
    return score.fit([(x, t["invalid"]) for t in train for x in gate.stages(t)])


def trace(gate: Gate, score, task: dict) -> list[float]:
    return [score(x) for x in gate.stages(task)]


def calibrate(scores: list[list[float]], invalid: list[bool], alpha: float,
              groups: list | None = None) -> float:
    """Largest threshold whose conformal bound (sum of losses + 1) / (n + 1) is <= alpha.
    With groups (e.g. several tasks built from one question), the exchangeable unit is
    the group and its loss is the mean over its tasks; n is the number of groups.
    Returns -inf (never commit) if even zero commits cannot meet it."""
    groups = groups if groups is not None else list(range(len(scores)))
    size = Counter(groups)
    n, lam = len(size), float("-inf")
    if 1 / (n + 1) > alpha:
        return lam
    first = sorted((min(s), bad / size[g]) for s, bad, g in zip(scores, invalid, groups))
    losses = 0.0
    for i, (c, w) in enumerate(first):
        losses += w
        if i + 1 < len(first) and first[i + 1][0] == c:
            continue
        if (losses + 1) / (n + 1) > alpha + 1e-12:
            break
        lam = c
    return lam


def run(scores: list[float], lam: float) -> tuple[bool, int]:
    """(committed, checks bought): commit at the first stage whose score is <= lam."""
    for t, s in enumerate(scores):
        if s <= lam:
            return True, t
    return False, len(scores) - 1


TIE = 1e-9  # far below any gap between cell scores


def evaluate(gate: Gate, train: list[dict], cal: list[dict], test: list[dict],
             alpha: float, tiebreak: bool = True, seed: int = 0) -> dict:
    """Rates are averaged per group (task key "q") when tasks carry one, matching the
    unit the guarantee is stated for; otherwise per task.

    tiebreak: add an independent uniform jitter (one draw per task, below any gap
    between scores) so the threshold can split a score cell. Without it a coarse score
    commits a whole cell or none of it, which penalizes coarse (e.g. lineage-blind)
    scores for granularity rather than information. The jitter is independent of
    validity, so the guarantee is unchanged."""
    import random
    rng = random.Random(seed)
    score = fit(gate, train)
    jit = lambda: TIE * rng.random() if tiebreak else 0.0
    def tr(t):
        u = jit()
        return [x + u for x in trace(gate, score, t)]
    groups = [t.get("q", i) for i, t in enumerate(cal)]
    lam = calibrate([tr(t) for t in cal], [t["invalid"] for t in cal], alpha, groups)
    res = [run(tr(t), lam) + (t["invalid"],) for t in test]
    single = [r for r, t in zip(res, test) if r[0] and independent_sources(support_roots(t)) == 1]
    return {"gate": gate.name, "budget": gate.budget, "alpha": alpha, "threshold": lam,
            **rates(res, [t.get("q", i) for i, t in enumerate(test)]),
            # selective risk among commits whose agreement rests on one source
            "single_source_commits": len(single),
            "single_source_invalid": sum(b for _, _, b in single) / len(single) if single else float("nan")}


def rates(res: list[tuple[bool, int, bool]], groups: list) -> dict:
    by: dict = defaultdict(list)
    for r, g in zip(res, groups):
        by[g].append(r)
    avg = lambda f: sum(sum(f(*r) for r in rs) / len(rs) for rs in by.values()) / len(by)
    commit = avg(lambda c, k, b: c)
    return {"invalid_commit": avg(lambda c, k, b: c and b), "commit": commit,
            "checks": avg(lambda c, k, b: k),
            "checks_per_commit": avg(lambda c, k, b: k if c else 0) / commit if commit else float("nan")}


def unguarded(test: list[dict], min_support: float = 0.5) -> dict:
    """Commit whenever a majority agrees: no checks, no guarantee."""
    res = [(len(t["support"]) > min_support * t["n"], 0, t["invalid"]) for t in test]
    return {"gate": "majority vote", "budget": 0, "alpha": None, "threshold": None,
            **rates(res, [t.get("q", i) for i, t in enumerate(test)])}
