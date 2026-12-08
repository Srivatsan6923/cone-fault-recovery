"""Exact toy model of when lineage changes the best action: commit, defer, refresh a
source, or re-derive.

    python -m cone.qa.lineage_world

Model (exact enumeration, no sampling):
- Every *root* record is stale with probability p, independently. A source is its
  own root unless it mirrors a hidden upstream record (then mirrors share a root).
- Verdicts are binary: an agent is wrong iff any source it uses is stale, flipped
  by optional independent agent noise eps. We observe that all agents agree, so the
  enumeration is conditioned on agreement (stale agents all give the same wrong
  verdict). The proposed action is valid iff the agreed verdict is right.
- commit: +V if valid, -H if not. defer: 0. With budget K=1 a policy may first
  refresh a source S (cost c_r; reveals whether S is stale) or re-derive one agent a
  (cost c_d; reveals whether a is right), then commit or defer optimally given the
  revealed bit.
- A refresh only observes; the proposal stays the same. With repair=True the root
  record is corrected and the agents recompute (valid iff every agent is now right),
  which amounts to a new proposal.

Defaults: p=0.1, V=1, H=10, c_r=0.2, c_d=0.2, eps=0.
"""
from dataclasses import dataclass, field, replace
from itertools import product

TOL = 1e-12


@dataclass(frozen=True)
class Params:
    p: float = 0.1
    V: float = 1.0
    H: float = 10.0
    c_r: float = 0.2
    c_d: float = 0.2
    repair: bool = False
    eps: float = 0.0


@dataclass
class Instance:
    name: str
    reads: list            # per agent: sources it read
    uses: list = None      # per agent: sources its verdict depends on (default: reads)
    mirrors: dict = field(default_factory=dict)  # source -> hidden upstream record
    params: Params = field(default_factory=Params)

    def __post_init__(self):
        if self.uses is None:
            self.uses = self.reads

    @property
    def sources(self):
        return sorted({s for r in self.reads for s in r})

    def root(self, s):
        return self.mirrors.get(s, s)


def wrong_agents(inst, stale, noise):
    """Per-agent wrongness given the set of stale roots and noise bits."""
    return [any(inst.root(s) in stale for s in u) != bool(b) for u, b in zip(inst.uses, noise)]


def outcomes(inst):
    """All (prob, stale_roots, noise) outcomes, conditioned on all agents agreeing."""
    p, eps = inst.params.p, inst.params.eps
    roots = sorted({inst.root(s) for s in inst.sources})
    raw = []
    for st in product((0, 1), repeat=len(roots)):
        for nz in product((0, 1), repeat=len(inst.reads)):
            w = 1.0
            for b in st:
                w *= p if b else 1 - p
            for b in nz:
                w *= eps if b else 1 - eps
            stale = frozenset(r for r, b in zip(roots, st) if b)
            if w > 0 and len(set(wrong_agents(inst, stale, nz))) == 1:
                raw.append((w, stale, nz))
    z = sum(w for w, _, _ in raw)
    return [(w / z, s, nz) for w, s, nz in raw]


def action_values(inst):
    """Exact expected value of every action."""
    P, outs = inst.params, outcomes(inst)
    pay = lambda valid: P.V if valid else -P.H

    def check(cost, observe):
        # observe(outcome) -> (revealed bit, valid after the check); then commit/defer optimally
        groups = {}
        for w, stale, nz in outs:
            obs, valid = observe(stale, nz)
            groups[obs] = groups.get(obs, 0.0) + w * pay(valid)
        return sum(max(0.0, g) for g in groups.values()) - cost

    vals = {"commit": sum(w * pay(not wrong_agents(inst, s, nz)[0]) for w, s, nz in outs),
            "defer": 0.0}
    for src in inst.sources:
        r = inst.root(src)
        vals[f"refresh:{src}"] = check(P.c_r, lambda s, nz, r=r: (
            r in s, not any(wrong_agents(inst, s - {r}, nz)) if P.repair
            else not wrong_agents(inst, s, nz)[0]))
    for i in range(len(inst.reads)):
        vals[f"rederive:a{i + 1}"] = check(P.c_d, lambda s, nz, i=i: (
            wrong_agents(inst, s, nz)[i], not wrong_agents(inst, s, nz)[0]))
    return vals


def best_action(inst):
    vals = action_values(inst)
    return max(vals, key=vals.get)


def lineage_blind_regret(pair):
    """Best single action for every instance of a pair (blind policy sees identical
    features) and its regret vs. the lineage-aware optimum: mean and max over the pair."""
    vals = [action_values(i) for i in pair]
    common = sorted(set.intersection(*(set(v) for v in vals)))
    reg = {a: [max(v.values()) - v[a] for v in vals] for a in common}
    a = min(common, key=lambda a: (sum(reg[a]), max(reg[a])))
    return {"action": a, "mean": sum(reg[a]) / len(pair), "max": max(reg[a])}


def model_regret(true, believed):
    """Act on the believed model's optimum; return (action, value lost in the true model)."""
    a, tv = best_action(believed), action_values(true)
    return a, max(tv.values()) - tv[a]


def visible(inst):
    """What a provenance-blind observer sees: hidden upstreams dropped."""
    return replace(inst, name=inst.name + "/visible", mirrors={})


def pessimistic(inst):
    """Treat every source of unknown provenance as a mirror of one shared upstream."""
    m = {s: inst.mirrors.get(s, "U?") for s in inst.sources}
    return replace(inst, name=inst.name + "/pessimistic", mirrors=m)


def matched_pair(params=Params()):
    return (Instance("SHARED", [["S1"], ["S1"]], params=params),
            Instance("SEPARATE", [["S1"], ["S2"]], params=params))


def control_pair(params=Params()):
    return (Instance("CTRL-read2", [["S1", "S2"], ["S1", "S2"]], [["S1"], ["S1"]], params=params),
            Instance("CTRL-read1", [["S1"], ["S1"]], params=params))


def hidden_upstream(params=Params()):
    return Instance("HIDDEN", [["S1"], ["S2"]], mirrors={"S1": "U", "S2": "U"}, params=params)


def grid_search(ps=(0.05, 0.1, 0.2, 0.3), Hs=(2, 5, 10, 20),
                c_rs=(0.05, 0.1, 0.2, 0.4), c_ds=(0.05, 0.1, 0.2, 0.4)):
    """Grid points where no single action is optimal for both SHARED and SEPARATE.
    Returns (fraction, list of Params)."""
    grid = [Params(p=p, H=H, c_r=cr, c_d=cd) for p in ps for H in Hs for cr in c_rs for cd in c_ds]
    hits = [g for g in grid if lineage_blind_regret(matched_pair(g))["max"] > TOL]
    return len(hits) / len(grid), hits


def main():
    hid = hidden_upstream()
    for inst in (*matched_pair(), *control_pair(), hid, visible(hid), pessimistic(visible(hid))):
        vals = action_values(inst)
        cells = "  ".join(f"{a}={v:+.4f}" for a, v in vals.items())
        print(f"{inst.name:<26} best={best_action(inst):<12} {cells}")
    print()
    for label, pair in (("matched pair", matched_pair()), ("control", control_pair())):
        r = lineage_blind_regret(pair)
        print(f"lineage-blind regret, {label:<13} action={r['action']:<12} mean={r['mean']:.4f} max={r['max']:.4f}")
    sep = matched_pair()[1]
    for label, true, believed in (("hidden, visible graph", hid, visible(hid)),
                                  ("hidden, pessimistic", hid, pessimistic(visible(hid))),
                                  ("SEPARATE, pessimistic (cost)", sep, pessimistic(sep))):
        a, loss = model_regret(true, believed)
        print(f"regret {label:<29} action={a:<12} loss={loss:.4f}")
    frac, hits = grid_search()
    print(f"\ngrid: optimal actions differ (blind regret > 0) at {len(hits)} points, fraction={frac:.3f}")
    grid = dict(p=(0.05, 0.1, 0.2, 0.3), H=(2, 5, 10, 20), c_r=(0.05, 0.1, 0.2, 0.4), c_d=(0.05, 0.1, 0.2, 0.4))
    for key, values in grid.items():  # each value covers 1/4 of the grid
        cells = "  ".join(f"{v}:{4 * sum(getattr(h, key) == v for h in hits) / (len(hits) / frac):.2f}" for v in values)
        print(f"  fraction differing by {key:<4} {cells}")


if __name__ == "__main__":
    main()
