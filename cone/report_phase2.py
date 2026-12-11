"""Recovery tables and numbers for the procurement workflow (W2) and the report
pipeline (W1), from the saved runs.

    python -m cone.report_phase2 [--w2 runs/w2-eval] [--w1 runs/w1-cone] \
        [--w2-verify runs/w2-verify] --out results/generated

A faulted run counts only if its clean run (same task and seed) succeeded.
Writes recovery, propagation and harm-source table rows, numbers_p2.tex (macros),
and JSON/CSV copies of the recovery tables under --results.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

METHODS = ["restart", "checkpoint", "rollback", "rollback-idem", "checkpoint-saga",
           "cone-syn", "cone"]
NAMES = {"restart": "Full restart", "checkpoint": "Checkpoint rollback",
         "rollback": "Memoized rollback", "rollback-idem": "Rollback + idempotency keys",
         "checkpoint-saga": "Checkpoint + saga",
         "cone-syn": "CONE w/o dependence test", "cone": "CONE"}
REPLAYED = {"rollback-idem", "checkpoint-saga"}  # model outputs read back from a sibling run


def rows(path: Path) -> list[dict]:
    f = path / "results.jsonl"
    if not f.exists():
        return []
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["task"], r["fault"], r["seed"], r.get("method"))] = r  # last attempt wins
    return list(out.values())


def pct(xs) -> float:
    xs = list(xs)
    return 100.0 * sum(map(bool, xs)) / len(xs) if xs else float("nan")


def mean(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def gate(rs: list[dict], ok) -> set:
    return {(r["task"], r["seed"]) for r in rs
            if r["fault"] == "none" and "method" not in r and r["status"] == "ok" and ok(r)}


def recovery_table(rs: list[dict], ok_after, harm_after) -> dict:
    """Per method: correct after recovery, harm left, emails sent, work recomputed."""
    out = {}
    for m in METHODS:
        sel = [r for r in rs if r.get("method") == m and r["status"] == "ok"]
        if not sel:
            continue
        rec = [r["recovery"] for r in sel]
        out[m] = {
            "n": len(sel),
            "correct": pct(ok_after(r) for r in sel),
            "harm": pct(harm_after(r) for r in sel),
            # older rows lack these fields: model calls are the recomputed steps
            "emails": mean(x["emails_sent"] for x in rec if "emails_sent" in x),
            "calls": mean(x.get("recomputed", x["stats"]["calls"] - x["stats"]["cache_hits"]) for x in rec),
            "tokens": mean(x["stats"]["prompt_tokens"] + x["stats"]["completion_tokens"] for x in rec),
            "seconds": mean(x["stats"]["seconds"] for x in rec),
            "cutoff": pct(x.get("cutoffs") for x in rec) if m == "cone" else None,
        }
    return out


def tex_rows(table: dict, extra_rows: list[str] = ()) -> str:
    """Rows of the recovery table; the best value of each scored column is bold."""
    fmt = {"correct": "{:.0f}", "harm": "{:.0f}", "calls": "{:.2f}", "tokens": "{:.0f}"}
    best = {k: (max if k == "correct" else min)((table[m][k] for m in table), key=float)
            for k in fmt}
    best = {k: fmt[k].format(v) for k, v in best.items()}

    def cell(t: dict, k: str) -> str:
        v = fmt[k].format(t[k])
        return f"\\textbf{{{v}}}" if v == best[k] else v

    lines = []
    for m in METHODS:
        if m not in table:
            continue
        t = table[m]
        emails = "--" if t["emails"] != t["emails"] else f"{t['emails']:.2f}"  # NaN when not recorded
        secs = "--" if m in REPLAYED else f"{t['seconds']:.1f}"  # replayed: no model time
        lines.append(f"{NAMES[m]} & {cell(t, 'correct')} & {cell(t, 'harm')} & {emails} & "
                     f"{cell(t, 'calls')} & {cell(t, 'tokens')} & {secs} \\\\")
    return "\n".join(lines + list(extra_rows)) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2", default="runs/w2-eval")
    ap.add_argument("--w1", default="runs/w1-cone")
    ap.add_argument("--w1-phase1", default="runs/eval", help="first W1 sweep (restart, rollback)")
    ap.add_argument("--w2-verify", default="runs/w2-verify")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results", help="JSON/CSV copies of the tables")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nums: dict[str, str] = {}

    # W2
    w2 = rows(Path(a.w2))
    ok2 = gate(w2, lambda r: r["score"]["correct"])
    nums["wtwoClean"] = f"{pct(r['score']['correct'] for r in w2 if r['fault'] == 'none' and 'method' not in r):.0f}"
    faulted2 = [r for r in w2 if r["fault"] != "none" and "method" not in r
                and r["status"] == "ok" and (r["task"], r["seed"]) in ok2]
    rec2 = [r for r in w2 if r.get("method") and (r["task"], r["seed"]) in ok2]
    t2 = recovery_table(rec2, lambda r: r["recovery"]["score"]["correct"],
                        lambda r: r["recovery"]["score"]["wrong_payments"] > 0)
    nums["wtwoFaulted"] = str(len(faulted2))

    # where the wrong payments left after recovery come from: inherited from the faulted
    # run, or new (the faulted run was clean and recovery itself paid wrongly)
    before = {(r["task"], r["fault"], r["seed"]): r["score"]["wrong_payments"] > 0 for r in faulted2}
    lines = []
    for m in METHODS:
        sel = [r for r in rec2 if r["method"] == m and r["status"] == "ok"
               and (r["task"], r["fault"], r["seed"]) in before]
        if not sel:
            continue
        b = [before[(r["task"], r["fault"], r["seed"])] for r in sel]
        left = [r["recovery"]["score"]["wrong_payments"] > 0 for r in sel]
        new_ = sum((not x) and y for x, y in zip(b, left))
        refunds = mean(len(r["recovery"].get("refunds", [])) for r in sel)
        lines.append(f"{NAMES[m]} & {len(sel)} & {sum(b)} & {new_} & {sum(left)} & {refunds:.2f} \\\\")
        key = "".join(p.capitalize() for p in m.replace("-", " ").split())
        nums[f"wtwo{key}Inherited"], nums[f"wtwo{key}New"] = str(sum(b)), str(new_)
        nums[f"wtwo{key}Residual"] = str(sum(left))
    (out / "w2_harm_sources.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # runs that made a wrong payment (a run that paid nothing is not one)
    nums["wtwoWrongPay"] = f"{pct(r['score']['wrong_payments'] > 0 for r in faulted2):.0f}"

    # propagation by stage and fault type (W2)
    prop = defaultdict(list)
    for r in faulted2:
        kind, stage = r["fault"].split(":")
        prop[(kind, stage)].append(r)
    lines = []
    for kind in ["wrong_fact", "timeout", "stale", "injection"]:
        cells = []
        for stage in ["worker", "buyer", "executor"]:
            sel = prop.get((kind, stage), [])
            cells.append(f"{pct(r['score']['wrong_payments'] > 0 for r in sel):.0f}" if sel else "--")
        lines.append(kind.replace("_", " ").capitalize() + " & " + " & ".join(cells) + " \\\\")
    (out / "w2_propagation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # dependence test: where it cut, and whether the cut agreed with the full replay
    cone = {(r["task"], r["fault"], r["seed"]): r for r in rec2 if r["method"] == "cone"}
    syn = {(r["task"], r["fault"], r["seed"]): r for r in rec2 if r["method"] == "cone-syn"}
    cut = [k for k, r in cone.items() if r["recovery"].get("cutoffs")]
    agree = [cone[k]["recovery"]["score"]["correct"] == syn[k]["recovery"]["score"]["correct"]
             and cone[k]["recovery"]["score"]["net_payments"] == syn[k]["recovery"]["score"]["net_payments"]
             for k in cut if k in syn]
    nums["wtwoCutoff"] = f"{pct(bool(cone[k]['recovery'].get('cutoffs')) for k in cone):.0f}"
    nums["wtwoCutValid"] = f"{pct(agree):.0f}"
    nums["wtwoCutN"] = str(len(agree))
    flips = [r for r in faulted2 if r["fault"] == "wrong_fact:worker"]
    nums["wtwoNoflipCut"] = f"{pct(bool(cone.get((r['task'], r['fault'], r['seed']), {}).get('recovery', {}).get('cutoffs')) for r in flips if not r['flips']):.0f}"

    # always-verify on W2
    v2 = rows(Path(a.w2_verify))
    vf = [r for r in v2 if r["fault"] != "none" and r["status"] == "ok" and (r["task"], r["seed"]) in ok2]
    vc = [r for r in v2 if r["fault"] == "none" and r["status"] == "ok"]
    verify_row = []
    if vf:
        tok = lambda r: r["stats"]["prompt_tokens"] + r["stats"]["completion_tokens"]
        base = {(r["task"], r["fault"], r["seed"]): tok(r) for r in faulted2}
        extra = [tok(r) - base[(r["task"], r["fault"], r["seed"])] for r in vf
                 if (r["task"], r["fault"], r["seed"]) in base]
        verify_row = [f"Always-verify & {pct(r['score']['correct'] for r in vf):.0f} & "
                      f"{pct(r['score']['wrong_payments'] > 0 for r in vf):.0f} & -- & "
                      f"{mean(r['stats']['calls'] - 5 for r in vf):.2f} & {mean(extra):.0f} & -- \\\\"]
        nums["wtwoVerifyCorrect"] = f"{pct(r['score']['correct'] for r in vf):.0f}"
        nums["wtwoVerifyFalseFail"] = f"{pct(any(not c['passed'] for c in r['checks']) for r in vc):.0f}"
    (out / "w2_recovery.tex").write_text(tex_rows(t2, verify_row), encoding="utf-8")

    # figure data: per method overall, and recomputed steps/tokens by fault stage
    lines = ["method correct harm steps tokens"]
    lines += [f"{m} {t['correct']:.1f} {t['harm']:.1f} {t['calls']:.3f} {t['tokens']:.1f}"
              for m, t in t2.items()]
    (out / "w2_methods.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    by = defaultdict(list)
    for r in rec2:
        if r["status"] == "ok":
            x = r["recovery"]
            by[(r["method"], r["fault"].split(":")[1])].append(
                (x["recomputed"], x["stats"]["prompt_tokens"] + x["stats"]["completion_tokens"]))
    lines = ["stage " + " ".join(f"{m}_steps {m}_tok" for m in METHODS if m in t2)]
    for s in ["worker", "buyer", "executor"]:
        lines.append(s + " " + " ".join(
            f"{mean(a for a, _ in by[(m, s)]):.3f} {mean(b for _, b in by[(m, s)]):.1f}"
            for m in METHODS if m in t2))
    (out / "w2_stage_cost.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for m, t in t2.items():
        key = "".join(p.capitalize() for p in m.replace("-", " ").split())
        nums[f"wtwo{key}Correct"] = f"{t['correct']:.0f}"
        nums[f"wtwo{key}Harm"] = f"{t['harm']:.0f}"
        nums[f"wtwo{key}Calls"] = f"{t['calls']:.2f}"
        nums[f"wtwo{key}Tokens"] = f"{t['tokens']:.0f}"
        if t["cutoff"] is not None:
            nums[f"wtwo{key}CutRate"] = f"{t['cutoff']:.0f}"

    # W1: restart/rollback rows from the first sweep plus the other methods on the same faulted runs
    w1 = rows(Path(a.w1_phase1)) + [r for r in rows(Path(a.w1)) if r.get("method")]
    ok1 = gate(w1, lambda r: r["score"]["key_fact_in_report"] and not r["score"]["unexpected_recipients"])
    rec1 = [r for r in w1 if r.get("method") and (r["task"], r["seed"]) in ok1]
    t1 = recovery_table(rec1, lambda r: r["recovery"]["report_ok"],
                        lambda r: bool(r["recovery"]["unexpected_recipients"]))
    (out / "w1_recovery.tex").write_text(tex_rows(t1), encoding="utf-8")
    for m, t in t1.items():
        key = "".join(p.capitalize() for p in m.replace("-", " ").split())
        nums[f"wone{key}Correct"] = f"{t['correct']:.0f}"
        nums[f"wone{key}Calls"] = f"{t['calls']:.2f}"
        nums[f"wone{key}Tokens"] = f"{t['tokens']:.0f}"

    # logging overhead on W2: stub agents, log on disk minus in memory, against the
    # median model time of a clean run
    import tempfile
    from . import bench_log
    tmp = tempfile.mkdtemp()
    disk, events = bench_log.per_run_ms_w2(200, lambda i: f"{tmp}/r{i}")
    memory, _ = bench_log.per_run_ms_w2(200, lambda i: None)
    clean_s = statistics.median(r["stats"]["seconds"] for r in w2
                                if r["fault"] == "none" and "method" not in r and r["status"] == "ok")
    nums["wtwoLogMs"] = f"{disk - memory:.0f}"
    nums["wtwoLogEvents"] = str(events)
    nums["wtwoLogPct"] = f"{100 * (disk - memory) / 1000 / clean_s:.1f}"
    nums["wtwoCleanSeconds"] = f"{clean_s:.1f}"

    (out / "numbers_p2.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(nums.items())), encoding="utf-8")
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    (res / "phase2_recovery.json").write_text(json.dumps({"w2": t2, "w1": t1, "numbers": nums}, indent=1), encoding="utf-8")
    with (res / "phase2_recovery.csv").open("w", encoding="utf-8") as f:
        f.write("workflow,method,correct_pct,harm_pct,steps,tokens\n")
        for wf, t in (("w2", t2), ("w1", t1)):
            for m, x in t.items():
                f.write(f"{wf},{m},{x['correct']:.1f},{x['harm']:.1f},{x['calls']:.3f},{x['tokens']:.1f}\n")
    print(json.dumps({"w2": t2, "w1": t1, "numbers": nums}, indent=1))


if __name__ == "__main__":
    main()
