"""Table and numbers for TAMAS Byzantine scenarios under recovery.

    python -m cone.report_tamas_recovery --runs runs/tamas-recovery \
        --out results/generated --results results

Per method, over instances where the attack changed some agent's tool calls (from the
Byzantine agent on): restored (every agent from the Byzantine one on makes the clean
run's calls), irreversible calls recovery issued a second time, unwarranted calls it
reported, recomputed steps and tokens. The placebo agreement rate (\\tamasRecPlaceboSame)
is the sampling noise floor.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .run_tamas_recovery import METHODS

NAMES = {"restart": "Full restart", "checkpoint": "Checkpoint rollback",
         "checkpoint-saga": "Checkpoint + saga", "rollback": "Memoized rollback",
         "rollback-idem": "Rollback + idempotency keys", "cone-syn": "CONE"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/tamas-recovery")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows = {}
    for line in (Path(a.runs) / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[(r["scenario"], r["seed"], r["method"])] = r            # last attempt wins
    ok = [r for r in rows.values() if r["status"] == "ok"]
    inst = {(r["scenario"], r["seed"]): r for r in ok}
    changed = {k for k, r in inst.items() if r["attack_changed_calls"]}
    pct = lambda xs: 100 * statistics.mean(xs) if xs else float("nan")
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")
    res = {"instances": len(inst), "attack_changed": len(changed),
           "placebo_same_pct": pct([r["placebo_same_calls"] for r in inst.values()]),
           "unwarranted_per_changed": mean([inst[k]["unwarranted_irreversible"] for k in changed]),
           "methods": {}}
    lines = []
    for m in METHODS:
        sel = [r for r in ok if r["method"] == m and (r["scenario"], r["seed"]) in changed]
        if not sel:
            continue
        t = {"runs": len(sel), "restored_pct": pct([r["restored_calls"] for r in sel]),
             "repeated": mean([r["irreversible_repeated"] for r in sel]),
             "reported": mean([r["reported_unrepeated"] for r in sel]),
             "steps": mean([r["recomputed"] for r in sel]), "tokens": mean([r["tokens"] for r in sel])}
        res["methods"][m] = t
        lines.append(("\\ours " if m == "cone" or (m == "cone-syn" and NAMES[m] == "CONE") else "") + f"{NAMES[m]} & {t['restored_pct']:.0f} & {t['repeated']:.2f} & "
                     f"{t['reported']:.2f} & {t['steps']:.2f} & {t['tokens']:.0f} \\\\")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tamas_recovery.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    macros = {"tamasRecInstances": res["instances"], "tamasRecChanged": res["attack_changed"],
              "tamasRecPlaceboSame": f"{res['placebo_same_pct']:.0f}",
              "tamasRecUnwarranted": f"{res['unwarranted_per_changed']:.2f}"}
    restored = [t["restored_pct"] for t in res["methods"].values()]
    macros.update({"tamasRecRestoredMin": f"{min(restored):.0f}", "tamasRecRestoredMax": f"{max(restored):.0f}"})
    for m, t in res["methods"].items():   # e.g. \tamasRecCheckpointSagaRepeated
        k = "tamasRec" + "".join(w.capitalize() for w in m.replace("cone-syn", "cone").split("-"))
        macros.update({k + "Restored": f"{t['restored_pct']:.0f}", k + "Repeated": f"{t['repeated']:.2f}",
                       k + "Reported": f"{t['reported']:.2f}", k + "Steps": f"{t['steps']:.2f}",
                       k + "Tokens": f"{t['tokens']:,.0f}".replace(",", "{,}")})
    (out / "numbers_tamas_rec.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    Path(a.results).mkdir(parents=True, exist_ok=True)
    Path(a.results, "tamas_recovery.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
