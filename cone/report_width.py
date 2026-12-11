"""Recovery cost against workflow width, from the scripts/run_width.sh runs.

    python -m cone.report_width --runs runs --gen results/generated \
        --results results --fig results/figures

A faulted run counts only if its clean run (same task and seed) succeeded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .figures import COL_W, C, plt, save
from .report_phase2 import gate, mean, pct, rows

WIDTHS = [3, 6, 12, 24]
METHODS = [("restart", "full restart", C["grey"], "o"),
           ("checkpoint-saga", "checkpoint + saga", C["orange"], "s"),
           ("cone-syn", "CONE w/o test", C["sky"], "^"),
           ("cone", "CONE", C["blue"], "D")]
WORD = {3: "Three", 6: "Six", 12: "Twelve", 24: "TwentyFour"}
KEY = {"restart": "Restart", "checkpoint-saga": "Saga", "cone-syn": "ConeSyn", "cone": "Cone"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--gen", default="results/generated")
    ap.add_argument("--results", default="results")
    ap.add_argument("--fig", default="results/figures")
    a = ap.parse_args()
    for d in (a.gen, a.results, a.fig):
        Path(d).mkdir(parents=True, exist_ok=True)
    table, nums = {}, {}
    for w in WIDTHS:
        rs = rows(Path(a.runs) / f"width-w{w}")
        if not rs:
            continue
        ok = gate(rs, lambda r: r["score"]["correct"])
        rec = [r for r in rs if r.get("method") and r["status"] == "ok" and (r["task"], r["seed"]) in ok]
        table[w] = {"clean_ok": len(ok), "clean": len([r for r in rs if r["fault"] == "none"])}
        for m, *_ in METHODS:
            sel = [r["recovery"] for r in rec if r["method"] == m]
            table[w][m] = {"n": len(sel),
                           "correct": pct(x["score"]["correct"] for x in sel),
                           "harm": pct(x["score"]["wrong_payments"] > 0 for x in sel),
                           "steps": mean(x["recomputed"] for x in sel),
                           "tokens": mean(x["stats"]["prompt_tokens"] + x["stats"]["completion_tokens"]
                                          for x in sel),
                           "cut": pct(x.get("cutoffs") for x in sel)}
            t = table[w][m]
            p = f"width{WORD[w]}{KEY[m]}"
            nums[p + "Correct"], nums[p + "Tokens"] = f"{t['correct']:.0f}", f"{t['tokens']:,.0f}"
            nums[p + "Steps"] = f"{t['steps']:.2f}"
        nums[f"width{WORD[w]}N"] = str(table[w]["cone"]["n"])
        nums[f"width{WORD[w]}Clean"] = f"{100 * len(ok) / table[w]['clean']:.0f}"
        s, c = table[w]["checkpoint-saga"]["tokens"], table[w]["cone"]["tokens"]
        nums[f"width{WORD[w]}Saving"] = f"{100 * (1 - c / s):.0f}"
        nums[f"width{WORD[w]}Ratio"] = f"{s / c:.1f}"
    Path(a.results, "width.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    Path(a.gen, "numbers_width.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(nums.items())), encoding="utf-8")

    ws = sorted(table)
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    for m, label, col, mk in METHODS:
        ax.plot(ws, [table[w][m]["tokens"] for w in ws], marker=mk, color=col, label=label,
                markeredgecolor="black", markeredgewidth=0.4, markersize=4, linewidth=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ws, [str(w) for w in ws])
    ax.minorticks_off()
    ax.set_xlabel("workers in the workflow (fault at one worker)")
    ax.set_ylabel("tokens per recovery")
    ax.set_ylim(0, None)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", handlelength=1.5)
    save(fig, Path(a.fig), "width_cost")
    for w in ws:
        print(w, table[w]["clean_ok"], "/", table[w]["clean"],
              {m: (t["n"], round(t["correct"]), round(t["steps"], 2), round(t["tokens"]))
               for m, t in table[w].items() if isinstance(t, dict)})


if __name__ == "__main__":
    main()
