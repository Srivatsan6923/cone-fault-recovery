"""Paper figures (300 dpi PDF and PNG) from the generated tables and results/.

    python -m cone.figures --gen results/generated --results results --out results/figures
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito, colourblind-safe
C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
     "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
COL_W = 3.375  # inches: (7 in - 0.25 in) / 2
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def macros(gen: Path) -> dict:
    txt = (gen / "numbers_p2.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", txt))


def stage_cost(gen: Path, out: Path) -> None:
    """Recomputed tokens per recovery by the stage of the fault."""
    rows = [l.split() for l in (gen / "w2_stage_cost.dat").read_text(encoding="utf-8").splitlines()]
    head, data = rows[0], {r[0]: r[1:] for r in rows[1:]}
    tok = lambda m, s: float(data[s][head.index(f"{m}_tok") - 1])
    methods = [("restart", "full restart", C["grey"]),
               ("checkpoint-saga", "checkpoint (+ saga)", C["orange"]),
               ("rollback", "memoized rollback (+ keys, CONE w/o test)", C["sky"]),
               ("cone", "CONE", C["blue"])]
    stages = ["worker", "buyer", "executor"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    w = 0.2
    for k, (m, label, col) in enumerate(methods):
        xs = [i + (k - 1.5) * w for i in range(3)]
        ys = [tok(m, s) for s in stages]
        ax.bar(xs, ys, w, label=label, color=col, edgecolor="black", linewidth=0.4)
        # label only the worker stage: at the buyer and executor the bars are equal
        ax.text(xs[0], ys[0] + 15, f"{ys[0]:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(3), ["fault at a worker", "at the buyer", "at the executor"])
    ax.set_ylabel("tokens per recovery")
    ax.set_ylim(0, 1150)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=0.8)
    save(fig, out, "stage_cost")


def harm_sources(gen: Path, out: Path) -> None:
    """Runs left with a wrong payment after recovery, split by where it came from."""
    n = macros(gen)
    methods = [("Restart", "restart"), ("Checkpoint", "checkpoint"), ("Rollback", "memoized rollback"),
               ("RollbackIdem", "rollback + keys"), ("CheckpointSaga", "checkpoint + saga"),
               ("ConeSyn", "CONE w/o test"), ("Cone", "CONE")]
    total = int(n["wtwoFaulted"])
    inh = [100 * (int(n[f"wtwo{k}Residual"]) - int(n[f"wtwo{k}New"])) / total for k, _ in methods]
    new = [100 * int(n[f"wtwo{k}New"]) / total for k, _ in methods]
    fig, ax = plt.subplots(figsize=(COL_W, 1.75))
    xs = range(len(methods))
    ax.bar(xs, inh, 0.6, color=C["red"], edgecolor="black", linewidth=0.4,
           label="inherited from the faulty run")
    ax.bar(xs, new, 0.6, bottom=inh, color=C["yellow"], edgecolor="black", linewidth=0.4,
           label="new: recovery paid again", hatch="///")
    for x, a, b in zip(xs, inh, new):
        ax.text(x, a + b + 2, f"{a + b:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(list(xs), [l for _, l in methods], fontsize=6.5, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylabel("runs with wrong payment (%)")
    ax.set_ylim(0, 110)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=1, handlelength=1.2)
    save(fig, out, "harm_sources")


def gate_detection(res: Path, out: Path) -> None:
    """Missed faults against false holds, per method, one marker per model."""
    f = res / "gate_detection.json"
    if not f.exists():
        print("skip gate figure: no", f)
        return
    d = json.loads(f.read_text(encoding="utf-8"))
    methods = [("majority vote | bNone", "majority vote", C["grey"], "o"),
               ("lineage-blind gate | b0", "blind gate, no check", C["orange"], "s"),
               ("lineage-aware gate | b0", "lineage gate, no check", C["sky"], "^"),
               ("lineage-aware gate | b1", "lineage gate, one check", C["blue"], "D")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for key, label, col, mk in methods:
        pts = [(r["cells"][key]["false_hold%"], r["cells"][key]["missed%"]) for r in d.values()]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=col, marker=mk,
                   edgecolor="black", linewidth=0.4, label=label, zorder=3)
    ax.set_xlabel("false holds: valid answers held (%)")
    ax.set_ylabel("missed faults: invalid\nanswers committed (%)")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 95)
    ax.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.3)
    save(fig, out, "gate_detection")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="results/generated")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage_cost(Path(a.gen), out)
    harm_sources(Path(a.gen), out)
    gate_detection(Path(a.results), out)


if __name__ == "__main__":
    main()
