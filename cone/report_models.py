"""Recovery on W2 for two models, side by side.

Reads the phase2_recovery.json that cone.report_phase2 writes for each model.

    python -m cone.report_models --a results/phase2_recovery.json \
        --b results/llama/phase2_recovery.json --out results/generated
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report_phase2 import METHODS, NAMES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first model (Qwen)")
    ap.add_argument("--b", required=True, help="second model (Llama)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qa = json.loads(Path(a.a).read_text(encoding="utf-8"))
    qb = json.loads(Path(a.b).read_text(encoding="utf-8"))
    ta, tb = qa["w2"], qb["w2"]
    lines = []
    for m in METHODS:
        if m in ta and m in tb:
            cells = [f"{t[m]['correct']:.0f} & {t[m]['harm']:.0f} & {t[m]['tokens']:.0f}" for t in (ta, tb)]
            lines.append(f"{NAMES[m]} & {cells[0]} & {cells[1]} \\\\")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "w2_models.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    nb = qb["numbers"]
    macros = {"llamaFaulted": nb["wtwoFaulted"], "llamaClean": nb["wtwoClean"],
              "llamaWrongPay": nb["wtwoWrongPay"], "llamaCutRate": nb.get("wtwoConeCutRate", "--"),
              "llamaCutN": nb["wtwoCutN"], "llamaCutValid": nb["wtwoCutValid"],
              "llamaRestartHarm": nb["wtwoRestartHarm"], "llamaConeCorrect": nb["wtwoConeCorrect"],
              "llamaRollbackIdemCorrect": nb.get("wtwoRollbackIdemCorrect", "--"),
              "llamaConeTokens": nb["wtwoConeTokens"], "llamaCheckpointSagaTokens": nb.get("wtwoCheckpointSagaTokens", "--"),
              "llamaRestartTokens": nb["wtwoRestartTokens"],
              "llamaVerifyCorrect": nb.get("wtwoVerifyCorrect", "--")}
    (out / "numbers_models.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
