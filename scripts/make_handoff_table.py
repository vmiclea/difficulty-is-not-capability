r"""Supplementary table: the information-transfer extension (docs/handoff_extension_protocol.md), from the frozen
results (outputs/results/cells.csv, rows handoff[...]). One row per task: the specialist, Gemini 2.5 Flash without
hand-off (A), with the specialist's answer (B) and with its answer and confidence (C); the paired changes B - A and
C - A; the fixed and broken masses (points; for accuracy tasks the shares of all items that the VLM fixes / breaks
relative to the specialist) and the agreement with the specialist, A -> B -> C.

Output: paper/supplementary/tab_s_handoff_tasks.tex

Usage:
    python scripts/make_handoff_table.py
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("CV-Bench depth order", "CV-Bench-3D", "Depth", "accuracy"),
         ("CV-Bench distance", "CV-Bench-3D", "Distance", "accuracy"),
         ("POPE (existence)", "POPE-adv", "eval", "accuracy"),
         ("D$^3$ (described objects)", "D3", "eval", "balanced"),
         ("GroundingME", "GroundingME", "eval", "balanced"),
         ("ReasonSeg (segmentation)", "ReasonSeg-val", "handoff run", "gIoU")]


def _num(x: str) -> float:
    return float(x) * 100


def _ci(r) -> str:
    return f"${_num(r['delta']):+.1f}$ [${_num(r['ci_lo']):+.1f}$, ${_num(r['ci_hi']):+.1f}$]"


def _terms(note: str) -> dict:
    """{'fixed': (A, X), 'broken': (A, X), 'agreement': (A, X)} from a row note."""
    out = {}
    for key in ("fixed", "broken"):
        m = re.search(rf"\b{key} ([\d.]+) -> ([\d.]+)", note)
        out[key] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"agreement with specialist ([\d.]+) -> ([\d.]+)", note)
    out["agreement"] = (float(m.group(1)), float(m.group(2)))
    return out


def main() -> None:
    with open(ROOT / "outputs" / "results" / "cells.csv") as f:
        rows = list(csv.DictReader(f))
    body = []
    for label, bench, subset, _metric in TASKS:
        get = {r["pipeline"]: r for r in rows if r["benchmark"] == bench and r["subset"] == subset}
        h = {c: get.get(f"handoff[gemini25_flash_t0 {c}]") for c in ("pred", "conf")}
        d = {c: get.get(f"handoff[gemini25_flash_t0 {c}] vs no hand-off") for c in ("pred", "conf")}
        if not all(h.values()) or not all(d.values()):
            continue
        spec = _num(h["conf"]["value"]) - _num(h["conf"]["delta"])
        plain = _num(d["conf"]["value"]) - _num(d["conf"]["delta"])
        t = {c: _terms(h[c]["note"]) for c in h}
        tri = {k: f"{100 * t['pred'][k][0]:.0f} / {100 * t['pred'][k][1]:.0f} / {100 * t['conf'][k][1]:.0f}"
               for k in ("fixed", "broken")}
        agree = f"{t['pred']['agreement'][0]:.2f} / {t['pred']['agreement'][1]:.2f} / {t['conf']['agreement'][1]:.2f}"
        body.append(f"{label} & {spec:.1f} & {plain:.1f} & {_num(h['pred']['value']):.1f} & "
                    f"{_num(h['conf']['value']):.1f} & {_ci(d['pred'])} & {_ci(d['conf'])} & {tri['fixed']} & "
                    f"{tri['broken']} & {agree} \\\\")
    tex = [r"\begin{table*}[htbp]", r"\centering", r"\small",
           r"\caption{Information transfer beyond recognition (Gemini~2.5 Flash, no thinking; protocol fixed "
           r"before the runs). A: the VLM alone (the cached answers); B: told the specialist's answer; C: told its "
           r"answer and confidence (CV-Bench: the relative difference of the two estimates; POPE, D$^3$, "
           r"GroundingME: presence probability calibrated on the calibration split; ReasonSeg: the detector score of the handed-off box). "
           r"Scores in points of the task metric; changes with 95\% paired bootstrap intervals (clustered by image "
           r"for POPE and D$^3$). Fixed and broken: the masses $E_w[(V-S)^+]$ and $E_w[(S-V)^+]$ relative to the "
           r"specialist (points; for accuracy, the share of all items the VLM fixes or breaks), A / B / C. "
           r"Agreement: share of inputs on which the VLM's answer matches the specialist's (boxes: same presence "
           r"decision and, if present, overlapping boxes at IoU $\ge 0.5$). ReasonSeg: specialist and all masks "
           r"recomputed in one run.}",
           r"\label{tab:s-handoff-tasks}", r"\begin{adjustbox}{max width=\textwidth}",
           r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
           r"Task & Specialist & A & B & C & B $-$ A & C $-$ A & Fixed (A/B/C) & Broken (A/B/C) & "
           r"Agreement (A/B/C) \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
           r"\end{table*}"]
    path = ROOT / "paper" / "supplementary" / "tab_s_handoff_tasks.tex"
    path.write_text("\n".join(tex) + "\n")
    print(f"{len(body)} tasks -> {path}")


if __name__ == "__main__":
    main()
