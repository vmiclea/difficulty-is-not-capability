r"""Supplementary tables: the information-transfer extension (docs/handoff_extension_protocol.md), from the frozen
results (outputs/results/cells.csv, rows handoff[...]).

Table S6, one row per task: the specialist, Gemini 2.5 Flash without hand-off (A), with the specialist's answer (B)
and with its answer and confidence (C); the paired changes B - A, C - A and C - B; the fixed and broken masses
(points; for accuracy tasks the shares of all items that the VLM fixes / breaks relative to the specialist) and the
agreement with the specialist, A / B / C (box tasks: also the presence decision alone).

Table S7, protocol details: per task, the confidence shown in C, how it was calibrated, and the VLM cost per 1,000
inputs of A, B and C from the logged tokens.

Output: paper/supplementary/tab_s_handoff_tasks.tex, paper/supplementary/tab_s_handoff_protocol.tex

Usage:
    python scripts/make_handoff_table.py
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("CV-Bench depth order", "CV-Bench-3D", "Depth", "Depth"),
         ("CV-Bench distance", "CV-Bench-3D", "Distance", "Distance"),
         ("POPE (existence)", "POPE-adv", "eval", "eval"),
         ("D$^3$ (described objects)", "D3", "eval", "eval"),
         ("GroundingME", "GroundingME", "eval", "eval"),
         ("ReasonSeg (segmentation)", "ReasonSeg-val", "handoff run", None)]
# what configuration C states besides the answer, and how it was calibrated
SHOWN = {
    "CV-Bench depth order": ("relative difference of the two estimated depths, in \\%", "none (not a probability)"),
    "CV-Bench distance": ("relative difference of the two estimated distances to the reference object, in \\%",
                          "none (not a probability)"),
    "POPE (existence)": ("probability that the object is present",
                         "Platt scaling of the log SigLIP~2 score on the 300 calibration questions"),
    "D$^3$ (described objects)": ("probability that a matching object is present",
                                  "Platt scaling of the log top detection score on the queries of the 40 "
                                  "calibration images"),
    "GroundingME": ("probability that a matching object is present",
                    "Platt scaling of the log top detection score on the 200 calibration items"),
    "ReasonSeg (segmentation)": ("Grounding DINO score of the handed-off box, stated as a score",
                                 "none (not a probability)")}


def _num(x: str) -> float:
    return float(x) * 100


def _ci(r) -> str:
    return f"${_num(r['delta']):+.1f}$ [${_num(r['ci_lo']):+.1f}$, ${_num(r['ci_hi']):+.1f}$]"


def _terms(note: str) -> dict:
    """{'fixed': (A, X), 'broken': (A, X), 'agreement': (A, X), 'presence': (A, X) or None} from a row note."""
    out = {}
    for key in ("fixed", "broken"):
        m = re.search(rf"\b{key} ([\d.]+) -> ([\d.]+)", note)
        out[key] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"agreement with specialist ([\d.]+) -> ([\d.]+)", note)
    out["agreement"] = (float(m.group(1)), float(m.group(2)))
    m = re.search(r"presence agreement ([\d.]+) -> ([\d.]+)", note)
    out["presence"] = (float(m.group(1)), float(m.group(2))) if m else None
    return out


def _tasks_table(rows: list[dict]) -> list[tuple]:
    body, costs = [], []
    for label, bench, subset, plain_subset in TASKS:
        get = {r["pipeline"]: r for r in rows if r["benchmark"] == bench and r["subset"] == subset}
        h = {c: get.get(f"handoff[gemini25_flash_t0 {c}]") for c in ("pred", "conf")}
        d = {c: get.get(f"handoff[gemini25_flash_t0 {c}] vs no hand-off") for c in ("pred", "conf")}
        cb = get.get("handoff[gemini25_flash_t0 conf] vs pred")
        if not all(h.values()) or not all(d.values()) or cb is None:
            continue
        plain = next((r for r in rows if r["benchmark"] == bench and r["subset"] == plain_subset
                      and r["pipeline"] == "gemini25_flash_t0"), None)
        costs.append((label, plain, h))
        spec = _num(h["conf"]["value"]) - _num(h["conf"]["delta"])
        a_score = _num(d["conf"]["value"]) - _num(d["conf"]["delta"])
        t = {c: _terms(h[c]["note"]) for c in h}
        tri = {k: f"{100 * t['pred'][k][0]:.0f} / {100 * t['pred'][k][1]:.0f} / {100 * t['conf'][k][1]:.0f}"
               for k in ("fixed", "broken")}
        agree = f"{t['pred']['agreement'][0]:.2f} / {t['pred']['agreement'][1]:.2f} / {t['conf']['agreement'][1]:.2f}"
        if t["pred"]["presence"]:
            agree += (f" ({t['pred']['presence'][0]:.2f} / {t['pred']['presence'][1]:.2f} / "
                      f"{t['conf']['presence'][1]:.2f})")
        body.append(f"{label} & {spec:.1f} & {a_score:.1f} & {_num(h['pred']['value']):.1f} & "
                    f"{_num(h['conf']['value']):.1f} & {_ci(d['pred'])} & {_ci(d['conf'])} & {_ci(cb)} & "
                    f"{tri['fixed']} & {tri['broken']} & {agree} \\\\")
    tex = [r"\begin{sidewaystable}", r"\centering", r"\small",
           r"\caption{Information transfer beyond recognition (Gemini~2.5 Flash, no thinking; protocol fixed "
           r"before the runs). A: the VLM alone (the cached answers); B: told the specialist's answer; C: told its "
           r"answer and confidence (Table~\ref{tab:s-handoff-protocol}). "
           r"Scores in points of the task metric; changes with 95\% paired bootstrap intervals (clustered by image "
           r"for POPE and D$^3$); C $-$ B: what the confidence adds once the answer is known. Fixed and broken: the "
           r"masses $E_w[(V-S)^+]$ and $E_w[(S-V)^+]$ relative to the specialist (points; for accuracy, the share of "
           r"all items the VLM fixes or breaks), A / B / C. Agreement: share of inputs on which the VLM's answer "
           r"matches the specialist's (boxes: same presence decision and, if present, overlapping boxes at IoU "
           r"$\ge 0.5$; in brackets for D$^3$ and GroundingME, the same presence decision alone). ReasonSeg: "
           r"specialist and all masks recomputed in one run.}",
           r"\label{tab:s-handoff-tasks}", r"\begin{adjustbox}{max width=\textwidth}",
           r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
           r"Task & Specialist & A & B & C & B $-$ A & C $-$ A & C $-$ B & Fixed (A/B/C) & Broken (A/B/C) & "
           r"Agreement (A/B/C) \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
           r"\end{sidewaystable}"]
    path = ROOT / "paper" / "supplementary" / "tab_s_handoff_tasks.tex"
    path.write_text("\n".join(tex) + "\n")
    print(f"{len(body)} tasks -> {path}")
    return costs


def _protocol_table(costs: list[tuple], seg_a_usd: float | None) -> None:
    rows = []
    for label, plain, h in costs:
        if plain is not None and plain.get("usd_per_1k"):
            a = f"{float(plain['usd_per_1k']):.2f}"
        else:
            a = f"{seg_a_usd:.2f}" if seg_a_usd is not None else "---"
        shown, calib = SHOWN[label]
        rows.append(f"{label} & {shown} & {calib} & {a} / {float(h['pred']['usd_per_1k']):.2f} / "
                    f"{float(h['conf']['usd_per_1k']):.2f} \\\\")
    tex = [r"\begin{table*}[htbp]", r"\centering", r"\small",
           r"\caption{Protocol details of the information-transfer extension (Table~\ref{tab:s-handoff-tasks}). "
           r"Confidence: what configuration C states besides the answer. Cost: Gemini~2.5 Flash list price per "
           r"1{,}000 inputs from the logged tokens of each configuration, A / B / C. The hand-off adds only its "
           r"prefix to the prompt; the differences come mostly from the length of the answers, which the hand-off "
           r"shortens on CV-Bench and ReasonSeg. The specialist runs in all three configurations, at the cost of "
           r"its own pipeline (main paper, Table~\ref{main-tab:compute}). ReasonSeg A: the box call of the cached run.}",
           r"\label{tab:s-handoff-protocol}", r"\begin{adjustbox}{max width=\textwidth}",
           r"\begin{tabular}{@{}>{\raggedright}p{0.2\textwidth}>{\raggedright}p{0.25\textwidth}"
           r">{\raggedright\arraybackslash}p{0.3\textwidth}c@{}}", r"\toprule",
           r"Task & Confidence shown in C & Calibration & Cost, USD / 1k (A / B / C) \\", r"\midrule", *rows,
           r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
    path = ROOT / "paper" / "supplementary" / "tab_s_handoff_protocol.tex"
    path.write_text("\n".join(tex) + "\n")
    print(f"{len(rows)} tasks -> {path}")


def main() -> None:
    with open(ROOT / "outputs" / "results" / "cells.csv") as f:
        rows = list(csv.DictReader(f))
    costs = _tasks_table(rows)
    try:   # ReasonSeg A: the box call of the cached three-call run (needs the ReasonSeg texts)
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import make_figures as mf
        seg_a = mf._seg_costs("gemini25_flash_t0")["box"]
    except Exception as e:  # noqa: BLE001
        print("ReasonSeg A cost unavailable:", e)
        seg_a = None
    _protocol_table(costs, seg_a)


if __name__ == "__main__":
    main()
