r"""[D1] Tables of the supplementary material (paper/supplementary/), from the frozen result files.

  tab_s_handoff.tex   pooled hand-off contrasts on the two heads every VLM was run on (CE, ArcFace), including the
                      2x2 order x framing control (handoff_pooled_shared.json, handoff_pooled.json)
  tab_s_router.tex    learned-router sensitivity to the cross-fitting fold assignment (learned_deferral*.csv)

Usage:
    python scripts/make_supplement_tables.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from vfmvlm.config import OUTPUT_DIR

RES = OUTPUT_DIR / "results"
PCT = "\\%"
EXCLUDED: set = set()   # datasets left out of the supplementary tables
SUP = Path(__file__).resolve().parents[1] / "paper" / "supplementary"
VLM = {"qwen3vl_8b": "Qwen3-VL-8B", "gemini25_flash_t0": "Gemini 2.5 Flash", "gemini31_pro_low": "Gemini 3.1 Pro (low)"}
NAMES = {"rank - base": "rank $-$ names", "conf - base": "rank + prob. $-$ names", "conf - rank": "rank + prob. $-$ rank",
         "conf_raw - base": "rank + raw prob. $-$ names", "conf - conf_raw": "calibrated $-$ raw prob.",
         "plain_rank - plain_rand": "encoder order $-$ random order (no framing)",
         "expert_rank - expert_rand": "``ranked'' framing, encoder order $-$ ``proposed'', random order",
         "expert_rand - plain_rand": "``proposed'' framing $-$ none (random order)",
         "expert_rank - plain_rank": "``ranked'' framing $-$ none (encoder order)",
         "expert_rank - plain_rand": "``ranked'', encoder order $-$ plain, random order"}


def _ci(r) -> str:
    return f"${100 * r['delta']:+.1f}$ [${100 * r['ci_lo']:+.1f}$, ${100 * r['ci_hi']:+.1f}$]"


def handoff() -> None:
    shared = json.loads((RES / "handoff_pooled_shared.json").read_text())
    rows = ["\\begin{table}[ht]", "\\centering\\small",
            "\\caption{Pooled hand-off contrasts restricted to the two encoder heads on which all three VLMs were run "
            "(cross-entropy and ArcFace; Aircraft and CUB-200), VLM accuracy on the 40\\% least-confident images, "
            "points with 95\\% bootstrap CIs clustered by image. Lower block: the $2\\times2$ control of the ranked "
            "hand-off (cross-entropy head only): the same three names in random or encoder order, with no framing or "
            "with an ``expert classifier proposed / ranked these candidates'' sentence.}",
            "\\label{tab:s-handoff}", "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{@{}lccc@{}}",
            "\\toprule", "Contrast & " + " & ".join(VLM.values()) + " \\\\", "\\midrule"]
    by = {(r["vlm"], r["contrast"]): r for r in shared}
    for block in (("rank - base", "conf - base", "conf - rank", "conf_raw - base", "conf - conf_raw"),
                  ("plain_rank - plain_rand", "expert_rand - plain_rand", "expert_rank - expert_rand",
                   "expert_rank - plain_rank", "expert_rank - plain_rand")):
        for c in block:
            cells = [_ci(by[(v, c)]) if (v, c) in by else "---" for v in VLM]
            rows.append(f"{NAMES[c]} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    rows += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""]
    (SUP / "tab_s_handoff.tex").write_text("\n".join(rows))


def router() -> None:
    files = sorted(RES.glob("learned_deferral_seed*.csv"))
    runs = [list(csv.DictReader(open(RES / "learned_deferral.csv")))] + [list(csv.DictReader(open(f))) for f in files]
    runs = [[r for r in run if r["dataset"] not in EXCLUDED] for run in runs]   # datasets not in the paper
    # multi-expert rows are labelled by their (seed-dependent) VLM call rate: key them by lambda only
    key = lambda r: (r["dataset"], r["stage0"], r["resolver"], r["router"],  # noqa: E731
                     r["budget"] if r["router"] == "binary" else "")
    base = {key(r): r for r in runs[0]}
    deltas = {k: [100 * float(r["learned_minus_confidence"])] for k, r in base.items()}
    sig = {k: [(float(r["ci_lo"]) > 0) - (float(r["ci_hi"]) < 0)] for k, r in base.items()}
    for run in runs[1:]:
        for r in run:
            if key(r) in deltas:
                deltas[key(r)].append(100 * float(r["learned_minus_confidence"]))
                sig[key(r)].append((float(r["ci_lo"]) > 0) - (float(r["ci_hi"]) < 0))
    spread = np.array([max(v) - min(v) for v in deltas.values()])
    flips = sum(1 for k in sig if len(set(sig[k])) > 1)
    sign_flips = sum(1 for k in sig if len({s for s in sig[k] if s}) > 1)   # significant in opposite directions
    out = {"seeds": len(runs), "cells": len(deltas), "median_range_pts": float(np.median(spread)),
           "max_range_pts": float(spread.max()), "significance_changes": flips, "significant_sign_flips": sign_flips}
    (RES / "learned_deferral_seeds.json").write_text(json.dumps(out, indent=1))
    worst = sorted(deltas.items(), key=lambda kv: -(max(kv[1]) - min(kv[1])))[:8]
    rows = ["\\begin{table}[ht]", "\\centering\\small",
            f"\\caption{{Sensitivity of the learned routers (Section~\\ref{{main-sec:sel-learned}}) to the 5-fold cross-fitting assignment: "
            f"learned $-$ confidence routing (points) over {len(runs)} fold seeds, for the {len(deltas)} reported "
            f"cells. Median range across seeds {out['median_range_pts']:.1f} points, maximum "
            f"{out['max_range_pts']:.1f}; {flips} cells move across the significance threshold (median largest "
            f"absolute difference 1.2 points, at most 2.9) and {sign_flips} are significant in opposite directions under different seeds. Rows: the eight cells with the largest range.}}",
            "\\label{tab:s-router}", "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{@{}llllrrr@{}}",
            "\\toprule", "Dataset & Specialist & VLM & Router, budget & Seed 0 & Min & Max \\\\", "\\midrule"]
    for k, v in worst:
        rows.append(f"{k[0].replace('_', ' ')} & {k[1].split('@')[0].replace('_', ' ')} & "
                    f"{k[2].split(':')[0].replace('_', ' ')} & {k[3].replace('_', ' ')}{', ' + k[4].replace('%', PCT) if k[4] else ''} & "
                    f"${v[0]:+.1f}$ & ${min(v):+.1f}$ & ${max(v):+.1f}$ \\\\")
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""]
    (SUP / "tab_s_router.tex").write_text("\n".join(rows))
    print(out)


if __name__ == "__main__":
    SUP.mkdir(parents=True, exist_ok=True)
    handoff()
    router()
