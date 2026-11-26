r"""[D1] Sensitivity of the accuracy-cost frontiers (Fig. 4) to API and GPU prices.

Every plotted policy point of Fig. 4 is rebuilt with its cost split into an API part (Gemini list prices, logged
tokens) and a GPU part (specialists and Qwen3-VL-8B on one L4 at $0.85/h, stage by stage). For each price setting
(API factor a, GPU factor g) the cost is a*API + g*GPU and the Pareto front (no other point both cheaper and at
least as good) is recomputed. No model is re-run. Planner points are left out (they are far inside the front).

Output: outputs/results/price_sensitivity.json, paper/supplementary/tab_s_prices.tex

Usage:
    python scripts/price_sensitivity.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402

SETTINGS = [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (5.0, 1.0), (1.0, 0.5), (1.0, 2.0)]
TIMES, PCT, END = "$\\times$", "\\%", "\\\\"
SUP = Path(__file__).resolve().parents[1] / "paper" / "supplementary"


def _points() -> dict:
    """panel -> list of (name, api_usd, gpu_usd, score)."""
    cells = {(r["benchmark"], r["subset"], r["pipeline"]): r for r in mf._csv("cells.csv")}
    cls = mf._csv("classification_deferral.csv")
    sp = mf._spec_usd()
    gpu_h = mf.L4_USD_PER_H / 3600
    out = {}
    for ds, title in (("fgvc_aircraft", "Aircraft"), ("cub200", "CUB-200")):
        rows = [r for r in cls if r["dataset"] == ds and r["stage0"] == "siglip2_so400m16@384-lp-s42"
                and r["budget"].endswith("%")]
        pts = []
        for res, nm in (("gemini25_flash_t0", "Flash deferral"), ("qwen3vl_8b", "Qwen deferral"),
                        ("gemini31_pro_high", "Pro deferral")):
            for r in rows:
                if r["resolver"] == res:
                    pts.append((f"{nm} {r['budget']}", float(r["usd_per_1k_images"] or 0),
                                sp["siglip"] + float(r["gpu_s_per_1k_images"] or 0) * gpu_h,
                                100 * float(r["hybrid_acc"])))
        spec = [p for p in pts if p[0].startswith("Flash")][0]
        ens = max(100 * float(r["hybrid_acc"]) for r in rows if r["resolver"].startswith("ensemble:dinov3"))
        pts += [("specialist", 0.0, sp["siglip"], 100 * float(rows[0]["encoder_acc"])),
                ("two-encoder ensemble", 0.0, sp["siglip"] + sp["dinov3"], ens)]
        del spec
        out[title] = pts
    c0, c4 = mf._seg_costs("gemini25_flash_t0"), mf._seg_costs("gemini25_flash_t4k")
    v = lambda p: 100 * float(cells[("ReasonSeg-val", "all", p)]["value"])  # noqa: E731
    pts = [("Grounding DINO + SAM", 0.0, sp["gd_sam"], v("gdino")),
           ("re-ranked specialist", 0.0, sp["gd_sig_sam"], v("siglip")),
           ("text-only rewrite", c0["textnp"], sp["gd_sam"], v("gemini25_flash_t0-textnp")),
           ("image-grounded rewrite", c0["np"], sp["gd_sam"], v("gemini25_flash_t0-np")),
           ("VLM box + SAM", c0["box"], sp["sam"], v("gemini25_flash_t0-box")),
           ("VLM box + SAM, 4k thinking", c4["box"], sp["sam"], v("gemini25_flash_t4k-box"))]
    for b in range(10, 100, 10):
        pts.append((f"deferral to VLM box {b}%", c0["box"] * b / 100, sp["gd_sig_sam"] + sp["sam"] * b / 100,
                    v(f"route-full[gemini25_flash_t0-box]@{b}%")))
    out["ReasonSeg"] = pts
    d = lambda p: cells[("D3", "eval", p)]  # noqa: E731
    usd = {k: float(d(k)["usd_per_1k"]) for k in ("gemini25_flash_t0", "gemini25_flash_t1k", "gemini25_flash_t4k",
                                                    "gemini25_flash_t16k")}
    pts = [("specialist", 0.0, sp["gd_sig"], 100 * float(d("siglip")["value"]))]
    for k, nm in (("gemini25_flash_t0", "Flash"), ("gemini25_flash_t1k", "Flash 1k")):
        for b in range(10, 110, 10):
            pts.append((f"deferral to {nm} {b}%", usd[k] * b / 100, sp["gd_sig"],
                        100 * float(d(f"route-full[{k}]@{b}%")["value"])))
        share = float(d(f"route[{k}]@40% vs split")["note"].split("split ")[1].split("%")[0]) / 100
        pts.append((f"role split, {nm}", usd[k] * share, sp["gd_sig"],
                    100 * float(d(f"split[siglip presence + {k} boxes] vs specialist")["value"])))
    for k in ("gemini25_flash_t4k", "gemini25_flash_t16k"):
        pts.append((f"VLM alone, {k.split('_t')[1]} thinking", usd[k], 0.0, 100 * float(d(k)["value"])))
    out["D3"] = pts
    for panel, extra in mf._handoff_points(cells, sp).items():
        out[panel] += extra
    return out


def _front(pts, a, g) -> list[str]:
    best, front = -np.inf, []
    for name, api, gpu, score in sorted(pts, key=lambda p: (a * p[1] + g * p[2], -p[3])):
        if score > best + 1e-9:
            front.append(name)
            best = score
    return front


def main() -> None:
    panels = _points()
    res = {}
    for panel, pts in panels.items():
        base = _front(pts, 1.0, 1.0)
        res[panel] = {"actual": base, "settings": {}}
        for a, g in SETTINGS:
            f = _front(pts, a, g)
            res[panel]["settings"][f"API x{a:g}, GPU x{g:g}"] = {"front": f, "joins": sorted(set(f) - set(base)),
                                                                   "leaves": sorted(set(base) - set(f))}
    (mf.RES / "price_sensitivity.json").write_text(json.dumps(res, indent=1))
    rows = ["\\begin{table}[ht]", "\\centering\\small",
            "\\caption{Pareto front of each panel of the main paper's accuracy--cost figure under scaled prices "
            "(API factor $\\times$ GPU factor), recomputed from the cost traces; no model is re-run. Listed: points "
            "that join or leave the front relative to the actual prices (both factors 1). ``---'': front unchanged.}",
            "\\label{tab:s-prices}", "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{@{}llp{0.62\\textwidth}@{}}",
            "\\toprule", "Panel & Prices (API, GPU) & Change of the Pareto front \\\\", "\\midrule"]
    for panel, r in res.items():
        first = True
        for k, ch in r["settings"].items():
            if k == "API x1, GPU x1":
                continue
            txt = "; ".join(([f"joins: {', '.join(ch['joins'])}"] if ch["joins"] else [])
                            + ([f"leaves: {', '.join(ch['leaves'])}"] if ch["leaves"] else [])) or "---"
            prices = k.replace("x", TIMES)
            txt = txt.replace("%", PCT)
            rows.append(f"{panel if first else ''} & {prices} & {txt} " + END)
            first = False
        rows.append("\\addlinespace")
        print(panel, "actual front:", r["actual"])
        for k, ch in r["settings"].items():
            print("  ", k, "joins", ch["joins"], "leaves", ch["leaves"])
    rows[-1] = "\\bottomrule"
    rows += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""]
    (SUP / "tab_s_prices.tex").write_text("\n".join(rows))


if __name__ == "__main__":
    main()
