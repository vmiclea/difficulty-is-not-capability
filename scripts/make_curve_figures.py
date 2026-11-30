r"""[D1] The article's deferral-curve and confidence-decile figures, in the editorial design, from the frozen results.

  fig_deferral_v2     hybrid accuracy vs share of least-confident images deferred (SigLIP 2 specialist), per VLM and
                      for the cheap two-encoder ensemble; outputs/results/classification_deferral.csv
  fig_uncertainty_v2  (a, b) accuracy within deciles of the specialist's confidence; outputs/reports/why_analysis.json
                      (c) ceiling-adjusted gain of a second cheap encoder: gain / (100 - specialist accuracy), i.e. the
                      net share of the remaining error recovered; outputs/cells/profile/*.json (12 dataset x encoder)

Output: paper/figures/fig_deferral_v2.pdf, fig_uncertainty_v2.pdf (+ .png)

Usage:
    python scripts/make_curve_figures.py
"""

import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
INK, MUTED, GRID = "#233C50", "#5f6b76", "#e3e8ec"
GREY, TEAL, BLUE, ORANGE = "#5f6b76", "#1f8f7a", "#2376A3", "#c97b35"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#b9c3cb",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def _axes(ax, title):
    ax.set_title(title, fontsize=7.6, color=INK, loc="left", weight="bold")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_deferral_v2():
    with open(OUTPUT_DIR / "results" / "classification_deferral.csv") as f:
        rows = list(csv.DictReader(f))
    series = [("ensemble:dinov3_vitb16@512_siglip2_so400m16@384", "Cheap ensemble", GREY, "s"),
              ("qwen3vl_8b", "Qwen3-VL-8B", TEAL, "^"), ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE, "o"),
              ("gemini31_pro_high", "Gemini 3.1 Pro (high)", ORANGE, "D")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))
    for ax, (ds, title) in zip(axes, (("fgvc_aircraft", "FGVC Aircraft"), ("cub200", "CUB-200")), strict=True):
        sel = [r for r in rows if r["dataset"] == ds and r["stage0"].startswith("siglip2")]
        enc = 100 * float(sel[0]["encoder_acc"])
        for res, label, color, marker in series:
            pts = sorted((int(r["budget"].rstrip("%")), 100 * float(r["hybrid_acc"])) for r in sel
                         if r["resolver"] == res and r["budget"].endswith("%"))
            if pts:
                x, y = zip(*pts, strict=True)
                ax.plot(x, y, color=color, lw=1.4, marker=marker, ms=3.6, label=label)
        ax.axhline(enc, color=INK, lw=0.8, ls=(0, (1, 2)), label="Specialist alone")
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlabel("Deferred images (%)")
        ax.set_ylabel("Hybrid accuracy (%)")
        _axes(ax, title)
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3)
    return fig


def fig_uncertainty_v2():
    why = json.loads((OUTPUT_DIR / "reports" / "why_analysis.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, ds, title in ((axes[0], "fgvc_aircraft", "Aircraft"), (axes[1], "cub200", "CUB-200")):
        d = why[ds]["by_decile"]
        x = np.arange(1, 11)
        for key, label, color, marker in (("encoder", "SigLIP 2", GREY, "s"),
                                          ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE, "o"),
                                          ("qwen3vl_8b", "Qwen3-VL-8B", TEAL, "^"),
                                          ("gemini31_pro_high", "Gemini 3.1 Pro (high)", ORANGE, "D")):
            y = np.array([np.nan if v is None else 100 * v for v in d[key]])
            ax.plot(x, y, color=color, lw=1.4, marker=marker, ms=3.4, label=label)
        ax.set_xticks([1, 4, 7, 10])
        ax.set_ylim(20, 102)
        ax.set_xlabel("Confidence decile")
        ax.set_ylabel("Accuracy (%)")
        _axes(ax, title)
    ax = axes[2]
    style = {"cub200": ("CUB", BLUE, "o"), "fgvc_aircraft": ("Aircraft", ORANGE, "s"),
             "stanford_cars": ("Cars", "#3a9a3a", "^"), "oxford_pets": ("Pets", "#c0392b", "D")}
    pts = []
    for f in sorted(glob.glob(str(OUTPUT_DIR / "cells" / "profile" / "*.json"))):
        prof = json.loads(Path(f).read_text())
        acc = np.mean([r["base_test"] for r in prof])
        keys = [k for k in prof[0] if k.startswith("gain:ens")]
        gain = max(np.nanmean([r[k] if r[k] is not None else np.nan for r in prof]) for k in keys)
        pts.append((100 * acc, 100 * gain / (1 - acc), Path(f).stem.split("__")[0]))
    for ds, (label, color, marker) in style.items():
        ax.scatter([p[0] for p in pts if p[2] == ds], [p[1] for p in pts if p[2] == ds], marker=marker, s=18,
                   color=color, label=label, zorder=3)
    ax.set_xlabel("Specialist accuracy (%)")
    ax.set_ylabel("Error headroom recovered (%)")
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    _axes(ax, "Ceiling-adjusted gain")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.4, bbox_to_anchor=(0.36, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
    return fig


def main() -> None:
    for fn in (fig_deferral_v2, fig_uncertainty_v2):
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{fn.__name__}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", fn.__name__)


if __name__ == "__main__":
    main()
