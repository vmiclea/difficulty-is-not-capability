r"""[D1] Figure 8: the empirical decision guide (Section 8), redrawn from the designed version with the wording agreed
in review (utility over the strongest cheap reference; conditional on held-out measurements).

Output: paper/figures/fig_decision_guide.pdf (+ .png)

Usage:
    python scripts/make_decision_guide.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
INK, EDGE, ARROW, LABEL = "#1d2b3a", "#1d2b3a", "#5f6b76", "#5f6b76"
FILL = {"q": "#e7edf2", "q2": "#e2eef5", "keep": "#eef2f5", "test": "#e2f0ea", "end": "#f8eee2"}
END_EDGE = "#c97b35"

# name: (centre x, centre y, width, height, text, style)
NODES = {
    "base": (0.50, 0.93, 0.42, 0.085, "Measure the strongest cheap reference\n(specialist or cheap fusion, with its cost)", "q"),
    "vlm": (0.50, 0.79, 0.42, 0.10, "Does any VLM-assisted policy improve utility\nover the strongest cheap reference?", "q"),
    "keep": (0.14, 0.63, 0.25, 0.085, "Keep the specialist /\ncheap fusion", "keep"),
    "unc": (0.62, 0.63, 0.42, 0.10, "Does the specialist's uncertainty predict\nwhere the VLM improves (vs random routing)?", "q2"),
    "split": (0.40, 0.455, 0.30, 0.11, "Candidate to evaluate: role split\nor query rewrite along the\ncapability, vs random routing", "test"),
    "defer": (0.84, 0.455, 0.28, 0.11, "Candidate to evaluate: budgeted\ndeferral; learned routing only if\nit beats no fusion out of fold", "test"),
    "info": (0.61, 0.28, 0.55, 0.10, "Evaluate information transfer: does passing the specialist's\nranking, confidence or box reduce harmful overrides?", "test"),
    "end": (0.61, 0.12, 0.55, 0.10, "Compare total cost and task score on held-out data, including no fusion;\nadd thinking only where its marginal utility is positive", "end"),
}
EDGES = [("base", "vlm", None), ("vlm", "keep", "No"), ("vlm", "unc", "Yes"), ("unc", "split", "No"),
         ("unc", "defer", "Yes"), ("split", "info", None), ("defer", "info", None), ("info", "end", None)]


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 0.985)
    ax.axis("off")
    for x, y, w, h, text, style in NODES.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=FILL[style], ec=END_EDGE if style == "end" else EDGE, lw=0.9))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.35)
    for a, b, label in EDGES:
        xa, ya, _, ha, *_ = NODES[a]
        xb, yb, _, hb, *_ = NODES[b]
        start = (xa + (0.12 if xb > xa + 0.05 else -0.12 if xb < xa - 0.05 else 0) * (label is not None), ya - ha / 2)
        end = (xb, yb + hb / 2)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.0,
                                                              shrinkA=0, shrinkB=1, mutation_scale=8))
        if label:
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.8, color=LABEL,
                    bbox=dict(fc="white", ec="none", pad=0.6))
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_decision_guide.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", FIG / "fig_decision_guide.pdf")


if __name__ == "__main__":
    main()
