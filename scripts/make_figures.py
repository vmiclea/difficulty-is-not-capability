r"""[D1] Paper figures, generated only from the frozen tables in outputs/results/ (and two saved reports).

  (fig1_overview and fig_tasks: scripts/make_overview.py, built from real examples)
  fig2_results_map   gain over the best cheap specialist, task × fusion type (diverging, values printed)
  fig3_deferral      hybrid accuracy vs deferral budget (classification, SigLIP 2 specialist)
  fig4_frontier      accuracy vs VLM cost per 1k inputs: every fusion policy on one plane per task
  fig5_uncertainty   (a) accuracy by specialist-confidence decile; (b) cheap-fusion gain vs specialist accuracy
  fig6_handoff       what carries the hand-off gain (pooled contrasts, Flash vs 3.1 Pro)
Palette: reference data-viz palette, slots 1–3 (validated all-pairs) + neutral greys; gains/losses on a diverging
blue–orange scale with a grey midpoint. Output: paper/figures/<name>.pdf (+ .png for checking).

Usage:
    python scripts/make_figures.py
"""

import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402

RES = OUTPUT_DIR / "results"
FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SPEC = "#6f6e69"   # specialists / cheap fusions: neutral
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig2_results_map, fig3_deferral, fig4_frontier, fig5_uncertainty, fig_kappa_beta):
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{fn.__name__}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {fn.__name__}")


def _csv(name: str) -> list[dict]:
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def _grid(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure 2

SHORT = {"qwen3vl_8b": "Qwen", "gemma4_12b": "Gemma", "gemini25_flash_t0": "Flash", "gemini25_flash_t1k": "Flash 1k",
         "gemini25_flash_t4k": "Flash 4k", "gemini31_pro_high": "3.1 Pro",
         "gemini31_pro_high:classaware-siglip2_so400m16@384+anon": "3.1 Pro", "qwen3vl_8b-box": "Qwen",
         "gemini25_flash_t0-box": "Flash", "qwen3vl_8b-np": "Qwen", "qwen3vl_8b-textnp": "Qwen",
         "gemini25_flash_t0-np": "Flash", "gemini25_flash_t0-textnp": "Flash"}


def fig2_results_map():
    cls = {(r["dataset"], r["stage0"][:6], r["resolver"]): r for r in _csv("classification_deferral.csv")
           if r["budget"] == "selected"}
    cells = {(r["benchmark"], r["subset"], r["pipeline"]): r for r in _csv("cells.csv") if r["delta"]}
    learned = _csv("learned_deferral.csv")

    def sig(r):
        return float(r["ci_lo"]) > 0 or float(r["ci_hi"]) < 0

    def best(cands):
        """The best of several (row, label) candidates, by point estimate: (value, significant, label)."""
        cands = [(100 * float(r["delta"]), sig(r), label) for r, label in cands if r]
        return max(cands, key=lambda v: v[0]) if cands else None

    def c(ds, s0, res, label=None):
        r = cls.get((ds, s0, res))
        return best([(r, label)]) if r else None

    def vlm_deferral(ds, s0):
        return best([(cls.get((ds, s0, k)), SHORT[k]) for k in
                     ("qwen3vl_8b", "gemma4_12b", "gemini25_flash_t0", "gemini31_pro_high",
                      "gemini31_pro_high:classaware-siglip2_so400m16@384+anon")])

    def learned_best(ds, s0):
        return best([({"delta": r["learned_minus_confidence"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]},
                      SHORT.get(r["resolver"], r["resolver"]))
                     for r in learned if r["dataset"] == ds and r["stage0"].startswith(s0)
                     and r["router"] == "binary-abstain vs encoder"])

    def cell(bench, subset, pipes, fmt="{}"):
        return best([(cells.get((bench, subset, p)), fmt.format(SHORT.get(k, k))) for p, k in pipes])

    nothink = ("qwen3vl_8b", "gemini25_flash_t0")
    rows = [
        ("Aircraft (SigLIP 2)", [c("fgvc_aircraft", "siglip", "ensemble:dinov3_vitb16@512_siglip2_so400m16@384"),
                                 vlm_deferral("fgvc_aircraft", "siglip"), learned_best("fgvc_aircraft", "siglip2"),
                                 None, None, None]),
        ("CUB (SigLIP 2)", [c("cub200", "siglip", "ensemble:dinov3_vitb16@512_siglip2_so400m16@384"),
                            vlm_deferral("cub200", "siglip"), learned_best("cub200", "siglip2"), None, None, None]),
        ("Cars (DINOv2)", [c("stanford_cars", "dinov2", "ensemble:dinov2_vitb14@518_siglip2_so400m16@384"),
                           vlm_deferral("stanford_cars", "dinov2"), learned_best("stanford_cars", "dinov2"), None,
                           None, None]),
        ("FineGrainOCR", [c("finegrainocr", "siglip", "ocr-average:ocr-tfidf", "OCR"),
                          vlm_deferral("finegrainocr", "siglip"), None, None, None, None]),
        ("Depth order", [None, cell("CV-Bench-3D", "Depth", [(f"route[{k}]@cross-fit", k) for k in nothink]), None,
                         cell("CV-Bench-3D", "Depth", [(k, k) for k in nothink]), None,
                         cell("CV-Bench-3D", "Depth", [("thinking[gemini25_flash_t0 -> gemini25_flash_t4k]",
                                                        "gemini25_flash_t4k")], "{}")]),
        ("Distance", [None, cell("CV-Bench-3D", "Distance", [(f"route[{k}]@cross-fit", k) for k in nothink]), None,
                      cell("CV-Bench-3D", "Distance", [(k, k) for k in nothink]), None,
                      cell("CV-Bench-3D", "Distance", [("thinking[gemini25_flash_t0 -> gemini25_flash_t4k]",
                                                        "gemini25_flash_t4k")])]),
        ("ReasonSeg", [None,
                       cell("ReasonSeg-val", "all", [(f"route[{k}-box]@cross-fit", f"{k}-box") for k in nothink]),
                       None, cell("ReasonSeg-val", "all", [(f"{k}-box", f"{k}-box") for k in nothink], "{} box"),
                       cell("ReasonSeg-val", "all",
                            [(f"{k}-{t}", f"{k}-{t}") for k in nothink for t in ("np", "textnp")], "{} rewrite"),
                       cell("ReasonSeg-val", "all", [("thinking[gemini25_flash_t0-box -> gemini25_flash_t4k-box]",
                                                      "gemini25_flash_t4k")])]),
        ("D³ grounding", [None, cell("D3", "eval", [(f"route[{k}]@cross-fit", k) for k in nothink]), None,
                          cell("D3", "eval", [(k, k) for k in nothink]),
                          cell("D3", "eval",
                               [(f"split[siglip presence + {k} boxes] vs specialist", k) for k in nothink]),
                          cell("D3", "eval", [("thinking[gemini25_flash_t0 -> gemini25_flash_t1k]",
                                               "gemini25_flash_t1k")])]),
        ("GroundingME", [None, cell("GroundingME", "eval", [(f"route[{k}]@cross-fit", k) for k in nothink]), None,
                         cell("GroundingME", "eval", [(k, k) for k in nothink]),
                         cell("GroundingME", "eval", [(f"split[siglip presence + {k} boxes] vs specialist", k)
                                                      for k in nothink]),
                         cell("GroundingME", "eval", [("thinking[gemini25_flash_t0 -> gemini25_flash_t1k]",
                                                       "gemini25_flash_t1k")])]),
        ("POPE existence", [None, None, None, cell("POPE-adv", "eval", [(k, k) for k in nothink]), None,
                            cell("POPE-adv", "common 1000",
                                 [("gemini25_flash_t4k (thinking)", "gemini25_flash_t4k")])]),
    ]
    cols = ["Cheap\nsecond opinion", "Uncertainty\ndeferral to VLM", "Learned\ndeferral", "VLM on\nevery input",
            "Decomposition\n(VLM + specialist)", "Thinking\n(on − off)"]
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f4f3f0", BLUE])
    fig, ax = plt.subplots(figsize=(7.4, 4.25))
    vmax = 25
    for i, (_, vals) in enumerate(rows):
        for j, v in enumerate(vals):
            if v is None:
                ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, fc="white", ec=GRID, lw=0.6))
                ax.text(j + 0.48, i + 0.46, "–", ha="center", va="center", color=MUTED, fontsize=7)
                continue
            val, significant, label = v
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, fc=cmap(0.5 + np.clip(val, -vmax, vmax) / (2 * vmax)),
                                       ec="white", lw=1.5))
            dark = abs(val) > 0.55 * vmax
            ax.text(j + 0.48, i + 0.40, f"{val:+.1f}" + ("" if significant else "°"), ha="center", va="center",
                    fontsize=7.4, color="white" if dark else INK, weight="bold" if significant else "normal")
            if label:
                ax.text(j + 0.48, i + 0.74, label, ha="center", va="center", fontsize=5.4,
                        color="white" if dark else INK2)
    ax.axhline(4 - 0.04, color=MUTED, lw=0.6, xmin=0, xmax=1)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), -0.6)
    ax.set_yticks([i + 0.46 for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xticks([j + 0.48 for j in range(len(cols))], cols)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(0, len(rows) + 0.55, "Bold = 95% CI excludes 0; ° = not significant; grey text = the VLM behind the "
            "value. Above the line: vs the specialist alone; below: vs the best cheap specialist.", fontsize=6.0,
            color=INK2, va="top")
    return fig


# ---------------------------------------------------------------- figure 3

def fig3_deferral():
    rows = _csv("classification_deferral.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    series = [("ensemble:dinov3_vitb16@512_siglip2_so400m16@384", "DINOv3+SigLIP ensemble", SPEC, "-"),
              ("qwen3vl_8b", "Qwen3-VL-8B", AQUA, "-"), ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE, "-"),
              ("gemini31_pro_high", "Gemini 3.1 Pro (high)", ORANGE, "-")]
    for ax, (ds, title) in zip(axes, (("fgvc_aircraft", "FGVC Aircraft"), ("cub200", "CUB-200")), strict=True):
        enc = None
        for res, label, color, ls in series:
            pts = sorted((int(r["budget"].rstrip("%")), 100 * float(r["hybrid_acc"])) for r in rows
                         if r["dataset"] == ds and r["stage0"].startswith("siglip") and r["resolver"] == res
                         and r["budget"].endswith("%"))
            if not pts:
                continue
            enc = enc or 100 * float(next(r["encoder_acc"] for r in rows if r["dataset"] == ds
                                          and r["stage0"].startswith("siglip")))
            x, y = zip(*pts, strict=True)
            ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=4, mec="white", mew=0.8, label=label)
            if not (res.startswith("gemini31") and ds == "cub200"):   # no room there; the legend covers it
                dy = 0.45 if res.startswith("gemini31") else 0.0
                ax.text(x[-1] + 0.8, y[-1] + dy, label, color=INK2, fontsize=6.3, va="center")
        ax.axhline(enc, color=MUTED, lw=0.8, ls="--")
        ax.set_title(f"{title}   (dashed: SigLIP 2 alone, {enc:.1f}%)", fontsize=8, color=INK, loc="left")
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlim(-1, 58)
        ax.set_xlabel("deferral budget (% of images routed)")
        _grid(ax)
    axes[0].set_ylabel("hybrid accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ---------------------------------------------------------------- figure 5

def fig5_uncertainty():
    why = json.loads((OUTPUT_DIR / "reports" / "why_analysis.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, ds, title in ((axes[0], "fgvc_aircraft", "(a) Aircraft"), (axes[1], "cub200", "(b) CUB-200")):
        d = why[ds]["by_decile"]
        x = np.arange(1, 11)
        for key, label, color in (("encoder", "SigLIP 2", SPEC), ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE),
                                  ("qwen3vl_8b", "Qwen3-VL-8B", AQUA)):
            y = np.array([np.nan if v is None else 100 * v for v in d[key]])
            ax.plot(x, y, color=color, lw=2, marker="o", ms=3.5, mec="white", mew=0.6, label=label)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("specialist-confidence decile\n(1 = least confident)")
        ax.set_xticks([1, 4, 7, 10])
        _grid(ax)
    axes[0].set_ylabel("accuracy in decile (%)")
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=6.2, loc="lower right")
    # (c) cheap-fusion gain vs specialist accuracy (study A, 12 dataset × encoder pairs)
    ax = axes[2]
    pts = []
    for f in sorted(glob.glob(str(OUTPUT_DIR / "cells" / "profile" / "*.json"))):
        rows = json.loads(Path(f).read_text())
        acc = np.mean([r["base_test"] for r in rows])
        keys = [k for k in rows[0] if k.startswith("gain:ens")]
        gain = max(np.nanmean([r[k] if r[k] is not None else np.nan for r in rows]) for k in keys)
        pts.append((100 * acc, 100 * gain, Path(f).stem.split("__")[0]))
    markers = {"cub200": "o", "fgvc_aircraft": "s", "stanford_cars": "^", "oxford_pets": "D"}
    names = {"cub200": "CUB", "fgvc_aircraft": "Aircraft", "stanford_cars": "Cars", "oxford_pets": "Pets"}
    for ds, m in markers.items():
        xs = [p[0] for p in pts if p[2] == ds]
        ys = [p[1] for p in pts if p[2] == ds]
        ax.scatter(xs, ys, marker=m, s=26, color=BLUE, edgecolor="white", linewidth=0.6, label=names[ds], zorder=3)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("specialist accuracy (%)")
    ax.set_ylabel("gain of second encoder (pts)")
    ax.set_title("(c) gain shrinks with specialist strength", fontsize=8, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    rho = np.corrcoef(np.argsort(np.argsort([p[0] for p in pts])), np.argsort(np.argsort([p[1] for p in pts])))[0, 1]
    ax.text(0.97, 0.95, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
            color=INK2)
    _grid(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- figure 4

FLASH = (0.30, 2.50)          # USD per 1M input / output (incl. thinking) tokens, Gemini 2.5 Flash list price
L4_USD_PER_H = 0.85           # on-demand g2-standard-8 (1x L4): converts local GPU-seconds to dollars


def _flash_usd(rows: list[dict]) -> float:
    """Mean cost per 1,000 calls from logged tokens."""
    return 1000 * float(np.mean([r["input_tokens"] * FLASH[0] + (r["output_tokens"] + r.get("reasoning_tokens", 0))
                                 * FLASH[1] for r in rows])) / 1e6


def _seg_costs(key: str) -> dict:
    """Per-pipeline cost of the ReasonSeg answers (USD / 1k queries). Each cached row holds the summed tokens of three
    calls (image + rewrite prompt, image + box prompt, text-only rewrite prompt). Prompt and answer strings are
    counted exactly with the count-tokens endpoint (scripts/seg_token_counts.py); the image tokens are the remainder
    of the logged input, split over the two image calls (the same image is sent twice); thinking tokens, logged only
    as a total, are split equally across the three calls."""
    from datasets import load_dataset
    from seg_cell import BOX_PROMPT, NP_PROMPT, TEXT_NP_PROMPT
    text = {str(r["ann_id"]): r["text"] for r in load_dataset("Ricky06662/ReasonSeg_val", split="test")
            .select_columns(["ann_id", "text"])}
    n = json.loads((OUTPUT_DIR / "cells" / "seg" / "token_counts.json").read_text())["_strings"]
    cost = {"np": [], "box": [], "textnp": []}
    for r in map(json.loads, (OUTPUT_DIR / "cells" / "seg" / f"{key}_answers.jsonl").read_text().splitlines()):
        q = text[r["id"]]
        p_np, p_box, p_tx = (n[P.format(q=q)] for P in (NP_PROMPT, BOX_PROMPT, TEXT_NP_PROMPT))
        img = (r["input_tokens"] - p_np - p_box - p_tx) / 2
        o_np, o_tx = n.get(r["np"], 0), n.get(r.get("textnp", ""), 0)
        o_box = max(r["output_tokens"] - o_np - o_tx, 1)
        think = r.get("reasoning_tokens", 0) / 3
        cost["np"].append((img + p_np) * FLASH[0] + (o_np + think) * FLASH[1])
        cost["box"].append((img + p_box) * FLASH[0] + (o_box + think) * FLASH[1])
        cost["textnp"].append(p_tx * FLASH[0] + (o_tx + think) * FLASH[1])
    return {k: 1000 * float(np.mean(v)) / 1e6 for k, v in cost.items()}


def _spec_usd() -> dict:
    """Measured specialist cost (USD per 1k inputs on one L4, scripts/time_specialists.py)."""
    rows = {r["pipeline"]: float(r["usd_per_1k"]) for r in _csv("compute.csv")}
    return {"siglip": rows["encoder siglip2_so400m16"], "dinov3": rows["encoder dinov3_vitb16"],
            "gd_sam": rows["Grounding DINO + SAM 2.1"],
            "gd_sig_sam": rows["Grounding DINO + SigLIP 2 re-rank + SAM 2.1"],
            "gd_sig": rows["Grounding DINO + SigLIP 2 scoring (no mask)"],
            "sam": rows["stage: SAM 2.1 mask from one box"]}   # the VLM-box path: the VLM's box goes to SAM only


def _handoff_points(cells: dict, sp: dict) -> dict:
    """Information-transfer policies on the frontier (docs/handoff_extension_protocol.md): Flash told the specialist's
    answer (B) or answer + confidence (C), as (name, api_usd, gpu_usd, score) per 1k inputs. API: the logged tokens
    of the hand-off calls (the longer prompt included). GPU: the specialist that produces the hand-off, plus SAM on the
    VLM's box for ReasonSeg (the same stages as the re-ranked specialist pipeline). ReasonSeg scores come from the
    hand-off run, in which the specialist and every mask were recomputed (its no-hand-off VLM box: 59.9 there, 60.1 in
    the cached run)."""
    out = {}
    for panel, bench, subset, gpu in (("ReasonSeg", "ReasonSeg-val", "handoff run", sp["gd_sig_sam"]),
                                      ("D3", "D3", "eval", sp["gd_sig"])):
        out[panel] = []
        for cfg, nm in (("pred", "hand-off: answer"), ("conf", "hand-off: answer + confidence")):
            r = cells[(bench, subset, f"handoff[gemini25_flash_t0 {cfg}]")]
            out[panel].append((nm, float(r["usd_per_1k"]), gpu, 100 * float(r["value"])))
    return out


def _pareto(ax) -> None:
    """Grey step line through the points of a panel that no other point beats on both cost and score."""
    pts = [tuple(p) for c in ax.collections for p in c.get_offsets()]
    pts += [(x, y) for ln in ax.get_lines() if ln.get_marker() not in (None, "None", "") for x, y in
            zip(ln.get_xdata(), ln.get_ydata(), strict=True)]
    front, best = [], -np.inf
    for x, y in sorted(pts, key=lambda p: (p[0], -p[1])):
        if y > best:
            front.append((x, y))
            best = y
    xs, ys = zip(*front, strict=True)
    ax.step(xs, ys, where="post", color="#b8b8b8", lw=3, alpha=0.6, zorder=1, solid_capstyle="round")
    ax.scatter(xs, ys, s=70, facecolor="none", edgecolor="#8a8a8a", lw=0.8, zorder=6)


def fig_kappa_beta():
    """Hand-off mechanism (Section 5.2): VLM competence on the specialist's errors (kappa) and breakage of its correct
    answers (beta) on the deferred images, names -> rank -> rank + probabilities, two shared heads (CE, ArcFace)."""
    rows = json.loads((RES / "handoff_kappa_beta.json").read_text())
    vlms = [("qwen3vl_8b", "Qwen3-VL-8B", AQUA, "o"), ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE, "s"),
            ("gemini31_pro_low", "Gemini 3.1 Pro", ORANGE, "D")]
    steps = [("base", "names"), ("rank", "rank"), ("conf", "rank +\nprobabilities")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, term, title in ((axes[0], "kappa", "(a) Specialist errors the VLM fixes  ($\\kappa$)"),
                            (axes[1], "beta", "(b) Correct specialist answers the VLM breaks  ($\\beta$)")):
        for key, name, color, marker in vlms:
            r = {x["handoff"]: x for x in rows if x["vlm"] == key}
            xs = range(len(steps))
            ys = [r[k][term] for k, _ in steps]
            lo = [r[k][term] - r[k][f"{term}_lo"] for k, _ in steps]
            hi = [r[k][f"{term}_hi"] - r[k][term] for k, _ in steps]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.2,
                        capsize=0, elinewidth=1, zorder=3)
            if term == "kappa":   # identity labelled once (panel b repeats colours and markers)
                ax.text(len(steps) - 1 + 0.08, ys[-1], name, color=INK2, fontsize=6.6, va="center")
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([lab for _, lab in steps], fontsize=6.8)
        ax.set_xlim(-0.2, len(steps) - 1 + 0.75)
        ax.set_ylim(0, 0.6)
        ax.set_title(title, fontsize=7.6, color=INK, loc="left")
        _grid(ax)
    axes[0].set_ylabel("rate on the deferred images")
    axes[0].set_xlabel("hand-off", fontsize=7)
    axes[1].set_xlabel("hand-off", fontsize=7)
    fig.tight_layout()
    return fig


def fig4_frontier():
    cells = {(r["benchmark"], r["subset"], r["pipeline"]): r for r in _csv("cells.csv")}
    cls = _csv("classification_deferral.csv")
    planner = {(r["benchmark"], r["pipeline"]): r for r in _csv("planner_gemini25_flash_t0.csv")}
    pri = {(r["benchmark"], r["pipeline"]): r for r in _csv("planner_gemini25_flash_t0-priors.csv")}
    pdir = OUTPUT_DIR / "cells" / "planner" / "gemini25_flash_t0"
    sp = _spec_usd()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    axes = axes.ravel()
    pt = dict(s=30, edgecolor="white", linewidth=0.6, zorder=4)

    def planner_point(ax, bench, task, pipe_cost, base=0.0):
        for suffix, table, face in (("", planner, INK), ("-priors", pri, "white")):
            rows = [json.loads(x) for x in (pdir.parent / (pdir.name + suffix) / f"{task}.jsonl").read_text()
                    .splitlines()]
            rows = [r for r in rows if r.get("choice")]
            usd = base + _flash_usd(rows) + float(np.mean([pipe_cost.get(r["choice"], 0.0) for r in rows]))
            val = 100 * float(table[(bench, f"planner[gemini25_flash_t0{'+priors' if suffix else ''}]")]["value"])
            ax.scatter([usd], [val], marker="*", s=70, color=face, edgecolor=INK, linewidth=0.7, zorder=5)

    # (a, b) recognition: deferral curves against the free cheap pipelines
    for ax, ds, title in ((axes[0], "fgvc_aircraft", "(a) Aircraft"), (axes[1], "cub200", "(b) CUB-200")):
        rows = [r for r in cls if r["dataset"] == ds and r["stage0"] == "siglip2_so400m16@384-lp-s42"]

        def curve(res, rows=rows):
            pts = [(sp["siglip"] + float(r["usd_per_1k_images"] or 0)
                    + float(r["gpu_s_per_1k_images"] or 0) * L4_USD_PER_H / 3600,
                    100 * float(r["hybrid_acc"])) for r in rows if r["resolver"] == res and r["budget"].endswith("%")]
            return sorted(pts)

        spec = curve("gemini25_flash_t0")[0][1]
        cheap = max(p[1] for p in curve("ensemble:dinov3_vitb16@512_siglip2_so400m16@384"))
        ax.scatter([sp["siglip"]], [spec], marker="s", color=SPEC, **pt)
        ax.scatter([sp["siglip"] + sp["dinov3"]], [cheap], marker="s", color=INK2, **pt)
        for res, color in (("gemini25_flash_t0", BLUE), ("qwen3vl_8b", AQUA), ("gemini31_pro_high", ORANGE)):
            c = curve(res)
            xs, ys = zip(*c, strict=True)
            ax.plot((xs), ys, color=color, lw=1.6, marker="o", ms=3, mec="white", mew=0.5, zorder=3)
        qwen_s = max(float(r["gpu_s_per_1k_images"] or 0) / float(r["budget"].rstrip("%")) * 100
                     for r in rows if r["resolver"] == "qwen3vl_8b" and r["budget"] == "40%") / 1000
        planner_point(ax, ds, ds, {"vlm": qwen_s * L4_USD_PER_H / 3600 * 1000, "ensemble": sp["dinov3"]},
                      base=sp["siglip"])
        ax.set_ylabel("accuracy (%)") if ax is axes[0] else None
        ax.set_title(title, fontsize=8, color=INK, loc="left")

    # (c) ReasonSeg val: deferral to the VLM box at 0-100% vs random routing, and the decompositions
    ax = axes[2]
    c0, c4 = _seg_costs("gemini25_flash_t0"), _seg_costs("gemini25_flash_t4k")
    v = lambda p: 100 * float(cells[("ReasonSeg-val", "all", p)]["value"])  # noqa: E731
    ax.scatter([sp["gd_sam"], sp["gd_sig_sam"]], [v("gdino"), v("siglip")], marker="s", color=[SPEC, INK2], **pt)
    budgets = [0] + [int(round(100 * b)) for b in np.arange(0.1, 1.01, 0.1)]
    for kind, style in (("route-full", "-"), ("random", "--")):
        ys = [v("siglip")] + [v(f"{kind}[gemini25_flash_t0-box]@{b}%") for b in budgets[1:]]
        xs = [sp["gd_sig_sam"] + (c0["box"] + sp["sam"]) * b / 100 for b in budgets]
        ax.plot(xs, ys, color=BLUE, lw=1.6 if kind == "route-full" else 1.1,
                ls=style, marker="o" if kind == "route-full" else None, ms=3, mec="white", mew=0.5, zorder=3)
    for p, k, m in (("gemini25_flash_t0-textnp", "textnp", "D"), ("gemini25_flash_t0-np", "np", "D")):
        ax.scatter([c0[k] + sp["gd_sam"]], [v(p)], marker=m, color=BLUE, **pt)
    ax.scatter([c4["box"] + sp["sam"]], [v("gemini25_flash_t4k-box")], marker="o", color="#9cc3ef", **pt)
    hand = _handoff_points(cells, sp)
    for (_nm, api, gpu, val), face in zip(hand["ReasonSeg"], ("white", BLUE), strict=True):
        ax.scatter([api + gpu], [val], marker="^", s=34, facecolor=face, edgecolor=BLUE, linewidth=0.9, zorder=5)
    planner_point(ax, "reasonseg", "reasonseg", {"gdino": sp["gd_sam"], "siglip": sp["gd_sig_sam"],
                                                 "rewrite": c0["np"] + sp["gd_sam"], "box": c0["box"] + sp["sam"]})
    ax.set_ylabel("gIoU")
    ax.set_title("(c) ReasonSeg (val)", fontsize=8, color=INK, loc="left")

    # (d) D3: deferral at 0-100% (no thinking, 1k thinking), the role split, thinking budgets
    ax = axes[3]
    d = lambda p: cells[("D3", "eval", p)]  # noqa: E731
    usd = {k: float(d(k)["usd_per_1k"]) for k in ("gemini25_flash_t0", "gemini25_flash_t1k", "gemini25_flash_t4k",
                                                    "gemini25_flash_t16k")}
    spec = 100 * float(d("siglip")["value"])
    ax.scatter([sp["gd_sig"]], [spec], marker="s", color=INK2, **pt)
    for k, color in (("gemini25_flash_t0", BLUE), ("gemini25_flash_t1k", "#9cc3ef")):
        ys = [spec] + [100 * float(d(f"route-full[{k}]@{b}%")["value"]) for b in budgets[1:]]
        ax.plot([sp["gd_sig"] + usd[k] * b / 100 for b in budgets], ys, color=color, lw=1.6, marker="o", ms=3,
                mec="white",
                mew=0.5, zorder=3)
        share = float(d(f"route[{k}]@40% vs split")["note"].split("split ")[1].split("%")[0]) / 100
        split = 100 * float(d(f"split[siglip presence + {k} boxes] vs specialist")["value"])
        ax.scatter([sp["gd_sig"] + usd[k] * share], [split],
                   marker="D", color=color, **pt)
    ax.scatter([usd["gemini25_flash_t4k"], usd["gemini25_flash_t16k"]],
               [100 * float(d(k)["value"]) for k in ("gemini25_flash_t4k", "gemini25_flash_t16k")],
               marker="o", color="#9cc3ef", **pt)
    for (_nm, api, gpu, val), face in zip(hand["D3"], ("white", BLUE), strict=True):
        ax.scatter([api + gpu], [val], marker="^", s=34, facecolor=face, edgecolor=BLUE, linewidth=0.9, zorder=5)
    planner_point(ax, "d3", "d3", {"specialist": sp["gd_sig"], "vlm": usd["gemini25_flash_t0"],
                                   "vlm_think": usd["gemini25_flash_t1k"],
                                   "split": sp["gd_sig"] + usd["gemini25_flash_t0"]})
    ax.set_ylabel("balanced score")
    ax.set_title("(d) D³", fontsize=8, color=INK, loc="left")

    for ax in axes:
        _pareto(ax)
        ax.set_xscale("log")
        ax.set_xlim(0.006, 14)   # Gemini 3.1 Pro deferral at 40% costs about $9 per 1,000 images
        ax.set_xticks([0.01, 0.1, 1, 10])
        ax.set_xticklabels(["0.01", "0.1", "1", "10"])
        ax.minorticks_off()
        ax.set_xlabel("total cost (USD / 1k inputs)")
        _grid(ax)
        ax.tick_params(labelsize=6.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", ls="", color=SPEC, label="specialist"),
               Line2D([], [], marker="s", ls="", color=INK2, label="best cheap fusion"),
               Line2D([], [], color=BLUE, marker="o", ms=3, label="uncertainty deferral, Flash"),
               Line2D([], [], color=BLUE, ls="--", label="random routing, Flash"),
               Line2D([], [], color="#9cc3ef", marker="o", ms=3, label="Flash with thinking"),
               Line2D([], [], color=AQUA, marker="o", ms=3, label="deferral, Qwen3-VL-8B"),
               Line2D([], [], color=ORANGE, marker="o", ms=3, label="deferral, Gemini 3.1 Pro"),
               Line2D([], [], marker="D", ls="", color=BLUE, label="decomposition"),
               Line2D([], [], marker="^", ls="", color=BLUE, label="hand-off: answer + confidence"),
               Line2D([], [], marker="^", ls="", color=BLUE, markerfacecolor="white", label="hand-off: answer only"),
               Line2D([], [], marker="*", ls="", color=INK, ms=8, label="LLM planner"),
               Line2D([], [], marker="*", ls="", color="white", markeredgecolor=INK, ms=8,
                      label="planner + accuracy priors")]
    handles.append(Line2D([], [], color="#b8b8b8", lw=3, alpha=0.6, label="Pareto front (cost, score)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- figure 6

def fig6_handoff():
    pooled = json.loads((RES / "handoff_pooled.json").read_text())
    want = [("rank - base", "ranking\n(vs names)"), ("conf - rank", "+ probabilities\n(vs ranking)"),
            ("conf - conf_raw", "calibrated vs\nraw probabilities")]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    width = 0.27
    for k, (vlm, label, color) in enumerate((("qwen3vl_8b", "Qwen3-VL-8B", AQUA),
                                             ("gemini25_flash_t0", "Gemini 2.5 Flash", BLUE),
                                             ("gemini31_pro_low", "Gemini 3.1 Pro", ORANGE))):
        for i, (contrast, _) in enumerate(want):
            r = next((p for p in pooled if p["vlm"] == vlm and p["contrast"] == contrast), None)
            if r is None:
                continue
            x = i + (k - 1) * width
            v = 100 * r["delta"]
            ax.bar(x, v, width * 0.92, color=color, label=label if i == 0 else None)
            ax.errorbar(x, v, yerr=[[v - 100 * r["ci_lo"]], [100 * r["ci_hi"] - v]], color=INK2, lw=0.8, capsize=2)
            top = 100 * r["ci_hi"] if v >= 0 else 100 * r["ci_lo"]
            ax.text(x, top + (0.5 if v >= 0 else -0.5), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.0, color=INK)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylim(-4.2, 19.5)
    ax.set_xticks(range(len(want)), [w[1] for w in want])
    ax.set_ylabel("VLM accuracy on deferred images (pts)")
    ax.set_title("The weaker the VLM, the more it uses the confidence", fontsize=8, color=INK, loc="left",
                 weight="bold")
    ax.legend(frameon=False, fontsize=6.3, loc="upper right", title="weakest → strongest", title_fontsize=6.0)
    _grid(ax)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
