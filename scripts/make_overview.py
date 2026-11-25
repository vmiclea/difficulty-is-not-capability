r"""[D1] Overview figures built from real examples of the study (not schematic boxes).

  fig1_overview   the four fusion axes, each shown on one real input with the pipelines' actual outputs,
                  and the evaluation protocol that every comparison follows
  fig_tasks       the six capability types, one real example each, with the specialist's and the VLM's answer

Every number printed in the figures is read from cached per-item outputs (outputs/cells/, outputs/stage0/).
The only thing recomputed is the ReasonSeg masks for the four example queries, which the cell stores as
intersection / union counts only: `--masks` re-runs the cell's own Grounding DINO + SAM 2.1 code on them and
caches the masks in outputs/figures_cache/ (the IoUs it prints match outputs/cells/seg/results.jsonl).

Usage:
    python scripts/make_overview.py --masks     # once, needs the detector and SAM weights (GPU or MPS)
    python scripts/make_overview.py
"""

import argparse
import glob
import json
import os
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, FIG, GRID, INK, INK2, MUTED, ORANGE  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELLS = OUTPUT_DIR / "cells"
CACHE = OUTPUT_DIR / "figures_cache"
D3_ROOT = Path(os.environ.get("VFMVLM_D3_ROOT", ROOT / "dataset" / "d3"))
DATA = ROOT / "dataset"
PALE = "#eef4fc"
OK, BAD = "✓", "✗"

# The examples. ReasonSeg ids are ann_ids of ReasonSeg val; D³ ids are image_sentence ids of the eval split.
RS_SELECT, RS_DECOMP, RS_GALLERY = "307352084_54958c99e4_o", "7872473112_5c62c847fd_o", "5620115042_2a6e23e3a0_o"
CUB_IMG = "002.Laysan_Albatross/Laysan_Albatross_0104_630.jpg"
AIR_IMG = "1860580.jpg"
OCR_IMG = "025293001886/rgb_20190528_191138.jpg"
CVB_IDX, POPE_QID = "1733", "664"
D3_BUDGET, D3_GALLERY = "8922_406", "4564_142"


# ---------------------------------------------------------------- data

def _jsonl(path: Path, key: str = "id") -> dict:
    return {str(r[key]): r for r in map(json.loads, open(path))}


def _masks() -> None:
    """Re-run the ReasonSeg cell's own pipeline on the example queries and cache image, masks and boxes."""
    import seg_cell as sc
    import torch
    from datasets import load_dataset
    answers = _jsonl(CELLS / "seg" / "gemini25_flash_t0_answers.jsonl")
    data = load_dataset("Ricky06662/ReasonSeg_val", split="test")
    ids = [str(i) for i in data["ann_id"]]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    models = sc.Models(device)
    CACHE.mkdir(parents=True, exist_ok=True)
    for rid in (RS_SELECT, RS_DECOMP, RS_GALLERY):
        row = data[ids.index(rid)]
        image, gt, a = row["image"].convert("RGB"), np.array(row["mask"], dtype=bool), answers[rid]
        boxes, scores = models.boxes(image, row["text"])
        text_boxes, _ = models.boxes(image, a["textnp"])
        vlm_box = sc.parse_box(a["raw_box"], image.width, image.height, "yxyx")
        out = {"gd": models.mask(image, boxes[0]), "tx": models.mask(image, text_boxes[0]),
               "vl": models.mask(image, vlm_box)}
        iou = {k: float((m & gt).sum() / max((m | gt).sum(), 1)) for k, m in out.items()}
        image.save(CACHE / f"rs_{rid}.jpg", quality=92)
        np.savez_compressed(CACHE / f"rs_{rid}.npz", gt=gt, **out)
        meta = {"text": row["text"], "np": a["np"], "textnp": a["textnp"], "gd_score": scores[0], "iou": iou}
        (CACHE / f"rs_{rid}.json").write_text(json.dumps(meta, indent=1))
        print(rid, {k: round(v, 2) for k, v in iou.items()})


def _rs(rid: str) -> tuple:
    meta = json.loads((CACHE / f"rs_{rid}.json").read_text())
    rows = map(json.loads, (CELLS / "seg" / "results.jsonl").read_text().splitlines())
    stored = {r["pipeline"]: r["inter"] / max(r["union"], 1) for r in rows if r["id"] == rid}
    for k, pipe in (("gd", "gdino"), ("tx", "gemini25_flash_t0-textnp"), ("vl", "gemini25_flash_t0-box")):
        assert abs(meta["iou"][k] - stored[pipe]) < 0.01, (rid, k, meta["iou"][k], stored[pipe])
    return Image.open(CACHE / f"rs_{rid}.jpg"), np.load(CACHE / f"rs_{rid}.npz"), meta


def _d3(qid: str) -> dict:
    import d3_cell
    q = {x["qid"]: x for x in d3_cell.load_queries(D3_ROOT, 240, 40, 42)["eval"]}[qid]
    t0 = _jsonl(CELLS / "d3" / "gemini25_flash_t0_boxes.jsonl")[qid]
    t1 = _jsonl(CELLS / "d3" / "gemini25_flash_t1k_boxes.jsonl")[qid]
    det = max(_jsonl(CELLS / "d3" / "detections.jsonl")[qid]["raw"], key=lambda r: r["gd"])
    return {"query": q, "image": Image.open(q["image"]).convert("RGB"), "t0": t0, "t1": t1, "det": det}


def _probe(model: str, dataset: str, image_id: str) -> tuple:
    z = np.load(OUTPUT_DIR / "stage0" / model / dataset / "test.npz", allow_pickle=True)
    k = [str(i) for i in z["ids"]].index(image_id)
    return z["probs"][k], [str(c) for c in z["classes"]], int(z["labels"][k])


def _handoff(vlm_dir: str, dataset: str, image_id: str) -> dict:
    d = CELLS / "handoff" / "siglip2_so400m16@384-ce-s42" / vlm_dir
    return {v: _jsonl(d / f"{dataset}_{v}.jsonl")[image_id]["pred"] for v in ("base", "conf")}


# ---------------------------------------------------------------- drawing helpers

def _show(ax, image, focus: float = 0.5) -> tuple:
    """Crop to the panel's own aspect ratio (focus = horizontal centre of the crop, 0-1); returns the crop
    offset for overlays."""
    pos = ax.get_position()
    aspect = pos.width * ax.figure.get_figwidth() / (pos.height * ax.figure.get_figheight())
    w, h = image.size
    if w / h > aspect:
        nw = int(h * aspect)
        left = int(min(max(focus * w - nw / 2, 0), w - nw))
        x0, y0, image = left, 0, image.crop((left, 0, left + nw, h))
    else:
        nh = int(w / aspect)
        x0, y0, image = 0, (h - nh) // 2, image.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    ax.imshow(image, aspect="auto")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True), s.set_color(GRID), s.set_linewidth(0.6)
    return x0, y0


def _mask(ax, mask, offset, color, alpha=0.45, edge=True, frame=False) -> None:
    x0, y0 = offset
    h, w = ax.images[0].get_array().shape[:2]
    m = mask[y0:y0 + h, x0:x0 + w]
    rgba = np.zeros((*m.shape, 4))
    rgba[m] = (*matplotlib.colors.to_rgb(color), alpha)
    ax.imshow(rgba, interpolation="nearest", aspect="auto")
    if edge:
        ax.contour(m, levels=[0.5], colors=[color], linewidths=1.1)
    if frame and m.any():   # small objects: a box around the mask so it reads at print size
        ys, xs = np.nonzero(m)
        pad = 0.03 * max(m.shape)
        ax.add_patch(Rectangle((xs.min() - pad, ys.min() - pad), xs.max() - xs.min() + 2 * pad,
                               ys.max() - ys.min() + 2 * pad, fill=False, ec=color, lw=1.6))


def _box(ax, box, offset, color, dashed=False, label=None) -> None:
    x0, y0 = offset
    a, b, c, d = box
    ax.add_patch(Rectangle((a - x0, b - y0), c - a, d - b, fill=False, ec=color, lw=1.8,
                           ls=(0, (3, 2)) if dashed else "-"))
    if label:
        ax.text(a - x0 + 4, b - y0 + 4, label, color="white", fontsize=6, va="top", weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none"))


def _chars(fig, frac: float, size: float) -> int:
    """How many characters of DejaVu Sans at `size` pt fit in `frac` of the figure width."""
    return int(frac * fig.get_figwidth() * 72 / (size * 0.55))


def _lines(fig, x, y, rows, frac, size=6.6, gap=0.032) -> float:
    """Outcome rows: (mark, text) with mark in {OK, BAD, None}; wraps text to `frac` of the figure width;
    returns the y below the last row."""
    for mark, text in rows:
        wrapped = textwrap.wrap(text, _chars(fig, frac - (0.016 if mark else 0), size)) or [""]
        if mark:
            fig.text(x, y, mark, color=BLUE if mark == OK else ORANGE, fontsize=size + 1.5, weight="bold",
                     va="top")
        for n, part in enumerate(wrapped):
            fig.text(x + (0.016 if mark else 0), y - n * gap * 0.82, part, fontsize=size,
                     color=INK if mark else INK2, va="top", style="normal" if mark else "italic")
        y -= gap * (0.82 * len(wrapped) + 0.25)
    return y


def _quote(text: str, words: int = 14) -> str:
    """The last sentence of a long query (the question itself), abridged with an ellipsis."""
    parts = [p for p in re.split(r"(?<=[.?!,])\s+", text.strip()) if p]
    q = parts[-1] if len(parts) > 1 else text
    if len(parts) > 1 and len(q.split()) < 6:
        q = " ".join(parts[-2:])
    if q != text:
        q = "…" + q
    tokens = q.split()
    return "“" + (" ".join(tokens[:words]) + ("…" if len(tokens) > words else "")) + "”"


# ---------------------------------------------------------------- figure 1

def fig1_overview():
    sel_img, sel_m, sel = _rs(RS_SELECT)
    dec_img, dec_m, dec = _rs(RS_DECOMP)
    probs, classes, label = _probe("siglip2_so400m16@384-ce-s42", "cub200", CUB_IMG)
    qwen = _handoff("qwen3vl_8b", "cub200", CUB_IMG)
    top = np.argsort(-probs)[:3]
    kendo = _d3(D3_BUDGET)
    assert classes[top[0]] == classes[label] and qwen["base"] != label and qwen["conf"] == label
    assert kendo["t0"]["boxes"] and not kendo["t1"]["boxes"] and not kendo["query"]["gt"]

    fig = plt.figure(figsize=(6.2, 4.4))
    cols = [0.0, 0.2525, 0.505, 0.7575]
    cw = 0.2425
    heads = [("1", "Selection", "when to call the VLM"),
             ("2", "Information transfer", "what the specialist hands over"),
             ("3", "Decomposition", "who solves which sub-problem"),
             ("4", "Budget", "how much the VLM reasons")]
    for x, (n, name, q) in zip(cols, heads, strict=True):
        fig.patches.append(FancyBboxPatch((x, 0.905), cw, 0.09, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, fc=PALE, ec="none"))
        fig.text(x + 0.016, 0.962, n, fontsize=8.5, weight="bold", color="white", va="center", ha="center",
                 bbox=dict(boxstyle="circle,pad=0.22", fc=BLUE, ec="none"))
        fig.text(x + 0.036, 0.962, name, fontsize=7.5, weight="bold", color=INK, va="center")
        fig.text(x + 0.036, 0.926, q, fontsize=6.0, color=INK2, va="center")

    axes = [fig.add_axes((x, 0.545, cw, 0.345)) for x in cols]
    size, ytop = 6.4, 0.522
    ends = []

    # 1 Selection: a confident specialist that is wrong is never deferred.
    off = _show(axes[0], sel_img)
    _mask(axes[0], sel_m["gd"], off, ORANGE)
    _mask(axes[0], sel_m["vl"], off, BLUE)
    ends.append(_lines(fig, cols[0], ytop, [
        (None, _quote(sel["text"], 12)),
        (None, f"detector confidence {sel['gd_score']:.2f}: kept, never deferred"),
        (BAD, f"Detector + SAM: IoU {sel['iou']['gd']:.2f}"),
        (OK, f"VLM box + SAM: IoU {sel['iou']['vl']:.2f}")], cw, size))

    # 2 Information transfer: the specialist's probabilities change a weak VLM's answer.
    _show(axes[1], Image.open(DATA / "cub200" / "CUB_200_2011" / "images" / CUB_IMG).convert("RGB"))
    inset = axes[1].inset_axes((0.03, 0.04, 0.94, 0.34))
    names = [classes[t] for t in top][::-1]
    inset.barh(range(3), probs[top][::-1], color=[MUTED, MUTED, BLUE], height=0.55)
    for i, (nm, p) in enumerate(zip(names, probs[top][::-1], strict=True)):
        inset.text(p + 0.02, i, f"{p:.2f}  {nm}", va="center", fontsize=5.8, color=INK)
    inset.set_xlim(0, 1.25), inset.set_ylim(-0.6, 3.1), inset.set_yticks([]), inset.set_xticks([])
    inset.patch.set_facecolor("white"), inset.patch.set_alpha(0.85)
    for s in inset.spines.values():
        s.set_visible(False)
    inset.text(0.02, 2.65, "specialist's top-3 (SigLIP 2 probe)", fontsize=5.6, color=INK2, va="center")
    ends.append(_lines(fig, cols[1], ytop, [
        (None, "top-3 handed to the VLM (Qwen3-VL-8B)"),
        (BAD, f"names only → {classes[qwen['base']]}"),
        (OK, f"names + probabilities → {classes[qwen['conf']]}")], cw, size))

    # 3 Decomposition: the VLM interprets the query, the specialists execute it.
    off = _show(axes[2], dec_img)
    _mask(axes[2], dec_m["gd"], off, ORANGE)
    _mask(axes[2], dec_m["tx"], off, BLUE, alpha=0.6, frame=True)
    ends.append(_lines(fig, cols[2], ytop, [
        (None, _quote(dec["text"], 12)),
        (None, f"VLM rewrites the query from its text → “{dec['textnp'].lower()}”"),
        (BAD, f"Detector on the raw query: IoU {dec['iou']['gd']:.2f}"),
        (OK, f"Detector + SAM on the rewrite: IoU {dec['iou']['tx']:.2f}")], cw, size))

    # 4 Budget: a small thinking budget lets the VLM verify a negated description.
    off = _show(axes[3], kendo["image"])
    _box(axes[3], kendo["t0"]["boxes"][0], off, ORANGE, dashed=True, label="no thinking")
    ends.append(_lines(fig, cols[3], ytop, [
        (None, f"“{kendo['query']['text']}”: no such athlete in the image"),
        (BAD, "Flash, no thinking: draws a box"),
        (OK, f"Flash, 1k budget ({kendo['t1']['reasoning_tokens']} tokens used): returns nothing")], cw, size))

    findings = ["Confidence marks difficulty for the specialist, not where the VLM helps (AUROC 0.47–0.48).",
                "Ranking and confidence carry the hand-off; the weaker the VLM, the more it uses the confidence.",
                "The VLM interprets, the specialists execute: +24 to +34 gIoU, mostly from language alone.",
                "Thinking pays for verifying compositional descriptions, as a step; not for recognition."]
    box_top = min(ends) - 0.012
    wrapped = [textwrap.wrap(f, _chars(fig, cw - 0.02, 6.5)) for f in findings]
    line = 6.5 * 1.4 / 72 / fig.get_figheight()          # one text line, in figure fractions
    box_h = max(map(len, wrapped)) * line + 0.03
    for x, lines in zip(cols, wrapped, strict=True):
        fig.patches.append(FancyBboxPatch((x, box_top - box_h), cw, box_h,
                                          boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure,
                                          fc="white", ec=BLUE, lw=0.8))
        fig.text(x + 0.01, box_top - 0.015, "\n".join(lines), fontsize=6.5, color=INK, va="top", linespacing=1.4)

    protocol = ("Every comparison:  reference = best cheap specialist  ·  budgets chosen out of fold  "
                "·  paired bootstrap, image-clustered 95% CIs  ·  VLM cost per 1,000 inputs")
    fig.text(0.5, box_top - box_h - 0.045, protocol, ha="center", fontsize=5.6, color=INK2,
             bbox=dict(boxstyle="round,pad=0.45", fc="#f4f3f0", ec="none"))
    return fig


# ---------------------------------------------------------------- capability gallery

def fig_tasks():
    air_p, air_c, air_y = _probe("siglip2_so400m16@384-ce-s42", "fgvc_aircraft", AIR_IMG)
    air_vlm = _handoff("", "fgvc_aircraft", AIR_IMG)["base"]
    ocr_v, ocr_c, ocr_y = _probe("siglip2_so400m16@384-lp-s42", "finegrainocr", OCR_IMG)
    ocr_t, _, _ = _probe("ocr-tfidf-lp-s42", "finegrainocr", OCR_IMG)
    assert air_p.argmax() == air_y != air_vlm and ocr_t.argmax() == ocr_y != ocr_v.argmax()
    depth = {k: _jsonl(CELLS / "depth" / f"{k}_Depth.jsonl", "idx")[CVB_IDX]
             for k in ("depthpro", "gemini25_flash_t4k")}
    from datasets import load_dataset
    cvb = load_dataset("nyu-visionx/CV-Bench", split="test")[int(CVB_IDX)]
    choices = cvb["choices"]
    pope = load_dataset("lmms-lab/POPE", "Full", split="adversarial")
    prow = pope[[str(q) for q in pope["question_id"]].index(POPE_QID)]
    pdet = _jsonl(CELLS / "pope" / "specialists.jsonl")[POPE_QID]["gdino"]
    pvlm = _jsonl(CELLS / "pope" / "gemini25_flash_t0.jsonl")[POPE_QID]["pred"]
    assert prow["answer"] == "no" and pvlm == 0
    rs_img, rs_m, rs = _rs(RS_GALLERY)
    d3 = _d3(D3_GALLERY)

    fig = plt.figure(figsize=(6.2, 5.6))
    tiles = [
        ("Fine-grained recognition", "FGVC Aircraft; also CUB, Cars, Pets",
         glob.glob(str(DATA / "fgvc_aircraft" / "**" / AIR_IMG), recursive=True)[0],
         [(None, "Which aircraft variant is this?"),
          (OK, f"SigLIP 2 probe: {air_c[air_y]} ({air_p.max():.2f})"),
          (BAD, f"Gemini Flash, names only: {air_c[air_vlm]}")], "Cheap fusion wins"),
        ("Text-defined products", "FineGrainOCR, 256 grocery SKUs",
         str(CACHE / ("ocr_" + OCR_IMG.replace("/", "_"))),
         [(None, "Which SKU? Look-alike packs differ in print only."),
          (BAD, f"SigLIP 2 probe: a look-alike SKU ({ocr_v.max():.2f})"),
          (OK, "OCR text probe: the right SKU")], "Cheap OCR fusion wins"),
        ("Geometry", "CV-Bench 3D; fresh NYUv2 questions",
         None, [(None, f"Closer: the {choices[0]} (red) or the {choices[1]} (blue)?"),
                (OK if depth["depthpro"]["pred"] == depth["depthpro"]["label"] else BAD,
                 f"Depth Pro: {choices[depth['depthpro']['pred']]}"),
                (OK if depth["gemini25_flash_t4k"]["pred"] == depth["gemini25_flash_t4k"]["label"] else BAD,
                 f"Gemini Flash, 4k thinking: {choices[depth['gemini25_flash_t4k']['pred']]}")],
         "Specialist wins"),
        ("Reasoning segmentation", "ReasonSeg val and test",
         None, [(None, _quote(rs["text"], 12)),
                (BAD, f"Detector on the query: IoU {rs['iou']['gd']:.2f}"),
                (OK, f"VLM rewrite → detector + SAM: IoU {rs['iou']['tx']:.2f}")], "VLM interprets"),
        ("Described-object grounding", "D³ (negations, absent targets); GroundingME",
         None, [(None, f"“{d3['query']['text']}”"),
                (BAD, f"Detector's top box ({d3['det']['gd']:.2f})"),
                (OK, "Gemini Flash's box")], "VLM needed; defer or split"),
        ("Object existence", "POPE, adversarial split",
         None, [(None, f"“{prow['question']}”  (answer: no)"),
                (BAD, f"Detector: yes (score {pdet:.2f})"),
                (OK, "Gemini Flash: no")], "VLM wins"),
    ]
    xs, ys = [0.01, 0.343, 0.676], [0.53, 0.04]
    w, h = 0.314, 0.27
    for n, (title, bench, path, rows, verdict) in enumerate(tiles):
        x, y0 = xs[n % 3], ys[n // 3]
        fig.text(x, y0 + 0.445, title, fontsize=8.2, weight="bold", color=INK, va="top")
        fig.text(x, y0 + 0.418, bench, fontsize=6.2, color=MUTED, va="top")
        ax = fig.add_axes((x, y0 + 0.13, w, h))
        if n == 0:
            _show(ax, Image.open(path).convert("RGB"))
        elif n == 1:
            _show(ax, Image.open(path).convert("RGB"), focus=0.68)   # the dataset's photos are dark: crop to the pack
        elif n == 2:
            _show(ax, cvb["image"].convert("RGB"))
        elif n == 3:
            off = _show(ax, rs_img)
            _mask(ax, rs_m["gd"], off, ORANGE)
            _mask(ax, rs_m["tx"], off, BLUE, alpha=0.6, frame=True)
        elif n == 4:
            off = _show(ax, d3["image"])
            _box(ax, d3["det"]["box"], off, ORANGE)
            _box(ax, d3["t0"]["boxes"][0], off, BLUE)
        else:
            _show(ax, prow["image"].convert("RGB"))
        ax.text(0.98, 0.97, verdict, transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color="white",
                weight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=BLUE if "VLM" in verdict else INK2,
                                         ec="none", alpha=0.92))
        _lines(fig, x, y0 + 0.118, rows, w, size=6.4, gap=0.028)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", action="store_true", help="recompute the ReasonSeg example masks first")
    args = parser.parse_args()
    if args.masks:
        _masks()
    for fn in (fig1_overview, fig_tasks):
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{fn.__name__}.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {fn.__name__}")


if __name__ == "__main__":
    main()
