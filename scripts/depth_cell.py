r"""Depth cell of the cross-task study: does VLM reasoning beat a depth foundation model on depth questions?

CV-Bench 3D (Omni3D: Hypersim / SUN RGB-D / nuScenes; objects marked with coloured boxes, 2 options):
  Depth     "which object is closer to the camera?"            -> geometry (perceptual)
  Distance  "which object is closer to the <reference> object?" -> geometry + object reference (compositional)
Specialists (no language): Depth Pro (metric depth + focal length) and Depth Anything V2 (relative).
  Depth:    the box whose central-region median depth is smaller is closer.
  Distance: box centres are back-projected to 3D with Depth Pro's depth and focal length.
VLMs answer the benchmark prompt directly (letter only). Hybrid: the questions where the specialist's
margin is smallest go to the VLM. Answers are cached per item (JSONL), so --n can grow step by step.

Decision ladder (per task): compare VLM vs the best specialist on the same items with a paired
bootstrap CI. CI < 0 -> closed (VLM loses); CI > 0 -> signal (scale up, add thinking); else grow --n.

Usage:
    python scripts/depth_cell.py --n 100 --vlms gemini25_flash_t0
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

from vfmvlm.config import OUTPUT_DIR
from vfmvlm.metrics import accuracy, paired_bootstrap
from vfmvlm.models import load_vlm

CELL = OUTPUT_DIR / "cells" / "depth"
TASKS = ("Depth", "Distance")
BUDGETS = (0.1, 0.2, 0.3, 0.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100, help="items per task (first n of a seeded shuffle)")
    parser.add_argument("--vlms", nargs="*", default=["gemini25_flash_t0"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reparse", action="store_true", help="re-score the cached answers with parse_option")
    args = parser.parse_args()
    if args.reparse:
        reparse()
        return

    data = load_dataset("nyu-visionx/CV-Bench", split="test")
    items = {}
    for task in TASKS:
        subset = data.filter(lambda r, t=task: r["task"] == t).shuffle(seed=args.seed)
        items[task] = subset.select(range(min(args.n, len(subset))))

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    for spec in ("depthpro", "dav2"):
        for task in TASKS:
            _run_specialist(spec, task, items[task], device)
    for key in args.vlms:
        vlm = load_vlm(key)
        for task in TASKS:
            _run_vlm(vlm, key, task, items[task], args.workers)
        vlm.unload()
    _report(items, args.vlms)


# --- specialists ------------------------------------------------------------------------------

_MODELS = {}


def _depth_model(spec: str, device: str):
    if spec not in _MODELS:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthProForDepthEstimation
        hf = {"depthpro": "apple/DepthPro-hf", "dav2": "depth-anything/Depth-Anything-V2-Large-hf"}[spec]
        cls = DepthProForDepthEstimation if spec == "depthpro" else AutoModelForDepthEstimation
        _MODELS[spec] = (AutoImageProcessor.from_pretrained(hf), cls.from_pretrained(hf).to(device).eval(), device)
    return _MODELS[spec]


@torch.inference_mode()
def _depth_map(spec: str, image, device: str) -> tuple[np.ndarray, float | None]:
    """Depth map at image resolution (metres for Depth Pro; Depth Anything returns relative disparity,
    converted to an inverse so that smaller = closer) and the focal length in pixels (Depth Pro only)."""
    processor, model, device = _depth_model(spec, device)
    inputs = processor(images=image, return_tensors="pt").to(device)
    outputs = model(**inputs)
    post = processor.post_process_depth_estimation(outputs, target_sizes=[(image.height, image.width)])[0]
    depth = post["predicted_depth"].float().cpu().numpy()
    if spec == "dav2":
        depth = 1.0 / np.maximum(depth, 1e-6)   # disparity -> inverse; only the order matters here
    focal = post.get("focal_length")
    return depth, (float(focal) if focal is not None else None)


def _box_depth(depth: np.ndarray, box) -> float:
    """Median depth of the central half of a box (the box edges often cover background)."""
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
    region = depth[int(max(cy - h, 0)):int(cy + h) + 1, int(max(cx - w, 0)):int(cx + w) + 1]
    return float(np.median(region)) if region.size else float(depth[int(cy), int(cx)])


def _point3d(depth: np.ndarray, box, focal: float, size) -> np.ndarray:
    x0, y0, x1, y1 = box
    u, v = (x0 + x1) / 2, (y0 + y1) / 2
    z = _box_depth(depth, box)
    return np.array([(u - size[0] / 2) * z / focal, (v - size[1] / 2) * z / focal, z])


def _run_specialist(spec: str, task: str, items, device: str) -> None:
    path = CELL / f"{spec}_{task}.jsonl"
    done = _done(path)
    todo = [r for r in items if str(r["idx"]) not in done]
    if task == "Distance" and spec == "dav2":
        return   # relative depth has no metric scale for 3D distances
    for r in tqdm(todo, desc=f"{spec}/{task}"):
        image = r["image"].convert("RGB")
        depth, focal = _depth_map(spec, image, device)
        if task == "Depth":
            a, b = (_box_depth(depth, box) for box in r["bbox"][:2])
            pred, margin = (0 if a < b else 1), abs(a - b) / max(a, b, 1e-6)
        else:
            # Distance boxes are stored [blue = option A, green = option B, red = reference] (checked on the
            # drawn box colours); Depth boxes are [red = A, blue = B].
            a, b, ref = (_point3d(depth, box, focal, image.size) for box in r["bbox"][:3])
            da, db = np.linalg.norm(a - ref), np.linalg.norm(b - ref)
            pred, margin = (0 if da < db else 1), abs(da - db) / max(da, db, 1e-6)
        _append(path, {"idx": str(r["idx"]), "pred": pred, "label": _label(r), "margin": margin})


# --- VLMs -------------------------------------------------------------------------------------


def _run_vlm(vlm, key: str, task: str, items, workers: int) -> None:
    path = CELL / f"{key}_{task}.jsonl"
    done = _done(path)
    todo = [r for r in items if str(r["idx"]) not in done]

    def ask(r):
        out = vlm.generate([r["image"].convert("RGB")], r["prompt"] + "\nAnswer with the option letter only.")
        return {"idx": str(r["idx"]), "pred": parse_option(out.text), "label": _label(r),
                "raw": out.text, "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "reasoning_tokens": out.reasoning_tokens, "latency_s": round(out.latency_s, 3)}

    with ThreadPoolExecutor(workers if vlm.spec.get("backend") else 1) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=f"{key}/{task}"):
            _append(path, row)


def parse_option(text: str) -> int:
    """Option index (A = 0, B = 1) from a VLM answer; -1 if it gives none (e.g. stops before answering).

    Gemini 2.5 Flash often ignores "letter only" and reasons first ("... the trailer (green box) is closer ...
    The final answer is $\\boxed{A}$"). Taking the first A/B anywhere in the upper-cased text, as the first version
    of this function did, then reads the "B" of "BY" or "BOX". The final answer is taken instead: a boxed letter,
    an "answer is (X)" phrase, a bare letter on the last line, or else the last "(X)"."""
    t = text.strip()
    for pattern in (r"boxed\{\s*\(?([AB])\)?\s*\}", r"answer(?: is)?\s*:?\s*\(?([AB])\)"):
        found = re.findall(pattern, t, re.IGNORECASE)
        if found:
            return "AB".index(found[-1].upper())
    last = re.fullmatch(r"\W*\(?([AB])\)?\W*", t.splitlines()[-1] if t else "", re.IGNORECASE)
    if last:   # a bare letter on the last line (the whole answer, or after the reasoning)
        return "AB".index(last.group(1).upper())
    found = re.findall(r"\(([AB])\)", t)
    return "AB".index(found[-1]) if found else -1


def reparse() -> None:
    """Re-score every cached VLM answer of this cell with parse_option (the answers keep their full text)."""
    for path in sorted([*CELL.glob("*_D*.jsonl"), *CELL.glob("handoff/*.jsonl")]):
        if path.name.startswith("._"):   # macOS metadata files
            continue
        rows = _read(path)
        if not rows or "raw" not in rows[0]:
            continue
        new = [dict(r, pred=parse_option(r["raw"])) for r in rows]
        changed = sum(a["pred"] != b["pred"] for a, b in zip(rows, new, strict=True))
        path.write_text("".join(json.dumps(r) + "\n" for r in new))
        print(f"{path.name}: {changed} of {len(rows)} predictions changed")


# --- report -----------------------------------------------------------------------------------


def _report(items, vlms) -> None:
    for task in TASKS:
        ids = [str(r["idx"]) for r in items[task]]
        rows = {name: _rows(CELL / f"{name}_{task}.jsonl") for name in ["depthpro", "dav2", *vlms]}
        labels = np.array([rows["depthpro"][i]["label"] for i in ids])
        pred = {n: np.array([rows[n][i]["pred"] for i in ids]) for n in rows if all(i in rows[n] for i in ids)}
        print(f"\n== CV-Bench {task}  (n={len(ids)})")
        for name, p in pred.items():
            print(f"  {name:<22} accuracy {100 * accuracy(labels, p):5.1f}")
        best = max((n for n in pred if n in ("depthpro", "dav2")), key=lambda n: accuracy(labels, pred[n]))
        margin = np.array([rows[best][i]["margin"] for i in ids])
        for name in vlms:
            if name not in pred:
                continue
            d = paired_bootstrap(accuracy, labels, pred[name], pred[best])
            verdict = ("CLOSED (VLM loses)" if d["ci_high"] < 0 else
                       "SIGNAL (VLM wins)" if d["ci_low"] > 0 else "unclear")
            print(f"  {name} minus {best}: {100 * d['delta']:+.1f} "
                  f"[{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]  -> {verdict}")
            cells = []
            for b in BUDGETS:
                routed = margin <= np.quantile(margin, b)
                hybrid = np.where(routed, pred[name], pred[best])
                g = paired_bootstrap(accuracy, labels, hybrid, pred[best])
                cells.append(f"{int(100 * b)}%: {100 * g['delta']:+.1f} [{100 * g['ci_low']:+.1f}]")
            print(f"    hybrid ({best} defers its lowest-margin questions to {name}): " + "  ".join(cells))
        report = {task: {n: float(accuracy(labels, p)) for n, p in pred.items()}}
        _append(CELL / "report.jsonl", {"task": task, "n": len(ids), **report})


def _label(r) -> int:
    return "AB".index(r["answer"].strip("()"))


def _rows(path: Path) -> dict:
    return {row["idx"]: row for row in _read(path)}


def _done(path: Path) -> set:
    return set(_rows(path))


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
