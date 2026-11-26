r"""Contamination check for the depth cell: freshly generated depth questions with ground-truth depth.

Qwen3-VL-8B matched Depth Pro on CV-Bench (98 / 92), which may reflect training on CV-Bench-like
Omni3D data. Here the questions are new: NYUv2 val images (288x384) with measured depth (metres),
marks drawn by this script, wording not used by any benchmark.
  points   two marked points (red A, blue B); "which point is closer to the camera?"
  objects  two labelled regions (red box A, blue box B; largest blob of two NYU-13 classes)
Pairs are kept only when the ground-truth depth ratio is >= 1.15 (median depth for regions).
Specialist: Depth Pro + the same rule (median depth at the mark). VLMs answer A or B.

Usage:
    python scripts/fresh_depth.py --n 200 --vlms qwen3vl_8b gemini25_flash_t0
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image, ImageDraw
from scipy import ndimage
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from depth_cell import parse_option  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402
from vfmvlm.metrics import accuracy, paired_bootstrap  # noqa: E402
from vfmvlm.models import load_vlm  # noqa: E402

CELL = OUTPUT_DIR / "cells" / "fresh_depth"
NYU13 = ["bed", "books", "ceiling", "chair", "floor", "furniture", "objects", "picture", "sofa", "table", "tv",
         "wall", "window"]
OBJECTS = {0, 3, 7, 8, 9, 10, 12}   # bed, chair, picture, sofa, table, tv, window: nameable, bounded objects
Q_POINTS = ("Two points are marked in this image: point A (red circle) and point B (blue circle). "
            "Which point is closer to the camera?\n(A) point A\n(B) point B\nAnswer with the option letter only.")
Q_OBJECTS = ("Two objects are marked in this image: the {a} in the red box (A) and the {b} in the blue box (B). "
             "Which of the two is closer to the camera?\n(A) the {a}\n(B) the {b}\nAnswer with the option letter only.")


def build(n: int, seed: int) -> list[dict]:
    path = CELL / "questions.jsonl"
    if path.is_file():
        # image paths were written on the machine that built the questions: resolve them in this cache folder
        return [dict(q, image=str(CELL / "images" / Path(q["image"]).name))
                for q in (json.loads(line) for line in path.read_text().splitlines())]
    rng = np.random.default_rng(seed)
    data = load_dataset("tanganke/nyuv2", split="val")
    order = rng.permutation(len(data))
    (CELL / "images").mkdir(parents=True, exist_ok=True)
    out = []
    for idx in order:
        if len(out) >= 2 * n:
            break
        r = data[int(idx)]
        rgb = (np.transpose(np.array(r["image"]), (1, 2, 0)) * 255).astype(np.uint8)
        depth = np.array(r["depth"])[0]
        seg = np.array(r["segmentation"])
        kind = "points" if sum(q["task"] == "points" for q in out) < n else "objects"
        q = _points(rng, depth) if kind == "points" else _objects(rng, depth, seg)
        if q is None:
            continue
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for mark, colour in zip(q["marks"], ("red", "blue"), strict=True):
            if kind == "points":
                x, y = mark
                draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=colour, width=3)
            else:
                draw.rectangle(mark, outline=colour, width=3)
        file = CELL / "images" / f"{kind}_{int(idx)}.png"
        image.save(file)
        prompt = Q_POINTS if kind == "points" else Q_OBJECTS.format(a=q["names"][0], b=q["names"][1])
        out.append({"id": f"{kind}_{int(idx)}", "task": kind, "image": str(file), "prompt": prompt,
                    "marks": q["marks"], "label": q["label"], "ratio": q["ratio"]})
    path.write_text("".join(json.dumps(q) + "\n" for q in out))
    return out


def _points(rng, depth):
    ys, xs = np.nonzero(depth > 0)
    for _ in range(50):
        i, j = rng.integers(0, len(ys), 2)
        a, b = (int(xs[i]), int(ys[i])), (int(xs[j]), int(ys[j]))
        if np.hypot(a[0] - b[0], a[1] - b[1]) < 60 or min(a[0], b[0]) < 10 or min(a[1], b[1]) < 10:
            continue
        da, db = depth[a[1], a[0]], depth[b[1], b[0]]
        ratio = max(da, db) / min(da, db)
        if ratio >= 1.15:
            return {"marks": [a, b], "label": int(db < da), "ratio": float(ratio)}
    return None


def _objects(rng, depth, seg):
    present = [c for c in OBJECTS if (seg == c).sum() > 800]
    if len(present) < 2:
        return None
    a, b = rng.choice(present, 2, replace=False)
    boxes, meds = [], []
    for c in (a, b):
        lab, n = ndimage.label(seg == c)
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        blob = lab == (int(np.argmax(sizes)) + 1)
        valid = depth[blob & (depth > 0)]
        if valid.size < 200:
            return None
        ys, xs = np.nonzero(blob)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        meds.append(float(np.median(valid)))
    ratio = max(meds) / min(meds)
    if ratio < 1.15:
        return None
    return {"marks": boxes, "names": [NYU13[a], NYU13[b]], "label": int(meds[1] < meds[0]), "ratio": ratio}


@torch.inference_mode()
def depth_pro(questions: list[dict]) -> None:
    from transformers import AutoImageProcessor, DepthProForDepthEstimation
    path = CELL / "depthpro.jsonl"
    done = set(_rows(path))
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "mps"
    proc = AutoImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(device).eval()
    for q in tqdm(todo, desc="depthpro"):
        image = Image.open(q["image"]).convert("RGB")   # the marks are thin; the rule reads depth at the marks
        out = model(**proc(images=image, return_tensors="pt").to(device))
        d = proc.post_process_depth_estimation(out, target_sizes=[(image.height, image.width)])[0]["predicted_depth"]
        d = d.float().cpu().numpy()
        vals = []
        for m in q["marks"]:
            if q["task"] == "points":
                x, y = m
                vals.append(float(np.median(d[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4])))
            else:
                x0, y0, x1, y1 = m
                cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
                vals.append(float(np.median(d[int(cy - h):int(cy + h) + 1, int(cx - w):int(cx + w) + 1])))
        _append(path, {"id": q["id"], "pred": int(vals[1] < vals[0]), "label": q["label"]})


def vlm_answers(key: str, questions: list[dict], workers: int) -> None:
    path = CELL / f"{key}.jsonl"
    done = set(_rows(path))
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        return
    vlm = load_vlm(key)

    def ask(q):
        out = vlm.generate([Image.open(q["image"]).convert("RGB")], q["prompt"])
        return {"id": q["id"], "pred": parse_option(out.text), "label": q["label"], "raw": out.text,
                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "reasoning_tokens": out.reasoning_tokens}

    with ThreadPoolExecutor(workers if vlm.spec.get("backend") else 1) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=key):
            _append(path, row)
    vlm.unload()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200, help="questions per task")
    parser.add_argument("--vlms", nargs="*", default=["qwen3vl_8b", "gemini25_flash_t0"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    questions = build(args.n, args.seed)
    depth_pro(questions)
    for key in args.vlms:
        vlm_answers(key, questions, args.workers)
    for task in ("points", "objects"):
        qs = [q for q in questions if q["task"] == task]
        ids = [q["id"] for q in qs]
        labels = np.array([q["label"] for q in qs])
        preds = {n: np.array([_rows(CELL / f"{n}.jsonl")[i]["pred"] for i in ids]) for n in ["depthpro", *args.vlms]}
        print(f"\n== fresh NYUv2 {task} (n={len(ids)}, label balance {labels.mean():.2f})")
        for n, p in preds.items():
            print(f"  {n:<20} accuracy {100 * accuracy(labels, p):5.1f}")
        for n in args.vlms:
            d = paired_bootstrap(accuracy, labels, preds[n], preds["depthpro"])
            print(f"  {n} minus depthpro: {100 * d['delta']:+.1f} "
                  f"[{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]")


def _rows(path: Path) -> dict:
    if not path.is_file():
        return {}
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
