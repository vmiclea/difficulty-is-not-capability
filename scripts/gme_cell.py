r"""Verification cell 3: GroundingME (arXiv 2512.17495; 1,005 long descriptions, one target box each).

201 "Rejection" items describe an object that is NOT in the image (the right answer is no box); the rest have
one target. Same pipelines and scoring as the D³ cell (scripts/d3_cell.py): Grounding DINO, SigLIP re-scoring,
text-only rewrite, VLM boxes; thresholds tuned on a calibration split (balanced score = mean of target and
rejection items). GroundingME reports Qwen3-VL-8B rejection 0 -> 4.5 when thinking is switched on.

Usage:
    python scripts/gme_cell.py --calib 200 --vlms gemini25_flash_t0 gemini25_flash_t1k --stage answers
    python scripts/gme_cell.py --calib 200 --vlms gemini25_flash_t0 gemini25_flash_t1k --stage all
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import d3_cell as d  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402

d.CELL = OUTPUT_DIR / "cells" / "gme"   # reuse the D³ code with its own cache folder


def load_items(calib: int, seed: int) -> dict:
    data = load_dataset("lirang04/GroundingME", split="test")
    root = d.CELL / "images"
    root.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(seed).permutation(len(data))
    out = {"calib": [], "eval": []}
    for n, idx in enumerate(order):
        r = data[int(idx)]
        file = root / f"{r['id']}.jpg"
        if not file.is_file():
            r["image"].convert("RGB").save(file, quality=95)
        bbox = r["bbox"]
        rejection = r["subtask_l1"] == "Rejection"
        gt = [] if rejection or not bbox else [[float(v) for v in bbox]]
        out["calib" if n < calib else "eval"].append({
            "qid": str(r["id"]), "image": str(file), "text": r["description"], "negated": rejection,
            "calib": n < calib, "gt": gt, "subtask": r["subtask_l1"]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib", type=int, default=200)
    parser.add_argument("--vlms", nargs="*", default=["gemini25_flash_t0", "gemini25_flash_t1k"])
    parser.add_argument("--text-vlm", default="gemini25_flash_t0")
    parser.add_argument("--slow-vlms", nargs="*", default=[])
    parser.add_argument("--slow-images", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage", choices=("answers", "all"), default="all",
                        help="answers = VLM calls only (no GPU); all = also detections and the report")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    queries = load_items(args.calib, args.seed)
    every = queries["calib"] + queries["eval"]
    d._vlm_answers(args, every)
    if args.stage == "answers":
        return
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    cache = d.CELL / "detections.jsonl"
    done = set(d._rows(cache))
    rewrites = d._rows(d.CELL / "textnp.jsonl")
    todo = [q for q in every if q["qid"] not in done]
    det = d.Detector(device) if todo else None
    from PIL import Image
    for q in tqdm(todo, desc="detect"):
        image = Image.open(q["image"]).convert("RGB")
        phrase = rewrites.get(q["qid"], {}).get("phrase")
        d._append(cache, {"id": q["qid"], "raw": det.detect(image, q["text"][:900]),
                          "textnp": det.detect(image, phrase) if phrase else []})
    d._report(args, queries)


if __name__ == "__main__":
    main()
