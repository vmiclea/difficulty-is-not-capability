r"""[D1] Compute cost of the cheap specialists (and of the local VLM, on the same GPU), for the accuracy-cost study.

Every pipeline is timed on real benchmark inputs on one NVIDIA L4 (g2-standard-8), batch size 1, after warm-up, with
CUDA synchronisation around each call; reported as GPU-seconds per input (mean and median over N inputs). Images:
ReasonSeg val (segmentation pipelines, encoders), CV-Bench 3D (depth). The specialists' cost per 1,000 inputs in
dollars follows from the on-demand price of the machine (L4_USD_PER_H). The OCR reader of FineGrainOCR is Google
Cloud Vision (an API: priced per image, not timed here).

Output: outputs/results/compute.csv

Usage:
    python scripts/time_specialists.py --n 50
"""

import argparse
import csv
import json
import statistics
import time

import numpy as np
import torch
from datasets import load_dataset

from vfmvlm.config import OUTPUT_DIR

L4_USD_PER_H = 0.85
OUT = OUTPUT_DIR / "results" / "compute.csv"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time(fn, inputs, warmup=3) -> list[float]:
    for x in inputs[:warmup]:
        fn(x)
    out = []
    for x in inputs:
        _sync()
        t = time.perf_counter()
        fn(x)
        _sync()
        out.append(time.perf_counter() - t)
    return out


def _row(name, what, secs) -> dict:
    mean = statistics.fmean(secs)
    return {"pipeline": name, "unit": what, "n": len(secs), "gpu_s_mean": round(mean, 4),
            "gpu_s_median": round(statistics.median(secs), 4),
            "usd_per_1k": round(1000 * mean * L4_USD_PER_H / 3600, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    rows = []
    rs = load_dataset("Ricky06662/ReasonSeg_val", split="test").select(range(args.n))
    images = [r["image"].convert("RGB") for r in rs]
    queries = [r["text"] for r in rs]

    # 1. frozen encoders (+ linear probe: a matrix product, negligible): one image per call
    from vfmvlm.models import load_vfm
    for key in ("siglip2_so400m16", "dinov2_vitb14", "dinov3_vitb16"):
        enc = load_vfm(key)
        rows.append(_row(f"encoder {key}", "image", _time(lambda im, enc=enc: enc.encode([im]), images)))
        enc.unload()
        torch.cuda.empty_cache()
        print(rows[-1], flush=True)

    # 2. detector + segmenter pipelines (the ReasonSeg cell's own code)
    import seg_cell as sc
    m = sc.Models("cuda")

    def gdino_sam(i):
        boxes, _ = m.boxes(images[i], queries[i])
        m.mask(images[i], boxes[0])

    def gdino_siglip_sam(i):
        boxes, _ = m.boxes(images[i], queries[i])
        m.mask(images[i], boxes[m.siglip_pick(images[i], queries[i], boxes)])

    def gdino_siglip(i):   # D3-style presence scoring: detector boxes re-scored by SigLIP 2, no mask
        boxes, _ = m.boxes(images[i], queries[i])
        m.siglip_pick(images[i], queries[i], boxes)

    idx = list(range(len(images)))
    for name, fn in (("Grounding DINO + SAM 2.1", gdino_sam), ("Grounding DINO + SigLIP 2 re-rank + SAM 2.1",
                     gdino_siglip_sam), ("Grounding DINO + SigLIP 2 scoring (no mask)", gdino_siglip)):
        rows.append(_row(name, "query", _time(fn, idx)))
        print(rows[-1], flush=True)
    # stage by stage (each stage timed on its own, inputs from the previous stage precomputed)
    boxes = {i: m.boxes(images[i], queries[i])[0] for i in idx}
    for name, fn in (("stage: Grounding DINO (top-5 boxes)", lambda i: m.boxes(images[i], queries[i])),
                     ("stage: SigLIP 2 re-rank of the 5 boxes", lambda i: m.siglip_pick(images[i], queries[i],
                                                                                        boxes[i])),
                     ("stage: SAM 2.1 mask from one box", lambda i: m.mask(images[i], boxes[i][0]))):
        rows.append(_row(name, "query", _time(fn, idx)))
        print(rows[-1], flush=True)
    m = None   # free the models before the next block
    torch.cuda.empty_cache()

    # 3. depth (the depth cell's own loader), CV-Bench 3D images
    import depth_cell as dc
    cvb = load_dataset("nyu-visionx/CV-Bench", split="test")
    depth_images = [cvb[i]["image"].convert("RGB") for i in range(len(cvb)) if cvb[i]["task"] == "Depth"][:args.n]
    rows.append(_row("Depth Pro", "image", _time(lambda im: dc._depth_map("depthpro", im, "cuda"), depth_images)))
    print(rows[-1], flush=True)
    dc._MODELS.clear()
    torch.cuda.empty_cache()

    # 4. the local VLM on the same GPU, for comparison (box prompt on ReasonSeg; names-only classification prompt)
    from vfmvlm.models import load_vlm
    vlm = load_vlm("qwen3vl_8b")

    def qwen_box(i):
        im = images[i].copy()
        im.thumbnail((1280, 1280))
        vlm.generate([im], sc.BOX_PROMPT.format(q=queries[i]))

    rows.append(_row("Qwen3-VL-8B, one box answer", "query", _time(qwen_box, idx)))
    print(rows[-1], flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT.with_suffix(".json")).write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": rows}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    np.random.seed(0)
    main()
