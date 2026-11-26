r"""Verification cell 2: POPE-adversarial ("Is there a <object> in the image?", 50% yes / 50% no, COCO val2014).

The second verification benchmark next to D³, and the setting of "More Thinking, Less Seeing?" (2505.21523),
which reports that longer reasoning INCREASES hallucination: does a thinking budget help or hurt here?
Cheap specialists (no language reasoning), thresholds tuned on separate calibration items (balanced accuracy):
  siglip   SigLIP 2 image-text probability for "a photo of a <object>"
  gdino    Grounding DINO's highest box score for "<object>"
VLMs answer yes/no. Reported: accuracy (= balanced, classes are 50/50), yes-recall, no-recall (absence),
paired bootstrap vs the best cheap specialist, and a cascade where the specialist's "no" is final.

Usage:
    python scripts/pope_cell.py --n 1000 --calib 300 --vlms gemini25_flash_t0 gemini25_flash_t4k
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
from vfmvlm.vlm import thinking_unfinished

CELL = OUTPUT_DIR / "cells" / "pope"
OBJ = re.compile(r"Is there an? (.+?) in the im\w*ge\?", re.IGNORECASE)   # 57 questions say "imange"
THRESHOLDS = np.round(np.arange(0.02, 0.99, 0.02), 2)


def items(n: int, calib: int, seed: int):
    data = load_dataset("lmms-lab/POPE", "Full", split="adversarial").shuffle(seed=seed)
    picked = data.select(range(min(n + calib, len(data))))
    return picked.select(range(calib)), picked.select(range(calib, len(picked)))


@torch.inference_mode()
def specialists(rows, device: str) -> None:
    path = CELL / "specialists.jsonl"
    done = set(_rows(path))
    todo = [r for r in rows if str(r["question_id"]) not in done]
    if not todo:
        return
    from transformers import AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor
    sg_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch16-384")
    sg = AutoModel.from_pretrained("google/siglip2-so400m-patch16-384").to(device).eval()
    gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(device).eval()
    for r in tqdm(todo, desc="specialists"):
        image, obj = r["image"].convert("RGB"), OBJ.search(r["question"]).group(1)
        s_in = sg_proc(text=[f"a photo of a {obj}"], images=[image], padding="max_length", max_length=64,
                       truncation=True, return_tensors="pt").to(device)
        sg_p = float(torch.sigmoid(sg(**s_in).logits_per_text[0, 0]))
        g_in = gd_proc(images=image, text=f"{obj}.", return_tensors="pt").to(device)
        out = gd(**g_in)
        res = gd_proc.post_process_grounded_object_detection(out, g_in["input_ids"], threshold=0.0, text_threshold=0.0,
                                                             target_sizes=[(image.height, image.width)])[0]
        gd_s = float(res["scores"].max()) if len(res["scores"]) else 0.0
        _append(path, {"id": str(r["question_id"]), "siglip": sg_p, "gdino": gd_s})


def vlm_answers(key: str, rows, workers: int, limit: int | None = None) -> None:
    path = CELL / f"{key}.jsonl"
    done = set(_rows(path))
    todo = [r for r in rows if str(r["question_id"]) not in done][:limit]
    if not todo:
        return
    vlm = load_vlm(key)
    local = not vlm.spec.get("backend")
    max_tokens = (2048 if vlm.spec.get("thinking") else 16) if local else None

    def ask(r):
        out = vlm.generate([r["image"].convert("RGB")], r["question"] + " Answer yes or no.", max_tokens)
        answer = out.text.rsplit("</think>", 1)[-1].strip().lower()
        yes = 1 if re.search(r"\byes\b", answer) else 0 if re.search(r"\bno\b", answer) else -1
        if thinking_unfinished(out.text, vlm.spec):   # trace cut before "</think>": no answer (scored wrong)
            yes = -1
        return {"id": str(r["question_id"]), "pred": yes, "raw": answer[:80], "input_tokens": out.input_tokens,
                "output_tokens": out.output_tokens, "reasoning_tokens": out.reasoning_tokens}

    with ThreadPoolExecutor(workers if not local else 1) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=key):
            _append(path, row)
    vlm.unload()


def report(calib, ev, vlms) -> None:
    spec = _rows(CELL / "specialists.jsonl")
    y_cal = np.array([r["answer"] == "yes" for r in calib], dtype=int)
    y = np.array([r["answer"] == "yes" for r in ev], dtype=int)
    ids = [str(r["question_id"]) for r in ev]
    cheap = {}
    for kind in ("siglip", "gdino"):
        cal = np.array([spec[str(r["question_id"])][kind] for r in calib])
        thr = max(THRESHOLDS, key=lambda t, c=cal: accuracy(y_cal, (c >= t).astype(int)))
        cheap[kind] = (np.array([spec[i][kind] for i in ids]) >= thr).astype(int)
        print(f"  {kind} threshold {thr}")
    best = max(cheap, key=lambda k: accuracy(y, cheap[k]))
    print(f"\n== POPE-adversarial (n={len(ids)}, 50% yes)\n  {'pipeline':<24} {'n':>5} {'acc':>6} {'yes-rec':>8} "
          f"{'no-rec':>7}  vs {best} (paired)   cascade ({best} 'no' is final)")
    for name, p in cheap.items():
        print(f"  {name:<24} {len(ids):>5} {100 * accuracy(y, p):6.1f} {100 * p[y == 1].mean():8.1f} "
              f"{100 * (1 - p[y == 0]).mean():7.1f}")
    for key in vlms:
        rows = _rows(CELL / f"{key}.jsonl")
        mask = np.array([i in rows for i in ids])
        if not mask.any():
            continue
        p = np.array([rows[i]["pred"] for i in ids if i in rows])
        yy, b = y[mask], cheap[best][mask]
        d = paired_bootstrap(accuracy, yy, p, b)
        casc = np.where(b == 0, 0, p)
        c = paired_bootstrap(accuracy, yy, casc, p)
        print(f"  {key:<24} {mask.sum():>5} {100 * accuracy(yy, p):6.1f} {100 * (p[yy == 1] == 1).mean():8.1f} "
              f"{100 * (p[yy == 0] == 0).mean():7.1f}  {100 * d['delta']:+.1f} [{100 * d['ci_low']:+.1f}, "
              f"{100 * d['ci_high']:+.1f}]   {100 * accuracy(yy, casc):.1f} ({100 * c['delta']:+.1f} vs VLM)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--calib", type=int, default=300)
    parser.add_argument("--vlms", nargs="*", default=["gemini25_flash_t0", "gemini25_flash_t4k"])
    parser.add_argument("--slow-vlms", nargs="*", default=[], help="run on the first --slow-n eval items only")
    parser.add_argument("--slow-n", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", choices=("answers", "all"), default="all",
                        help="answers = VLM calls only (no specialists, no report)")
    args = parser.parse_args()
    calib, ev = items(args.n, args.calib, args.seed)
    for key in args.vlms:
        vlm_answers(key, list(ev), args.workers, args.slow_n if key in args.slow_vlms else None)
    if args.stage == "answers":
        return
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    specialists(list(calib) + list(ev), device)
    report(list(calib), list(ev), args.vlms)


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
