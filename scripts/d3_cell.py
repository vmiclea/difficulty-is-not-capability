r"""Detection cell of the cross-task study: D³ described object detection (Xie et al., NeurIPS 2023).

Each (image, description) pair from the image's scenario group is one query; the description may be
present (boxes to find) or absent (the right answer is "nothing"), and 78 of 422 descriptions are negated
("horseman without helmet"). Pipelines:
  gdino     Grounding DINO with the description; boxes above a score threshold        (specialist)
  siglip    Grounding DINO boxes re-scored by SigLIP 2 crop-text similarity            (cheap control)
  textnp    a language model rewrites the description from the text only -> Grounding DINO (language control)
  <vlm>     the VLM returns every matching box, or none                                 (Gemini box_2d)
Thresholds of gdino / siglip / textnp are tuned on separate calibration images (max mean score).
Score per query: present -> F1 of predicted vs ground-truth boxes at IoU 0.5; absent -> 1 if nothing is
returned, else 0. Reported overall and for present / absent / negated queries; paired bootstrap vs the
best cheap pipeline (decision ladder). Answers and detections are cached per query.

Usage:
    python scripts/d3_cell.py --root ../d3 --images 80 --vlms gemini25_flash_t0
"""

import argparse
import json
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from vfmvlm.config import OUTPUT_DIR
from vfmvlm.metrics import paired_bootstrap
from vfmvlm.models import load_vlm
from vfmvlm.vlm import thinking_unfinished

CELL = OUTPUT_DIR / "cells" / "d3"
BOX_PROMPT = ("Find every object in the image that matches this description: \"{d}\". "
              "Return only JSON: a list of {{\"box_2d\": [ymin, xmin, ymax, xmax]}} with coordinates normalised to "
              "0-1000, one entry per matching object. If nothing in the image matches, return [].")
TEXT_PROMPT = ("Description of objects to find in an image you cannot see: \"{d}\"\nRewrite it as a short noun "
               "phrase (1 to 5 words) naming the objects to detect. Answer with the phrase only.")
THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)


def load_queries(root: Path, n_images: int, n_calib: int, seed: int):
    groups, sents, images = (pickle.loads((root / f"d3_pkl/{n}.pkl").read_bytes())
                             for n in ("groups", "sentences", "images"))
    anns = json.loads((root / "d3_json/d3_full_annotations.json").read_text())["annotations"]
    gt = {}
    for a in anns:
        x, y, w, h = a["bbox"]
        gt.setdefault((a["image_id"], a["category_id"]), []).append([x, y, x + w, y + h])
    ids = sorted(images)
    rng = np.random.default_rng(seed)
    picked = rng.choice(ids, size=n_images + n_calib, replace=False)
    out = {"calib": [], "eval": []}
    for n, img_id in enumerate(picked):
        img = images[int(img_id)]
        for sid in groups[img["group_id"]]["inner_sent_id"]:
            s = sents[sid]
            out["calib" if n < n_calib else "eval"].append({"calib": n < n_calib,
                "qid": f"{img_id}_{sid}", "image": str(root / "d3_images" / img["file_name"]),
                "text": s["raw_sent"], "negated": bool(s["is_negative"]),
                "gt": gt.get((int(img_id), sid), [])})
    return out


QUAD = re.compile(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]")


def parse_boxes(text: str, width: int, height: int, order: str = "yxyx") -> list[list[float]]:
    """All 0-1000 boxes in a VLM answer, in pixels. Gemini: [ymin, xmin, ymax, xmax]; Qwen3-VL: [x1, y1, x2, y2]."""
    boxes = []
    for quad in QUAD.findall(text):
        a, b, c, d = (float(v) / 1000 for v in quad)
        x0, y0, x1, y1 = (b, a, d, c) if order == "yxyx" else (a, b, c, d)
        boxes.append([x0 * width, y0 * height, x1 * width, y1 * height])
    return boxes


def _slow_subset(queries: list[dict], n_images: int) -> list[dict]:
    """Eval queries of the first n eval images (calibration is only needed for the cheap pipelines)."""
    images = list(dict.fromkeys(q["image"] for q in queries if not q.get("calib")))[:n_images]
    keep = set(images)
    return [q for q in queries if not q.get("calib") and q["image"] in keep]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score(pred: list | None, gt: list) -> float:
    """pred None = invalid answer (a thinking trace cut before its answer): wrong whether or not gt is empty."""
    if pred is None:
        return 0.0
    if not gt:
        return float(len(pred) == 0)
    if not pred:
        return 0.0
    used, tp = set(), 0
    for p in pred:
        best = max(((iou(p, g), j) for j, g in enumerate(gt) if j not in used), default=(0, None))
        if best[0] >= 0.5:
            used.add(best[1])
            tp += 1
    precision, recall = tp / len(pred), tp / len(gt)
    return 2 * precision * recall / (precision + recall) if tp else 0.0


class Detector:
    def __init__(self, device: str):
        from transformers import AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gd = self.gd.to(device).eval()
        self.sg_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch16-384")
        self.sg = AutoModel.from_pretrained("google/siglip2-so400m-patch16-384").to(device).eval()

    @torch.inference_mode()
    def detect(self, image, text: str) -> list[dict]:
        """All Grounding DINO boxes (score >= 0.1) with their score and a SigLIP crop-text probability."""
        inputs = self.gd_proc(images=image, text=text.lower().rstrip(".") + ".", return_tensors="pt").to(self.device)
        out = self.gd(**inputs)
        res = self.gd_proc.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=0.1, text_threshold=0.1, target_sizes=[(image.height, image.width)])[0]
        boxes = res["boxes"].cpu().tolist()
        scores = res["scores"].cpu().tolist()
        if not boxes:
            return []
        crops = [image.crop(tuple(int(v) for v in b)) for b in boxes]
        sg_in = self.sg_proc(text=[text], images=crops, padding="max_length", max_length=64, truncation=True,
                             return_tensors="pt").to(self.device)
        sg = torch.sigmoid(self.sg(**sg_in).logits_per_text[0]).cpu().tolist()
        return [{"box": b, "gd": s, "sg": g} for b, s, g in zip(boxes, scores, sg, strict=True)]


def nms(dets: list[dict], key: str, thr: float) -> list[list]:
    kept = []
    for d in sorted((d for d in dets if d[key] >= thr), key=lambda d: -d[key]):
        if all(iou(d["box"], k) < 0.5 for k in kept):
            kept.append(d["box"])
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="folder with d3_images/, d3_pkl/, d3_json/")
    parser.add_argument("--images", type=int, default=80)
    parser.add_argument("--calib-images", type=int, default=40)
    parser.add_argument("--vlms", nargs="*", default=["gemini25_flash_t0"])
    parser.add_argument("--text-vlm", default="gemini25_flash_t0", help="model for the text-only rewrite")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--slow-vlms", nargs="*", default=[],
                        help="VLMs run only on the first --slow-images eval images")
    parser.add_argument("--slow-images", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    queries = load_queries(args.root, args.images, args.calib_images, args.seed)
    every = queries["calib"] + queries["eval"]
    _vlm_answers(args, every)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    cache = CELL / "detections.jsonl"
    done = set(_rows(cache))
    rewrites = _rows(CELL / "textnp.jsonl")
    todo = [q for q in every if q["qid"] not in done]
    det = Detector(device) if todo else None   # load the detectors only if something is left to detect
    for q in tqdm(todo, desc="detect"):
        image = Image.open(q["image"]).convert("RGB")
        row = {"id": q["qid"], "raw": det.detect(image, q["text"])}
        phrase = rewrites.get(q["qid"], {}).get("phrase")
        row["textnp"] = det.detect(image, phrase) if phrase else []
        _append(cache, row)
    _report(args, queries)


def _vlm_answers(args, queries) -> None:
    jobs = [(key, BOX_PROMPT, True) for key in args.vlms] + [(args.text_vlm, TEXT_PROMPT, False)]
    for key, prompt, with_image in jobs:
        path = CELL / (f"{key}_boxes.jsonl" if with_image else "textnp.jsonl")
        done = {i for i, r in _rows(path).items() if "error" not in r}
        pool_q = _slow_subset(queries, args.slow_images) if key in args.slow_vlms else queries
        todo = [q for q in pool_q if q["qid"] not in done]
        if not todo:
            continue
        vlm = load_vlm(key)
        local, order = not vlm.spec.get("backend"), vlm.spec.get("box_order", "yxyx")
        # Local models: room for a box list, or for a thinking trace and then the list.
        max_tokens = (2048 if vlm.spec.get("thinking") else 512) if local else None

        def ask(q, vlm=vlm, prompt=prompt, with_image=with_image, local=local, order=order, max_tokens=max_tokens):
            image = Image.open(q["image"]).convert("RGB") if with_image else None
            sent = image
            if image is not None and local and max(image.size) > 1280:
                # D³ images reach 7,317 px: a local VLM tokenises every patch. Boxes are relative (0-1000), so
                # they are mapped back with the ORIGINAL size below.
                sent = image.copy()
                sent.thumbnail((1280, 1280))
            try:
                out = vlm.generate([sent] if sent else [], prompt.format(d=q["text"]), max_tokens)
            except Exception as error:   # a rejected request is logged and skipped, not fatal for the run
                return {"id": q["qid"], "error": str(error)[:300], "image": q["image"], "text": q["text"],
                        "size": list(image.size) if image else None}
            answer = out.text.rsplit("</think>", 1)[-1]   # a thinking model's trace may contain numbers too
            row = {"id": q["qid"], "raw": answer[:2000], "input_tokens": out.input_tokens,
                   "output_tokens": out.output_tokens, "reasoning_tokens": out.reasoning_tokens}
            if with_image and thinking_unfinished(out.text, vlm.spec):
                # trace cut at the token cap before "</think>": no answer; boxes None scores 0 (see score)
                row.update(boxes=None, invalid="thinking trace cut before </think>")
            elif with_image:
                row["boxes"] = parse_boxes(answer, image.width, image.height, order)
            else:
                row["phrase"] = answer.strip().strip("\"'.")
            return row

        with ThreadPoolExecutor(args.workers) as pool:
            for row in tqdm(pool.map(ask, todo), total=len(todo), desc=f"{key} {'boxes' if with_image else 'text'}"):
                _append(path, row)
        vlm.unload()


def _report(args, queries) -> None:
    det = _rows(CELL / "detections.jsonl")

    def cheap_scores(qs, kind, thr):
        key = "sg" if kind == "siglip" else "gd"
        field = "textnp" if kind == "textnp" else "raw"
        return np.array([score(nms(det[q["qid"]][field], key, thr), q["gt"]) for q in qs])

    # Tune on the BALANCED score (mean of present and absent queries): two thirds of D³ queries are absent,
    # so the plain mean rewards a pipeline that never answers.
    calib_present = np.array([bool(q["gt"]) for q in queries["calib"]])
    balanced = lambda s, p: (s[p].mean() + s[~p].mean()) / 2  # noqa: E731
    tuned = {kind: max(THRESHOLDS, key=lambda t, k=kind: balanced(cheap_scores(queries["calib"], k, t),
                                                                   calib_present))
             for kind in ("gdino", "siglip", "textnp")}
    ev = queries["eval"]
    cheap = {kind: cheap_scores(ev, kind, thr) for kind, thr in tuned.items()}
    present_all = np.array([bool(q["gt"]) for q in ev])
    best = max(cheap, key=lambda k: balanced(cheap[k], present_all))
    print(f"\n== D³ ({len(ev)} eval queries; thresholds from calibration: {tuned})")
    print(f"  {'pipeline':<24} {'n':>5} {'balanced':>9} {'present':>8} {'absent':>7} {'negated':>8}"
          f"  vs {best} (balanced)")
    mean = lambda y, p: float(np.mean(p))  # noqa: E731
    for name in [*cheap, *args.vlms]:
        if name in cheap:
            mask, s = np.ones(len(ev), dtype=bool), cheap[name]
        else:
            rows = {i: r for i, r in _rows(CELL / f"{name}_boxes.jsonl").items() if "error" not in r}
            mask = np.array([q["qid"] in rows for q in ev])
            if not mask.any():
                continue
            s = np.array([score(rows[q["qid"]].get("boxes", []), q["gt"]) for q, m in zip(ev, mask, strict=True) if m])
        p = present_all[mask]
        neg = np.array([q["negated"] for q, m in zip(ev, mask, strict=True) if m])
        line = (f"  {name:<24} {mask.sum():>5} {100 * balanced(s, p):9.1f} {100 * s[p].mean():8.1f} "
                f"{100 * s[~p].mean():7.1f} {100 * s[neg].mean():8.1f}")
        if name not in cheap:
            # Paired bootstrap of the balanced score on the same queries: weight by 1 / group size.
            w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
            d = paired_bootstrap(mean, np.zeros(len(p)), s * w, cheap[best][mask] * w)
            verdict = "CLOSED" if d["ci_high"] < 0 else "SIGNAL" if d["ci_low"] > 0 else "unclear"
            line += f"  {100 * d['delta']:+.1f} [{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}] {verdict}"
        print(line)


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
