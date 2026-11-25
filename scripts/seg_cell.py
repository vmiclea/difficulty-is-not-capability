r"""Segmentation cell of the cross-task study: ReasonSeg (reasoning queries, median 19 words).

Every pipeline ends in the same mask model, SAM 2.1 (box prompt), so differences come from WHICH box:
  gdino        Grounding DINO reads the query; its top box                      (specialist, no reasoning)
  siglip       SigLIP 2 re-ranks Grounding DINO's top-5 boxes by crop-text similarity (cheap control)
  <vlm>-np     the VLM rewrites the query into a short noun phrase -> Grounding DINO top box
               (the core mechanism of SAM 3 Agent, arXiv 2511.16719)
  <vlm>-box    the VLM outputs the box itself (Gemini's box_2d, 0-1000)
  <vlm>-textnp the same rewrite from the query TEXT ONLY (no image): is the gain image-grounded reasoning,
               or just turning a long sentence into a noun phrase that any language model could produce?
Metric: per-query mask IoU; gIoU = mean IoU, cIoU = sum(intersection) / sum(union) (ReasonSeg protocol).
Hybrid: the queries with the lowest Grounding DINO score go to a VLM pipeline. Per-query results are cached.

Usage:
    python scripts/seg_cell.py --n 100 --vlms gemini25_flash_t0
    python scripts/seg_cell.py --split test --n 779 --vlms qwen3vl_8b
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
from vfmvlm.metrics import paired_bootstrap
from vfmvlm.models import load_vlm

CELL = OUTPUT_DIR / "cells" / "seg"
BUDGETS = (0.1, 0.2, 0.3, 0.4)
NP_PROMPT = ("Instruction: \"{q}\"\nWhich object in the image does the instruction refer to? "
             "Answer with a short noun phrase of 1 to 4 words naming that object, nothing else.")
TEXT_NP_PROMPT = ("Instruction about an image you cannot see: \"{q}\"\nWhich object is the instruction most "
                  "likely referring to? Answer with a short noun phrase of 1 to 4 words, nothing else.")
BOX_PROMPT = ("Instruction: \"{q}\"\nFind the object in the image that the instruction refers to. Return only JSON: "
              "{{\"box_2d\": [ymin, xmin, ymax, xmax]}} with coordinates normalised to 0-1000.")


class Models:
    def __init__(self, device: str):
        from transformers import (
            AutoModel,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Sam2Model,
            Sam2Processor,
        )
        self.device = device
        self.gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gd = self.gd.to(device).eval()
        self.sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
        self.sam = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(device).eval()
        self.sg_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch16-384")
        self.sg = AutoModel.from_pretrained("google/siglip2-so400m-patch16-384").to(device).eval()

    @torch.inference_mode()
    def boxes(self, image, text: str, k: int = 5) -> tuple[list, list]:
        """Grounding DINO's top-k boxes (xyxy, pixels) and scores for a text prompt."""
        text = text.lower().strip().rstrip(".") + "."
        inputs = self.gd_proc(images=image, text=text, return_tensors="pt").to(self.device)
        out = self.gd(**inputs)
        res = self.gd_proc.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=0.0, text_threshold=0.0, target_sizes=[(image.height, image.width)])[0]
        order = torch.argsort(res["scores"], descending=True)[:k]
        return res["boxes"][order].cpu().tolist(), res["scores"][order].cpu().tolist()

    @torch.inference_mode()
    def mask(self, image, box) -> np.ndarray:
        inputs = self.sam_proc(images=image, input_boxes=[[box]], return_tensors="pt").to(self.device)
        out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        return masks.reshape(-1, image.height, image.width)[0].numpy().astype(bool)

    @torch.inference_mode()
    def siglip_pick(self, image, text: str, boxes: list) -> int:
        crops = [image.crop(tuple(int(v) for v in b)) for b in boxes]
        inputs = self.sg_proc(text=[text], images=crops, padding="max_length", max_length=64, truncation=True,
                              return_tensors="pt").to(self.device)
        out = self.sg(**inputs)
        return int(out.logits_per_text[0].argmax())


BOX_RE = re.compile(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]")


def parse_box(raw: str, width: int, height: int, order: str = "yxyx") -> list | None:
    """A 0-1000 box from a VLM answer, in pixels of the ORIGINAL image. Gemini writes [ymin, xmin, ymax, xmax];
    Qwen3-VL writes [x1, y1, x2, y2] (checked against ground-truth boxes: mean IoU 0.71 vs 0.22)."""
    found = BOX_RE.search(raw or "")
    if not found:
        return None
    a, b, c, d = (float(v) / 1000 for v in found.groups())
    x0, y0, x1, y1 = (b, a, d, c) if order == "yxyx" else (a, b, c, d)
    return [x0 * width, y0 * height, x1 * width, y1 * height]


def iou_parts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    return int(np.logical_and(pred, gt).sum()), int(np.logical_or(pred, gt).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--vlms", nargs="*", default=["gemini25_flash_t0"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="ReasonSeg split (val: 200, test: 779); test results go to cells/seg_test")
    parser.add_argument("--answers-only", action="store_true", help="VLM answers only (no GPU, no masks)")
    args = parser.parse_args()

    global CELL
    if args.split == "test":
        CELL = OUTPUT_DIR / "cells" / "seg_test"
    data = load_dataset(f"Ricky06662/ReasonSeg_{args.split}", split="test").shuffle(seed=args.seed)
    items = data.select(range(min(args.n, len(data))))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    # VLM text/box answers first (API, parallel); then every mask on the local GPU.
    ann_ids = [str(i) for i in items["ann_id"]]   # ids only: a row decodes its image and a nested-list mask
    for key in args.vlms:
        done = {i for i, row in _rows(CELL / f"{key}_answers.jsonl").items() if "textnp" in row}
        if all(i in done for i in ann_ids):
            continue   # every answer is cached: do not load the model
        vlm = load_vlm(key)
        _vlm_answers(vlm, key, items, args.workers)
        vlm.unload()
    if args.answers_only:
        return
    models = Models(device)
    path = CELL / "results.jsonl"
    done = {(r["id"], r["pipeline"]) for r in _read(path)}
    answers = {key: _rows(CELL / f"{key}_answers.jsonl") for key in args.vlms}
    from vfmvlm.config import load_config
    box_orders = {key: load_config("models")["vlms"][key].get("box_order", "yxyx") for key in args.vlms}
    for r in tqdm(items, desc="masks"):
        rid, image = str(r["ann_id"]), r["image"].convert("RGB")
        gt = np.array(r["mask"], dtype=bool)
        boxes, scores = models.boxes(image, r["text"])
        top = scores[0] if scores else 0.0
        candidates = {"gdino": boxes[0] if boxes else None,
                      "siglip": boxes[models.siglip_pick(image, r["text"], boxes)] if boxes else None}
        for key in args.vlms:
            a = answers[key].get(rid, {})
            np_boxes, _ = models.boxes(image, a["np"]) if a.get("np") else ([], [])
            candidates[f"{key}-np"] = np_boxes[0] if np_boxes else None
            candidates[f"{key}-box"] = parse_box(a.get("raw_box"), image.width, image.height,
                                                 box_orders[key]) if a else None
            if a.get("textnp"):
                text_boxes, _ = models.boxes(image, a["textnp"])
                candidates[f"{key}-textnp"] = text_boxes[0] if text_boxes else None
        for pipeline, box in candidates.items():
            if (rid, pipeline) in done:
                continue
            inter, union = iou_parts(models.mask(image, box), gt) if box is not None else (0, int(gt.sum()))
            _append(path, {"id": rid, "pipeline": pipeline, "inter": inter, "union": union, "gdino_score": top})
    _report(ann_ids, args.vlms)


def _vlm_answers(vlm, key: str, items, workers: int) -> None:
    path = CELL / f"{key}_answers.jsonl"
    done = {i for i, row in _rows(path).items() if "textnp" in row}
    # Indices, not rows: materialising every row (image + mask as nested lists) exhausts memory on the test split.
    todo = [n for n, i in enumerate(items["ann_id"]) if str(i) not in done]
    rows = items.select_columns(["ann_id", "image", "text"])

    local = not vlm.spec.get("backend")

    def ask(n):
        r = rows[n]
        image = r["image"].convert("RGB")
        if local:
            # ReasonSeg images reach 2288 px; a local VLM tokenises every patch and runs out of memory on a
            # 24 GB GPU. Boxes come back relative (0-1000), so downscaling does not change their meaning.
            image.thumbnail((1280, 1280))
        np_out = vlm.generate([image], NP_PROMPT.format(q=r["text"]))
        box_out = vlm.generate([image], BOX_PROMPT.format(q=r["text"]))
        text_out = vlm.generate([], TEXT_NP_PROMPT.format(q=r["text"]))
        box = None
        found = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", box_out.text)
        if found:
            y0, x0, y1, x1 = (float(v) / 1000 for v in found.groups())
            box = [x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height]
        cost = {f: getattr(np_out, f) + getattr(box_out, f) + getattr(text_out, f)
                for f in ("input_tokens", "output_tokens", "reasoning_tokens")}
        return {"id": str(r["ann_id"]), "np": np_out.text.strip().strip("\"'."), "box": box,
                "textnp": text_out.text.strip().strip("\"'."),
                "raw_box": box_out.text[:400], **cost}

    with ThreadPoolExecutor(workers if vlm.spec.get("backend") else 1) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=f"{key} answers"):
            _append(path, row)


def _report(ids: list[str], vlms: list[str]) -> None:
    rows = _read(CELL / "results.jsonl")
    by = {}
    for row in rows:
        by.setdefault(row["pipeline"], {})[row["id"]] = row
    pipelines = [p for p in by if all(i in by[p] for i in ids)]
    iou = {p: np.array([by[p][i]["inter"] / max(by[p][i]["union"], 1) for i in ids]) for p in pipelines}
    print(f"\n== ReasonSeg {CELL.name} (n={len(ids)}): gIoU / cIoU")
    for p in pipelines:
        c = sum(by[p][i]["inter"] for i in ids) / max(sum(by[p][i]["union"] for i in ids), 1)
        print(f"  {p:<28} gIoU {100 * iou[p].mean():5.1f}  cIoU {100 * c:5.1f}")
    best = max((p for p in ("gdino", "siglip") if p in iou), key=lambda p: iou[p].mean())
    score = np.array([by["gdino"][i]["gdino_score"] for i in ids])
    mean = lambda y, p: float(np.mean(p))  # noqa: E731  paired_bootstrap metric over per-query IoUs
    for p in pipelines:
        if p in ("gdino", "siglip"):
            continue
        d = paired_bootstrap(mean, np.zeros(len(ids)), iou[p], iou[best])
        verdict = "CLOSED (VLM loses)" if d["ci_high"] < 0 else "SIGNAL (VLM wins)" if d["ci_low"] > 0 else "unclear"
        cells = []
        for b in BUDGETS:
            routed = score <= np.quantile(score, b)
            g = paired_bootstrap(mean, np.zeros(len(ids)), np.where(routed, iou[p], iou[best]), iou[best])
            cells.append(f"{int(100 * b)}%: {100 * g['delta']:+.1f} [{100 * g['ci_low']:+.1f}]")
        print(f"  {p} minus {best} (gIoU): {100 * d['delta']:+.1f} [{100 * d['ci_low']:+.1f}, "
              f"{100 * d['ci_high']:+.1f}] -> {verdict}\n    hybrid: " + "  ".join(cells))


def _rows(path: Path) -> dict:
    return {row["id"]: row for row in _read(path)}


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
