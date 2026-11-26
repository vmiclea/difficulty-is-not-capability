r"""Information-transfer extension (docs/handoff_extension_protocol.md): the VLM is told the specialist's answer (B)
or its answer and confidence (C) before the original benchmark prompt. A (no hand-off) is the cached run.

Tasks and specialists (the best cheap specialist of each, as in the paper):
  depth, distance  CV-Bench 3D, Depth Pro; confidence = relative difference of the two estimates (not a probability)
  d3               D³, Grounding DINO + SigLIP 2 scoring (threshold 0.25); confidence = presence probability,
                   Platt-calibrated on the calibration queries from the log top score
  gme              GroundingME, Grounding DINO (threshold 0.75); confidence as for D³
  reasonseg        ReasonSeg val, SigLIP 2 re-ranking of Grounding DINO's top-5 boxes; confidence = that box's
                   Grounding DINO score (stated as a score, not a probability). Boxes and all masks (specialist,
                   A, B, C) are recomputed locally with the same models (stage "masks").

Output: outputs/cells/<cell>/handoff/<vlm>_<task>_<config>.jsonl (+ cells/seg/handoff/{specialist,results}.jsonl).

Usage:
    python scripts/handoff_tasks.py --task depth distance d3 gme --config pred conf
    python scripts/handoff_tasks.py --task reasonseg --stage specialist      # local models
    python scripts/handoff_tasks.py --task reasonseg --config pred conf      # API answers
    python scripts/handoff_tasks.py --task reasonseg --stage masks           # local models
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import d3_cell as d3  # noqa: E402
from depth_cell import parse_option  # noqa: E402

from vfmvlm.config import OUTPUT_DIR  # noqa: E402

CELLS = OUTPUT_DIR / "cells"
D3_ROOT = Path(os.environ.get("VFMVLM_D3_ROOT", Path(__file__).resolve().parents[1] / "dataset" / "d3"))
SPEC = {"d3": ("sg", 0.25), "gme": ("gd", 0.75)}   # reference specialist of each task: score key, tuned threshold


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


SIGNED_QUAD = re.compile(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]")


def boxes_clamped(text: str, w: int, h: int) -> list[list[float]]:
    """Every Gemini box_2d ([ymin, xmin, ymax, xmax], 0-1000) in pixels. Unlike d3_cell.parse_boxes this accepts
    slightly negative coordinates (Gemini writes e.g. -2 for a box touching the border, mostly when the handed-off
    box does) and clamps them to the image."""
    out = []
    for quad in SIGNED_QUAD.findall(text or ""):
        a, b, c, d = (min(max(float(v), 0.0), 1000.0) / 1000 for v in quad)
        out.append([b * w, a * h, d * w, c * h])
    return out


def _box2d(box, w, h) -> list[int]:
    x0, y0, x1, y1 = box
    return [round(1000 * y0 / h), round(1000 * x0 / w), round(1000 * y1 / h), round(1000 * x1 / w)]


def _run(vlm, path: Path, jobs: list[tuple[str, list, str, callable]], workers: int) -> None:
    """jobs: (id, load_images() -> list, prompt, parse(answer) -> dict); images are loaded only when asked."""
    done = {r["id"] for r in _read(path) if "error" not in r}
    todo = [j for j in jobs if j[0] not in done]

    def ask(job):
        qid, images, prompt, parse = job
        try:
            out = vlm.generate(images(), prompt)
        except Exception as error:   # logged and retried on the next call, not fatal
            return {"id": qid, "error": str(error)[:300]}
        return {"id": qid, **parse(out.text), "raw": out.text[:600], "prompt_prefix": prompt.split("\n")[0][:400],
                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "reasoning_tokens": out.reasoning_tokens}

    with ThreadPoolExecutor(workers) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=path.stem):
            _append(path, row)


# --- CV-Bench ---------------------------------------------------------------------------------------------------

def depth_jobs(task: str, config: str) -> list:
    from datasets import load_dataset
    data = load_dataset("nyu-visionx/CV-Bench", split="test")
    items = data.filter(lambda r: r["task"] == task).shuffle(seed=42).select(range(100))
    spec = {r["idx"]: r for r in _read(CELLS / "depth" / f"depthpro_{task}.jsonl")}
    what = "depths" if task == "Depth" else "distances to the reference object"
    jobs = []
    for r in items:
        s = spec[str(r["idx"])]
        prefix = f"An expert depth-estimation model answers: ({'AB'[s['pred']]})."
        if config == "conf":
            prefix += (f" The two objects' estimated {what} differ by {100 * s['margin']:.0f}% "
                       "(a larger difference means a more confident model).")

        def parse(text):
            return {"pred": parse_option(text)}

        jobs.append((str(r["idx"]), lambda image=r["image"]: [image.convert("RGB")],
                     prefix + "\n" + r["prompt"] + "\nAnswer with the option letter only.", parse))
    return jobs


# --- D³ and GroundingME -------------------------------------------------------------------------------------------

def grounding_jobs(task: str, config: str) -> list:
    if task == "d3":
        q, cell = d3.load_queries(D3_ROOT, 240, 40, 42), CELLS / "d3"
    else:
        import gme_cell  # its import points d3.CELL at the GroundingME folder; only load_items is used here
        q, cell = gme_cell.load_items(200, 42), CELLS / "gme"
    det = {r["id"]: r for r in _read(cell / "detections.jsonl")}
    key, thr = SPEC[task]

    def top(x):
        return np.log(max([b[key] for b in det[x["qid"]]["raw"]], default=1e-30) + 1e-30)

    platt = LogisticRegression(C=1e6).fit(np.array([[top(x)] for x in q["calib"]]),
                                          np.array([bool(x["gt"]) for x in q["calib"]], dtype=int))
    jobs = []
    for x in q["eval"]:
        w, h = Image.open(x["image"]).size
        boxes = d3.nms(det[x["qid"]]["raw"], key, thr)
        answer = json.dumps([{"box_2d": _box2d(b, w, h)} for b in boxes])
        prefix = f"An expert detector's answer: {answer}."
        if config == "conf":
            prefix += f" Its estimated probability that a matching object is present: " \
                      f"{platt.predict_proba([[top(x)]])[0, 1]:.2f}."

        def parse(text, w=w, h=h):
            return {"boxes": boxes_clamped(text, w, h)}

        jobs.append((x["qid"], lambda f=x["image"]: [Image.open(f).convert("RGB")],
                     prefix + "\n" + d3.BOX_PROMPT.format(d=x["text"]), parse))
    return jobs


# --- ReasonSeg ----------------------------------------------------------------------------------------------------

def _reasonseg_items():
    from datasets import load_dataset
    return load_dataset("Ricky06662/ReasonSeg_val", split="test").shuffle(seed=42).select(range(200))


def reasonseg_specialist(device: str) -> None:
    import seg_cell
    path = CELLS / "seg" / "handoff" / "specialist.jsonl"
    done = {r["id"] for r in _read(path)}
    items = _reasonseg_items()
    # Grounding DINO and SigLIP 2 only (seg_cell.Models also loads SAM 2.1, not needed here; memory)
    from transformers import AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor
    models = seg_cell.Models.__new__(seg_cell.Models)
    models.device = device
    models.gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    models.gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base")
    models.gd = models.gd.to(device).eval()
    models.sg_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch16-384")
    models.sg = AutoModel.from_pretrained("google/siglip2-so400m-patch16-384").to(device).eval()
    for r in tqdm(items, desc="reasonseg specialist"):
        rid = str(r["ann_id"])
        if rid in done:
            continue
        image = r["image"].convert("RGB")
        boxes, scores = models.boxes(image, r["text"])
        k = models.siglip_pick(image, r["text"], boxes) if boxes else None
        _append(path, {"id": rid, "box": boxes[k] if boxes else None, "score": scores[k] if boxes else 0.0,
                       "size": [image.width, image.height]})


def reasonseg_jobs(config: str) -> list:
    import seg_cell
    spec = {r["id"]: r for r in _read(CELLS / "seg" / "handoff" / "specialist.jsonl")}
    jobs = []
    items = _reasonseg_items()
    rows = items.select_columns(["ann_id", "image", "text"])
    for n, rid in enumerate(str(i) for i in items["ann_id"]):
        r = {"text": rows[n]["text"]}
        s = spec[rid]
        w, h = s["size"]
        prefix = ("An expert detector's answer: " + json.dumps({"box_2d": _box2d(s["box"], w, h)}) + "."
                  if s["box"] else "An expert detector found nothing.")
        if config == "conf" and s["box"]:
            prefix += (f" Its detector score: {s['score']:.2f} "
                       "(a score, not a probability; higher means more confident).")

        def parse(text, w=w, h=h):
            found = boxes_clamped(text, w, h)
            return {"box": found[0] if found else None}

        jobs.append((rid, lambda n=n: [rows[n]["image"].convert("RGB")],
                     prefix + "\n" + seg_cell.BOX_PROMPT.format(q=r["text"]), parse))
    return jobs


def reasonseg_masks(device: str, vlm_key: str) -> None:
    """Masks for the specialist box, A (cached box answer), B and C, all with the same SAM 2.1 run."""
    import seg_cell
    path = CELLS / "seg" / "handoff" / "results.jsonl"
    done = {(r["id"], r["pipeline"]) for r in _read(path)}
    spec = {r["id"]: r for r in _read(CELLS / "seg" / "handoff" / "specialist.jsonl")}
    plain = {r["id"]: r for r in _read(CELLS / "seg" / f"{vlm_key}_answers.jsonl")}
    hand = {c: {r["id"]: r for r in _read(CELLS / "seg" / "handoff" / f"{vlm_key}_reasonseg_{c}.jsonl")
                if "error" not in r} for c in ("pred", "conf")}
    models = seg_cell.Models(device)
    for r in tqdm(_reasonseg_items(), desc="reasonseg masks"):
        rid = str(r["ann_id"])
        image = r["image"].convert("RGB")
        gt = np.array(r["mask"], dtype=bool)
        boxes = {"specialist": spec[rid]["box"],
                 "A": seg_cell.parse_box(plain.get(rid, {}).get("raw_box"), image.width, image.height),
                 **{c: hand[c].get(rid, {}).get("box") for c in ("pred", "conf")}}
        for name, box in boxes.items():
            if (rid, name) in done:
                continue
            inter, union = seg_cell.iou_parts(models.mask(image, box), gt) if box is not None else (0, int(gt.sum()))
            _append(path, {"id": rid, "pipeline": name, "inter": inter, "union": union, "box": box})


def reparse_signed(vlm_key: str) -> None:
    """The first runs parsed boxes with d3_cell.parse_boxes / seg_cell.parse_box, which drop a box with a negative
    coordinate. Re-score those answers (their saved text is complete) with boxes_clamped."""
    sizes = {}
    for task in ("d3", "gme"):
        q = d3.load_queries(D3_ROOT, 240, 40, 42)["eval"] if task == "d3" else None
        if q is None:
            import gme_cell
            q = gme_cell.load_items(200, 42)["eval"]
        sizes[task] = {x["qid"]: Image.open(x["image"]).size for x in q}
    sizes["reasonseg"] = {r["id"]: tuple(r["size"]) for r in _read(CELLS / "seg" / "handoff" / "specialist.jsonl")}
    for task, cell, field in (("d3", "d3", "boxes"), ("gme", "gme", "boxes"), ("reasonseg", "seg", "box")):
        for config in ("pred", "conf"):
            path = CELLS / cell / "handoff" / f"{vlm_key}_{task}_{config}.jsonl"
            rows, changed = _read(path), 0
            for r in rows:
                if "error" in r or not re.search(r"[\[,]\s*-\d", r["raw"]):
                    continue
                found = boxes_clamped(r["raw"], *sizes[task][r["id"]])
                r[field] = found if field == "boxes" else (found[0] if found else None)
                changed += 1
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{path.name}: {changed} answers re-parsed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", choices=("depth", "distance", "d3", "gme", "reasonseg"), required=True)
    parser.add_argument("--config", nargs="*", choices=("pred", "conf"), default=["pred", "conf"])
    parser.add_argument("--stage", choices=("answers", "specialist", "masks", "reparse"), default="answers",
                        help="reparse: re-score cached answers that contain negative box coordinates")
    parser.add_argument("--vlm", default="gemini25_flash_t0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="first n items only (smoke test)")
    args = parser.parse_args()
    if args.stage == "reparse":
        reparse_signed(args.vlm)
        return
    if args.stage != "answers":
        import torch
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        (reasonseg_specialist(device) if args.stage == "specialist" else reasonseg_masks(device, args.vlm))
        return
    from vfmvlm.models import load_vlm
    vlm = load_vlm(args.vlm)
    for task in args.task:
        cell = {"depth": "depth", "distance": "depth", "d3": "d3", "gme": "gme", "reasonseg": "seg"}[task]
        for config in args.config:
            jobs = (depth_jobs(task.capitalize(), config) if task in ("depth", "distance") else
                    grounding_jobs(task, config) if task in ("d3", "gme") else reasonseg_jobs(config))
            _run(vlm, CELLS / cell / "handoff" / f"{args.vlm}_{task}_{config}.jsonl", jobs[: args.limit],
                 args.workers)


if __name__ == "__main__":
    main()
