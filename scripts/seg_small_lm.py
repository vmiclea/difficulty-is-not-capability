r"""[D1] Control for the text-only rewrite on ReasonSeg: how much of its gain does a very small text-only model get?

A 0.5B instruction-tuned language model (Qwen2.5-0.5B-Instruct, no image) answers the same text-only rewrite prompt as
the VLMs (seg_cell.TEXT_NP_PROMPT); the noun phrase goes through the same Grounding DINO + SAM 2.1 pipeline. If it
recovers most of the VLMs' text-only gain, the rewrite mainly adapts the prompt to the detector; if not, the semantic
interpretation needs a larger model's knowledge. Results are appended to outputs/cells/seg_test/results.jsonl as
pipeline "qwen25_05b-textnp" (answers in qwen25_05b_answers.jsonl).

Usage:
    python scripts/seg_small_lm.py      # GPU
"""

import json

import numpy as np
import seg_cell as sc
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
KEY = "qwen25_05b"


def main() -> None:
    cell = sc.OUTPUT_DIR / "cells" / "seg_test"
    ans_path = cell / f"{KEY}_answers.jsonl"
    done = {json.loads(x)["id"]: json.loads(x) for x in ans_path.read_text().splitlines()} if ans_path.is_file() else {}
    data = load_dataset("Ricky06662/ReasonSeg_test", split="test")
    ids = [str(i) for i in data["ann_id"]]
    texts = data["text"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    with open(ans_path, "a") as f:
        for i, q in tqdm(list(zip(ids, texts, strict=True)), desc="small-LM rewrite"):
            if i in done:
                continue
            msgs = [{"role": "user", "content": sc.TEXT_NP_PROMPT.format(q=q)}]
            inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to("cuda")
            with torch.inference_mode():
                out = lm.generate(**inp, max_new_tokens=16, do_sample=False)
            n_in = inp["input_ids"].shape[1]
            phrase = tok.decode(out[0, n_in:], skip_special_tokens=True).strip().strip("\"'.").split("\n")[0]
            row = {"id": i, "textnp": phrase}
            f.write(json.dumps(row) + "\n")
            done[i] = row
    del lm
    torch.cuda.empty_cache()
    models = sc.Models("cuda")
    res_path = cell / "results.jsonl"
    have = {(r["id"], r["pipeline"]) for r in map(json.loads, res_path.read_text().splitlines())}
    rows = data.select_columns(["ann_id", "image", "mask"])
    for n in tqdm(range(len(rows)), desc="masks"):
        rid = str(rows[n]["ann_id"])
        if (rid, f"{KEY}-textnp") in have:
            continue
        r = rows[n]
        image, gt = r["image"].convert("RGB"), np.array(r["mask"], dtype=bool)
        boxes, _ = models.boxes(image, done[rid]["textnp"] or "object")
        inter, union = sc.iou_parts(models.mask(image, boxes[0]), gt) if boxes else (0, int(gt.sum()))
        with open(res_path, "a") as f:
            f.write(json.dumps({"id": rid, "pipeline": f"{KEY}-textnp", "inter": inter, "union": union}) + "\n")


if __name__ == "__main__":
    main()
