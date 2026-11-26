r"""Decoupled verification on D³: think about WHETHER the described object is there, localise WITHOUT thinking.

Motivation (EXPERIMENTS.md, 7 Oct): thinking raises absence detection in every model that actually thinks,
but for Gemini 2.5 Pro it also degrades localisation, so its net value is model-dependent. Here the two are
separated:
  presence     the VLM answers only "does anything match the description? yes/no" (with or without thinking)
  localise     boxes from the no-thinking run of the same model family (cached)
  decoupled    presence "no" -> no boxes; otherwise the no-thinking boxes
Compared on the same queries with: no-thinking boxes alone, thinking boxes alone, and the cheap SigLIP gate.

Usage:
    python scripts/d3_decouple.py --family flash      # Gemini 2.5 Flash on all 955 eval queries
    python scripts/d3_decouple.py --family pro         # Gemini 2.5 Pro on the 98-query subset
"""

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import d3_cell as d  # noqa: E402

from vfmvlm.metrics import paired_bootstrap  # noqa: E402
from vfmvlm.models import load_vlm  # noqa: E402
from vfmvlm.vlm import thinking_unfinished  # noqa: E402

PRESENCE_PROMPT = ("Description: \"{d}\"\nDoes anything in this image match the description exactly (all of its "
                   "attributes, relations and negations)? Answer yes or no.")
FAMILIES = {
    # family: (no-thinking box model, thinking box model, presence models [no-thinking, thinking], subset?)
    "flash": ("gemini25_flash_t0", "gemini25_flash_t1k", ["gemini25_flash_t0", "gemini25_flash_t1k"], False),
    "pro": ("gemini25_pro_t128", "gemini25_pro_t4k", ["gemini25_pro_t128", "gemini25_pro_t4k"], True),
}


def presence(key: str, queries: list[dict], workers: int) -> dict:
    path = d.CELL / f"{key}_presence.jsonl"
    done = {i for i, r in d._rows(path).items() if "error" not in r}
    todo = [q for q in queries if q["qid"] not in done]
    if todo:
        vlm = load_vlm(key)

        def ask(q):
            try:
                out = vlm.generate([Image.open(q["image"]).convert("RGB")], PRESENCE_PROMPT.format(d=q["text"]))
            except Exception as error:
                return {"id": q["qid"], "error": str(error)[:200]}
            answer = out.text.rsplit("</think>", 1)[-1].strip().lower()
            yes = 1 if re.search(r"\byes\b", answer) else 0 if re.search(r"\bno\b", answer) else -1
            if thinking_unfinished(out.text, vlm.spec):   # trace cut before "</think>": no answer
                yes = -1
            return {"id": q["qid"], "present": yes, "raw": answer[:120], "input_tokens": out.input_tokens,
                    "output_tokens": out.output_tokens, "reasoning_tokens": out.reasoning_tokens}

        with ThreadPoolExecutor(workers) as pool:
            for row in tqdm(pool.map(ask, todo), total=len(todo), desc=f"{key} presence"):
                d._append(path, row)
    return d._rows(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=FAMILIES, default="flash")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "d3")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    box_fast, box_think, presence_models, subset = FAMILIES[args.family]
    queries = d.load_queries(args.root, 240, 40, 42)["eval"]
    if subset:   # the 98 queries every model was compared on (those Qwen-Thinking answered)
        keep = d._rows(d.CELL / "qwen3vl_8b_thinking_boxes.jsonl")
        queries = [q for q in queries if q["qid"] in keep]
    pres = {m: presence(m, queries, args.workers) for m in presence_models}
    boxes = {m: d._rows(d.CELL / f"{m}_boxes.jsonl") for m in (box_fast, box_think)}
    det = d._rows(d.CELL / "detections.jsonl")
    queries = [q for q in queries if all(q["qid"] in pres[m] and "error" not in pres[m][q["qid"]]
                                         for m in presence_models)]
    present = np.array([bool(q["gt"]) for q in queries])
    w = np.where(present, 0.5 / present.sum(), 0.5 / (~present).sum()) * len(queries)

    def scores(pred_fn):
        return np.array([d.score(pred_fn(q), q["gt"]) for q in queries])

    fast = lambda q: boxes[box_fast][q["qid"]].get("boxes", [])  # noqa: E731
    pipelines = {
        f"boxes, no thinking ({box_fast})": scores(fast),
        f"boxes, thinking ({box_think})": scores(lambda q: boxes[box_think][q["qid"]].get("boxes", [])),
        "SigLIP gate + no-thinking boxes": scores(lambda q: fast(q) if d.nms(det[q["qid"]]["raw"], "sg", 0.25)
                                                  else []),
    }
    for m in presence_models:
        pipelines[f"presence {m} + no-thinking boxes"] = scores(
            lambda q, m=m: fast(q) if pres[m][q["qid"]]["present"] != 0 else [])
    print(f"\n== D³ decoupled ({args.family}; n={len(queries)}: {present.sum()} present, {(~present).sum()} absent)")
    base = pipelines[f"boxes, no thinking ({box_fast})"]
    for name, s in pipelines.items():
        g = paired_bootstrap(lambda y, a: float(np.mean(a)), np.zeros(len(queries)), s * w, base * w)
        print(f"  {name:<52} balanced {100 * (s[present].mean() + s[~present].mean()) / 2:5.1f}  "
              f"present {100 * s[present].mean():5.1f}  absent {100 * s[~present].mean():5.1f}  "
              f"vs no-thinking boxes {100 * g['delta']:+5.1f} [{100 * g['ci_low']:+.1f}, {100 * g['ci_high']:+.1f}]")
    for m in presence_models:
        r = [pres[m][q["qid"]] for q in queries]
        price_in, price_out = (1.25, 10.0) if "pro" in m else (0.30, 2.50)
        usd = sum(x["input_tokens"] * price_in + (x["output_tokens"] + x.get("reasoning_tokens", 0)) * price_out
                  for x in r) / 1e6
        print(f"  presence step {m}: ${1000 * usd / len(r):.2f} per 1,000 queries, "
              f"mean thinking tokens {np.mean([x.get('reasoning_tokens', 0) for x in r]):.0f}")


if __name__ == "__main__":
    main()
