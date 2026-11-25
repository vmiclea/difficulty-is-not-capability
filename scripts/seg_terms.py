r"""[D1] Frozen numbers for two ReasonSeg analyses quoted in the text (Sections 3.2 and 6.1).

1. Terms of Eq. (2) on the test split (IoU >= 0.5 counts as correct), overall and per tercile of Grounding DINO's
   confidence: d = specialist (SigLIP-re-ranked pipeline) failure rate, kappa = VLM pipeline correct on those
   failures, beta = VLM pipeline wrong on the specialist's successes; for the Flash and Qwen box and text-only
   rewrite pipelines.
2. Length (words) of the text-only noun phrases of the small-LM control and of the two VLMs.

Output: outputs/results/reasonseg_terms.json

Usage:
    python scripts/seg_terms.py
"""

import json

import numpy as np

from vfmvlm.config import OUTPUT_DIR

CELL = OUTPUT_DIR / "cells" / "seg_test"


def main() -> None:
    by = {}
    for r in map(json.loads, (CELL / "results.jsonl").read_text().splitlines()):
        by.setdefault(r["pipeline"], {})[r["id"]] = r
    ids = sorted(by["siglip"])
    iou = lambda p, i: by[p][i]["inter"] / max(by[p][i]["union"], 1)  # noqa: E731
    s = np.array([iou("siglip", i) >= 0.5 for i in ids])
    score = np.array([by["gdino"][i].get("gdino_score", np.nan) for i in ids])
    bins = np.digitize(score, np.nanquantile(score, [1 / 3, 2 / 3]))
    out = {"terms": {}, "phrase_words": {}}
    for p in ("gemini25_flash_t0-box", "qwen3vl_8b-box", "gemini25_flash_t0-textnp", "qwen3vl_8b-textnp"):
        v = np.array([iou(p, i) >= 0.5 for i in ids])
        rows = {"all": np.ones(len(ids), bool), **{f"tercile_{b + 1}": bins == b for b in range(3)}}
        out["terms"][p] = {k: {"d": float(1 - s[m].mean()), "kappa": float(v[m & ~s].mean()),
                               "beta": float(1 - v[m & s].mean())} for k, m in rows.items()}
    for key in ("qwen25_05b", "gemini25_flash_t0", "qwen3vl_8b"):
        words = [len(json.loads(x).get("textnp", "").split()) for x in (CELL / f"{key}_answers.jsonl").read_text().splitlines()]
        out["phrase_words"][key] = {"mean": float(np.mean(words)), "median": float(np.median(words))}
    (OUTPUT_DIR / "results" / "reasonseg_terms.json").write_text(json.dumps(out, indent=1))
    for p, t in out["terms"].items():
        print(p, {k: {kk: round(vv, 2) for kk, vv in x.items()} for k, x in t.items()})
    print(out["phrase_words"])


if __name__ == "__main__":
    main()
