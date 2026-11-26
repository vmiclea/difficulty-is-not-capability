r"""Information transfer on POPE-adversarial: the VLM is told the cheap specialist's confidence before it answers.

Mirrors the recognition hand-off (handoff_sweep.py, variant "conf": "An expert classifier ranked these candidates ...
with its probabilities"). The specialist is SigLIP 2, the best cheap specialist and the one whose confidence drives
uncertainty deferral on POPE (freeze_cells.py). Its image-text score is mapped to a probability by Platt scaling on
the 300 calibration questions (logistic regression on the log score), as the recognition hand-off shows
temperature-scaled probabilities. Same 1,000 evaluation questions and the same prompt suffix as pope_cell.py, so the
no-hand-off answers (outputs/cells/pope/<vlm>.jsonl) are the paired baseline.

Output: outputs/cells/pope/handoff/<vlm>_conf.jsonl (one line per question, with token counts).

Usage:
    python scripts/pope_handoff.py --vlm gemini25_flash_t0 --workers 8
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from pope_cell import CELL, OBJ, _append, _rows, items  # noqa: E402

from vfmvlm.models import load_vlm  # noqa: E402

OUT = CELL / "handoff"


def parse(answer: str) -> int:
    """yes -> 1, no -> 0; answers that state absence without the word "no" ("I did not find any trucks in this
    image") count as no; anything else -> -1 (scored as wrong)."""
    if re.search(r"\byes\b", answer):
        return 1
    if re.search(r"\bno\b|did not find|do not see|cannot see|there (is|are) no", answer):
        return 0
    return -1


def threshold(calib) -> float:
    """SigLIP 2's decision threshold, tuned on the calibration questions as in freeze_cells.py."""
    spec = _rows(CELL / "specialists.jsonl")
    cal = np.array([spec[str(r["question_id"])]["siglip"] for r in calib])
    y = np.array([r["answer"] == "yes" for r in calib], dtype=int)
    grid = np.unique(np.concatenate([np.round(np.arange(0.0, 1.0001, 0.01), 2),
                                     np.quantile(cal, np.linspace(0, 1, 101))]))
    return float(max(grid, key=lambda t: ((cal >= t) == y).mean()))


def platt(calib) -> LogisticRegression:
    spec = _rows(CELL / "specialists.jsonl")
    x = np.log(np.maximum([spec[str(r["question_id"])]["siglip"] for r in calib], 1e-30)).reshape(-1, 1)
    y = np.array([r["answer"] == "yes" for r in calib], dtype=int)
    return LogisticRegression(C=1e6).fit(x, y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vlm", default="gemini25_flash_t0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", choices=("conf", "pred"), default="conf",
                        help="conf: calibrated probability (C); pred: the specialist's yes/no answer only (B)")
    parser.add_argument("--reparse", action="store_true", help="re-score the cached answers with parse()")
    args = parser.parse_args()
    if args.reparse:
        path = OUT / f"{args.vlm}_{args.config}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        path.write_text("".join(json.dumps(dict(r, pred=parse(r["raw"]))) + "\n" for r in rows))
        print(f"re-parsed {len(rows)} answers; unparsed: {sum(parse(r['raw']) == -1 for r in rows)}")
        return
    calib, ev = items(1000, 300, 42)
    model = platt(calib)
    thr = threshold(calib)
    spec = _rows(CELL / "specialists.jsonl")
    path = OUT / f"{args.vlm}_{args.config}.jsonl"
    done = set(_rows(path))
    todo = [r for r in ev if str(r["question_id"]) not in done][: args.limit]
    vlm = load_vlm(args.vlm)

    def ask(r):
        qid = str(r["question_id"])
        obj = OBJ.search(r["question"]).group(1)
        p = float(model.predict_proba(np.log([[max(spec[qid]["siglip"], 1e-30)]]))[0, 1])
        if args.config == "conf":
            prefix = f"An expert detector estimated the probability that there is a {obj} in this image: {p:.2f}."
        else:   # the specialist's own decision: SigLIP 2 score at its threshold tuned on calibration
            prefix = f"An expert detector answers: {'yes' if spec[qid]['siglip'] >= thr else 'no'}."
        prompt = prefix + "\n" + r["question"] + " Answer yes or no."
        out = vlm.generate([r["image"].convert("RGB")], prompt, None)
        answer = out.text.rsplit("</think>", 1)[-1].strip().lower()
        return {"id": qid, "pred": parse(answer), "p_shown": round(p, 4), "raw": answer[:80],
                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "reasoning_tokens": out.reasoning_tokens}

    with ThreadPoolExecutor(args.workers) as pool:
        for row in tqdm(pool.map(ask, todo), total=len(todo), desc=f"{args.vlm} {args.config}"):
            _append(path, row)
    print(f"{len(_rows(path))} answers -> {path}")


if __name__ == "__main__":
    main()
