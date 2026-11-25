r"""[D1] Score-level fusion of the specialist and a VLM (reviewer baseline): the VLM scores, the specialist weighs.

Part 1 (GPU, --score): for every image of the stratified 1,000-image test subset (same ids as Tables 2-3), Qwen3-VL-8B
scores each of the specialist's top-3 candidates by the log-likelihood of answering with that name, under the same
names-only prompt as the hand-off study (candidates in alphabetical order, so the prompt carries no ranking). One
forward pass per candidate; nothing is generated. Cached in outputs/cells/score_fusion/<dataset>.jsonl.

Part 2 (laptop, default): fuse within the top 3,
    score(c) = w * log p_specialist(c) + (1 - w) * log softmax_top3(VLM log-likelihood)(c)
with w chosen by 5-fold cross-fitting on a grid (each image scored with a w chosen on the other folds), and the same
with the two-encoder ensemble as the cheap side. Reported against the specialist and the ensemble with paired
bootstrap CIs; also the VLM's own likelihood choice. Output: outputs/results/score_fusion.csv

Usage:
    python scripts/score_fusion.py --score            # on the GPU machine
    python scripts/score_fusion.py                    # fusion + report
"""

import argparse
import csv
import json
import time

import numpy as np

from vfmvlm.artifacts import load_arrays, stage0_path
from vfmvlm.config import OUTPUT_DIR, load_config
from vfmvlm.data import stratified_subset

CELL = OUTPUT_DIR / "cells" / "score_fusion"
OUT = OUTPUT_DIR / "results" / "score_fusion.csv"
DATASETS = ("fgvc_aircraft", "cub200", "stanford_cars", "oxford_pets")
SPECIALIST = "siglip2_so400m16@384-lp-s42"
ENSEMBLE = "dinov3_vitb16@512_siglip2_so400m16@384-lp-s42"
VLM = "qwen3vl_8b"
GRID = np.round(np.linspace(0, 1, 21), 2)
SEED, FOLDS = 42, 5


def _subset(name: str) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    s0 = load_arrays(stage0_path(SPECIALIST, name, "test"))
    idx = stratified_subset(s0["labels"].tolist(), 1000, SEED)
    ids = [str(s0["ids"][i]) for i in idx]
    ens = load_arrays(stage0_path(ENSEMBLE, name, "test"))
    pos = {str(i): n for n, i in enumerate(ens["ids"])}
    return ids, s0["labels"][idx], s0["probs"][idx], ens["probs"][[pos[i] for i in ids]]


# ---------------------------------------------------------------- part 1: VLM likelihoods (GPU)

def score(names: list[str]) -> None:
    import torch

    from vfmvlm.data import load_dataset
    from vfmvlm.models import load_vlm
    from vfmvlm.prompts import PROMPT

    vlm = load_vlm(VLM)   # load_vlm already loads the weights
    proc, model = vlm.processor, vlm.model
    tok = proc.tokenizer
    for name in names:
        path = CELL / f"{name}.jsonl"
        done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.is_file() else set()
        ids, _, probs, _ = _subset(name)
        test = load_dataset(name, "test")
        pos = {str(i): n for n, i in enumerate(test.ids)}
        task = load_config("datasets")["datasets"][name]["task"]
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        for n, i in enumerate(ids):
            if i in done:
                continue
            top = [int(c) for c in np.argsort(-probs[n])[:3]]
            options = sorted(top, key=lambda c: test.classes[c])
            prompt = PROMPT.format(task=task, target="this image",
                                   options="\n".join(test.classes[c] for c in options))
            image = test[pos[i]]["image"].convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                      {"type": "text", "text": prompt}]}]
            inputs = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                              return_tensors="pt", **vlm.spec.get("chat_template_kwargs", {}))
            inputs = inputs.to(model.device, dtype=model.dtype)
            n_prompt = inputs["input_ids"].shape[1]
            logp = {}
            t0 = time.perf_counter()
            for c in top:
                answer = tok(test.classes[c], add_special_tokens=False, return_tensors="pt")["input_ids"]
                answer = answer.to(model.device)
                full = {k: v for k, v in inputs.items()}
                full["input_ids"] = torch.cat([inputs["input_ids"], answer], 1)
                full["attention_mask"] = torch.ones_like(full["input_ids"])
                for k, v in inputs.items():   # other per-token tensors (e.g. multimodal token types): text = 0
                    if k not in ("input_ids", "attention_mask") and torch.is_tensor(v) and v.dim() == 2 \
                            and v.shape[1] == n_prompt:
                        full[k] = torch.cat([v, torch.zeros_like(answer, dtype=v.dtype)], 1)
                with torch.inference_mode():   # logits only where the answer is scored (memory: long image inputs)
                    logits = model(**full, logits_to_keep=answer.shape[1] + 1).logits[0, :-1].float()
                lp = torch.log_softmax(logits, -1).gather(1, answer[0][:, None]).squeeze(1)
                logp[c] = {"sum": float(lp.sum()), "mean": float(lp.mean()), "tokens": int(answer.shape[1])}
            row = {"id": i, "candidates": top, "logp": {str(c): v for c, v in logp.items()},
                   "gpu_s": time.perf_counter() - t0}
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            if n % 100 == 0:
                print(f"{name}: {n}/{len(ids)} ({time.time() - start:.0f}s)", flush=True)


# ---------------------------------------------------------------- part 2: fusion (laptop)

def _boot(diff: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def _fuse(p_cheap: np.ndarray, vlm_logp: np.ndarray, top: np.ndarray, y: np.ndarray, w: float) -> np.ndarray:
    lc = np.log(np.take_along_axis(p_cheap, top, 1) + 1e-12)
    m = vlm_logp.max(1, keepdims=True)
    lv = vlm_logp - m - np.log(np.exp(vlm_logp - m).sum(1, keepdims=True))   # log-softmax over the top 3
    pick = top[np.arange(len(top)), (w * lc + (1 - w) * lv).argmax(1)]
    return (pick == y).astype(float)


def report() -> None:
    rows = []
    for name in DATASETS:
        path = CELL / f"{name}.jsonl"
        if not path.is_file():
            continue
        cache = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
        ids, y, probs, ens = _subset(name)
        keep = [n for n, i in enumerate(ids) if i in cache]
        ids, y, probs, ens = [ids[n] for n in keep], y[keep], probs[keep], ens[keep]
        top = np.array([cache[i]["candidates"] for i in ids])
        vlm = np.array([[cache[i]["logp"][str(c)]["sum"] for c in t] for i, t in zip(ids, top, strict=True)])
        spec = (probs.argmax(1) == y).astype(float)
        ensemble = (ens.argmax(1) == y).astype(float)
        fold = np.random.default_rng(SEED).permutation(len(y)) % FOLDS
        results = {"VLM likelihood alone (top 3)": _fuse(probs, vlm, top, y, 0.0)}
        for cheap_name, p in (("specialist", probs), ("ensemble", ens)):
            acc, chosen = np.zeros(len(y)), []
            for f in range(FOLDS):
                tr, te = fold != f, fold == f
                w = max(GRID, key=lambda w, p=p, tr=tr: _fuse(p[tr], vlm[tr], top[tr], y[tr], w).mean())
                acc[te] = _fuse(p[te], vlm[te], top[te], y[te], w)
                chosen.append(float(w))
            results[f"score fusion: {cheap_name} + VLM (w cross-fitted, {min(chosen):.2f}-{max(chosen):.2f})"] = acc
        gpu = float(np.mean([cache[i]["gpu_s"] for i in ids]))
        for method, acc in results.items():
            for ref, base in (("specialist", spec), ("ensemble", ensemble)):
                lo, hi = _boot(acc - base)
                rows.append({"dataset": name, "n": len(y), "method": method, "accuracy": round(acc.mean(), 4),
                             "ref": ref, "ref_accuracy": round(base.mean(), 4),
                             "delta": round(float((acc - base).mean()), 4), "ci_lo": round(lo, 4),
                             "ci_hi": round(hi, 4), "gpu_s_per_image": round(gpu, 3)})
    if not rows:
        print("no cached scores yet: run with --score on the GPU machine")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:<14} {r['method']:<58} {100 * r['accuracy']:5.1f}  vs {r['ref']:<10} "
              f"{100 * r['delta']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", action="store_true", help="compute the VLM likelihoods (GPU)")
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = parser.parse_args()
    if args.score:
        score(args.datasets)
    report()


if __name__ == "__main__":
    main()
