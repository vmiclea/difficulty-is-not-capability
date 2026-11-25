r"""[D1] Classic dynamic selection baselines (cached outputs only, no model calls).

Per recognition dataset, on the same stratified 1,000-image test subset as Tables 2-3 and the learned routers, with the
SigLIP 2 probe as the specialist. Pool: the three cheap linear probes (SigLIP 2, DINOv3, DINOv2), optionally plus a
VLM that answered every image (Qwen3-VL-8B or Gemma 4 12B, choosing among the specialist's top 3). Region of
competence: the k = 7 nearest neighbours in SigLIP 2 embedding space, taken from the other folds (5-fold
cross-fitting, so no image is scored with its own label):
  OLA      overall local accuracy (Woods et al., 1997): the single pool member most accurate on the region
  KNORA-E  (Ko et al., 2008) the members correct on the whole region, shrinking k until one is; majority vote
  KNORA-U  every member votes once per region neighbour it classifies correctly
Reported: accuracy, difference with the specialist and with the cheap two-encoder ensemble (paired bootstrap, 5,000
resamples), and the share of images whose decision used the VLM (the VLM is only called when it is selected).

Output: outputs/results/des.csv

Usage:
    python scripts/des_baselines.py
"""

import csv
import json

import numpy as np

from vfmvlm.artifacts import load_arrays, stage0_path
from vfmvlm.config import OUTPUT_DIR
from vfmvlm.data import stratified_subset

OUT = OUTPUT_DIR / "results" / "des.csv"
DATASETS = ("fgvc_aircraft", "cub200", "stanford_cars", "oxford_pets")
SPECIALIST = "siglip2_so400m16@384-lp-s42"
CHEAP = {"SigLIP 2": SPECIALIST, "DINOv3": "dinov3_vitb16@512-lp-s42", "DINOv2": "dinov2_vitb14@518-lp-s42"}
ENSEMBLE = "dinov3_vitb16@512_siglip2_so400m16@384-lp-s42"
VLMS = ("qwen3vl_8b", "gemma4_12b")
K, FOLDS, SEED = 7, 5, 42


def _probe(stage0: str, name: str, ids: list[str]) -> np.ndarray:
    a = load_arrays(stage0_path(stage0, name, "test"))
    pos = {str(i): n for n, i in enumerate(a["ids"])}
    return a["probs"][[pos[i] for i in ids]].argmax(1)


def _boot(diff: np.ndarray, n: int = 5000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _des(preds: np.ndarray, y: np.ndarray, feats: np.ndarray, vlm_col: int | None) -> dict:
    """preds: (n, members). Returns per-method predictions and whether the VLM was used, cross-fitted."""
    n, m = preds.shape
    dummy = int(y.max()) + 1                  # unparsable VLM answers (-1) vote for a class that is never right
    preds = np.where(preds < 0, dummy, preds)
    correct = preds == y[:, None]
    fold = np.random.default_rng(SEED).permutation(n) % FOLDS
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    out = {k: (np.zeros(n, dtype=int), np.zeros(n, dtype=bool)) for k in ("OLA", "KNORA-E", "KNORA-U")}
    for f in range(FOLDS):
        test, dsel = np.where(fold == f)[0], np.where(fold != f)[0]
        nn = np.argsort(-(feats[test] @ feats[dsel].T), axis=1)[:, :K]
        for row, t in enumerate(test):
            region = correct[dsel[nn[row]]]                          # (K, members)
            # OLA
            best = int(region.mean(0).argmax())
            out["OLA"][0][t], out["OLA"][1][t] = preds[t, best], best == vlm_col
            # KNORA-E: members correct on all of the k nearest neighbours, shrinking k
            chosen = None
            for k in range(K, 0, -1):
                ok = region[:k].all(0)
                if ok.any():
                    chosen = np.where(ok)[0]
                    break
            if chosen is None:                                         # nobody correct on the nearest one: all vote
                chosen = np.arange(m)
            votes = np.bincount(preds[t, chosen], minlength=dummy + 1)
            out["KNORA-E"][0][t] = int(votes.argmax())
            out["KNORA-E"][1][t] = vlm_col is not None and vlm_col in chosen
            # KNORA-U: one vote per neighbour a member classifies correctly
            weights = region.sum(0)
            votes = np.bincount(preds[t], weights=weights, minlength=dummy + 1) if weights.any() else \
                np.bincount(preds[t], minlength=dummy + 1)
            out["KNORA-U"][0][t] = int(votes.argmax())
            out["KNORA-U"][1][t] = vlm_col is not None and weights[vlm_col] > 0
    return out


def main() -> None:
    rows = []
    for name in DATASETS:
        s0 = load_arrays(stage0_path(SPECIALIST, name, "test"))
        idx = stratified_subset(s0["labels"].tolist(), 1000, SEED)
        ids = [str(s0["ids"][i]) for i in idx]
        y = s0["labels"][idx]
        emb = load_arrays(OUTPUT_DIR / "embeddings" / "siglip2_so400m16@384" / name / "test.npz")
        epos = {str(i): n for n, i in enumerate(emb["ids"])}
        feats = emb["embeddings"][[epos[i] for i in ids]].astype(np.float32)
        cheap = np.stack([_probe(st, name, ids) for st in CHEAP.values()], 1)
        spec = (cheap[:, 0] == y).astype(float)
        ens = (_probe(ENSEMBLE, name, ids) == y).astype(float)
        pools = {"cheap probes": (cheap, None)}
        for vlm in VLMS:
            f = OUTPUT_DIR / "vlm" / vlm / name / f"test_top3-{SPECIALIST}.jsonl"
            answers = {r["id"]: r["pred"] for r in map(json.loads, f.read_text().splitlines())} if f.is_file() else {}
            if all(i in answers for i in ids):
                pools[f"cheap probes + {vlm}"] = (np.column_stack([cheap, [answers[i] for i in ids]]), cheap.shape[1])
        for pool, (preds, vlm_col) in pools.items():
            for method, (pred, used) in _des(preds, y, feats, vlm_col).items():
                acc = (pred == y).astype(float)
                for ref, base in (("specialist", spec), ("ensemble", ens)):
                    lo, hi = _boot(acc - base)
                    rows.append({"dataset": name, "pool": pool, "method": method, "accuracy": round(acc.mean(), 4),
                                 "ref": ref, "ref_accuracy": round(base.mean(), 4),
                                 "delta": round(float((acc - base).mean()), 4), "ci_lo": round(lo, 4),
                                 "ci_hi": round(hi, 4), "vlm_share": round(float(used.mean()), 3)})
        print(name, "specialist", spec.mean(), "ensemble", ens.mean())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["ref"] == "ensemble":
            print(f"{r['dataset']:<14} {r['pool']:<26} {r['method']:<8} acc {100 * r['accuracy']:5.1f}  "
                  f"vs ensemble {100 * r['delta']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]  "
                  f"VLM used {100 * r['vlm_share']:.0f}%")


if __name__ == "__main__":
    main()
