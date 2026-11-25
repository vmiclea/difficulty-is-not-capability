r"""[D1] Step 2: learned deferral baselines vs confidence routing (cached answers only, no model calls).

Per dataset × stage 0 (SigLIP 2 / DINOv2 linear probe) × VLM resolver, on the stratified 1,000-image test subset:
  confidence   route the b % least-confident images (top-1 probability) — the baseline of the whole study;
  learned      a post-hoc defer model (in the spirit of Jitkrittum et al., NeurIPS 2023; not a reimplementation):
               a gradient-boosted regressor predicts the per-image BENEFIT of deferring (VLM right − encoder right,
               in {−1, 0, 1}) from encoder-output features — sorted top-10 probabilities, entropy, margin — plus the
               cheap second opinion: agreement of the encoder with the two-encoder ensemble and the ensemble's top-1
               probability. 5-fold cross-fitting: each image is scored by a model that never saw it. The b % images
               with the highest predicted benefit are routed;
  oracle       route exactly the images where the VLM is right and the encoder wrong (upper bound).
Where a resolver answered only the 40 % least-confident images, both routers choose within that pool (budgets
≤ 40 %). Reported per budget: hybrid accuracy, learned − confidence (paired bootstrap CI), oracle.
Multi-expert router (same features, cross-fitted per-expert correctness models): per image choose among encoder,
ensemble and VLM maximising predicted correctness − λ·[VLM]; λ sweeps the VLM call rate; compared with the
best fixed policy at the same call rate (confidence routing to the VLM, ensemble elsewhere / everywhere).

Output: outputs/results/learned_deferral.csv (+ .json).

Usage:
    python scripts/learned_deferral.py              # fold seed 0 (the reported tables)
    python scripts/learned_deferral.py --seed 3     # sensitivity: another fold assignment -> learned_deferral_seed3.csv
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from freeze_classification import DATASETS, STAGE0, _resolvers  # noqa: E402

from vfmvlm.artifacts import load_arrays, stage0_path  # noqa: E402
from vfmvlm.config import OUTPUT_DIR, load_config  # noqa: E402
from vfmvlm.data import stratified_subset  # noqa: E402

OUT = OUTPUT_DIR / "results"
FOLD_SEED = 0   # cross-fitting fold assignment; --seed changes it (sensitivity of the learned routers)
BUDGETS = (0.1, 0.2, 0.3, 0.4)
N_BOOT = 5000


def main() -> None:
    models = load_config("models")["vlms"]
    rows = []
    for name in DATASETS:
        for stage0, ens in STAGE0.items():
            if not stage0_path(stage0, name, "test").is_file() or not stage0_path(ens, name, "test").is_file():
                continue
            s0 = load_arrays(stage0_path(stage0, name, "test"))
            idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
            ids = [str(s0["ids"][i]) for i in idx]
            y, probs = s0["labels"][idx], s0["probs"][idx]
            e = load_arrays(stage0_path(ens, name, "test"))
            pos = {str(i): n for n, i in enumerate(e["ids"])}
            eprobs = np.stack([e["probs"][pos[i]] for i in ids])
            feats = _features(probs, eprobs)
            enc, conf, ens_pred = probs.argmax(1), probs.max(1), eprobs.argmax(1)
            for res, r in _resolvers(name, stage0, ids, models).items():
                if ":" in res:   # plain prompts only (variants are covered in the frozen deferral table)
                    continue
                rows += _binary(name, stage0, res, r, y, enc, conf, feats)
                if r["answered"].all():
                    rows += _multi(name, stage0, res, r, y, enc, ens_pred, feats)
            print(f"{name:<14} {stage0:<30} done", flush=True)
    _write(rows)


def _features(probs: np.ndarray, eprobs: np.ndarray) -> np.ndarray:
    top = -np.sort(-probs, 1)[:, :10]
    ent = -(probs * np.log(probs + 1e-12)).sum(1)
    agree = (probs.argmax(1) == eprobs.argmax(1)).astype(float)
    return np.column_stack([top, ent, top[:, 0] - top[:, 1], agree, eprobs.max(1),
                            eprobs[np.arange(len(probs)), probs.argmax(1)]])


def _folds(y: np.ndarray, seed: int | None = None):
    return KFold(5, shuffle=True, random_state=FOLD_SEED if seed is None else seed).split(np.zeros(len(y)))


def _binary(name, stage0, res, r, y, enc, conf, feats) -> list[dict]:
    pool = r["answered"]
    vlm = r["pred"]
    benefit = (vlm == y).astype(float) - (enc == y)
    pred_benefit = np.full(len(y), -np.inf)
    for tr, te in _folds(y):
        tr, te = tr[pool[tr]], te[pool[te]]
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        model.fit(feats[tr], benefit[tr])
        pred_benefit[te] = model.predict(feats[te])
    out = []
    n = len(y)
    for b in BUDGETS:
        k = int(round(b * n))
        if k > pool.sum():
            continue
        conf_routed = np.zeros(n, bool)
        conf_routed[np.argsort(np.where(pool, conf, np.inf))[:k]] = True
        learned_routed = np.zeros(n, bool)
        learned_routed[np.argsort(-pred_benefit)[:k]] = True
        oracle_routed = np.zeros(n, bool)
        gain_idx = np.flatnonzero(pool & (benefit > 0))
        oracle_routed[gain_idx[:k]] = True
        hyb = {k_: np.where(m, vlm, enc) == y for k_, m in (("confidence", conf_routed), ("learned", learned_routed),
                                                           ("oracle", oracle_routed))}
        diff = hyb["learned"].astype(float) - hyb["confidence"]
        lo, hi = _boot(diff)
        out.append({"dataset": name, "stage0": stage0, "resolver": res, "router": "binary",
                    "budget": f"{int(100 * b)}%",
                    "pool": "all" if pool.all() else "40% least-confident", "encoder_acc": float((enc == y).mean()),
                    "confidence_acc": float(hyb["confidence"].mean()), "learned_acc": float(hyb["learned"].mean()),
                    "oracle_acc": float(hyb["oracle"].mean()), "learned_minus_confidence": float(diff.mean()),
                    "ci_lo": lo, "ci_hi": hi})
    # abstaining learned router: route only images with a positive predicted benefit (data-driven call rate)
    routed = pool & (pred_benefit > 0)
    rate = routed.mean()
    conf_routed = np.zeros(n, bool)
    if routed.sum():
        conf_routed[np.argsort(np.where(pool, conf, np.inf))[: routed.sum()]] = True
    learned_ok = np.where(routed, vlm, enc) == y
    conf_ok = np.where(conf_routed, vlm, enc) == y
    for ref_name, ref_ok in (("encoder", enc == y), ("confidence@same-rate", conf_ok)):
        diff = learned_ok.astype(float) - ref_ok
        lo, hi = _boot(diff)
        out.append({"dataset": name, "stage0": stage0, "resolver": res, "router": f"binary-abstain vs {ref_name}",
                    "budget": f"{100 * rate:.1f}% (learned)", "pool": "all" if pool.all() else "40% least-confident",
                    "encoder_acc": float((enc == y).mean()), "confidence_acc": float(ref_ok.mean()),
                    "learned_acc": float(learned_ok.mean()), "oracle_acc": float(np.where(pool & (benefit > 0), vlm,
                                                                                         enc).__eq__(y).mean()),
                    "learned_minus_confidence": float(diff.mean()), "ci_lo": lo, "ci_hi": hi})
    return out


def _multi(name, stage0, res, r, y, enc, ens_pred, feats) -> list[dict]:
    """Per image choose encoder / ensemble / VLM by predicted correctness − λ·[VLM call]."""
    experts = {"encoder": enc, "ensemble": ens_pred, "vlm": r["pred"]}
    p_ok = {k: np.zeros(len(y)) for k in experts}
    for tr, te in _folds(y):
        for k, pred in experts.items():
            target = (pred == y).astype(int)
            if target[tr].min() == target[tr].max():
                p_ok[k][te] = target[tr][0]
                continue
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
            clf.fit(feats[tr], target[tr])
            p_ok[k][te] = clf.predict_proba(feats[te])[:, 1]
    out = []
    conf = feats[:, 0]
    for lam in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        score = np.column_stack([p_ok["encoder"], p_ok["ensemble"], p_ok["vlm"] - lam])
        choice = score.argmax(1)
        pred = np.choose(choice, [enc, ens_pred, r["pred"]])
        rate = (choice == 2).mean()
        # fixed policy at the same VLM call rate: ensemble everywhere, VLM on the least-confident `rate` images
        routed = conf <= np.quantile(conf, rate) if rate > 0 else np.zeros(len(y), bool)
        fixed = np.where(routed, r["pred"], ens_pred)
        diff = (pred == y).astype(float) - (fixed == y)
        lo, hi = _boot(diff)
        out.append({"dataset": name, "stage0": stage0, "resolver": res, "router": f"multi-expert λ={lam}",
                    "budget": f"{100 * rate:.0f}% VLM calls", "pool": "all", "encoder_acc": float((enc == y).mean()),
                    "confidence_acc": float((fixed == y).mean()), "learned_acc": float((pred == y).mean()),
                    "oracle_acc": float(np.any(np.stack([e == y for e in experts.values()]), axis=0).mean()),
                    "learned_minus_confidence": float(diff.mean()), "ci_lo": lo, "ci_hi": hi,
                    "note": f"ensemble chosen {100 * (choice == 1).mean():.0f}%; fixed = ensemble + confidence→VLM"})
    return out


def _boot(diff: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    stats = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _write(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    stem = "learned_deferral" + (f"_seed{FOLD_SEED}" if FOLD_SEED else "")
    with open(OUT / f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if FOLD_SEED:
        return
    (OUT / "learned_deferral.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} rows -> {OUT / 'learned_deferral.csv'}\n")
    for r in rows:
        print(f"  {r['dataset']:<13} {r['stage0'][:12]:<12} {r['resolver'][:20]:<20} {r['router'][:22]:<22} "
              f"{r['budget']:<16} conf/fixed {100 * r['confidence_acc']:5.1f}  learned {100 * r['learned_acc']:5.1f}  "
              f"Δ {100 * r['learned_minus_confidence']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]  "
              f"oracle {100 * r['oracle_acc']:5.1f}")


if __name__ == "__main__":
    if "--seed" in sys.argv:
        FOLD_SEED = int(sys.argv[sys.argv.index("--seed") + 1])
    main()
