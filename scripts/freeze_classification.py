r"""[D1] Step 1, classification: one frozen table of encoder → resolver deferral (cached answers only).

Protocol (the same for every cell; see docs/protocol.md):
  * images      the stratified 1,000-image test subset per dataset (vfmvlm.data.stratified_subset, seed 42) — the
                subset every VLM run used;
  * routing     the encoder's top-1 probability; at budget b the b·1000 least-confident images go to the resolver
                (the threshold is a quantile of the confidences, which uses no labels);
  * budgets     0 / 10 / 20 / 30 / 40 %. A budget is reported only if the resolver answered EVERY routed image
                (some Gemini runs covered only the 10 % or 40 % least-confident);
  * selection   a headline budget is chosen on validation answers when they exist (Qwen); otherwise by 2-fold
                cross-fitting on the test subset (choose on one half, score the other, swap; 20 repeats; ties →
                smaller budget), so no test label picks its own budget;
  * intervals   paired bootstrap over images (5,000 resamples) of hybrid − encoder accuracy; for the cross-fitted
                budget also a nested bootstrap (1,000 image resamples x 5 label-stratified two-fold splits) that re-runs
                the budget selection. The routing thresholds of every budget are fixed on the full evaluation subset
                (the policy's definition), so a resample never routes an image the resolver did not answer;
  * cost        cross-fitted rows: the cost of the images actually routed on the held-out halves, per 1,000;
                API resolvers: USD per 1,000 images at list prices (tokens incl. thinking, as logged); local
                resolvers (Qwen, Gemma): GPU-seconds per 1,000 images (logged latency); cheap resolvers: ~0.
Resolvers: every cached VLM answer file for the stage 0 (plain top-3 prompt and its variants: class-aware
references, anonymised, POC), plus the two-encoder probability ensemble as the cheap specialist.

Output: outputs/results/classification_deferral.csv (+ .json), one row per (dataset, stage 0, resolver, budget),
with budget = "selected" for the headline row.

Usage:
    python scripts/freeze_classification.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from vfmvlm.artifacts import load_arrays, read_jsonl, stage0_path
from vfmvlm.config import OUTPUT_DIR, load_config
from vfmvlm.data import stratified_subset

OUT = OUTPUT_DIR / "results"
DATASETS = ("cub200", "fgvc_aircraft", "stanford_cars", "oxford_pets", "finegrainocr")
STAGE0 = {"siglip2_so400m16@384-lp-s42": "dinov3_vitb16@512_siglip2_so400m16@384-lp-s42",
          "dinov2_vitb14@518-lp-s42": "dinov2_vitb14@518_siglip2_so400m16@384-lp-s42"}
BUDGETS = (0.0, 0.1, 0.2, 0.3, 0.4)
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-pro": (1.25, 10.00), "gemini-3.1-pro-preview": (2.00, 12.00),
          "gemini-3.8-flash": (1.50, 7.50)}  # 3.8 Flash: standard rate from 2027-01-01 (intro $0.75/$3.75)
N_BOOT, N_REPEAT, N_NESTED = 5000, 20, 1000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_config("models")["vlms"]
    rows = []
    for name in DATASETS:
        for stage0, ens in STAGE0.items():
            path = stage0_path(stage0, name, "test")
            if not path.is_file():
                continue
            s0 = load_arrays(path)
            idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
            ids = [str(s0["ids"][i]) for i in idx]
            y, probs = s0["labels"][idx], s0["probs"][idx]
            enc, conf = probs.argmax(1), probs.max(1)
            resolvers = _resolvers(name, stage0, ids, models)
            val_path = stage0_path(stage0, name, "val")
            s0_val = {}
            if val_path.is_file():
                v = load_arrays(val_path)
                s0_val = {str(i): (int(p.argmax()), float(p.max()))
                          for i, p in zip(v["ids"], v["probs"], strict=True)}
            ens_path = stage0_path(ens, name, "test")
            if ens_path.is_file():
                e = load_arrays(ens_path)
                pos = {str(i): n for n, i in enumerate(e["ids"])}
                resolvers["ensemble:" + ens.split("-lp")[0]] = {
                    "pred": np.array([int(e["probs"][pos[i]].argmax()) for i in ids]),
                    "answered": np.ones(len(ids), bool), "usd": np.zeros(len(ids)), "gpu_s": np.zeros(len(ids)),
                    "val": None}
            ocr_path = stage0_path("ocr-tfidf-lp-s42", name, "test")
            if ocr_path.is_file():   # FineGrainOCR: average of the encoder's and the OCR reader's probabilities
                o = load_arrays(ocr_path)
                pos = {str(i): n for n, i in enumerate(o["ids"])}
                resolvers["ocr-average:ocr-tfidf"] = {
                    "pred": np.array([int((probs[n] + o["probs"][pos[i]]).argmax()) for n, i in enumerate(ids)]),
                    "answered": np.ones(len(ids), bool), "usd": np.zeros(len(ids)), "gpu_s": np.zeros(len(ids)),
                    "val": None}
            for res, r in resolvers.items():
                rows += _cell(name, stage0, res, r, y, enc, conf, s0_val)
            print(f"{name:<14} {stage0:<30} {len(resolvers)} resolvers", flush=True)
    _write(rows)


def _resolvers(name: str, stage0: str, ids: list[str], models: dict) -> dict:
    out = {}
    for vlm_dir in sorted((OUTPUT_DIR / "vlm").iterdir()):
        folder = vlm_dir / name
        if not folder.is_dir():
            continue
        spec = models.get(vlm_dir.name, {})
        for f in sorted(folder.glob(f"test_top3-{stage0}*.jsonl")):
            variant = f.stem.removeprefix(f"test_top3-{stage0}")
            answers = {r["id"]: r for r in read_jsonl(f)}
            if not answers:
                continue
            pred = np.array([answers[i]["pred"] if i in answers else -9 for i in ids])
            answered = np.array([i in answers for i in ids])
            calls = [answers[i] for i in ids if i in answers]
            price = PRICES.get(spec.get("hf_id", ""))
            # per-image cost of each answered image (0 where unanswered): a budget is charged for exactly the
            # images it routes, not for the average answer in the file (files can cover more than one budget)
            usd = np.array([(answers[i]["input_tokens"] * price[0] + (answers[i]["output_tokens"]
                             + answers[i].get("reasoning_tokens", 0)) * price[1]) / 1e6
                            if price and i in answers else 0.0 for i in ids])
            gpu_s = np.array([answers[i].get("latency_s", 0.0) if not price and i in answers else 0.0 for i in ids])
            val_file = folder / f.name.replace("test_", "val_", 1)
            out[vlm_dir.name + (":" + variant.lstrip("+") if variant else "")] = {
                "pred": pred, "answered": answered, "usd": usd, "gpu_s": gpu_s,
                "val": val_file if val_file.is_file() else None}
    return out


def _hybrid(enc, conf, pred, budget, thr=None):
    """Route the least-confident images to the resolver. thr: the confidence threshold of the budget, fixed on the
    full evaluation subset; by default it is the budget's quantile of `conf` itself."""
    if budget == 0:
        return enc, np.zeros(len(enc), bool)
    routed = conf <= (np.quantile(conf, budget) if thr is None else thr)
    return np.where(routed, pred, enc), routed


def _cell(name, stage0, res, r, y, enc, conf, s0_val) -> list[dict]:
    feasible = [b for b in BUDGETS if b == 0 or r["answered"][_hybrid(enc, conf, r["pred"], b)[1]].all()]
    base = {"dataset": name, "stage0": stage0, "resolver": res, "encoder_acc": float((enc == y).mean())}
    rows = []
    for b in feasible:
        hyb, routed = _hybrid(enc, conf, r["pred"], b)
        rows.append({**base, "budget": f"{int(100 * b)}%", **_stats(hyb == y, enc == y),
                     "routed": int(routed.sum()), "resolver_acc_on_routed": _acc(r["pred"], y, routed),
                     **_cost(r, routed)})
    if len(feasible) > 1:
        sel = _select(r, y, enc, conf, feasible, s0_val)
        rows.append({**base, "budget": "selected", **sel})
        rows.append({**base, "budget": "holdout", **_holdout(r, y, enc, conf, feasible)})
    return rows


def _holdout(r, y, enc, conf, feasible) -> dict:
    """Strict check of the selected budget: one fixed label-stratified split into a development half (used only to
    choose the budget) and a held-out half (used only to report the gain)."""
    rng = np.random.default_rng(12345)
    dev = np.zeros(len(y), bool)
    for c in np.unique(y):
        m = np.flatnonzero(y == c)
        dev[rng.permutation(m)[: len(m) // 2]] = True
    b = max(feasible, key=lambda b: ((_hybrid(enc, conf, r["pred"], b)[0] == y)[dev].mean(), -b))
    hyb, _ = _hybrid(enc, conf, r["pred"], b)
    held = ~dev
    return {**_stats((hyb == y)[held], (enc == y)[held]), "selection": "holdout",
            "selected_budget": f"{int(100 * b)}% (chosen on the development half; reported on the held-out half)"}


def _select(r, y, enc, conf, feasible, s0_val) -> dict:
    """Headline budget: on validation answers if present, else 2-fold cross-fitting on the test subset."""
    val = [row for row in read_jsonl(r["val"]) if row["id"] in s0_val] if r["val"] is not None else []
    if len(val) >= 200:
        # choose on the validation images the VLM answered (encoder confidences from the stage-0 val split)
        vy = np.array([v["label"] for v in val])
        vp = np.array([v["pred"] for v in val])
        venc = np.array([s0_val[v["id"]][0] for v in val])
        vconf = np.array([s0_val[v["id"]][1] for v in val])
        b = max(feasible, key=lambda b: ((_hybrid(venc, vconf, vp, b)[0] == vy).mean(), -b))
        hyb, routed = _hybrid(enc, conf, r["pred"], b)
        return {**_stats(hyb == y, enc == y), "routed": int(routed.sum()), "selection": "validation",
                "selected_budget": f"{int(100 * b)}%", **_cost(r, routed)}
    rng = np.random.default_rng(0)
    gains = np.zeros(len(y))
    chosen, routed_n, costs = [], [], []
    for _ in range(N_REPEAT):
        fold = np.zeros(len(y), int)
        for c in np.unique(y):
            m = np.flatnonzero(y == c)
            fold[rng.permutation(m)[: len(m) // 2]] = 1
        for f in (0, 1):
            pick = fold != f
            b = max(feasible, key=lambda b: ((_hybrid(enc, conf, r["pred"], b)[0] == y)[pick].mean(), -b))
            hyb, routed = _hybrid(enc, conf, r["pred"], b)
            m = fold == f
            gains[m] += (hyb[m] == y[m]).astype(float) - (enc[m] == y[m])
            chosen.append(b)
            # calls and cost of the images actually routed on the held-out half, per 1,000 images
            routed_n.append((routed & m).sum() * len(y) / m.sum())
            costs.append(_cost(r, routed & m, m))
    gains /= N_REPEAT
    boot = [gains[rng.integers(0, len(y), len(y))].mean() for _ in range(N_BOOT)]
    mode = max(set(chosen), key=chosen.count)
    # nested bootstrap: each resample of images re-runs the out-of-fold budget selection (5 label-stratified splits),
    # so the interval also reflects the variability of the selection
    nested = []
    thr = {b: np.quantile(conf, b) for b in feasible if b > 0}   # fixed on the full subset (answered when routed)
    for _ in range(N_NESTED):
        ix = rng.integers(0, len(y), len(y))
        yy, ee, cc, pp = y[ix], enc[ix], conf[ix], np.asarray(r["pred"])[ix]
        g = np.zeros(len(yy))
        # folds over ORIGINAL images: all copies of a resampled image share one fold
        for _ in range(5):
            fold = _stratified_group_folds(ix, y, rng)
            for f in (0, 1):
                b = max(feasible, key=lambda b: ((_hybrid(ee, cc, pp, b, thr.get(b))[0] == yy)[fold != f].mean(),
                                                 -b))
                m = fold == f
                hyb_r, routed_r = _hybrid(ee, cc, pp, b, thr.get(b))
                assert (pp[routed_r] != -9).all(), "nested bootstrap routed an unanswered image"
                g[m] += (hyb_r[m] == yy[m]).astype(float) - (ee[m] == yy[m])
        nested.append(g.mean() / 5)
    return {"hybrid_acc": float((enc == y).mean() + gains.mean()), "delta": float(gains.mean()),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
            "ci_lo_nested": float(np.percentile(nested, 2.5)), "ci_hi_nested": float(np.percentile(nested, 97.5)),
            "routed": int(np.mean(routed_n)), "selection": "cross-fit",
            "selected_budget": f"{int(100 * mode)}% (mode; {100 * chosen.count(mode) / len(chosen):.0f}%)",
            **{k: round(float(np.mean([c[k] for c in costs])), 4) for k in costs[0]}}


def _stratified_group_folds(ix: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    """Label-stratified two-fold split over ORIGINAL images: ix are the original indices of a bootstrap resample; all
    copies of one image get the same fold. Tested in tests/test_group_folds.py."""
    uniq = np.unique(ix)
    fold_u = {}
    for c in np.unique(y[uniq]):
        m = uniq[y[uniq] == c]
        half = set(rng.permutation(m)[: len(m) // 2].tolist())
        fold_u.update({int(i): int(i in half) for i in m})
    return np.array([fold_u[int(i)] for i in ix])


def _stats(hyb_ok, enc_ok) -> dict:
    rng = np.random.default_rng(0)
    d = hyb_ok.astype(float) - enc_ok
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    return {"hybrid_acc": float(hyb_ok.mean()), "delta": float(d.mean()),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))}


def _acc(pred, y, mask):
    return float((pred[mask] == y[mask]).mean()) if mask.any() else None


def _cost(r, routed, pool=None) -> dict:
    """Cost per 1,000 images of the images routed (a boolean mask over the evaluation subset), among `pool` (default:
    the whole subset)."""
    scale = 1000 / (len(routed) if pool is None else pool.sum())
    return {"usd_per_1k_images": round(float(np.sum(np.asarray(r["usd"])[routed])) * scale, 4),
            "gpu_s_per_1k_images": round(float(np.sum(np.asarray(r["gpu_s"])[routed])) * scale, 1)}


def _write(rows: list[dict]) -> None:
    keys = ["dataset", "stage0", "resolver", "budget", "encoder_acc", "hybrid_acc", "delta", "ci_lo", "ci_hi",
            "ci_lo_nested", "ci_hi_nested", "routed", "resolver_acc_on_routed", "usd_per_1k_images", "gpu_s_per_1k_images", "selection",
            "selected_budget"]
    with open(OUT / "classification_deferral.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    Path(OUT / "classification_deferral.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} rows -> {OUT / 'classification_deferral.csv'}")
    print("\nHeadline (selected budget) per dataset / stage 0 / resolver, delta vs encoder [95% CI], cost per 1k:")
    for r in rows:
        if r["budget"] == "selected":
            cost = f"${r['usd_per_1k_images']:.2f}" if r["usd_per_1k_images"] else (
                f"{r['gpu_s_per_1k_images']:.0f} GPU-s" if r["gpu_s_per_1k_images"] else "~0")
            print(f"  {r['dataset']:<13} {r['stage0'][:16]:<16} {r['resolver'][:52]:<52} "
                  f"{100 * r['delta']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}] "
                  f"@{r['selected_budget']:<16} {cost}")


if __name__ == "__main__":
    main()
