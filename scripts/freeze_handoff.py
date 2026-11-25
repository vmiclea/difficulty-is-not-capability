r"""[D1] Step 1, information transfer: frozen table of the hand-off study (cached answers of handoff_sweep.py).

For each encoder head (loss_sweep.py: CE, label smoothing, focal, ArcFace, CosFace on SigLIP 2), dataset (FGVC
Aircraft, CUB-200), VLM (Gemini 2.5 Flash t0; Gemini 3.1 Pro low where run) and hand-off variant (names, rank,
probabilities, raw probabilities, k2 / k5, references, hints, yes/no checks, combinations, decisive-region crop / mark,
attribute text), on the same 1,000-image subset and the same deferred set (the head's 40 % least-confident images):
  * VLM accuracy on the deferred images, and its paired difference to the names-only hand-off ("base");
  * hybrid accuracy at budgets 10–40 % (the b % least-confident are a subset of the 40 % answered), and at a budget
    chosen by 2-fold cross-fitting, with its paired difference to the encoder alone and to "base" at its own
    cross-fitted budget.
Costs: the hand-off answer files did not log tokens; USD per 1,000 images uses the measured per-call averages of
the same prompts (Flash ≈ $0.0004, 3.1 Pro low ≈ $0.0052 per call) and is marked as estimated.

Output: outputs/results/handoff.csv (+ .json).

Usage:
    python scripts/freeze_handoff.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from handoff_sweep import VARIANTS, _cache  # noqa: E402

from vfmvlm.artifacts import load_arrays, stage0_path  # noqa: E402
from vfmvlm.config import OUTPUT_DIR  # noqa: E402
from vfmvlm.data import stratified_subset  # noqa: E402

OUT = OUTPUT_DIR / "results"
HEADS = ("ce", "ls", "focal", "arcface", "cosface")
DATASETS = ("fgvc_aircraft", "cub200")
VLMS = {"qwen3vl_8b": 0.0, "gemini25_flash_t0": 0.0004, "gemini31_pro_low": 0.0052}   # Qwen: local GPU
BUDGETS = (0.1, 0.2, 0.3, 0.4)
N_BOOT = 5000


def main() -> None:
    rows = []
    for head in HEADS:
        stage0 = f"siglip2_so400m16@384-{head}-s42"
        for name in DATASETS:
            s0 = load_arrays(stage0_path(stage0, name, "test"))
            idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
            ids = [str(s0["ids"][i]) for i in idx]
            y, probs = s0["labels"][idx], s0["probs"][idx]
            enc, conf = probs.argmax(1), probs.max(1)
            deferred = conf <= np.quantile(conf, 0.4)
            for vlm, usd_call in VLMS.items():
                preds = {}
                for v in VARIANTS:
                    path = _cache(stage0, vlm, name, v)
                    if path.is_file():
                        ans = {r["id"]: r["pred"] for r in map(json.loads, path.read_text().splitlines()) if r}
                        if all(i in ans for i, d in zip(ids, deferred, strict=True) if d):
                            preds[v] = np.array([ans.get(i, -9) for i in ids])
                if "base" not in preds:
                    continue
                base_ok = preds["base"] == y
                base_sel = _crossfit(enc, conf, preds["base"], y)
                for v, p in preds.items():
                    ok = p == y
                    d_def = ok[deferred].astype(float) - base_ok[deferred]
                    lo, hi = _boot(d_def)
                    row = {"head": head, "dataset": name, "vlm": vlm, "variant": v,
                           "encoder_acc": float((enc == y).mean()),
                           "encoder_acc_on_deferred": float((enc == y)[deferred].mean()),
                           "vlm_acc_on_deferred": float(ok[deferred].mean()),
                           "vs_base_on_deferred": float(d_def.mean()), "vs_base_lo": lo, "vs_base_hi": hi,
                           "usd_per_1k_at_40pct_est": round(400 * usd_call, 3)}
                    for b in BUDGETS:
                        hyb = np.where(conf <= np.quantile(conf, b), p, enc)
                        row[f"hybrid_{int(100 * b)}"] = float((hyb == y).mean())
                    sel = _crossfit(enc, conf, p, y)
                    lo, hi = _boot(sel["gain"])
                    row.update({"hybrid_crossfit": float((enc == y).mean() + sel["gain"].mean()),
                                "crossfit_vs_encoder": float(sel["gain"].mean()), "crossfit_lo": lo, "crossfit_hi": hi,
                                "crossfit_budget_mode": sel["mode"]})
                    dv = sel["gain"] - base_sel["gain"]
                    lo, hi = _boot(dv)
                    row.update({"crossfit_vs_base": float(dv.mean()), "crossfit_vs_base_lo": lo,
                                "crossfit_vs_base_hi": hi})
                    rows.append(row)
            print(f"{head:<8} {name:<14} done", flush=True)
    _write(rows)
    _pooled()
    _pooled(heads=("ce", "arcface"), tag="_shared")
    for name in DATASETS:   # per dataset (Figure 2): the same pooled contrasts, one dataset at a time
        _pooled(heads=("ce", "arcface"), tag=f"_shared_{name}", datasets=(name,))   # heads every VLM was run on: like-for-like across VLMs
    _framing_did()
    _kappa_beta()


def _kappa_beta() -> None:
    """Terms of Eq. (2) for the hand-off (Table 6, lower part; Fig. kappa/beta): on the 40% least-confident images of the
    two heads every VLM was run on (CE, ArcFace) x Aircraft, CUB: kappa = VLM accuracy on the specialist's errors,
    beta = VLM error rate on the specialist's correct answers, per VLM x hand-off (names, rank, rank + probabilities),
    with bootstrap CIs over images (2,000 resamples)."""
    out = []
    for vlm in VLMS:
        for v in ("base", "rank", "conf"):
            err, cor = [], []
            for head in ("ce", "arcface"):
                stage0 = f"siglip2_so400m16@384-{head}-s42"
                for name in DATASETS:
                    s0 = load_arrays(stage0_path(stage0, name, "test"))
                    idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
                    p, y = s0["probs"][idx], s0["labels"][idx]
                    deferred = p.max(1) <= np.quantile(p.max(1), 0.4)
                    path = _cache(stage0, vlm, name, v)
                    if not path.is_file():
                        continue
                    ans = {r["id"]: r["pred"] for r in map(json.loads, path.read_text().splitlines()) if r}
                    for i, d, pp, yy in zip(idx, deferred, p, y, strict=True):
                        k = str(s0["ids"][i])
                        if d and k in ans:
                            (cor if pp.argmax() == yy else err).append((f"{name}/{k}", float(ans[k] == yy)))
            if not err:
                continue
            rng = np.random.default_rng(0)
            row = {"vlm": vlm, "handoff": v, "n_errors": len(err), "n_correct": len(cor)}
            for term, pop, f in (("kappa", err, lambda a: a.mean()), ("beta", cor, lambda a: 1 - a.mean())):
                vals = np.array([x for _, x in pop])
                stats = [f(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(2000)]
                row.update({term: float(f(vals)), f"{term}_lo": float(np.percentile(stats, 2.5)),
                            f"{term}_hi": float(np.percentile(stats, 97.5))})
            out.append(row)
            print(f"  {vlm:<18} {v:<5} kappa {row['kappa']:.2f} [{row['kappa_lo']:.2f}, {row['kappa_hi']:.2f}]  "
                  f"beta {row['beta']:.2f} [{row['beta_lo']:.2f}, {row['beta_hi']:.2f}]  (n {len(err)}/{len(cor)})")
    (OUT / "handoff_kappa_beta.json").write_text(json.dumps(out, indent=1))


def _framing_did() -> None:
    """Cross-model contrast of the 2x2 framing control (CE head, same deferred images for both VLMs): difference in
    differences Flash - Qwen of (a) the framing effect at encoder order (expert_rank - plain_rank) and (b) the order
    effect without framing (plain_rank - plain_rand); paired bootstrap over images (2,000 resamples)."""
    stage0 = "siglip2_so400m16@384-ce-s42"
    out = []
    per = {}
    for name in DATASETS:
        s0 = load_arrays(stage0_path(stage0, name, "test"))
        idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
        y = {str(s0["ids"][i]): int(s0["labels"][i]) for i in idx}
        for vlm in ("qwen3vl_8b", "gemini25_flash_t0"):
            for v in ("plain_rand", "plain_rank", "expert_rand", "expert_rank"):
                path = _cache(stage0, vlm, name, v)
                if path.is_file():
                    for r in map(json.loads, path.read_text().splitlines()):
                        per.setdefault((vlm, v), {})[f"{name}/{r['id']}"] = float(r["pred"] == y[r["id"]])
    for label, (a, b) in (("framing at encoder order", ("expert_rank", "plain_rank")),
                          ("order without framing", ("plain_rank", "plain_rand"))):
        keys = sorted(set.intersection(*(set(per.get((m, v), {})) for m in ("qwen3vl_8b", "gemini25_flash_t0")
                                         for v in (a, b))))
        if not keys:
            continue
        eff = {m: np.array([per[(m, a)][k] - per[(m, b)][k] for k in keys]) for m in ("qwen3vl_8b", "gemini25_flash_t0")}
        did = eff["gemini25_flash_t0"] - eff["qwen3vl_8b"]
        rng = np.random.default_rng(0)
        stats = np.array([did[rng.integers(0, len(did), len(did))].mean() for _ in range(2000)])
        out.append({"contrast": f"{label}: Flash - Qwen", "n_images": len(keys), "delta": float(did.mean()),
                    "ci_lo": float(np.percentile(stats, 2.5)), "ci_hi": float(np.percentile(stats, 97.5)),
                    "p": float(min(1.0, 2 * min((stats <= 0).mean(), (stats >= 0).mean())))})
        print(f"  DiD {label:<26} {100 * did.mean():+5.1f} [{100 * out[-1]['ci_lo']:+.1f}, {100 * out[-1]['ci_hi']:+.1f}]"
              f"  p {out[-1]['p']:.3f}  ({len(keys)} images)")
    (OUT / "handoff_framing_did.json").write_text(json.dumps(out, indent=1))


CONTRASTS = (("rank", "base"), ("conf", "base"), ("conf", "rank"), ("conf_raw", "base"), ("conf", "conf_raw"),
             ("conf_crop", "conf"), ("conf_mark", "conf"), ("conf_attr", "conf"))
# Richer evidence, each against the hand-off it extends (names or ranking + probabilities); pooled over the two
# datasets and tested as one family with Holm's correction (Section 5.3 reads them together).
EVIDENCE = (("k2", "base"), ("k5", "base"), ("refs", "base"), ("hint", "base"), ("verify", "base"),
            ("conf_hint", "conf"), ("conf_verify", "conf"), ("conf_crop", "conf"), ("conf_mark", "conf"),
            ("conf_attr", "conf"))
# 2x2 control of the ranking: candidate order (random vs the encoder's) x framing (none vs "an expert classifier
# ranked/proposed these"); only for the CE head (handoff_sweep.py --variants plain_rand plain_rank expert_rand ...)
FRAMING = (("plain_rank", "plain_rand"), ("expert_rank", "expert_rand"), ("expert_rand", "plain_rand"),
           ("expert_rank", "plain_rank"), ("expert_rank", "plain_rand"))


def _pooled(heads=HEADS, tag="", datasets=DATASETS) -> None:
    """Pooled contrasts of VLM accuracy on the deferred images over heads × datasets, bootstrap clustered by image
    (the same images recur across heads, so item-level CIs would be optimistic)."""
    out = []
    for vlm in VLMS:
        correct = {}   # (head, dataset, variant) -> {image id: correct}
        for head in heads:
            stage0 = f"siglip2_so400m16@384-{head}-s42"
            for name in datasets:
                s0 = load_arrays(stage0_path(stage0, name, "test"))
                idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
                probs = s0["probs"][idx]
                deferred = probs.max(1) <= np.quantile(probs.max(1), 0.4)
                ids = [str(s0["ids"][i]) for i, d in zip(idx, deferred, strict=True) if d]
                y = {str(s0["ids"][i]): int(s0["labels"][i]) for i in idx}
                for v in VARIANTS:
                    path = _cache(stage0, vlm, name, v)
                    if path.is_file():
                        ans = {r["id"]: r["pred"] for r in map(json.loads, path.read_text().splitlines()) if r}
                        if all(i in ans for i in ids):
                            correct[(head, name, v)] = {i: float(ans[i] == y[i]) for i in ids}
        for a, b in dict.fromkeys(CONTRASTS + EVIDENCE + FRAMING):
            diffs, groups, cells = [], [], 0
            for (head, name, v), ca in correct.items():
                if v != a or (head, name, b) not in correct:
                    continue
                cb = correct[(head, name, b)]
                cells += 1
                for i in ca:
                    diffs.append(ca[i] - cb[i])
                    groups.append(f"{name}/{i}")
            if not diffs:
                continue
            diffs, groups = np.array(diffs), np.array(groups)
            keys = np.unique(groups)
            members = {k: np.flatnonzero(groups == k) for k in keys}
            rng = np.random.default_rng(0)
            stats = [diffs[np.concatenate([members[k] for k in rng.choice(keys, len(keys))])].mean()
                     for _ in range(2000)]
            stats = np.array(stats)
            p = min(1.0, 2 * min((stats <= 0).mean(), (stats >= 0).mean()))
            out.append({"vlm": vlm, "contrast": f"{a} - {b}", "cells": cells, "n_answers": len(diffs),
                        "n_images": len(keys), "delta": float(diffs.mean()),
                        "ci_lo": float(np.percentile(stats, 2.5)), "ci_hi": float(np.percentile(stats, 97.5)),
                        "p": float(p), "family": "evidence" if (a, b) in EVIDENCE else
                        "framing" if (a, b) in FRAMING else "hand-off"})
        fam = sorted([r for r in out if r["vlm"] == vlm and r["family"] == "evidence"], key=lambda r: r["p"])
        running = 0.0
        for k, r in enumerate(fam):   # Holm step-down
            running = max(running, min(1.0, (len(fam) - k) * r["p"]))
            r["p_holm"] = running
    (OUT / f"handoff_pooled{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"\nPooled contrasts [{tag or 'all heads'}] of VLM accuracy on deferred images (bootstrap clustered by image):")
    for r in out:
        print(f"  {r['vlm']:<18} {r['contrast']:<20} cells {r['cells']:>2}  n {r['n_answers']:>5} on "
              f"{r['n_images']:>4} images  {100 * r['delta']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]"
              f"  p {r['p']:.3f}" + (f"  Holm {r['p_holm']:.3f}" if "p_holm" in r else ""))


def _crossfit(enc, conf, pred, y) -> dict:
    """2-fold cross-fitted budget over {0, 10, ..., 40 %}; per-image gain over the encoder, averaged over repeats."""
    rng = np.random.default_rng(0)
    gain, chosen = np.zeros(len(y)), []
    options = (0.0, *BUDGETS)
    hyb = {b: (np.where(conf <= np.quantile(conf, b), pred, enc) if b else enc) for b in options}
    for _ in range(20):
        fold = np.zeros(len(y), bool)
        for c in np.unique(y):
            m = np.flatnonzero(y == c)
            fold[rng.permutation(m)[: len(m) // 2]] = True
        for f in (True, False):
            pick = fold != f
            b = max(options, key=lambda b: ((hyb[b] == y)[pick].mean(), -b))
            m = fold == f
            gain[m] += (hyb[b][m] == y[m]).astype(float) - (enc[m] == y[m])
            chosen.append(b)
    mode = max(set(chosen), key=chosen.count)
    return {"gain": gain / 20, "mode": f"{int(100 * mode)}% ({100 * chosen.count(mode) / len(chosen):.0f}%)"}


def _boot(diff: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    stats = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _write(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    (OUT / "handoff.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} rows -> {OUT / 'handoff.csv'}\n")
    print(f"  {'head':<8} {'dataset':<14} {'vlm':<18} {'variant':<12} {'VLM@def':>7} {'vs base [CI]':>22} "
          f"{'hyb@40':>7} {'cross-fit vs enc':>18} {'cross-fit vs base [CI]':>24}")
    for r in rows:
        if r["variant"] in ("base", "rank", "conf", "conf_raw", "conf_crop", "conf_attr"):
            print(f"  {r['head']:<8} {r['dataset']:<14} {r['vlm']:<18} {r['variant']:<12} "
                  f"{100 * r['vlm_acc_on_deferred']:7.1f} {100 * r['vs_base_on_deferred']:+6.1f} "
                  f"[{100 * r['vs_base_lo']:+.1f}, {100 * r['vs_base_hi']:+.1f}] {100 * r['hybrid_40']:7.1f} "
                  f"{100 * r['crossfit_vs_encoder']:+6.1f} @{r['crossfit_budget_mode']:<10} "
                  f"{100 * r['crossfit_vs_base']:+6.1f} [{100 * r['crossfit_vs_base_lo']:+.1f}, "
                  f"{100 * r['crossfit_vs_base_hi']:+.1f}]")


if __name__ == "__main__":
    main()
