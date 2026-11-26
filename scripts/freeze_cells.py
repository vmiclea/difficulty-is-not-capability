r"""[D1] Step 1, cross-task cells: one frozen long-format table from cached per-item outputs (no model calls).

Families and their cached inputs (outputs/cells/<family>/):
  seg          ReasonSeg val (200 queries) and test (seg_test, 779): per-query mask intersection / union
               per pipeline + Grounding DINO score
  depth        CV-Bench 3D (Depth, Distance; 100 + 100): per-item prediction, label, specialist margin
  fresh_depth  fresh NYUv2 questions (points, objects; 200 + 200): per-item prediction, label
  pope         POPE-adversarial (1,000 eval + 300 calibration): specialist scores, VLM yes/no (labels: lmms-lab/POPE)
  d3           D³ (240 eval + 40 calibration images, 955 eval queries): detections, VLM boxes, presence answers
Protocol (docs/protocol.md): every comparison is paired on the same items against the best cheap specialist; CIs are
paired bootstrap (5,000) over items — over IMAGES for D³ (several queries per image); specialist thresholds are tuned
on calibration items; uncertainty routing (specialist score / margin) is reported at budgets 10–40 % and at a budget
chosen by 2-fold cross-fitting; VLM cost is USD per 1,000 queries at list prices from logged tokens.

Output: outputs/results/cells.csv (+ .json). Columns: family, benchmark, subset, pipeline, metric, n, value, ref,
delta, ci_lo, ci_hi, usd_per_1k, note.

Usage:
    python scripts/freeze_cells.py
"""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d3_cell as d3  # noqa: E402

from vfmvlm.config import OUTPUT_DIR, load_config  # noqa: E402

CELLS = OUTPUT_DIR / "cells"
OUT = OUTPUT_DIR / "results"
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-pro": (1.25, 10.00), "gemini-3.1-pro-preview": (2.00, 12.00),
          "gemini-3.8-flash": (1.50, 7.50)}  # 3.8 Flash: standard rate from 2027-01-01 (intro $0.75/$3.75)
BUDGETS = (0.1, 0.2, 0.3, 0.4)
FULL = tuple(round(0.1 * k, 1) for k in range(1, 11))   # deferral up to every input (cost-matched view)
N_BOOT = 5000
D3_ROOT = Path(os.environ.get("VFMVLM_D3_ROOT", Path(__file__).resolve().parents[1] / "dataset" / "d3"))


def main() -> None:
    models = load_config("models")["vlms"]
    rows = []
    for fn in (_seg, _seg_test, _seg_handoff, _depth, _fresh_depth, _pope, _d3, _gme, _recognition_thinking,
               _recognition_every):
        new = fn(models)
        rows += new
        print(f"{fn.__name__[1:]:<12} {len(new)} rows", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["family", "benchmark", "subset", "pipeline", "metric", "n", "value", "ref", "delta", "ci_lo", "ci_hi",
            "ci_lo_nested", "ci_hi_nested", "usd_per_1k", "note"]
    with open(OUT / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    (OUT / "cells.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} rows -> {OUT / 'cells.csv'}\n")
    for r in rows:
        if r["metric"] in ("gIoU", "accuracy", "balanced") and r["subset"] in ("all", "Depth", "Distance", "points",
                                                                                  "objects", "eval"):
            ci = f"{100 * r['delta']:+5.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}] vs {r['ref']}" \
                if r.get("delta") is not None else ""
            cost = f"${r['usd_per_1k']:.2f}/1k" if r.get("usd_per_1k") else ""
            print(f"  {r['benchmark']:<12} {r['subset']:<9} {r['pipeline'][:44]:<44} {r['metric']:<9} n={r['n']:<4} "
                  f"{100 * r['value']:5.1f}  {ci:<34} {cost}")


# ---------------------------------------------------------------- helpers

def _read(path: Path) -> list[dict]:
    if path.name.startswith("._"):   # macOS AppleDouble metadata copied along with the caches
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def _boot(diff: np.ndarray, groups: np.ndarray | None = None, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if groups is None:
        stats = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    else:
        keys = np.unique(groups)
        members = {k: np.flatnonzero(groups == k) for k in keys}
        stats = []
        for _ in range(N_BOOT):
            idx = np.concatenate([members[k] for k in rng.choice(keys, len(keys))])
            stats.append(diff[idx].mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _row(family, bench, subset, pipeline, metric, values, ref_name=None, ref_values=None, groups=None, usd=None,
         note="", weights=None) -> dict:
    w = np.ones(len(values)) if weights is None else weights
    out = {"family": family, "benchmark": bench, "subset": subset, "pipeline": pipeline, "metric": metric,
           "n": len(values), "value": float(np.mean(values * w)), "usd_per_1k": usd, "note": note}
    if ref_values is not None:
        diff = (values - ref_values) * w
        lo, hi = _boot(diff, groups)
        out.update(ref=ref_name, delta=float(diff.mean()), ci_lo=lo, ci_hi=hi)
    return out


def _usd(models: dict, key: str, rows: list[dict]) -> float | None:
    price = PRICES.get(models.get(key.split("-")[0], {}).get("hf_id", ""))
    if not price or not rows or "input_tokens" not in rows[0]:
        return None
    return float(np.mean([r["input_tokens"] * price[0] + (r.get("output_tokens", 0) + r.get("reasoning_tokens", 0))
                          * price[1] for r in rows])) * 1000 / 1e6


def _routing(family, bench, subset, conf, base, alt, alt_name, ref_name, groups=None, weights=None,
             budgets=BUDGETS, tag="route") -> list[dict]:
    """Uncertainty routing: the lowest-confidence items go to `alt`; fixed budgets + a cross-fitted budget.
    tag "route-full" uses budgets up to 100% and adds random routing at each budget: its expected value per item is
    exactly b * alt + (1 - b) * base, so its gain and CI are b times those of always calling `alt`."""
    w = np.ones(len(base)) if weights is None else weights
    out = []
    for b in budgets:
        routed = conf <= np.quantile(conf, b) if b < 1 else np.ones(len(base), dtype=bool)
        out.append(_row(family, bench, subset, f"{tag}[{alt_name}]@{int(round(100 * b))}%", "routed",
                        np.where(routed, alt, base), ref_name, base, groups, weights=weights))
        if tag == "route-full":
            out.append(_row(family, bench, subset, f"random[{alt_name}]@{int(round(100 * b))}%", "routed",
                            b * alt + (1 - b) * base, ref_name, base, groups, weights=weights))
    gains, chosen = _crossfit(conf, base, alt, w, budgets, groups)
    lo, hi = _boot(gains, groups)
    nlo, nhi = _nested_ci(conf, base, alt, w, budgets, groups)
    mode = max(set(chosen), key=chosen.count)
    out.append(_holdout(family, bench, subset, conf, base, alt, alt_name, ref_name, groups, w, budgets, tag))
    out.append({"family": family, "benchmark": bench, "subset": subset, "pipeline": f"{tag}[{alt_name}]@cross-fit",
                "metric": "routed", "n": len(base), "value": float((base * w).mean() + gains.mean()), "ref": ref_name,
                "delta": float(gains.mean()), "ci_lo": lo, "ci_hi": hi, "ci_lo_nested": nlo, "ci_hi_nested": nhi,
                "usd_per_1k": None,
                "note": f"budget mode {int(100 * mode)}% ({100 * chosen.count(mode) / len(chosen):.0f}% of folds)"})
    return out


def _group_folds(keys, rng) -> np.ndarray:
    """Random two-fold split by group: every item with the same key (image, or original image of a bootstrap copy)
    gets the same fold. Tested in tests/test_group_folds.py."""
    uniq, inv = np.unique(np.asarray(keys), return_inverse=True)
    return (rng.random(len(uniq)) < 0.5)[inv]


def _learned(family, bench, feats, base, alt, alt_name, ref_name, groups, weights=None, seed=0) -> list[dict]:
    """Learned deferral as for recognition (learned_deferral.py): a gradient-boosted regressor predicts the per-item
    benefit of the VLM over the specialist (weighted by the metric weights) from the specialist's outputs and the
    cheap second opinion; 5-fold cross-fitting with folds drawn by image; items with a positive predicted benefit
    are routed (abstaining router, data-driven call rate). Compared with the specialist and with confidence deferral
    at the same call rate (`feats[:, 0]` is the confidence: lower = less confident)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    w = np.ones(len(base)) if weights is None else weights
    benefit = (alt - base) * w
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    fold = np.random.default_rng(seed).permutation(len(uniq))[inv] % 5
    pred = np.zeros(len(base))
    for f in range(5):
        tr, te = fold != f, fold == f
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        model.fit(feats[tr], benefit[tr])
        pred[te] = model.predict(feats[te])
    routed = pred > 0
    learned = np.where(routed, alt, base)
    conf_routed = np.zeros(len(base), bool)
    conf_routed[np.argsort(feats[:, 0], kind="stable")[: routed.sum()]] = True
    conf_ok = np.where(conf_routed, alt, base)
    note = f"learned router (abstaining), VLM calls {100 * routed.mean():.1f}%"
    return [_row(family, bench, "eval", f"learned[{alt_name}]", "metric", learned, ref_name, base, groups,
                 weights=weights, note=note),
            _row(family, bench, "eval", f"learned[{alt_name}] vs confidence@same-rate", "metric", learned,
                 f"route[{alt_name}]@same-rate", conf_ok, groups, weights=weights, note=note)]


def _handoff(family, bench, subset, metric, ref_name, spec, plain, hands, groups=None, weights=None,
             agree=None, usd=None, presence=None) -> list[dict]:
    """Information transfer (docs/handoff_extension_protocol.md): the VLM with the specialist's answer ("pred", B) or
    answer + confidence ("conf", C) against the specialist (`spec`, per-item scores) and against the same VLM without
    the hand-off (`plain`, A). Correction and breakage: the fixed and broken masses E_w[(V - S)+] and E_w[(S - V)+]
    (for 0/1 scores these are P(S wrong) * kappa and P(S right) * beta; kappa and beta are reported too).
    `agree`: per configuration, 1 where the VLM's answer matches the specialist's; `presence` (box tasks): 1 where
    only the presence decision (any box or none) matches."""
    w = np.ones(len(spec)) if weights is None else weights
    binary = set(np.unique(spec)) <= {0.0, 1.0}

    def terms(v):
        t = {"fixed": float(np.mean(w * np.maximum(v - spec, 0))),
             "broken": float(np.mean(w * np.maximum(spec - v, 0)))}
        if binary:
            s_ok = spec.astype(bool)
            t.update(kappa=float(v[~s_ok].mean()), beta=float(1 - v[s_ok].mean()))
        return t

    base = terms(plain)
    out = []
    for cfg, v in hands.items():
        t = terms(v)
        note = "; ".join(f"{k} {base[k]:.3f} -> {t[k]:.3f}" for k in t)
        if agree is not None:
            note += f"; agreement with specialist {agree['A'].mean():.2f} -> {agree[cfg].mean():.2f}"
        if presence is not None:
            note += f"; presence agreement {presence['A'].mean():.2f} -> {presence[cfg].mean():.2f}"
        key = f"handoff[gemini25_flash_t0 {cfg}]"
        out.append(_row(family, bench, subset, key, metric, v, ref_name, spec, groups, weights=weights,
                        usd=(usd or {}).get(cfg), note=note))
        out.append(_row(family, bench, subset, f"{key} vs no hand-off", metric, v, "gemini25_flash_t0", plain, groups,
                        weights=weights, note=note))
    if {"pred", "conf"} <= set(hands):   # C - B: what the confidence adds once the answer is known
        out.append(_row(family, bench, subset, "handoff[gemini25_flash_t0 conf] vs pred", metric, hands["conf"],
                        "handoff[gemini25_flash_t0 pred]", hands["pred"], groups, weights=weights))
    return out


def _crossfit(conf, base, alt, w, budgets, groups=None, repeats=20, seed=0):
    """Out-of-fold gain per item: the budget is chosen on one half and applied to the other, swapped, averaged over
    `repeats` random splits. Halves are drawn by group (image) when groups are given, so that no image contributes to
    both the selection and the evaluation of a split."""
    keys = groups if groups is not None else np.arange(len(base))
    rng = np.random.default_rng(seed)
    gains, chosen = np.zeros(len(base)), []
    for _ in range(repeats):
        fold = _group_folds(keys, rng)
        for f in (True, False):
            pick = fold != f
            b = max((0.0, *budgets), key=lambda b: (((np.where(conf <= np.quantile(conf, b), alt, base) - base) * w)
                                                     [pick].mean() if b else 0.0, -b))
            hyb = np.where(conf <= np.quantile(conf, b), alt, base) if b else base
            m = fold == f
            gains[m] += (hyb[m] - base[m]) * w[m]
            chosen.append(b)
    return gains / repeats, chosen


def _nested_ci(conf, base, alt, w, budgets, groups=None, n_boot=1000, seed=1) -> tuple[float, float]:
    """95% CI that also reflects the variability of the budget selection: each bootstrap resample (of images, when
    groups are given) re-runs the whole out-of-fold selection (5 random splits) before averaging the gain."""
    keys = groups if groups is not None else np.arange(len(base))
    uniq = np.unique(keys)
    members = {k: np.flatnonzero(keys == k) for k in uniq}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, len(uniq))
        idx = np.concatenate([members[k] for k in draw])
        # copies of a resampled image keep the ORIGINAL image key, so _crossfit puts all of them in the same fold
        # (a duplicate must never help choose the budget on one side and be scored on the other)
        g = np.concatenate([np.full(len(members[k]), k) for k in draw])
        gains, _ = _crossfit(conf[idx], base[idx], alt[idx], w[idx], budgets, g, repeats=5, seed=int(rng.integers(1e9)))
        stats.append(gains.mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _holdout(family, bench, subset, conf, base, alt, alt_name, ref_name, groups, w, budgets, tag) -> dict:
    """Strict check of the cross-fitted budget: one fixed split (by image group when given) into a development half,
    used only to choose the budget, and a held-out half, used only to report the gain (CI clustered by group)."""
    keys = groups if groups is not None else np.arange(len(base))
    uniq = np.unique(keys)
    dev_keys = set(np.random.default_rng(12345).permutation(uniq)[: len(uniq) // 2])
    dev = np.array([k in dev_keys for k in keys])
    b = max((0.0, *budgets), key=lambda b: (((np.where(conf <= np.quantile(conf, b), alt, base) - base) * w)
                                             [dev].mean() if b else 0.0, -b))
    hyb = np.where(conf <= np.quantile(conf, b), alt, base) if b else base
    held = ~dev
    g = (hyb - base)[held] * w[held]
    lo, hi = _boot(g, groups[held] if groups is not None else None)
    return {"family": family, "benchmark": bench, "subset": subset, "pipeline": f"{tag}[{alt_name}]@holdout",
            "metric": "routed", "n": int(held.sum()), "value": float((base * w)[held].mean() + g.mean()),
            "ref": ref_name, "delta": float(g.mean()), "ci_lo": lo, "ci_hi": hi, "usd_per_1k": None,
            "note": f"budget {int(round(100 * b))}% chosen on the development half; reported on the held-out half"}


# ---------------------------------------------------------------- families

def _seg(models, cell="seg", bench="ReasonSeg-val") -> list[dict]:
    by = {}
    for r in _read(CELLS / cell / "results.jsonl"):
        by.setdefault(r["pipeline"], {})[r["id"]] = r
    ids = sorted(set.intersection(*(set(v) for v in by.values())))
    iou = {p: np.array([by[p][i]["inter"] / max(by[p][i]["union"], 1) for i in ids]) for p in by}
    ref = max(("gdino", "siglip"), key=lambda p: iou[p].mean())
    answers = {k: _read(CELLS / cell / f"{k}_answers.jsonl") for k in {p.rsplit("-", 1)[0] for p in by}}
    out = []
    for p in by:
        usd = _usd(models, p.rsplit("-", 1)[0], answers.get(p.rsplit("-", 1)[0], [])) if "-" in p else None
        c = sum(by[p][i]["inter"] for i in ids) / max(sum(by[p][i]["union"] for i in ids), 1)
        out.append(_row("seg", bench, "all", p, "gIoU", iou[p], None if p == ref else ref,
                        None if p == ref else iou[ref], usd=usd, note=f"cIoU {100 * c:.1f}"))
    for kind in ("box", "np", "textnp"):
        off, on = f"gemini25_flash_t0-{kind}", f"gemini25_flash_t4k-{kind}"
        if off in iou and on in iou:
            out.append(_row("seg", bench, "all", f"thinking[{off} -> {on}]", "gIoU", iou[on], off, iou[off],
                            note="thinking contrast"))
    score = np.array([by["gdino"][i]["gdino_score"] for i in ids])
    for p in by:
        if p.endswith("-box") or p.endswith("-np"):
            out += _routing("seg", bench, "all", score, iou[ref], iou[p], p, ref)
        if "-" in p:   # cost-matched view: deferral allowed up to every query, against random routing
            out += _routing("seg", bench, "all", score, iou[ref], iou[p], p, ref, budgets=FULL, tag="route-full")
    return out


def _seg_test(models) -> list[dict]:
    return _seg(models, "seg_test", "ReasonSeg-test")


def _recognition_thinking(models) -> list[dict]:
    """Thinking on-off for recognition: Gemini 2.5 Flash with a 4k vs no thinking budget, on the same deferred
    images (the 40% least-confident under the SigLIP 2 probe; top-3 candidates)."""
    out = []
    vlm = OUTPUT_DIR / "vlm"
    stem = "test_top3-siglip2_so400m16@384-lp-s42"
    for ds in ("fgvc_aircraft", "cub200", "stanford_cars", "finegrainocr"):
        suffix = "+classaware-siglip2_so400m16@384+anon" if ds == "finegrainocr" else ""
        a, b = (vlm / f"gemini25_flash_{t}" / ds / f"{stem}{suffix}.jsonl" for t in ("t4k", "t0"))
        if not (a.exists() and b.exists()):
            continue
        ra, rb = ({r["id"]: r for r in _read(f)} for f in (a, b))
        ids = sorted(set(ra) & set(rb))
        oa = np.array([float(ra[i]["pred"] == ra[i]["label"]) for i in ids])
        ob = np.array([float(rb[i]["pred"] == rb[i]["label"]) for i in ids])
        out.append(_row("recognition", ds, f"deferred {len(ids)}", "thinking[gemini25_flash_t0 -> gemini25_flash_t4k]",
                        "accuracy", oa, "gemini25_flash_t0", ob,
                        usd=_usd(models, "gemini25_flash_t4k", list(ra.values())),
                        note="VLM accuracy on the 40% least-confident images"
                             + (", anonymised prompt" if suffix else "")))
    return out


def _recognition_every(models) -> list[dict]:
    """VLM on every input for recognition: the open VLMs answered all 1,000 test images (top-3 candidates of the
    specialist); compared with the specialist's own top-1 on the same images."""
    out = []
    for f in sorted((OUTPUT_DIR / "vlm").glob("*/*/test_top3-*-lp-s42.jsonl")):
        model, ds = f.parent.parent.name, f.parent.name
        if ds not in ("fgvc_aircraft", "cub200", "stanford_cars", "oxford_pets") or f.name.startswith("._"):
            continue
        r = _read(f)
        if len(r) != 1000:
            continue
        spec = np.array([float(x["candidates"][0] == x["label"]) for x in r])
        ok = np.array([float(x["pred"] == x["label"]) for x in r])
        enc = f.stem.removeprefix("test_top3-").removesuffix("-lp-s42")
        out.append(_row("recognition", ds, f"test 1000 ({enc})", f"every[{model}]", "accuracy", ok,
                        f"specialist[{enc}]",
                        spec, usd=_usd(models, model, r), note="VLM answers every image (top-3 candidates)"))
    return out


def _depth(models) -> list[dict]:
    out = []
    for task in ("Depth", "Distance"):
        files = {f.stem.rsplit("_", 1)[0]: {r["idx"]: r for r in _read(f)}
                 for f in (CELLS / "depth").glob(f"*_{task}.jsonl") if not f.name.startswith("._")}
        ids = sorted(set.intersection(*(set(v) for v in files.values())))
        ok = {k: np.array([float(v[i]["pred"] == v[i]["label"]) for i in ids]) for k, v in files.items()}
        ref = "depthpro"
        for k in files:
            usd = _usd(models, k, list(files[k].values()))
            out.append(_row("depth", "CV-Bench-3D", task, k, "accuracy", ok[k], None if k == ref else ref,
                            None if k == ref else ok[ref], usd=usd))
        if {"gemini25_flash_t0", "gemini25_flash_t4k"} <= set(ok):
            out.append(_row("depth", "CV-Bench-3D", task, "thinking[gemini25_flash_t0 -> gemini25_flash_t4k]",
                            "accuracy", ok["gemini25_flash_t4k"], "gemini25_flash_t0", ok["gemini25_flash_t0"],
                            note="thinking contrast"))
        margin = np.array([files[ref][i]["margin"] for i in ids])
        for k in files:
            if k not in (ref, "dav2"):
                out += _routing("depth", "CV-Bench-3D", task, margin, ok[ref], ok[k], k, ref)
        if "dav2" in files:
            # cheap second opinion: average of the two depth models' signed margins (pre-specified, no fitting)
            signed = lambda f, ids=ids: np.array([(1 if f[i]["pred"] == 1 else -1) * f[i]["margin"] for i in ids])  # noqa: E731
            fused = (signed(files[ref]) + signed(files["dav2"])) / 2
            label = np.array([files[ref][i]["label"] for i in ids])
            ok_f = ((fused > 0).astype(int) == label).astype(float)
            out.append(_row("depth", "CV-Bench-3D", task, "cheap fusion[depthpro + dav2]", "accuracy", ok_f, ref,
                            ok[ref], note="mean signed margin of the two depth models"))
        hdir = CELLS / "depth" / "handoff"
        hand = {c: {r["id"]: r for r in _read(hdir / f"gemini25_flash_t0_{task.lower()}_{c}.jsonl")
                    if "error" not in r} for c in ("pred", "conf")}
        if all(all(i in hand[c] for i in ids) for c in hand) and "gemini25_flash_t0" in files:
            lab = {i: files[ref][i]["label"] for i in ids}
            v = {c: np.array([float(hand[c][i]["pred"] == lab[i]) for i in ids]) for c in hand}
            spec_pred = np.array([files[ref][i]["pred"] for i in ids])
            agree = {"A": np.array([files["gemini25_flash_t0"][i]["pred"] for i in ids]) == spec_pred,
                     **{c: np.array([hand[c][i]["pred"] for i in ids]) == spec_pred for c in hand}}
            usd = {c: _usd(models, "gemini25_flash_t0", list(hand[c].values())) for c in hand}
            out += _handoff("depth", "CV-Bench-3D", task, "accuracy", ref, ok[ref], ok["gemini25_flash_t0"], v,
                            agree=agree, usd=usd)
    return out


def _seg_handoff(models) -> list[dict]:
    """ReasonSeg information transfer (handoff_tasks.py): masks of the specialist (SigLIP 2 re-ranking of Grounding
    DINO's top-5), of Flash without hand-off (A) and with the specialist's box (pred) or box + score (conf), all
    recomputed in one local run."""
    rows = _read(CELLS / "seg" / "handoff" / "results.jsonl")
    if not rows:
        return []
    by = {}
    for r in rows:
        by.setdefault(r["pipeline"], {})[r["id"]] = r
    ids = sorted(by["specialist"])
    if not all(all(i in by.get(p, {}) for i in ids) for p in ("A", "pred", "conf")):
        return []
    iou = {p: np.array([by[p][i]["inter"] / max(by[p][i]["union"], 1) for i in ids]) for p in by}

    def agree(p):
        return np.array([by[p][i]["box"] is not None and by["specialist"][i]["box"] is not None
                         and d3.iou(by[p][i]["box"], by["specialist"][i]["box"]) >= 0.5 for i in ids])

    hand = {c: {r["id"]: r for r in _read(CELLS / "seg" / "handoff" / f"gemini25_flash_t0_reasonseg_{c}.jsonl")}
            for c in ("pred", "conf")}
    usd = {c: _usd(models, "gemini25_flash_t0", list(hand[c].values())) for c in hand}
    out = [_row("seg", "ReasonSeg-val", "handoff run", "specialist (recomputed)", "gIoU", iou["specialist"],
                note="SigLIP 2 re-ranking, boxes and masks recomputed with the hand-off run")]
    out += _handoff("seg", "ReasonSeg-val", "handoff run", "gIoU", "specialist (recomputed)", iou["specialist"],
                    iou["A"], {c: iou[c] for c in ("pred", "conf")},
                    agree={p: agree(p) for p in ("A", "pred", "conf")}, usd=usd)
    return out


def _fresh_depth(models) -> list[dict]:
    q = {r["id"]: r for r in _read(CELLS / "fresh_depth" / "questions.jsonl")}
    files = {f.stem: {r["id"]: r for r in _read(f)} for f in (CELLS / "fresh_depth").glob("*.jsonl")
             if f.stem != "questions" and not f.name.startswith("._")}
    out = []
    for task in ("points", "objects"):
        ids = [i for i in q if q[i]["task"] == task and all(i in v for v in files.values())]
        ok = {k: np.array([float(v[i]["pred"] == q[i]["label"]) for i in ids]) for k, v in files.items()}
        for k in files:
            out.append(_row("depth", "fresh-NYUv2", task, k, "accuracy", ok[k], None if k == "depthpro" else "depthpro",
                            None if k == "depthpro" else ok["depthpro"], usd=_usd(models, k, list(files[k].values()))))
    return out


def _pope(models) -> list[dict]:
    from datasets import load_dataset
    data = load_dataset("lmms-lab/POPE", "Full", split="adversarial").shuffle(seed=42)
    data = data.select_columns(["question_id", "answer", "image_source"])
    picked = data.select(range(1300))
    label = {str(r["question_id"]): int(r["answer"] == "yes") for r in picked}
    image_of = {str(r["question_id"]): r["image_source"] for r in picked}
    calib = [str(r["question_id"]) for r in picked.select(range(300))]
    ev = [str(r["question_id"]) for r in picked.select(range(300, 1300))]
    spec = {r["id"]: r for r in _read(CELLS / "pope" / "specialists.jsonl")}
    thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    cheap = {}
    for kind in ("siglip", "gdino"):
        cal = np.array([spec[i][kind] for i in calib])
        yc = np.array([label[i] for i in calib])
        grid = np.unique(np.concatenate([thresholds, np.quantile(cal, np.linspace(0, 1, 101))]))
        thr = max(grid, key=lambda t: ((cal >= t) == yc).mean())
        cheap[kind] = np.array([float((spec[i][kind] >= thr) == label[i]) for i in ev])
        if kind == "gdino":
            thr_g = thr
    y = np.array([label[i] for i in ev])
    img = np.array([image_of[i] for i in ev])
    ref = max(cheap, key=lambda k: cheap[k].mean())
    # cheap second opinion: z-scored SigLIP (log) and detector scores averaged, threshold tuned on calibration
    feat = {"siglip": lambda i: np.log(max(spec[i]["siglip"], 1e-30)), "gdino": lambda i: spec[i]["gdino"]}
    mu = {k: np.mean([f(i) for i in calib]) for k, f in feat.items()}
    sd = {k: np.std([f(i) for i in calib]) + 1e-12 for k, f in feat.items()}
    zs = lambda ids: np.mean([[(feat[k](i) - mu[k]) / sd[k] for k in feat] for i in ids], axis=1)  # noqa: E731
    zc, ze = zs(calib), zs(ev)
    thr_f = max(np.quantile(zc, np.linspace(0, 1, 201)), key=lambda t: ((zc >= t) == yc).mean())
    fused = ((ze >= thr_f) == y).astype(float)
    out = [_row("pope", "POPE-adv", "eval", k, "accuracy", v, None if k == ref else ref,
                None if k == ref else cheap[ref], groups=img, note=f"{len(set(img))} images")
           for k, v in cheap.items()]
    out.append(_row("pope", "POPE-adv", "eval", "cheap fusion[siglip + gdino]", "accuracy", fused, ref, cheap[ref],
                    groups=img, note="z-scored scores averaged; threshold on calibration"))
    # uncertainty deferral: questions whose SigLIP score is closest (log scale) to its tuned threshold go to the VLM
    s_ev = np.array([max(spec[i]["siglip"], 1e-30) for i in ev])
    cal_s = np.array([spec[i]["siglip"] for i in calib])
    thr_s = max(np.unique(np.concatenate([thresholds, np.quantile(cal_s, np.linspace(0, 1, 101))])),
                key=lambda t: ((cal_s >= t) == yc).mean())
    conf_pope = np.abs(np.log(s_ev) - np.log(max(thr_s, 1e-30)))
    for k, v in (("trivial: always yes", y.astype(float)), ("trivial: always no", 1.0 - y)):
        out.append(_row("pope", "POPE-adv", "eval", k, "accuracy", v, ref, cheap[ref], groups=img,
                        note="trivial baseline"))
    vlm = {f.stem: {r["id"]: r for r in _read(f)} for f in (CELLS / "pope").glob("*.jsonl")
           if f.stem != "specialists" and not f.name.startswith("._")}
    for k, rows in vlm.items():
        m = np.array([i in rows for i in ev])
        ok = np.array([float(rows[i]["pred"] == label[i]) for i in np.array(ev)[m]])
        pred = np.array([rows[i]["pred"] for i in np.array(ev)[m]])
        yy = y[m]
        note = f"yes-recall {100 * (pred[yy == 1] == 1).mean():.1f}, no-recall {100 * (pred[yy == 0] == 0).mean():.1f}"
        out.append(_row("pope", "POPE-adv", "eval" if m.all() else f"first {m.sum()}", k, "accuracy", ok, ref,
                        cheap[ref][m], groups=img[m], usd=_usd(models, k, list(rows.values())), note=note))
        if m.all() and ref == "siglip":
            out += _routing("pope", "POPE-adv", "eval", conf_pope, cheap[ref], ok, k, ref, img)
            g_ev = np.array([spec[i]["gdino"] for i in ev])
            feats = np.column_stack([conf_pope, np.log(s_ev), g_ev, ze, (s_ev >= thr_s) == (g_ev >= thr_g)])
            out += [dict(r, metric="accuracy")
                    for r in _learned("pope", "POPE-adv", feats, cheap[ref], ok, k, ref, img)]
    # information transfer (pope_handoff.py): the VLM is told SigLIP 2's yes/no answer (pred) or its calibrated
    # probability (conf) before it answers
    hand = {c: {r["id"]: r for r in _read(CELLS / "pope" / "handoff" / f"gemini25_flash_t0_{c}.jsonl")}
            for c in ("pred", "conf")}
    plain = vlm.get("gemini25_flash_t0", {})
    hand = {c: h for c, h in hand.items() if all(i in h for i in ev)}
    if hand and all(i in plain for i in ev):
        v = {c: np.array([float(h[i]["pred"] == label[i]) for i in ev]) for c, h in hand.items()}
        ok_p = np.array([float(plain[i]["pred"] == label[i]) for i in ev])
        s_pred = np.array([spec[i]["siglip"] >= thr_s for i in ev]).astype(int)
        agree = {"A": np.array([plain[i]["pred"] for i in ev]) == s_pred,
                 **{c: np.array([h[i]["pred"] for i in ev]) == s_pred for c, h in hand.items()}}
        usd = {c: _usd(models, "gemini25_flash_t0", list(h.values())) for c, h in hand.items()}
        out += _handoff("pope", "POPE-adv", "eval", "accuracy", ref, cheap[ref], ok_p, v, groups=img, agree=agree,
                        usd=usd)
        if "conf" in v:
            out += _routing("pope", "POPE-adv", "eval", conf_pope, cheap[ref], v["conf"], "gemini25_flash_t0 conf",
                            ref, img)
    # thinking contrasts on common items
    for a, b in (("gemini25_flash_t4k", "gemini25_flash_t0"), ("qwen3vl_8b_thinking", "qwen3vl_8b")):
        common = [i for i in ev if i in vlm.get(a, {}) and i in vlm.get(b, {})]
        if common:
            oa = np.array([float(vlm[a][i]["pred"] == label[i]) for i in common])
            ob = np.array([float(vlm[b][i]["pred"] == label[i]) for i in common])
            out.append(_row("pope", "POPE-adv", f"common {len(common)}", f"{a} (thinking)", "accuracy", oa, b, ob,
                            groups=np.array([image_of[i] for i in common]), note="thinking contrast"))
    return out


def _d3(models, family: str = "d3", bench: str = "D3", q: dict | None = None, cell: Path | None = None) -> list[dict]:
    """D³ (default) or another described-object benchmark with the same caches (GroundingME: _gme)."""
    q = q or d3.load_queries(D3_ROOT, 240, 40, 42)
    cell = cell or d3.CELL
    det = d3._rows(cell / "detections.jsonl")
    ev, calib = q["eval"], q["calib"]

    def cheap_scores(qs, kind, thr):
        key, field = ("sg" if kind == "siglip" else "gd"), ("textnp" if kind == "textnp" else "raw")
        return np.array([d3.score(d3.nms(det[x["qid"]][field], key, thr), x["gt"]) for x in qs])

    def balanced(s, p):
        return (s[p].mean() + s[~p].mean()) / 2

    pc = np.array([bool(x["gt"]) for x in calib])
    tuned = {k: max(d3.THRESHOLDS, key=lambda t, k=k: balanced(cheap_scores(calib, k, t), pc))
             for k in ("gdino", "siglip", "textnp")}
    cheap = {k: cheap_scores(ev, k, t) for k, t in tuned.items()}
    present = np.array([bool(x["gt"]) for x in ev])
    image = np.array([x["qid"].split("_")[0] for x in ev])
    ref = max(cheap, key=lambda k: balanced(cheap[k], present))
    weights_all = np.where(present, 0.5 / present.sum(), 0.5 / (~present).sum()) * len(present)
    out = []

    def _top(x, field, key):
        return max([r[key] for r in det[x["qid"]][field]], default=1e-30)

    # learned-router features: confidence first (filled below), then both cheap models' scores and their agreement
    d3_raw = np.array([[np.log(max(_top(x, "raw", "sg"), 1e-30)), _top(x, "raw", "gd"),
                        sum(r["gd"] >= tuned["gdino"] for r in det[x["qid"]]["raw"]),
                        sum(r["sg"] >= tuned["siglip"] for r in det[x["qid"]]["raw"])] for x in ev])
    agree = ((d3_raw[:, 2] > 0) == (d3_raw[:, 3] > 0)).astype(float)   # the two specialists' presence decisions
    for k, s in cheap.items():
        out.append(_row(family, bench, "eval", k, "balanced", s, None if k == ref else ref,
                        None if k == ref else cheap[ref], image, weights=weights_all, note=f"threshold {tuned[k]}"))
    absent = np.array([d3.score([], x["gt"]) for x in ev])
    out.append(_row(family, bench, "eval", "trivial: always absent", "balanced", absent, ref, cheap[ref], image,
                    weights=weights_all, note="trivial baseline (no boxes for any query)"))
    boxes = {f.stem.removesuffix("_boxes"): {r["id"]: r for r in _read(f) if "error" not in r}
             for f in cell.glob("*_boxes.jsonl") if not f.name.startswith("._")}
    for k, rows in boxes.items():
        m = np.array([x["qid"] in rows for x in ev])
        if m.sum() < 50:
            continue
        s = np.array([d3.score(rows[x["qid"]].get("boxes", []), x["gt"]) for x, mm in zip(ev, m, strict=True) if mm])
        p = present[m]
        w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
        subset = "eval" if m.all() else f"subset {m.sum()}"
        out.append(_row(family, bench, subset, k, "balanced", s, ref, cheap[ref][m], image[m],
                        usd=_usd(models, k, list(rows.values())), weights=w,
                        note=f"present {100 * s[p].mean():.1f}, absent {100 * s[~p].mean():.1f}"))
        if m.all():
            # uncertainty deferral baseline: queries whose best specialist box score is closest to the specialist's
            # tuned presence threshold (log scale: SigLIP scores span many orders of magnitude) go to the VLM
            key = "sg" if ref == "siglip" else "gd"
            field = "textnp" if ref == "textnp" else "raw"
            top = np.array([max([r[key] for r in det[x["qid"]][field]], default=1e-30) for x in ev])
            conf = np.abs(np.log(np.maximum(top, 1e-30)) - np.log(max(tuned[ref], 1e-30)))
            d3_feats = np.column_stack([conf, d3_raw, agree])
            out += _routing(family, bench, "eval", conf, cheap[ref], s, k, ref, image, weights_all)
            out += _routing(family, bench, "eval", conf, cheap[ref], s, k, ref, image, weights_all,
                            budgets=FULL, tag="route-full")
            out += [dict(r, metric="balanced") for r in _learned(family, bench, d3_feats, cheap[ref], s, k, ref, image,
                                                                 weights_all)]
        if m.all() and all(x["qid"] in rows for x in calib):
            # role split: the cheap specialist decides presence (gate threshold tuned on calibration), the VLM
            # localises — as in d3_gate.py
            def split(qs, thr, rows=rows):
                return np.array([d3.score(rows[x["qid"]].get("boxes", [])
                                          if d3.nms(det[x["qid"]]["raw"], "sg", thr) else [], x["gt"]) for x in qs])

            thr = max(d3.THRESHOLDS, key=lambda t: balanced(split(calib, t), pc))
            out.append(_row(family, bench, "eval", f"split[siglip presence + {k} boxes]", "balanced", split(ev, thr), k,
                            s, image, weights=weights_all, note=f"role decomposition vs the same VLM; gate {thr}"))
            out.append(_row(family, bench, "eval", f"split[siglip presence + {k} boxes] vs specialist", "balanced",
                            split(ev, thr), ref, cheap[ref], image, weights=weights_all,
                            note=f"role decomposition vs the best cheap specialist; gate {thr}"))
            # deferral vs decomposition, paired: uncertainty deferral at 40% against the role split
            routed = conf <= np.quantile(conf, 0.4)
            gate = np.array([bool(d3.nms(det[x["qid"]]["raw"], "sg", thr)) for x in ev])
            out.append(_row(family, bench, "eval", f"route[{k}]@40% vs split", "balanced",
                            np.where(routed, s, cheap[ref]), f"split[{k}]", split(ev, thr), image,
                            weights=weights_all, note=f"VLM calls: deferral 40%, split {100 * gate.mean():.0f}% "
                                                      f"(VLM boxes used where the gate says present)"))
    # thinking on the full evaluation set (Flash: every budget was run on every query)
    full = {k: v for k, v in boxes.items() if all(x["qid"] in v for x in ev)}
    for on in ("gemini25_flash_t1k", "gemini25_flash_t4k", "gemini25_flash_t16k"):
        if "gemini25_flash_t0" in full and on in full:
            a, b = (np.array([d3.score(full[k][x["qid"]].get("boxes", []), x["gt"]) for x in ev])
                    for k in (on, "gemini25_flash_t0"))
            out.append(_row(family, bench, "eval", f"thinking[gemini25_flash_t0 -> {on}]", "balanced", a,
                            "gemini25_flash_t0", b, image, weights=weights_all, note="thinking contrast"))
    # thinking across model families: the same queries (those every model answered), off → on
    common = [i for i, x in enumerate(ev) if all(x["qid"] in boxes.get(k, {}) for k in (
        "gemini25_flash_t0", "gemini25_flash_t1k", "qwen3vl_8b", "qwen3vl_8b_thinking", "gemini25_pro_t128",
        "gemini25_pro_t4k", "gemini31_pro_low", "gemini31_pro_high"))]
    if len(common) >= 50:
        p = present[common]
        w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)

        def sc(k):
            return np.array([d3.score(boxes[k][ev[i]["qid"]].get("boxes", []), ev[i]["gt"]) for i in common])

        for off, on in (("gemini25_flash_t0", "gemini25_flash_t1k"), ("qwen3vl_8b", "qwen3vl_8b_thinking"),
                        ("gemini25_pro_t128", "gemini25_pro_t4k"), ("gemini31_pro_low", "gemini31_pro_high")):
            a, b = sc(on), sc(off)
            out.append(_row(family, bench, f"common {len(common)}", f"thinking[{off} -> {on}]", "balanced", a, off, b,
                            image[common], weights=w,
                            note=f"absent {100 * b[~p].mean():.0f} -> {100 * a[~p].mean():.0f}; "
                                 f"present {100 * b[p].mean():.0f} -> {100 * a[p].mean():.0f}"))
    # information transfer (handoff_tasks.py): the specialist's boxes (pred) or boxes + presence probability (conf)
    hand = {c: {r["id"]: r for r in _read(cell / "handoff" / f"gemini25_flash_t0_{family}_{c}.jsonl")
                if "error" not in r} for c in ("pred", "conf")}
    plain = boxes.get("gemini25_flash_t0", {})
    if all(all(x["qid"] in hand[c] and x["qid"] in plain for x in ev) for c in hand):
        key = "sg" if ref == "siglip" else "gd"
        spec_boxes = [d3.nms(det[x["qid"]]["raw"], key, tuned[ref]) for x in ev]

        def agrees(pred, sb):   # same presence decision and, if present, an overlapping box
            if not pred or not sb:
                return not pred and not sb
            return max(d3.iou(a, b) for a in pred for b in sb) >= 0.5

        v = {c: np.array([d3.score(hand[c][x["qid"]].get("boxes", []), x["gt"]) for x in ev]) for c in hand}
        a_scores = np.array([d3.score(plain[x["qid"]].get("boxes", []), x["gt"]) for x in ev])
        agree = {name: np.array([agrees(src[x["qid"]].get("boxes", []), sb) for x, sb in zip(ev, spec_boxes,
                                                                                           strict=True)])
                 for name, src in (("A", plain), *hand.items())}
        presence = {name: np.array([bool(src[x["qid"]].get("boxes", [])) == bool(len(sb)) for x, sb in
                                    zip(ev, spec_boxes, strict=True)]) for name, src in (("A", plain), *hand.items())}
        usd = {c: _usd(models, "gemini25_flash_t0", list(hand[c].values())) for c in hand}
        out += _handoff(family, bench, "eval", "balanced", ref, cheap[ref], a_scores, v, image, weights_all,
                        agree=agree, usd=usd, presence=presence)
    # decoupled verification (d3_decouple.py): a separate yes/no presence answer gates the no-thinking boxes
    for fast, presence_models in (("gemini25_flash_t0", ("gemini25_flash_t0", "gemini25_flash_t1k")),
                                  ("gemini25_pro_t128", ("gemini25_pro_t128", "gemini25_pro_t4k"))):
        pres = {m: {r["id"]: r for r in _read(cell / f"{m}_presence.jsonl") if "error" not in r}
                for m in presence_models}
        rows = boxes.get(fast, {})
        keep = [i for i, x in enumerate(ev) if x["qid"] in rows and all(x["qid"] in pres[m] for m in presence_models)]
        if len(keep) < 50:
            continue
        qs = [ev[i] for i in keep]
        p = present[keep]
        w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
        base = np.array([d3.score(rows[x["qid"]].get("boxes", []), x["gt"]) for x in qs])
        subset = "eval" if len(keep) == len(ev) else f"subset {len(keep)}"
        for m in presence_models:
            s = np.array([d3.score(rows[x["qid"]].get("boxes", []) if pres[m][x["qid"]]["present"] != 0 else [],
                                   x["gt"]) for x in qs])
            out.append(_row(family, bench, subset, f"decoupled[presence {m} + {fast} boxes]", "balanced", s, fast, base,
                            image[keep], usd=_usd(models, m, list(pres[m].values())), weights=w,
                            note=f"present {100 * s[p].mean():.1f}, absent {100 * s[~p].mean():.1f}"))
    return out



def _gme(models) -> list[dict]:
    """GroundingME (1,005 long descriptions; 201 rejection items with no target): 200 calibration + 805 eval items,
    same pipelines, role split and image-clustered CIs as D³ (one query per image)."""
    d3_cell_dir = d3.CELL
    import gme_cell  # sets d3.CELL to the GroundingME folder on import: restore it afterwards
    d3.CELL = d3_cell_dir
    q = gme_cell.load_items(200, 42)
    return _d3(models, "gme", "GroundingME", q, CELLS / "gme")

if __name__ == "__main__":
    main()
