r"""[D1] Empirical terms of the gain decomposition (Section 3, Eqs. 1-2) for recognition deferral.

For each dataset and each VLM that answered all 1,000 images of the stratified test subset (names-only top-3 prompt),
with the SigLIP 2 linear probe as the specialist:
  d     = P(S = 0)                    difficulty: the specialist's error rate
  kappa = P(V = 1 | S = 0)            conditional competence: VLM accuracy on the specialist's errors
  beta  = P(V = 0 | S = 1)            breakage: VLM error rate on the specialist's correct answers
overall and within the 40% least-confident and 60% most-confident images; and, at deferral budgets b = 10..40%,
the confidence-deferral gain against the oracle at the same budget, min(b, P(S = 0, V = 1)), with image-bootstrap CIs.

Output: outputs/results/decomposition.csv

Usage:
    python scripts/decomp_stats.py
"""

import csv

import numpy as np
from vfmvlm.artifacts import load_arrays, read_jsonl, stage0_path
from vfmvlm.config import OUTPUT_DIR
from vfmvlm.data import stratified_subset

STAGE0 = "siglip2_so400m16@384-lp-s42"
DATASETS = ("fgvc_aircraft", "cub200", "stanford_cars", "oxford_pets")
BUDGETS = (0.1, 0.2, 0.3, 0.4)
OUT = OUTPUT_DIR / "results" / "decomposition.csv"


def _terms(s, v) -> dict:
    e = s == 0
    return {"d": float(e.mean()), "kappa": float(v[e].mean()) if e.any() else np.nan,
            "beta": float(1 - v[~e].mean()) if (~e).any() else np.nan}


def main() -> None:
    rows = []
    rng = np.random.default_rng(0)
    for name in DATASETS:
        s0 = load_arrays(stage0_path(STAGE0, name, "test"))
        idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
        ids = [str(s0["ids"][i]) for i in idx]
        y, probs = s0["labels"][idx], s0["probs"][idx]
        s = (probs.argmax(1) == y).astype(float)
        conf = probs.max(1)
        low = conf <= np.quantile(conf, 0.4)
        for vlm_dir in sorted((OUTPUT_DIR / "vlm").iterdir()):
            f = vlm_dir / name / f"test_top3-{STAGE0}.jsonl"
            if not f.is_file():
                continue
            ans = {r["id"]: r["pred"] for r in read_jsonl(f)}
            full = all(i in ans for i in ids)
            if not full and not all(i in ans for i, m in zip(ids, low, strict=True) if m):
                continue
            # VLMs that answered only the 40% least-confident images: terms on that set, budgets up to 40%
            v = np.array([float(ans.get(i, -9) == yy) for i, yy in zip(ids, y, strict=True)])
            row = {"dataset": name, "vlm": vlm_dir.name, "n": len(y), "answered": "all" if full else "low40"}
            parts = (("all", np.ones(len(y), bool)), ("low40", low), ("high60", ~low)) if full else (("low40", low),)
            for tag, m in parts:
                row.update({f"{k}_{tag}": round(val, 4) for k, val in _terms(s[m], v[m]).items()})
            row["oracle_unconstrained"] = round(float(((s == 0) & (v == 1)).mean()), 4) if full else None
            for b in BUDGETS:
                g = conf <= np.quantile(conf, b)
                diff = g * (v - s)
                boot = [diff[rng.integers(0, len(y), len(y))].mean() for _ in range(2000)]
                row[f"defer_{int(100 * b)}"] = round(float(diff.mean()), 4)
                row[f"defer_{int(100 * b)}_ci"] = f"[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]"
                # oracle at budget b: defer (at most a fraction b of) the images the VLM fixes
                row[f"oracle_{int(100 * b)}"] = round(min(b, float(((s == 0) & (v == 1)).mean())), 4)
                row[f"fixed_{int(100 * b)}"] = round(float((g & (s == 0) & (v == 1)).mean()), 4)
                row[f"broken_{int(100 * b)}"] = round(float((g & (s == 1) & (v == 0)).mean()), 4)
            rows.append(row)
            print(f"{name:<14} {vlm_dir.name:<20} d(low40) {row['d_low40']:.3f}  kappa {row['kappa_low40']:.2f}  "
                  f"beta {row['beta_low40']:.2f}  defer@40 {100 * row['defer_40']:+.1f} {row['defer_40_ci']}  oracle@40 {100 * row['oracle_40']:.1f}"
                  f"")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)
    _table(rows)


NICE = {"fgvc_aircraft": "Aircraft", "cub200": "CUB", "stanford_cars": "Cars", "oxford_pets": "Pets",
        "gemini25_flash_t0": "Gemini 2.5 Flash", "gemini31_pro_high": "Gemini 3.1 Pro (high)", "qwen3vl_8b": "Qwen3-VL-8B",
        "gemma4_12b": "Gemma 4 12B"}


def _table(rows: list[dict]) -> None:
    """paper/sections/tab_decomp.tex: the terms of Eq. (2) on the 40% least-confident images (budget 40%)."""
    lines = [r"\begin{table*}[tbp]", r"\centering\small",
             r"\caption{The gain decomposition of Eq.~\eqref{eq:dk} measured on the 40\% least-confident images of "
             r"each 1{,}000-image test subset (SigLIP~2 linear probe; names-only top-3 prompt). $\hat d$: share of these "
             r"images the specialist gets wrong; $\hat\kappa$: VLM accuracy on them; $\hat\beta$: VLM error rate on the "
             r"deferred images the specialist gets right. Fixed and broken: shares of all 1{,}000 images (Eq.~"
             r"\eqref{eq:gain}) within the deferred 40\%; net: their difference, with a 95\% bootstrap CI. Oracle gain "
             r"over the available coverage: deferring exactly the images the VLM fixes, among the images it answered "
             r"---all 1{,}000 for Gemma, Qwen and, on Aircraft and CUB, Gemini 2.5 Flash (so the oracle can exceed "
             r"Fixed, which counts only the deferred 40\%), the deferred 40\% for Flash on Cars and for Gemini 3.1 Pro "
             r"(where the two coincide). It needs a budget equal to its own size, at most 9.1\% of the images.}",
             r"\label{tab:decomp}", r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{@{}llrrrrrlr@{}}", r"\toprule",
             r"Dataset & VLM & $\hat d$ & $\hat\kappa$ & $\hat\beta$ & Fixed & Broken & Net [95\% CI] & Oracle (coverage) \\",
             r"\midrule"]
    last = None
    for r in rows:
        if r["vlm"] not in NICE:
            continue
        lo, hi = (100 * float(x) for x in r["defer_40_ci"].strip("[]").split(","))
        ds = NICE[r["dataset"]] if r["dataset"] != last else ""
        if last is not None and r["dataset"] != last:
            lines.append(r"\addlinespace")
        last = r["dataset"]
        lines.append(f"{ds} & {NICE[r['vlm']]} & {r['d_low40']:.2f} & {r['kappa_low40']:.2f} & {r['beta_low40']:.2f} & "
                     f"{100 * r['fixed_40']:.1f} & {100 * r['broken_40']:.1f} & "
                     f"${100 * r['defer_40']:+.1f}$ [${lo:+.1f}$, ${hi:+.1f}$] & {100 * r['oracle_40']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}", ""]
    paper = OUTPUT_DIR.parent / "paper" / "sections"
    path = (paper if paper.is_dir() else OUTPUT_DIR / "results") / "tab_decomp.tex"
    path.write_text("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main()
