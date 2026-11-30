r"""Why do VLMs not improve over trained encoders? Four analyses on cached answers (no new model calls).

1. Error overlap: the VLM answering over ALL classes (direct mode, so no encoder steers it) against
   each encoder's probe: P(VLM right | encoder wrong) and the phi correlation of their correctness.
   If the VLM's knowledge is redundant with language-supervised encoders, overlap is higher there.
2. Shared difficulty: accuracy of each VLM resolver among the stage-0 top-k, by stage-0 confidence
   decile. If the images the encoder is unsure about are also hard for the VLM, deferral has little to gain.
3. Shared class knowledge: Spearman correlation between per-class accuracies of the direct VLM and of
   each encoder.
4. What extra thinking changes: answer flips between two Gemini thinking budgets on the same images,
   and thinking tokens spent on answers that end right vs wrong.

Usage:
    python scripts/why_analysis.py
"""

import argparse

import numpy as np
from scipy.stats import spearmanr

from vfmvlm.artifacts import load_arrays, read_jsonl, reports_dir, stage0_path, vlm_path, write_json

ENCODERS = {"DINOv2": "dinov2_vitb14@518-lp-s42", "DINOv3": "dinov3_vitb16@512-lp-s42",
            "SigLIP2": "siglip2_so400m16@384-lp-s42"}
DATASETS = ("fgvc_aircraft", "cub200", "stanford_cars", "oxford_pets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vlm", default="qwen3vl_8b")
    parser.add_argument("--stage0", default=ENCODERS["SigLIP2"])
    parser.add_argument("--resolvers", nargs="+",
                        default=["qwen3vl_8b", "gemini25_flash_t0", "gemini25_flash_t16k", "gemini31_pro_high"])
    args = parser.parse_args()
    report = {}
    for name in DATASETS:
        direct = read_jsonl(vlm_path(args.vlm, name, "test", "direct"))
        if not direct:
            continue
        ids = [r["id"] for r in direct]
        labels = np.array([r["label"] for r in direct])
        vlm_ok = np.array([r["pred"] == r["label"] for r in direct])
        entry = {"n": len(ids), "direct_vlm_accuracy": float(vlm_ok.mean()), "overlap": {}, "class_corr": {}}
        print(f"\n== {name}  (n={len(ids)}, direct {args.vlm} acc {100 * vlm_ok.mean():.1f})")

        # 1 + 3: error overlap and per-class correlation with each encoder
        for enc, stage0 in ENCODERS.items():
            path = stage0_path(stage0, name, "test")
            if not path.is_file():
                continue
            s0 = load_arrays(path)
            pos = {str(i): n for n, i in enumerate(s0["ids"])}
            enc_ok = s0["probs"][[pos[i] for i in ids]].argmax(1) == labels
            phi = float(np.corrcoef(enc_ok, vlm_ok)[0, 1]) if enc_ok.std() and vlm_ok.std() else None
            rescue = float(vlm_ok[~enc_ok].mean()) if (~enc_ok).any() else None
            classes = np.unique(labels)
            acc_vlm = [vlm_ok[labels == c].mean() for c in classes]
            acc_enc = [enc_ok[labels == c].mean() for c in classes]
            rho = float(spearmanr(acc_vlm, acc_enc).correlation) if len(classes) > 2 else None
            entry["overlap"][enc] = {"encoder_accuracy": float(enc_ok.mean()), "p_vlm_right_given_enc_wrong": rescue,
                                     "phi": phi}
            entry["class_corr"][enc] = rho
            print(f"  {enc:<8} enc acc {100 * enc_ok.mean():5.1f}  P(VLM right | enc wrong) "
                  f"{_pct(rescue)}  phi {_num(phi)}  per-class Spearman {_num(rho)}")

        # 2: VLM accuracy among the top-k by stage-0 confidence decile
        s0 = load_arrays(stage0_path(args.stage0, name, "test"))
        pos = {str(i): n for n, i in enumerate(s0["ids"])}
        conf = s0["probs"][[pos[i] for i in ids]].max(1)
        enc_ok = s0["probs"][[pos[i] for i in ids]].argmax(1) == labels
        decile = np.minimum((np.argsort(np.argsort(conf)) * 10) // len(conf), 9)   # 0 = least confident
        entry["by_decile"] = {"encoder": [float(enc_ok[decile == d].mean()) for d in range(10)]}
        print(f"  accuracy by {args.stage0.split('@')[0]} confidence decile (least -> most confident):")
        print(f"    {'encoder':<22} " + " ".join(f"{100 * a:4.0f}" for a in entry["by_decile"]["encoder"]))
        for resolver in args.resolvers:
            rows = {r["id"]: r for r in read_jsonl(vlm_path(resolver, name, "test", f"top3-{args.stage0}"))}
            accs = [np.mean([rows[i]["pred"] == rows[i]["label"] for i, d in zip(ids, decile, strict=True)
                             if d == k and i in rows]) if any(i in rows for i, d in zip(ids, decile, strict=True)
                                                              if d == k) else np.nan for k in range(10)]
            entry["by_decile"][resolver] = [None if np.isnan(a) else float(a) for a in accs]
            print(f"    {resolver:<22} " + " ".join("   -" if np.isnan(a) else f"{100 * a:4.0f}" for a in accs))

        # 4: what extra thinking changes (Gemini t0 vs t16k)
        lo = {r["id"]: r for r in read_jsonl(vlm_path("gemini25_flash_t0", name, "test", f"top3-{args.stage0}"))}
        hi = {r["id"]: r for r in read_jsonl(vlm_path("gemini25_flash_t16k", name, "test", f"top3-{args.stage0}"))}
        common = [i for i in lo if i in hi]
        if common:
            lo_ok = np.array([lo[i]["pred"] == lo[i]["label"] for i in common])
            hi_ok = np.array([hi[i]["pred"] == hi[i]["label"] for i in common])
            think = np.array([hi[i].get("reasoning_tokens", 0) for i in common])
            entry["thinking"] = {"n": len(common), "wrong_to_right": int(np.sum(~lo_ok & hi_ok)),
                                 "right_to_wrong": int(np.sum(lo_ok & ~hi_ok)),
                                 "think_tokens_when_right": float(think[hi_ok].mean()) if hi_ok.any() else None,
                                 "think_tokens_when_wrong": float(think[~hi_ok].mean()) if (~hi_ok).any() else None}
            t = entry["thinking"]
            print(f"  Gemini t0 -> t16k on {t['n']} deferred images: wrong->right {t['wrong_to_right']}, "
                  f"right->wrong {t['right_to_wrong']}; thinking tokens when right "
                  f"{_num(t['think_tokens_when_right'], 0)} vs wrong {_num(t['think_tokens_when_wrong'], 0)}")
        report[name] = entry
    path = reports_dir() / "why_analysis.json"
    write_json(path, report)
    print(f"\nSaved {path}")


def _pct(v):
    return "   -" if v is None else f"{100 * v:5.1f}"


def _num(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


if __name__ == "__main__":
    main()
