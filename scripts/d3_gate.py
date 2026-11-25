import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import d3_cell as d  # noqa: E402

from vfmvlm.metrics import paired_bootstrap  # noqa: E402

IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 80
q = d.load_queries(Path.home() / "cvpr2026/d3", IMAGES, 40, 42)
det = d._rows(d.CELL / "detections.jsonl")
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gemini25_flash_t0"
gem = d._rows(d.CELL / f"{MODEL}_boxes.jsonl")


def cascade(qs, key, thr):
    """Specialist decides presence (any box above thr); if present, the VLM's boxes are used."""
    return np.array([d.score(gem[x["qid"]].get("boxes", []) if d.nms(det[x["qid"]]["raw"], key, thr) else [], x["gt"])
                     for x in qs])


def present(qs):
    return np.array([bool(x["gt"]) for x in qs])


def balanced(s, p):
    return (s[p].mean() + s[~p].mean()) / 2


p = present(q["eval"])
w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
siglip = np.array([d.score(d.nms(det[x["qid"]]["raw"], "sg", 0.3), x["gt"]) for x in q["eval"]])
vlm = np.array([d.score(gem[x["qid"]].get("boxes", []), x["gt"]) for x in q["eval"]])
for key in ("gd", "sg"):
    thr = max(d.THRESHOLDS, key=lambda t, k=key: balanced(cascade(q["calib"], k, t), present(q["calib"])))
    s = cascade(q["eval"], key, thr)
    print(f"cascade gate={key} thr={thr}: balanced {100 * balanced(s, p):.1f}  present {100 * s[p].mean():.1f}  "
          f"absent {100 * s[~p].mean():.1f}")
    for name, ref in (("SigLIP alone", siglip), ("VLM alone", vlm)):
        g = paired_bootstrap(lambda y, a: float(np.mean(a)), np.zeros(len(p)), s * w, ref * w)
        print(f"   vs {name} (balanced): {100 * g['delta']:+.1f} [{100 * g['ci_low']:+.1f}, {100 * g['ci_high']:+.1f}]")
