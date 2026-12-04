r"""[D1] Case book (supplementary): for each task, the fusion the paper recommends against the policy it replaces, on
one real input chosen by rule, with the counts of inputs it fixes and breaks.

Per task, "before" and "after" are two pipelines evaluated on the same items (cached per-item outputs; same subsets
and thresholds as the frozen tables). An item is *fixed* when it goes from wrong to right (continuous metrics: from
below to at least 0.5 IoU / score) and *broken* in the opposite case. Where each image contributes one item the exact
McNemar test compares the two counts; where several items share an image (D³, POPE) the test is an image-level
sign-flip permutation test of the paired difference (20,000 draws), which respects the clustering. For continuous
scores (IoU, the D³ per-query score) the table also reports the continuous gain and loss masses of Eq. (4),
E[(after - before)^+] and E[(after - before)^-], in points.
Examples are not hand-picked: the shown item is the first fixed item in a random order (seed 0); the failure cards
show the first broken item in the same order.

Output: paper/figures/fig_casebook.pdf (six cards, in the paper), paper/figures/fig_casebook_bars.pdf (fixed/broken
shares of every task), paper/supplementary/fig_casebook_full.pdf (all cards, supplementary material),
outputs/results/casebook.csv, paper/sections/tab_casebook.tex

Usage:
    python scripts/make_casebook.py
"""

import csv
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, FIG, INK, INK2, MUTED, ORANGE  # noqa: E402
from make_overview import _box, _mask, _show  # noqa: E402

from vfmvlm.artifacts import load_arrays, stage0_path  # noqa: E402
from vfmvlm.config import OUTPUT_DIR  # noqa: E402
from vfmvlm.data import stratified_subset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELLS = OUTPUT_DIR / "cells"
CACHE = OUTPUT_DIR / "figures_cache" / "casebook"
GREEN = "#1b8a5a"
OCR_ZIP = ("https://www.dropbox.com/scl/fi/jraqxgrg0z7carmj7anxs/FineGrainOCR.zip"
           "?rlkey=qq9p7orig0csxo7s1vq1htc5r&dl=1")


def _jsonl(path: Path, key: str = "id") -> dict:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {str(r[key]): r for r in rows}


def _pick(ids, mask, seed=0):
    order = np.random.default_rng(seed).permutation(len(ids))
    for k in order:
        if mask[k]:
            return ids[k]
    return None


def _stats(before, after, groups=None, cont=None, weights=None) -> dict:
    """Fixed / broken counts and a paired test: exact McNemar (one item per image) or an image-level sign-flip
    permutation test (groups given). `cont` = (before scores, after scores) in [0, 1] adds the continuous masses."""
    b, a = np.asarray(before, bool), np.asarray(after, bool)
    fix, brk = int((~b & a).sum()), int((b & ~a).sum())
    if groups is None:
        p, test = (binomtest(fix, fix + brk, 0.5).pvalue if fix + brk else 1.0), "McNemar"
    else:
        diff = a.astype(float) - b
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        per = np.bincount(inv, weights=diff)
        rng = np.random.default_rng(0)
        signs = rng.choice((-1.0, 1.0), (20000, len(per)))
        null = np.abs(signs @ per)
        p, test = float((1 + (null >= abs(per.sum()) - 1e-9).sum()) / 20001), f"perm. ({len(per)} images)"
    out = {"n": len(b), "before": 100 * b.mean(), "after": 100 * a.mean(), "fixed": fix, "broken": brk, "p": p,
           "test": test, "fix_mask": ~b & a, "break_mask": b & ~a, "gain_mass": None, "loss_mass": None}
    if cont is not None:
        # weighted as the task metric is (balanced score: present and absent queries get equal total weight), so that
        # gain_mass - loss_mass equals the reported metric difference (Eq. 4)
        d = np.asarray(cont[1], float) - np.asarray(cont[0], float)
        w = np.ones(len(d)) if weights is None else np.asarray(weights, float)
        out.update({"gain_mass": 100 * float((w * np.clip(d, 0, None)).sum() / w.sum()),
                    "loss_mass": 100 * float((w * np.clip(-d, 0, None)).sum() / w.sum())})
    return out


# ---------------------------------------------------------------- tasks (per-item outcomes from cached outputs)

def recognition(name="cub200"):
    s0 = load_arrays(stage0_path("siglip2_so400m16@384-lp-s42", name, "test"))
    idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
    ids = [str(s0["ids"][i]) for i in idx]
    y, ps = s0["labels"][idx], s0["probs"][idx]
    e = load_arrays(stage0_path("dinov3_vitb16@512_siglip2_so400m16@384-lp-s42", name, "test"))
    d3 = load_arrays(stage0_path("dinov3_vitb16@512-lp-s42", name, "test"))
    pe, pd = ({str(i): n for n, i in enumerate(a["ids"])} for a in (e, d3))
    ens = np.array([e["probs"][pe[i]] for i in ids])
    dino = np.array([d3["probs"][pd[i]] for i in ids])
    classes = [str(c) for c in s0["classes"]]
    st = _stats(ps.argmax(1) == y, ens.argmax(1) == y)
    info = {i: {"y": classes[y[n]], "siglip": (classes[ps[n].argmax()], ps[n].max()),
                "dino": (classes[dino[n].argmax()], dino[n].max()), "ens": classes[ens[n].argmax()],
                "image": ROOT / "dataset" / "cub200" / "CUB_200_2011" / "images" / i} for n, i in enumerate(ids)}
    return ids, st, info


def products():
    s0 = load_arrays(stage0_path("siglip2_so400m16@384-lp-s42", "finegrainocr", "test"))
    o = load_arrays(stage0_path("ocr-tfidf-lp-s42", "finegrainocr", "test"))
    idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
    ids = [str(s0["ids"][i]) for i in idx]
    y, ps = s0["labels"][idx], s0["probs"][idx]
    pos = {str(i): n for n, i in enumerate(o["ids"])}
    po = np.array([o["probs"][pos[i]] for i in ids])
    classes = [str(c) for c in s0["classes"]]
    st = _stats(ps.argmax(1) == y, (ps + po).argmax(1) == y)
    info = {i: {"y": classes[y[n]], "siglip": (classes[ps[n].argmax()], ps[n].max()),
                "fused": classes[(ps[n] + po[n]).argmax()]} for n, i in enumerate(ids)}
    return ids, st, info


def geometry():
    dp = _jsonl(CELLS / "depth" / "depthpro_Distance.jsonl", "idx")
    fl = _jsonl(CELLS / "depth" / "gemini25_flash_t4k_Distance.jsonl", "idx")
    ids = sorted(set(dp) & set(fl), key=int)
    st = _stats([fl[i]["pred"] == fl[i]["label"] for i in ids], [dp[i]["pred"] == dp[i]["label"] for i in ids])
    return ids, st, {i: {"flash": fl[i]["pred"], "depth": dp[i]["pred"], "label": dp[i]["label"]} for i in ids}


def reasonseg():
    by = {}
    for r in map(json.loads, (CELLS / "seg_test" / "results.jsonl").read_text().splitlines()):
        by.setdefault(r["pipeline"], {})[r["id"]] = r["inter"] / max(r["union"], 1)
    ids = sorted(by["siglip"])
    st = _stats([by["siglip"][i] >= 0.5 for i in ids], [by["gemini25_flash_t0-textnp"][i] >= 0.5 for i in ids],
                cont=([by["siglip"][i] for i in ids], [by["gemini25_flash_t0-textnp"][i] for i in ids]))
    ans = _jsonl(CELLS / "seg_test" / "gemini25_flash_t0_answers.jsonl")
    return ids, st, {i: {"before": by["siglip"][i], "after": by["gemini25_flash_t0-textnp"][i],
                         "textnp": ans[i].get("textnp", "")} for i in ids}


def _d3_setup():
    import d3_cell as d
    import freeze_cells as fc
    q = d.load_queries(fc.D3_ROOT, 240, 40, 42)
    ev, calib = q["eval"], q["calib"]
    det = d._rows(d.CELL / "detections.jsonl")
    pc = np.array([bool(x["gt"]) for x in calib])

    def bal(s, p):
        return (s[p].mean() + s[~p].mean()) / 2

    def cheap(qs, t):
        return np.array([d.score(d.nms(det[x["qid"]]["raw"], "sg", t), x["gt"]) for x in qs])

    thr = max(d.THRESHOLDS, key=lambda t: bal(cheap(calib, t), pc))
    boxes = {k: {r["id"]: r for r in fc._read(d.CELL / f"{k}_boxes.jsonl") if "error" not in r}
             for k in ("qwen3vl_8b", "gemini25_flash_t0", "gemini25_flash_t1k")}
    return d, ev, det, thr, cheap(ev, thr), boxes


def _balanced_w(ev):
    p = np.array([bool(x["gt"]) for x in ev])
    return np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum())


def described(d3):
    d, ev, det, thr, spec, boxes = d3
    top = np.array([max([r["sg"] for r in det[x["qid"]]["raw"]], default=1e-30) for x in ev])
    conf = np.abs(np.log(np.maximum(top, 1e-30)) - np.log(thr))
    routed = conf <= np.quantile(conf, 0.4)
    vlm = np.array([d.score(boxes["qwen3vl_8b"][x["qid"]].get("boxes", []), x["gt"]) for x in ev])
    hyb = np.where(routed, vlm, spec)
    ids = [x["qid"] for x in ev]
    st = _stats(spec >= 0.5, hyb >= 0.5, groups=[x["qid"].split("_")[0] for x in ev], cont=(spec, hyb),
                weights=_balanced_w(ev))
    info = {x["qid"]: {"q": x, "spec_boxes": d.nms(det[x["qid"]]["raw"], "sg", thr),
                       "vlm_boxes": boxes["qwen3vl_8b"][x["qid"]].get("boxes", []), "routed": bool(r)}
            for x, r in zip(ev, routed, strict=True)}
    return ids, st, info


def thinking(d3):
    d, ev, _, _, _, boxes = d3
    c0 = np.array([d.score(boxes["gemini25_flash_t0"][x["qid"]].get("boxes", []), x["gt"]) for x in ev])
    c1 = np.array([d.score(boxes["gemini25_flash_t1k"][x["qid"]].get("boxes", []), x["gt"]) for x in ev])
    s0, s1 = c0 >= 0.5, c1 >= 0.5
    ids = [x["qid"] for x in ev]
    info = {x["qid"]: {"q": x, "t0": boxes["gemini25_flash_t0"][x["qid"]].get("boxes", []),
                       "t1": boxes["gemini25_flash_t1k"][x["qid"]].get("boxes", [])} for x in ev}
    return ids, _stats(s0, s1, groups=[x["qid"].split("_")[0] for x in ev], cont=(c0, c1),
                       weights=_balanced_w(ev)), info


def existence():
    from datasets import load_dataset
    data = load_dataset("lmms-lab/POPE", "Full", split="adversarial").shuffle(seed=42)
    picked = data.select_columns(["question_id", "answer", "image_source"]).select(range(1300))
    label = {str(r["question_id"]): int(r["answer"] == "yes") for r in picked}
    image_of = {str(r["question_id"]): r["image_source"] for r in picked}
    calib = [str(r["question_id"]) for r in picked.select(range(300))]
    ev = [str(r["question_id"]) for r in picked.select(range(300, 1300))]
    spec = _jsonl(CELLS / "pope" / "specialists.jsonl")
    cal = np.array([spec[i]["siglip"] for i in calib])
    yc = np.array([label[i] for i in calib])
    grid = np.unique(np.concatenate([np.round(np.arange(0.0, 1.0001, 0.01), 2),
                                     np.quantile(cal, np.linspace(0, 1, 101))]))
    thr = max(grid, key=lambda t: ((cal >= t) == yc).mean())
    fl = _jsonl(CELLS / "pope" / "gemini25_flash_t0.jsonl")
    st = _stats([(spec[i]["siglip"] >= thr) == label[i] for i in ev], [fl[i]["pred"] == label[i] for i in ev],
                groups=[image_of[i] for i in ev])
    return ev, st, {i: {"siglip": int(spec[i]["siglip"] >= thr), "flash": fl[i]["pred"], "label": label[i]}
                    for i in ev}


def handoff():
    z = load_arrays(stage0_path("siglip2_so400m16@384-ce-s42", "cub200", "test"))
    pos = {str(i): n for n, i in enumerate(z["ids"])}
    classes = [str(c) for c in z["classes"]]
    d = CELLS / "handoff" / "siglip2_so400m16@384-ce-s42" / "qwen3vl_8b"
    b, c = _jsonl(d / "cub200_base.jsonl"), _jsonl(d / "cub200_conf.jsonl")
    ids = [i for i in b if i in c]
    y = {i: int(z["labels"][pos[i]]) for i in ids}
    st = _stats([b[i]["pred"] == y[i] for i in ids], [c[i]["pred"] == y[i] for i in ids])
    info = {}
    for i in ids:
        p = z["probs"][pos[i]]
        top = np.argsort(-p)[:3]
        info[i] = {"top": [(classes[t], p[t]) for t in top], "names": classes[b[i]["pred"]] if b[i]["pred"] >= 0
                   else "(no valid answer)", "probs": classes[c[i]["pred"]] if c[i]["pred"] >= 0 else "(none)",
                   "y": classes[y[i]],
                   "image": ROOT / "dataset" / "cub200" / "CUB_200_2011" / "images" / i}
    return ids, st, info


# ---------------------------------------------------------------- images for the chosen items (cached)

def _reasonseg_example(rid):
    path = CACHE / f"rs_{rid}.npz"
    from datasets import load_dataset
    data = load_dataset("Ricky06662/ReasonSeg_test", split="test")
    ids = [str(i) for i in data["ann_id"]]
    row = data[ids.index(rid)]
    image = row["image"].convert("RGB")
    if not path.is_file():
        import seg_cell as sc
        import torch
        ans = _jsonl(CELLS / "seg_test" / "gemini25_flash_t0_answers.jsonl")[rid]
        m = sc.Models("mps" if torch.backends.mps.is_available() else "cpu")
        boxes, _ = m.boxes(image, row["text"])
        before = m.mask(image, boxes[m.siglip_pick(image, row["text"], boxes)])
        tb, _ = m.boxes(image, ans["textnp"])
        after = m.mask(image, tb[0])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, before=before, after=after)
    z = np.load(path)
    return image, row["text"], z["before"], z["after"]


def _ocr_text(item_id):
    path = CACHE / ("ocr_" + item_id.replace("/", "_") + ".json")
    img_path = CACHE / ("ocr_" + item_id.replace("/", "_"))
    if not path.is_file() or not img_path.is_file():
        from remotezip import RemoteZip
        CACHE.mkdir(parents=True, exist_ok=True)
        with RemoteZip(OCR_ZIP) as z:
            names = z.namelist()
            ean, file = item_id.split("/")
            im = next(n for n in names if n.endswith(f"/{ean}/{file}") and "/Images/" in n)
            tx = im.replace("/Images/", "/Text/").rsplit(".", 1)[0] + ".json"
            img_path.write_bytes(z.read(im))
            path.write_bytes(z.read(tx) if tx in names else b"[]")
    ann = json.loads(path.read_text())
    return Image.open(img_path).convert("RGB"), (ann[0].get("description", "") if ann else "")


def _depth_example(idx):
    path = CACHE / f"depth_{idx}.npz"
    from datasets import load_dataset
    row = load_dataset("nyu-visionx/CV-Bench", split="test")[int(idx)]
    image = row["image"].convert("RGB")
    if not path.is_file():
        import depth_cell as dc
        import torch
        depth, _ = dc._depth_map("depthpro", image, "mps" if torch.backends.mps.is_available() else "cpu")
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, depth=depth.astype(np.float16))
    return image, row, np.load(path)["depth"].astype(np.float32)


# ---------------------------------------------------------------- drawing

def _fit(ax, image) -> tuple:
    """Whole image, no crop (boxes near the border stay visible); zero offset for the overlays."""
    ax.imshow(image)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return 0, 0


def _depth_rgb(depth: np.ndarray) -> Image.Image:
    """Inverse depth clipped to its 2nd-98th percentile, magma colour map (near = bright)."""
    inv = 1.0 / np.maximum(depth, 1e-3)
    lo, hi = np.percentile(inv, [2, 98])
    norm = np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)
    return Image.fromarray((255 * matplotlib.colormaps["magma"](norm)[..., :3]).astype(np.uint8))


def _text(ax, lines, size=6.1):
    """lines: (colour, text); wrapped to the axis width."""
    ax.axis("off")
    width = int(ax.get_position().width * ax.figure.get_figwidth() * 72 / (size * 0.64))
    y = 1.0
    for color, text in lines:
        for part in textwrap.wrap(text, width) or [""]:
            ax.text(0, y, part, color=color, fontsize=size, va="top", transform=ax.transAxes,
                    weight="bold" if color == INK else "normal")
            y -= 0.115
        y -= 0.03


def _counts(st, unit):
    return (f"{st['fixed']} fixed, {st['broken']} broken of {st['n']} {unit}; "
            f"{st['before']:.1f}→{st['after']:.1f}, "
            + ("p<1e-4" if st["p"] < 1e-4 else f"p={st['p']:.0e}") + f" ({st['test'].split(' (')[0]})")


def _render(tasks, pick, fail, slots: dict, name: str, out_dir: Path = FIG) -> None:
    """Draw the cards named in `slots` (key -> position, two per row) into paper/figures/<name>.pdf."""
    rows = (max(slots.values()) // 2) + 1
    height = 2.28 + (rows - 1) * 2.44 + 0.6           # inches: top margin, row pitch, bottom text
    fig = plt.figure(figsize=(7.4, height))
    w_card, h_card = 0.485, 2.06 / height

    def card(key, title, policy):
        n = slots[key]
        x, y = 0.01 + (n % 2) * 0.5, 1 - (2.28 + (n // 2) * 2.44) / height
        fig.text(x, y + h_card + 0.05 / height, title, fontsize=7.4, weight="bold", color=INK, va="bottom")
        fig.text(x, y + h_card - 0.12 / height, policy, fontsize=6.0, color=MUTED, va="bottom")
        img = fig.add_axes((x, y + 0.66 / height, w_card * 0.46, h_card - 0.84 / height))
        img2 = fig.add_axes((x + w_card * 0.47, y + 0.66 / height, w_card * 0.46, h_card - 0.84 / height))
        txt = fig.add_axes((x, y - 0.36 / height, w_card * 0.96, 0.96 / height))
        return img, img2, txt

    def single(ax, ax2, image):
        _show(ax, image)
        ax2.axis("off")

    if "rec" in slots:
        # 1 recognition: + second encoder
        i = pick["rec"]
        r = tasks["rec"][2][i]
        a, b, t = card("rec", "Fine-grained recognition · CUB-200", "SigLIP 2 probe → probe on SigLIP 2 + DINOv3 features")
        single(a, b, Image.open(r["image"]).convert("RGB"))
        b.axis("off")
        _text(b, [(ORANGE, f"SigLIP 2: {r['siglip'][0]} ({r['siglip'][1]:.2f})"),
                  (MUTED, f"DINOv3: {r['dino'][0]} ({r['dino'][1]:.2f})"),
                  (GREEN, f"Joint probe: {r['ens']} (correct)")])
        _text(t, [(INK2, "Why: a probe on both encoders' features uses what the first one misses."),
                  (INK, _counts(tasks['rec'][1], "images"))])

    if "ocr" in slots:
        # 2 text-defined products: + OCR
        i = pick["ocr"]
        r = tasks["ocr"][2][i]
        image, text = _ocr_text(i)
        a, b, t = card("ocr", "Text-defined products · FineGrainOCR", "SigLIP 2 probe → + OCR text probe")
        single(a, b, image)
        snippet = " ".join(text.split())[:70]
        _text(b, [(ORANGE, f"SigLIP 2: look-alike SKU ({r['siglip'][1]:.2f})"), (GREEN, "+ OCR: correct SKU"),
                  (MUTED, f"OCR read: “{snippet}…”")])
        _text(t, [(INK2, "Why: look-alike packs differ only in print; the text names the variant."),
                  (INK, _counts(tasks['ocr'][1], "images"))])

    if "geo" in slots:
        # 3 geometry: Depth Pro
        i = pick["geo"]
        r = tasks["geo"][2][i]
        image, row, depth = _depth_example(i)
        a, b, t = card("geo", "Geometry · CV-Bench 3D distance", "Gemini 2.5 Flash, 4k thinking → Depth Pro + rule")
        _fit(a, image)
        _fit(b, _depth_rgb(depth))
        ch = row["choices"]
        ref = re.search(r"closer to the (.+?) \(", row["question"])
        question = f"Closer to the {ref.group(1)}: the {ch[0]} or the {ch[1]}?" if ref else row["question"][:90]
        _text(t, [(INK2, question + "  (right: Depth Pro, near = bright)"),
                  (ORANGE, f"Flash 4k: {ch[r['flash']]}   "), (GREEN, f"Depth Pro: {ch[r['depth']]} (correct)"),
                  (INK, _counts(tasks['geo'][1], "questions"))])

    if "seg" in slots:
        # 4 reasoning segmentation: text-only rewrite
        i = pick["seg"]
        r = tasks["seg"][2][i]
        image, query, mb, ma = _reasonseg_example(i)
        a, b, t = card("seg", "Reasoning segmentation · ReasonSeg test",
                       "SigLIP re-ranked detector → text-only rewrite + detector + SAM")
        off = _fit(a, image)
        _mask(a, mb, off, ORANGE)
        off = _fit(b, image)
        _mask(b, ma, off, BLUE)
        _text(t, [(INK2, "“" + " ".join(query.split()[-14:]) + "”"),
                  (MUTED, f"IoU {r['before']:.2f} → {r['after']:.2f} with the rewrite “{r['textnp']}”"),
                  (INK, _counts(tasks['seg'][1], "queries, IoU ≥ 0.5"))])

    if "d3" in slots:
        # 5 described objects: defer the uncertain presence decisions
        i = pick["d3"]
        r = tasks["d3"][2][i]
        image = Image.open(r["q"]["image"]).convert("RGB")
        a, b, t = card("d3", "Described objects · D³",
                       "specialist → defer the 40% least-certain presence decisions to Qwen")
        off = _fit(a, image)
        for bx in r["spec_boxes"]:
            _box(a, bx, off, ORANGE)
        off = _fit(b, image)
        for bx in r["vlm_boxes"]:
            _box(b, bx, off, BLUE)
        for bx in r["q"]["gt"]:
            _box(b, bx, off, GREEN, dashed=True)
        gt = "present" if r["q"]["gt"] else "absent"
        _text(t, [(INK2, f"“{r['q']['text']}” (target {gt})"),
                  (MUTED, "left: specialist" + ("" if r["spec_boxes"] else " (no box)")
                   + "; right: deferred to the VLM (dashed: ground truth)"),
                  (INK, _counts(tasks['d3'][1], "queries, score ≥ 0.5"))])

    if "pope" in slots:
        # 6 existence
        i = pick["pope"]
        r = tasks["pope"][2][i]
        from datasets import load_dataset
        pope = load_dataset("lmms-lab/POPE", "Full", split="adversarial")
        prow = pope[[str(q) for q in pope["question_id"]].index(i)]
        a, b, t = card("pope", "Object existence · POPE adversarial", "SigLIP 2 image–text score → Gemini 2.5 Flash")
        single(a, b, prow["image"].convert("RGB"))
        yn = {1: "yes", 0: "no"}
        _text(b, [(INK2, f"“{prow['question']}”"), (ORANGE, f"SigLIP 2: {yn[r['siglip']]}"),
                  (GREEN, f"Flash: {yn[r['flash']]} (correct)")])
        _text(t, [(INK2, "Why: similarity fires on related content; the VLM checks the object itself."),
                  (INK, _counts(tasks['pope'][1], "questions"))])

    if "hand" in slots:
        # 7 hand-off
        i = pick["hand"]
        r = tasks["hand"][2][i]
        a, b, t = card("hand", "Information transfer · CUB-200, Qwen3-VL-8B",
                       "names only → names + specialist probabilities")
        single(a, b, Image.open(r["image"]).convert("RGB"))
        _text(b, [(MUTED, "top-3: " + "; ".join(f"{n} {p:.2f}" for n, p in r["top"])),
                  (ORANGE, f"names only: {r['names']}"), (GREEN, f"+ probabilities: {r['probs']} (correct)")])
        _text(t, [(INK2, "Why: a weak VLM overturns correct answers; the probabilities tell it when to trust them."),
                  (INK, _counts(tasks['hand'][1], "deferred images"))])

    if "think" in slots:
        # 8 thinking
        i = pick["think"]
        r = tasks["think"][2][i]
        image = Image.open(r["q"]["image"]).convert("RGB")
        a, b, t = card("think", "Reasoning budget · D³", "Gemini 2.5 Flash, no thinking → 1k-token budget")
        off = _fit(a, image)
        for bx in r["t0"]:
            _box(a, bx, off, ORANGE)
        off = _fit(b, image)
        for bx in r["t1"]:
            _box(b, bx, off, BLUE)
        for bx in r["q"]["gt"]:
            _box(b, bx, off, GREEN, dashed=True)
        _text(t, [(INK2, f"“{r['q']['text']}” (target {'present' if r['q']['gt'] else 'absent'})"),
                  (MUTED, "left: no thinking" + ("" if r["t0"] else " (no box)") + "; right: 1k budget"
                   + ("" if r["t1"] else " (no box)") + " (dashed: ground truth)"),
                  (INK, _counts(tasks['think'][1], "queries, score ≥ 0.5"))])

    if "fail_seg" in slots:
        # failure cards
        i = fail["seg"]
        r = tasks["seg"][2][i]
        image, query, mb, ma = _reasonseg_example(i)
        a, b, t = card("fail_seg", "Where it hurts · ReasonSeg",
                       "the rewrite loses an object the re-ranked detector found")
        off = _fit(a, image)
        _mask(a, mb, off, ORANGE)
        off = _fit(b, image)
        _mask(b, ma, off, BLUE)
        _text(t, [(INK2, "“" + " ".join(query.split()[-14:]) + "”"),
                  (MUTED, f"IoU {r['before']:.2f} → {r['after']:.2f}; rewrite “{r['textnp']}”"),
                  (INK, f"{tasks['seg'][1]['broken']} such queries against {tasks['seg'][1]['fixed']} fixed")])

    if "fail_rec" in slots:
        i = fail["rec"]
        r = tasks["rec"][2][i]
        a, b, t = card("fail_rec", "Where it hurts · CUB-200", "the ensemble overturns a correct SigLIP 2 answer")
        single(a, b, Image.open(r["image"]).convert("RGB"))
        _text(b, [(GREEN, f"SigLIP 2: {r['siglip'][0]} ({r['siglip'][1]:.2f}, correct)"),
                  (MUTED, f"DINOv3: {r['dino'][0]} ({r['dino'][1]:.2f})"), (ORANGE, f"Joint probe: {r['ens']}")])
        _text(t, [(INK2, "The joint-feature probe can also follow the second encoder to a wrong class."),
                  (INK, f"{tasks['rec'][1]['broken']} such images against {tasks['rec'][1]['fixed']} fixed")])

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


BAR_LABELS = {"rec": "Recognition (CUB): + second encoder", "ocr": "Products (FineGrainOCR): + OCR probe",
              "geo": "Geometry (CV-Bench distance): Flash → Depth Pro",
              "seg": "Reasoning seg. (ReasonSeg): text-only rewrite", "d3": "Described objects (D³): defer 40% to Qwen",
              "pope": "Existence (POPE): SigLIP 2 → Flash", "hand": "Hand-off (CUB, Qwen): names → + probabilities",
              "think": "Reasoning budget (D³): Flash, 0 → 1k thinking",
              "cars": "Boundary (Cars, 96.6%): + second encoder"}


def _bars(tasks) -> None:
    """Diverging bars: share of items fixed (right) and broken (left), normalised by n; net change marked."""
    keys = list(BAR_LABELS)
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    for n, k in enumerate(keys[::-1]):
        st = tasks[k][1]
        f, b = 100 * st["fixed"] / st["n"], 100 * st["broken"] / st["n"]
        ax.barh(n, f, color=BLUE, height=0.62)
        ax.barh(n, -b, color=ORANGE, height=0.62)
        ax.plot([f - b], [n], marker="D", ms=4.2, color=INK, zorder=4)
        ax.text(f + 0.8, n, f"+{f:.1f}", va="center", fontsize=6.4, color=INK2)
        ax.text(-b - 0.8, n, f"−{b:.1f}", va="center", ha="right", fontsize=6.4, color=INK2)
        ax.text(-52, n, BAR_LABELS[k], va="center", ha="left", fontsize=6.8, color=INK)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks([])
    ax.set_xlim(-52, 46)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40])
    ax.set_xticklabels(["20", "10", "0", "10", "20", "30", "40"])
    ax.set_xlabel("share of items (%): broken (left) · fixed (right); ◆ net change", fontsize=7)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_casebook_bars.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d3 = _d3_setup()
    tasks = {"rec": recognition(), "ocr": products(), "geo": geometry(), "seg": reasonseg(), "d3": described(d3),
             "pope": existence(), "hand": handoff(), "think": thinking(d3)}
    pick = {k: _pick(ids, st["fix_mask"]) for k, (ids, st, _) in tasks.items()}
    fail = {k: _pick(tasks[k][0], tasks[k][1]["break_mask"]) for k in ("rec", "seg", "d3")}

    # paper: six cards, one per kind of recommendation; supplementary: every card, including failures
    _render(tasks, pick, fail, {k: n for n, k in enumerate(("rec", "geo", "seg", "d3", "hand", "think"))},
            "fig_casebook")
    _render(tasks, pick, fail, {k: n for n, k in enumerate(("rec", "ocr", "geo", "seg", "d3", "pope", "hand", "think",
                                                          "fail_seg", "fail_rec"))}, "fig_casebook_full",
            ROOT / "paper" / "supplementary")

    # table
    names = {"rec": ("Fine-grained recognition (CUB-200)", "SigLIP~2 $\\rightarrow$ + DINOv3 features (joint probe)", "accuracy"),
             "ocr": ("Text-defined products (FineGrainOCR)", "SigLIP~2 $\\rightarrow$ + OCR text probe", "accuracy"),
             "geo": ("Geometry (CV-Bench distance)", "Flash, 4k thinking $\\rightarrow$ Depth Pro", "accuracy"),
             "seg": ("Reasoning segmentation (ReasonSeg test)", "re-ranked detector $\\rightarrow$ text-only rewrite",
                     "IoU $\\ge 0.5$"),
             "d3": ("Described objects (D$^3$)", "specialist $\\rightarrow$ defer 40\\% to Qwen", "score $\\ge 0.5$"),
             "pope": ("Object existence (POPE)", "SigLIP~2 $\\rightarrow$ Gemini~2.5 Flash", "accuracy"),
             "hand": ("Hand-off (CUB-200, Qwen3-VL-8B)", "names $\\rightarrow$ + probabilities", "accuracy"),
             "think": ("Reasoning budget (D$^3$)", "Flash, no thinking $\\rightarrow$ 1k budget", "score $\\ge 0.5$"),
             "cars": ("Boundary: recognition (Cars, SigLIP~2 at 96.6\\%)", "SigLIP~2 $\\rightarrow$ + DINOv3 features (joint probe)",
                      "accuracy")}
    tasks["cars"] = recognition("stanford_cars")
    pick["cars"] = ""
    _bars(tasks)
    rows, tex = [], []
    for k, (task, policy, unit) in names.items():
        st = tasks[k][1]
        rows.append({"task": task, "policy": policy, "unit": unit, "n": st["n"], "before": round(st["before"], 1),
                     "after": round(st["after"], 1), "fixed": st["fixed"], "broken": st["broken"],
                     "p": st["p"], "test": st["test"], "gain_mass": st["gain_mass"], "loss_mass": st["loss_mass"],
                     "example": pick[k]})
        p = f"{st['p']:.2f}" if st["p"] >= 0.01 else f"{st['p']:.1g}" if st["p"] >= 1e-4 else f"$<10^{{{int(np.ceil(np.log10(max(st['p'], 1e-300))))}}}$"
        p += "$^\\dagger$" if st["test"] != "McNemar" else ""
        mass = (f"$+{st['gain_mass']:.1f}$ / $-{st['loss_mass']:.1f}$" if st["gain_mass"] is not None else "---")
        # change in the primary metric, unrounded: continuous masses where they exist, else exact counts
        delta = (st["gain_mass"] - st["loss_mass"] if st["gain_mass"] is not None
                 else 100 * (st["fixed"] - st["broken"]) / st["n"])
        metric = "gIoU" if k == "seg" else "balanced" if k in ("d3", "think") else "acc."
        tex.append(f"{task} & {policy} & {unit} & {st['n']} & {st['before']:.1f} & {st['after']:.1f} & "
                   f"{st['fixed']} & {st['broken']} & {p} & {mass} & ${delta:+.1f}$ {metric} \\\\")
    with open(OUTPUT_DIR / "results" / "casebook.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = ["\\begin{table*}[tbp]", "\\centering", "\\small",
            "\\caption{Selected policy comparisons: inputs fixed and broken by each policy against the policy it replaces "
            "(same items;",
            "cached per-item outputs, same subsets and thresholds as the main tables). Before/after: accuracy or share",
            "of items at IoU / score $\\ge 0.5$ (\\%). $p$: exact McNemar test, or ($^\\dagger$) an image-level sign-flip",
            "permutation test where several items share an image (D$^3$: 240 images; POPE: 458). Gain / loss mass: the",
            "continuous version of fixed / broken (Eq.~\\eqref{eq:fixbreak}) on the raw IoU or per-query score, in points,",
            "weighted as the task metric (D$^3$: balanced weights), so that gain $-$ loss equals the metric difference",
            "(D$^3$ rows: the balanced-score gains of Table~\\ref{tab:d3}; ReasonSeg: the gIoU gain). "
            "$\\Delta$ metric: the change in",
            "the primary task metric, from unrounded results. On ReasonSeg and D$^3$ it differs from the change "
            "in the thresholded",
            "share (after $-$ before).}",
            "\\label{tab:casebook}", "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{@{}lllrrrrrlll@{}}",
            "\\toprule",
            "Task & Before $\\rightarrow$ after & Count criterion & $n$ & Before & After & Fixed & Broken & $p$ & "
            "Gain / loss mass & "
            "$\\Delta$ metric \\\\",
            "\\midrule"]
    tail = ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    (ROOT / "paper" / "sections" / "tab_casebook.tex").write_text("\n".join(head + tex + tail) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
