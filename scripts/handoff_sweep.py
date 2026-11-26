r"""Handshake, side 2: what should the encoder SEND so the VLM decides best on the images it defers?

Fixed first stage (a loss_sweep.py head; default ArcFace on SigLIP 2), fixed deferred set (its 40% least-confident
of the 1,000-image test subset), fixed VLM (Gemini 2.5 Flash, no thinking). One hand-off ingredient at a time:
  base     the top-3 candidate names (alphabetical), "answer with the name"
  k2, k5   top-2 / top-5 candidates
  conf     top-3 in the encoder's rank order with its probabilities
  refs     base + one labelled reference image per candidate (nearest training image of that class)
  hint     base + a short "how to tell these apart" note written once per candidate set by a text-only model
  verify   one yes/no question per candidate ("Is this a <X>?"); pick the yes (ties -> encoder rank)
  rank          conf without the numbers (same rank order and "expert classifier" framing)
  conf_raw      conf with the head's RAW (uncalibrated) probabilities instead of temperature-scaled ones
  conf_hint     conf + the distinguishing-features note
  conf_verify   conf, then a yes/no check of the chosen class; if it fails, the next candidate (rank order)
                that passes, else the conf answer
  conf_crop     conf + a second image: the crop the encoder found most decisive between its top two candidates
                (evidence_build.py: Grad-CAM of logit(top-1) - logit(top-2))
  conf_mark     conf with that region circled in red on the image instead of cropped
  conf_attr     (CUB) conf + the encoder's attribute evidence: the CUB attributes that differ most among the
                candidates, scored by SigLIP 2's text tower ("this image: strong | A: strong, B: weak")
Reported: VLM accuracy on the deferred images, hybrid accuracy of the 1,000-image subset at 40% deferral, and
the paired difference to base. Answers are cached per (variant, image).

Usage:
    python scripts/handoff_sweep.py --datasets fgvc_aircraft cub200
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from tqdm.auto import tqdm

from vfmvlm.artifacts import embeddings_path, load_arrays, stage0_path
from vfmvlm.config import OUTPUT_DIR, load_config
from vfmvlm.data import load_dataset, stratified_subset
from vfmvlm.metrics import accuracy, paired_bootstrap
from vfmvlm.models import load_vlm
from vfmvlm.retrieval import class_aware_neighbors
from vfmvlm.vlm import parse_choice

CELL = OUTPUT_DIR / "cells" / "handoff"
EVIDENCE = OUTPUT_DIR / "cells" / "evidence"
DEFAULT_VLM = "gemini25_flash_t0"
VARIANTS = ("base", "k2", "k5", "rank", "conf", "conf_raw", "refs", "hint", "verify", "conf_hint", "conf_verify",
            "conf_crop", "conf_mark", "conf_attr", "plain_rand", "plain_rank", "expert_rand", "expert_rank")
# 2x2 control of the ranked hand-off (order x framing), identical bullet formatting in all four cells:
#   plain_rand   top-3, random order, no framing      plain_rank   top-3, the encoder's order, no framing
#   expert_rand  "an expert classifier proposed these candidates (in random order)"
#   expert_rank  "an expert classifier ranked these candidates, most likely first"
FRAMING = {"plain_rand": "", "plain_rank": "",
           "expert_rand": "An expert classifier proposed these candidates for the image, listed in random order:\n",
           "expert_rank": "An expert classifier ranked these candidates for the image, most likely first:\n"}
ASK = ("Which {task} is shown in {target}? Choose exactly one of the following options:\n{opts}\n"
       "Answer with the option name only.")
HINT_Q = ("You are helping someone tell apart these kinds of {task}: {names}. In at most 3 short bullet points, "
          "list the visual features that best distinguish them from each other.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage0", default="siglip2_so400m16@384-arcface-s42")
    parser.add_argument("--encoder", default="siglip2_so400m16@384", help="embeddings for reference retrieval")
    parser.add_argument("--vlm", default=DEFAULT_VLM)
    parser.add_argument("--datasets", nargs="+", default=["fgvc_aircraft", "cub200"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--budget", type=float, default=0.4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    tasks = load_config("datasets")["datasets"]
    vlm = load_vlm(args.vlm)
    for name in args.datasets:
        test, train = load_dataset(name, "test"), load_dataset(name, "train")
        s0 = load_arrays(stage0_path(args.stage0, name, "test"))
        idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
        probs, y = s0["probs"][idx], s0["labels"][idx]
        conf = probs.max(1)
        deferred = conf <= np.quantile(conf, args.budget)
        q_emb = load_arrays(embeddings_path(args.encoder, name, "test"))
        t_emb = load_arrays(embeddings_path(args.encoder, name, "train"))
        pos = {str(i): n for n, i in enumerate(test.ids)}
        qpos = {str(i): n for n, i in enumerate(q_emb["ids"])}
        classes, task = test.classes, tasks[name]["task"]
        raw = s0["probs_raw"][idx] if "probs_raw" in s0 else probs
        jobs = [(int(idx[n]), probs[n], raw[n]) for n in np.flatnonzero(deferred)]
        need_hints = any("hint" in v for v in args.variants)
        hints = _hints(vlm, task, classes, [np.argsort(-j[1])[:3] for j in jobs], name) if need_hints else {}
        evidence_path = EVIDENCE / args.stage0 / f"{name}.json"
        evidence = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
        ctx = {"vlm": vlm, "test": test, "train": train, "pos": pos, "qpos": qpos, "ids": s0["ids"],
               "q": q_emb["embeddings"], "t": t_emb["embeddings"], "t_labels": t_emb["labels"],
               "classes": classes, "task": task, "hints": hints, "evidence": evidence}
        answers = {}
        for variant in args.variants:
            if variant == "conf_attr" and not any("attrs" in e for e in evidence.values()):
                continue
            path = _cache(args.stage0, args.vlm, name, variant)   # answers depend on the head's candidates
            done = _rows(path)
            todo = [j for j in jobs if str(s0["ids"][j[0]]) not in done]
            with ThreadPoolExecutor(args.workers) as pool:
                for row in tqdm(pool.map(partial(_run, ctx, variant), todo), total=len(todo),
                                desc=f"{name}/{variant}"):
                    _append(path, row)
            answers[variant] = _rows(path)
        _report(name, s0, idx, y, probs, deferred, answers)


def _run(ctx: dict, variant: str, job) -> dict:
    i, p, raw = job
    if variant == "conf_raw":
        variant, p = "conf", raw   # same candidates (same ranking), only the shown probabilities differ
    image_id = str(ctx["ids"][i])
    item = ctx["test"][ctx["pos"][image_id]]
    query = ctx["q"][ctx["qpos"][image_id]]

    def refs_for(cands):
        return [ctx["train"][j]["image"] for j, _ in class_aware_neighbors(query, ctx["t"], ctx["t_labels"], cands)]

    if variant in ("conf_crop", "conf_mark", "conf_attr"):
        return {"id": image_id, "pred": _ask_evidence(ctx, variant, item["image"], p, ctx["evidence"][image_id])}
    pred = _ask(ctx["vlm"], variant, item["image"], p, ctx["classes"], ctx["task"], ctx["hints"], refs_for)
    return {"id": image_id, "pred": pred}


def _ask_evidence(ctx, variant, image, p, evidence) -> int:
    classes, task = ctx["classes"], ctx["task"]
    cands = [int(c) for c in np.argsort(-p)[:3]]
    names = [classes[c] for c in cands]
    image = image.convert("RGB")
    opts = "\n".join(f"- {classes[c]} (encoder probability {p[c]:.2f})" for c in cands)
    prompt = "An expert classifier ranked these candidates for the image, with its probabilities:\n" + opts + "\n"
    images = [image]
    if variant == "conf_crop":
        images.append(image.crop(evidence["box"]))
        prompt += ("The second image is a zoomed-in crop of the region the classifier found most decisive between "
                   "its top two candidates.\n")
    elif variant == "conf_mark":
        marked = image.copy()
        width = max(3, min(image.size) // 120)
        ImageDraw.Draw(marked).ellipse(evidence["box"], outline=(255, 0, 0), width=width)
        images = [marked]
        prompt += ("The red ellipse marks the region the classifier found most decisive between its top two "
                   "candidates.\n")
    else:
        prompt += ("Attributes the classifier measured in this image, and how typical each is of every candidate:\n"
                   + evidence["attrs"] + "\n")
    prompt += f"Which {task} is shown in {'the first image' if variant == 'conf_crop' else 'this image'}? "
    prompt += "Choose exactly one. Answer with the option name only."
    answer = parse_choice(ctx["vlm"].generate(images, prompt).text, names, spec=ctx["vlm"].spec)
    return classes.index(answer) if answer else -1


def _ask(vlm, variant, image, p, classes, task, hints, refs_for) -> int:
    rank = np.argsort(-p)
    k = {"k2": 2, "k5": 5}.get(variant, 3)
    cands = [int(c) for c in rank[:k]]
    if variant == "verify":
        yes = []
        for c in cands:
            out = vlm.generate([image], f"Is this {task} a {classes[c]}? Answer yes or no.").text.lower()
            yes.append(bool(re.search(r"\byes\b", out)))
        return next((c for c, v in zip(cands, yes, strict=True) if v), cands[0])
    if variant == "conf_verify":
        first = _ask(vlm, "conf", image, p, classes, task, hints, refs_for)
        order = [first] + [c for c in cands if c != first] if first >= 0 else cands
        for c in order:
            out = vlm.generate([image], f"Is this {task} a {classes[c]}? Answer yes or no.").text.lower()
            if re.search(r"\byes\b", out):
                return c
        return first if first >= 0 else cands[0]
    if variant in FRAMING:
        order = [int(c) for c in rank[:3]]
        if variant.endswith("_rand"):   # a fixed random order per candidate set, independent of the ranking
            seed = sum(c * 7919 ** k for k, c in enumerate(sorted(order))) % 2 ** 32
            order = [order[k] for k in np.random.default_rng(seed).permutation(3)]
        names = [classes[c] for c in order]
        opts = "\n".join(f"- {n}" for n in names)
        prompt = (FRAMING[variant] + opts + f"\nWhich {task} is shown in this image? Choose exactly one. "
                  "Answer with the option name only.")
        answer = parse_choice(vlm.generate([image], prompt).text, names, spec=vlm.spec)
        return classes.index(answer) if answer else -1
    if variant in ("conf", "conf_hint", "rank"):
        names = [classes[c] for c in cands]
        if variant == "rank":
            opts = "\n".join(f"{n}. {classes[c]}" for n, c in enumerate(cands, 1))
            head = "An expert classifier ranked these candidates for the image, most likely first:\n"
        else:
            opts = "\n".join(f"- {classes[c]} (encoder probability {p[c]:.2f})" for c in cands)
            head = "An expert classifier ranked these candidates for the image, with its probabilities:\n"
        prompt = (head + opts +
                  f"\nWhich {task} is shown in this image? Choose exactly one. Answer with the option name only.")
        if variant == "conf_hint":
            prompt += "\nHelpful distinguishing features:\n" + hints.get(tuple(sorted(cands)), "")
        images = [image]
    else:
        names = sorted(classes[c] for c in cands)
        opts = "\n".join(f"- {n}" for n in names)
        images, target, prefix = [image], "this image", ""
        if variant == "refs":
            order = [classes.index(n) for n in names]
            images = refs_for(order) + [image]
            prefix = ("The first images are labelled reference examples:\n" +
                      "\n".join(f"Image {i}: {n}" for i, n in enumerate(names, 1)) + "\nThe last image is the query.\n")
            target = "the query image"
        prompt = prefix + ASK.format(task=task, target=target, opts=opts)
        if variant == "hint":
            prompt += "\nHelpful distinguishing features:\n" + hints.get(tuple(sorted(cands)), "")
    answer = parse_choice(vlm.generate(images, prompt).text, names, ranked=variant == "rank", spec=vlm.spec)
    return classes.index(answer) if answer else -1


def _hints(vlm, task, classes, cand_sets, name) -> dict:
    path = CELL / f"{name}_hints.jsonl"
    cached = {tuple(r["cands"]): r["hint"] for r in _read(path)}
    todo = sorted({tuple(sorted(int(c) for c in s)) for s in cand_sets} - set(cached))

    def write(cands):
        text = vlm.generate([], HINT_Q.format(task=task, names=", ".join(classes[c] for c in cands))).text.strip()
        return {"cands": list(cands), "hint": text[:600]}

    with ThreadPoolExecutor(8) as pool:
        for row in tqdm(pool.map(write, todo), total=len(todo), desc=f"{name}/hints"):
            _append(path, row)
            cached[tuple(row["cands"])] = row["hint"]
    return cached


def _report(name, s0, idx, y, probs, deferred, answers) -> None:
    enc = probs.argmax(1)
    ids = [str(s0["ids"][i]) for i in idx]
    print(f"\n== {name}: hand-off variants on {deferred.sum()} deferred images (encoder acc there "
          f"{100 * accuracy(y[deferred], enc[deferred]):.1f}; alone on 1,000: {100 * accuracy(y, enc):.1f})")
    base = None
    for variant, rows in answers.items():
        pred = np.array([rows[i]["pred"] if d and i in rows else e
                         for i, d, e in zip(ids, deferred, enc, strict=True)])
        if base is None:
            base = pred
        d = paired_bootstrap(accuracy, y, pred, base)
        print(f"  {variant:<7} VLM acc on deferred {100 * accuracy(y[deferred], pred[deferred]):5.1f}   hybrid "
              f"{100 * accuracy(y, pred):5.1f}   vs base {100 * d['delta']:+.1f} [{100 * d['ci_low']:+.1f}, "
              f"{100 * d['ci_high']:+.1f}]")


def _cache(stage0: str, vlm: str, name: str, variant: str) -> Path:
    """Gemini 2.5 Flash (the default VLM) keeps the original paths; other VLMs get their own sub-folder."""
    folder = CELL / stage0 if vlm == DEFAULT_VLM else CELL / stage0 / vlm
    return folder / f"{name}_{variant}.jsonl"


def _rows(path: Path) -> dict:
    return {r["id"]: r for r in _read(path)}


def _read(path: Path) -> list:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
