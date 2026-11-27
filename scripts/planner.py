r"""[D1] Step 3: a simple LLM planner over the same experts (cached outputs; only the planner's choices cost calls).

A multimodal LLM sees the input (image + request; for recognition also the specialist's top-3 with probabilities)
and a description of the pipelines that are available for that task, with their costs, and picks ONE pipeline per
input. Every pipeline's per-item result is already cached, so the planner is scored without running anything else.

Tasks and pipelines (the same as in the frozen tables):
  recognition   FGVC Aircraft, CUB-200 (1,000-image test subsets): SigLIP 2 specialist / DINOv3+SigLIP 2 ensemble /
                Qwen3-VL-8B choosing among the specialist's top 3
  reasonseg     ReasonSeg val (200): Grounding DINO / + SigLIP 2 re-ranking / VLM rewrite -> Grounding DINO /
                VLM box (VLM = Gemini 2.5 Flash), all followed by SAM 2.1
  d3            D³ (955 eval queries on 240 images): Grounding DINO + SigLIP 2 / Gemini 2.5 Flash boxes /
                Flash with 1k thinking / role split (SigLIP 2 presence + Flash boxes)
Reported per task: the planner's metric and VLM-call rate, every fixed pipeline, the oracle (best pipeline per item)
and the planner minus the best fixed pipeline (paired bootstrap; clustered by image for D³).

Usage:
    python scripts/planner.py --planner gemini25_flash_t0
"""

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import d3_cell as d3  # noqa: E402
import freeze_cells as fc  # noqa: E402

from vfmvlm.artifacts import load_arrays, read_jsonl, stage0_path  # noqa: E402
from vfmvlm.config import OUTPUT_DIR, load_config  # noqa: E402
from vfmvlm.data import load_dataset, stratified_subset  # noqa: E402
from vfmvlm.models import load_vlm  # noqa: E402

CELL = OUTPUT_DIR / "cells" / "planner"
PROMPT = ("You control a vision system. A request arrives with the image shown. You can run exactly ONE of these "
          "pipelines to answer it:\n{options}\n\nRequest: {request}\n\nPick the pipeline most likely to give a correct "
          "answer for THIS input. If you expect two to be equally good, pick the cheaper one. "
          "Answer with the letter only.")


def recognition(name: str) -> dict:
    stage0, ens = "siglip2_so400m16@384-lp-s42", "dinov3_vitb16@512_siglip2_so400m16@384-lp-s42"
    s0 = load_arrays(stage0_path(stage0, name, "test"))
    idx = stratified_subset(s0["labels"].tolist(), 1000, 42)
    ids = [str(s0["ids"][i]) for i in idx]
    y, probs = s0["labels"][idx], s0["probs"][idx]
    e = load_arrays(stage0_path(ens, name, "test"))
    epos = {str(i): n for n, i in enumerate(e["ids"])}
    vlm = {r["id"]: r for r in read_jsonl(OUTPUT_DIR / "vlm" / "qwen3vl_8b" / name / f"test_top3-{stage0}.jsonl")}
    test = load_dataset(name, "test")
    pos = {str(i): n for n, i in enumerate(test.ids)}
    task = load_config("datasets")["datasets"][name]["task"]
    items = []
    for n, i in enumerate(ids):
        top = np.argsort(-probs[n])[:3]
        cands = ", ".join(f"{test.classes[c]} ({probs[n][c]:.2f})" for c in top)
        items.append({"id": i, "group": i, "image": lambda i=i: test[pos[i]]["image"],
                      "request": f"Which {task} is this? A specialist classifier's top 3 guesses, with its "
                                 f"probabilities: {cands}.",
                      "scores": {"specialist": float(probs[n].argmax() == y[n]),
                                 "ensemble": float(e["probs"][epos[i]].argmax() == y[n]),
                                 "vlm": float(vlm[i]["pred"] == y[n])}})
    options = {"specialist": ("accept the specialist classifier's top guess (a linear probe on SigLIP 2 features)",
                              "free"),
               "ensemble": ("average the specialist with a second frozen encoder (DINOv3) and take the top class",
                            "free"),
               "vlm": ("ask a vision-language model (Qwen3-VL-8B) to choose among the specialist's top 3", "about "
                       "1 GPU-second")}
    return {"items": items, "options": options, "vlm_pipes": {"vlm"}, "metric": "accuracy"}


def reasonseg() -> dict:
    from datasets import load_dataset as hf_load
    by = {}
    for r in fc._read(fc.CELLS / "seg" / "results.jsonl"):
        by.setdefault(r["pipeline"], {})[r["id"]] = r
    pipes = {"gdino": "gdino", "siglip": "siglip", "rewrite": "gemini25_flash_t0-np", "box": "gemini25_flash_t0-box"}
    data = {str(r["ann_id"]): r for r in hf_load("Ricky06662/ReasonSeg_val", split="test")}
    ids = sorted(set.intersection(*(set(by[p]) for p in pipes.values())))
    items = [{"id": i, "group": i, "image": lambda i=i: data[i]["image"], "request": data[i]["text"],
              "scores": {k: by[p][i]["inter"] / max(by[p][i]["union"], 1) for k, p in pipes.items()}} for i in ids]
    options = {"gdino": ("an open-vocabulary detector (Grounding DINO) reads the request and its top box is segmented "
                         "by SAM 2.1", "free"),
               "siglip": ("the same detector's top-5 boxes re-ranked by image-text similarity (SigLIP 2), then SAM "
                          "2.1", "free"),
               "rewrite": ("a VLM (Gemini 2.5 Flash) rewrites the request into a short noun phrase for the detector, "
                           "then SAM 2.1", "one VLM call"),
               "box": ("a VLM (Gemini 2.5 Flash) outputs the target box itself, then SAM 2.1", "one VLM call")}
    return {"items": items, "options": options, "vlm_pipes": {"rewrite", "box"}, "metric": "gIoU"}


def described() -> dict:
    q = d3.load_queries(fc.D3_ROOT, 240, 40, 42)
    det = d3._rows(d3.CELL / "detections.jsonl")
    ev, calib = q["eval"], q["calib"]
    pc = np.array([bool(x["gt"]) for x in calib])

    def bal(s, p):
        return (s[p].mean() + s[~p].mean()) / 2

    def cheap(qs, thr):
        return np.array([d3.score(d3.nms(det[x["qid"]]["raw"], "sg", thr), x["gt"]) for x in qs])

    thr = max(d3.THRESHOLDS, key=lambda t: bal(cheap(calib, t), pc))
    boxes = {k: {r["id"]: r for r in fc._read(d3.CELL / f"{k}_boxes.jsonl") if "error" not in r}
             for k in ("gemini25_flash_t0", "gemini25_flash_t1k")}

    def vlm(qs, k):
        return np.array([d3.score(boxes[k][x["qid"]].get("boxes", []), x["gt"]) for x in qs])

    def split(qs, t):
        return np.array([d3.score(boxes["gemini25_flash_t0"][x["qid"]].get("boxes", [])
                                  if d3.nms(det[x["qid"]]["raw"], "sg", t) else [], x["gt"]) for x in qs])

    gate = max(d3.THRESHOLDS, key=lambda t: bal(split(calib, t), pc))
    s = {"specialist": cheap(ev, thr), "vlm": vlm(ev, "gemini25_flash_t0"), "vlm_think": vlm(ev, "gemini25_flash_t1k"),
         "split": split(ev, gate)}
    items = [{"id": x["qid"], "group": x["qid"].split("_")[0], "image": lambda x=x: Image.open(x["image"]),
              "present": bool(x["gt"]),
              "request": f"Find every object matching this description, or report that there is none: "
                         f"\"{x['text']}\"", "scores": {k: float(v[n]) for k, v in s.items()}}
             for n, x in enumerate(ev)]
    options = {"specialist": ("an open-vocabulary detector (Grounding DINO) with image-text verification (SigLIP 2) "
                              "decides presence and returns boxes", "free"),
               "vlm": ("a VLM (Gemini 2.5 Flash, no thinking) returns the boxes (or none)", "one VLM call"),
               "vlm_think": ("the same VLM with a 1k-token thinking budget", "one VLM call, about 3x the tokens"),
               "split": ("the detector + SigLIP 2 decide whether the object is present; if so, the VLM returns "
                         "the boxes", "one VLM call when present")}
    return {"items": items, "options": options, "vlm_pipes": {"vlm", "vlm_think", "split"}, "metric": "balanced"}


def _priors(task: dict) -> dict:
    """Out-of-fold competence priors: items are split into two folds by image group; each item is told every
    pipeline's mean score (balanced for D3) on the OTHER fold, so no item sees a prior computed with its own label."""
    import zlib
    items, names = task["items"], list(task["options"])
    fold = {it["id"]: zlib.crc32(str(it["group"]).encode()) % 2 for it in items}
    out = {}
    for f in (0, 1):
        other = [it for it in items if fold[it["id"]] != f]
        if task["metric"] == "balanced":
            p = np.array([it["present"] for it in other])
            score = {k: 50 * (np.mean([it["scores"][k] for it, pp in zip(other, p, strict=True) if pp]) +
                              np.mean([it["scores"][k] for it, pp in zip(other, p, strict=True) if not pp]))
                     for k in names}
        else:
            score = {k: 100 * float(np.mean([it["scores"][k] for it in other])) for k in names}
        out[f] = score
    return {it["id"]: out[fold[it["id"]]] for it in items}


def parse_letter(text: str, letters: str) -> str | None:
    """The pipeline letter an answer finally states; None if it states none (never a letter inside a word).

    In order: the last \\boxed{X}; the last "answer (is) (:) X"; the last bold **X**; the last line that is only a
    letter ("C", "(C)", "C."); the last standalone capital option letter ("pipeline C", "pick C"), skipping the
    article "A" at the start of a sentence ("A detector would ...")."""
    t = (text or "").strip()
    pats = (rf"\\boxed\{{\s*\(?([{letters}])\)?\s*\}}",
            rf"\banswer(?:\s+is)?\s*:?\s*\**\s*\(?([{letters}])\)?(?![\w])",
            rf"\*\*\s*\(?([{letters}])\)?\s*[.:]?\s*\*\*")
    for pat in pats:
        found = re.findall(pat, t, re.IGNORECASE if pat is pats[1] else 0)
        if found:
            return found[-1].upper()
    for line in reversed([x for x in t.splitlines() if x.strip()]):
        m = re.fullmatch(rf"\W*\(?([{letters}])\)?\W*", line)
        if m:
            return m.group(1)
    tokens = [m for m in re.finditer(rf"(?<![\w-])([{letters}])(?![\w-])", t)
              if not (re.search(r"(^|[.!?:]\s+|\n\s*)$", t[:m.start()]) and re.match(r"\s+[a-z]", t[m.end():]))]
    return tokens[-1].group(1) if tokens else None


def unreliable(row: dict) -> bool:
    """A stored answer whose choice the first parser (first A-G character of the upper-cased text) may have read
    from inside a word: anything but a bare letter. The raw text of these rows was cut at 200 characters."""
    return "error" not in row and not re.fullmatch(r"\W*\(?[A-G]\)?\W*", row.get("raw", "").strip())


def ask(planner, task: dict, key: str, workers: int, priors: bool = False, reask: bool = False) -> dict:
    """reask=True: first drop the stored rows that are unreliable() (original file backed up next to it as
    <name>.jsonl.bak-unreliable), so that only those items are asked again."""
    path = CELL / (planner.key + ("-priors" if priors else "")) / f"{key}.jsonl"
    if reask and path.is_file():
        rows = fc._read(path)
        keep = [r for r in rows if not unreliable(r)]
        if len(keep) < len(rows):
            backup = path.with_name(path.name + ".bak-unreliable")
            if not backup.exists():
                backup.write_text(path.read_text())
            path.write_text("".join(json.dumps(r) + "\n" for r in keep))
            print(f"{path}: {len(rows) - len(keep)} unreliable answers removed, to be asked again")
    done = {r["id"]: r for r in fc._read(path)}
    names = list(task["options"])
    letters = "ABCDEFG"[:len(names)]
    measured = _priors(task) if priors else {}
    metric = {"accuracy": "accuracy (%)", "gIoU": "mean mask IoU (gIoU, %)",
              "balanced": "balanced score (%)"}[task["metric"]]

    def options_for(item):
        lines = []
        for c, (k, (d, cost)) in zip(letters, task["options"].items(), strict=True):
            line = f"{c}. {d} Cost: {cost}."
            if priors:
                line += f" Measured {metric} on other inputs of this task: {measured[item['id']][k]:.1f}."
            lines.append(line)
        return "\n".join(lines)

    def one(item):
        image = item["image"]().convert("RGB")
        image.thumbnail((1024, 1024))
        try:
            out = planner.generate([image], PROMPT.format(options=options_for(item), request=item["request"]))
        except Exception as error:   # logged and retried on the next run
            return {"id": item["id"], "error": str(error)[:300]}
        pick = parse_letter(out.text, letters)
        return {"id": item["id"], "raw": out.text, "choice": names[letters.index(pick)] if pick else None,
                "input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                "reasoning_tokens": out.reasoning_tokens}

    todo = [it for it in task["items"] if it["id"] not in done or "error" in done[it["id"]]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, open(path, "a", encoding="utf-8") as f:
        for row in tqdm(pool.map(one, todo), total=len(todo), desc=f"planner {key}"):
            f.write(json.dumps(row) + "\n")
            f.flush()
    return {r["id"]: r for r in fc._read(path) if "error" not in r}


def evaluate(key: str, task: dict, picks: dict, planner_key: str, price) -> list[dict]:
    # every answered item counts; an answer that names no pipeline (e.g. cut at the output cap) scores 0, as an
    # invalid answer does everywhere else in the study
    items = [it for it in task["items"] if it["id"] in picks]
    names = list(task["options"])
    s = {k: np.array([it["scores"][k] for it in items]) for k in names}
    choice = [picks[it["id"]].get("choice") for it in items]
    chosen = np.array([it["scores"][c] if c else 0.0 for it, c in zip(items, choice, strict=True)])
    oracle = np.max(np.stack([s[k] for k in names]), axis=0)
    groups = np.array([it["group"] for it in items])
    if task["metric"] == "balanced":
        p = np.array([it["present"] for it in items])
        w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
    else:
        w = np.ones(len(items))
    best = max(names, key=lambda k: float(np.mean(s[k] * w)))
    rate = float(np.mean([c in task["vlm_pipes"] for c in choice]))
    counts = {k: int(sum(c == k for c in choice)) for k in names}
    if any(c is None for c in choice):
        counts["invalid"] = int(sum(c is None for c in choice))
    rows = [fc._row("planner", key, f"n={len(items)}", k, task["metric"], s[k] * 1.0, weights=w) for k in names]
    rows.append(fc._row("planner", key, f"n={len(items)}", "oracle", task["metric"], oracle, weights=w))
    calls = list(picks.values())
    usd = (float(np.mean([r["input_tokens"] * price[0] + (r["output_tokens"] + r.get("reasoning_tokens", 0))
                          * price[1] for r in calls])) * 1000 / 1e6) if price else None
    rows.append(fc._row("planner", key, f"n={len(items)}", f"planner[{planner_key}]", task["metric"], chosen,
                        best, s[best], groups if key == "d3" else None, usd=usd, weights=w,
                        note=f"VLM pipelines chosen {100 * rate:.1f}%; choices {counts}; planner cost only"))
    return rows


def prior_only(key: str, task: dict) -> list[dict]:
    """Deterministic baseline for the planner with priors: each item gets the pipeline with the highest out-of-fold
    prior (the same priors the planner is told), i.e. the best fixed pipeline chosen on the other half of the items.
    Compared with the best fixed pipeline chosen in-sample (the reference of Table 4)."""
    items, names = task["items"], list(task["options"])
    pri = _priors(task)
    s = {k: np.array([it["scores"][k] for it in items]) for k in names}
    pick = [max(names, key=lambda k, it=it: pri[it["id"]][k]) for it in items]
    chosen = np.array([it["scores"][k] for it, k in zip(items, pick, strict=True)])
    groups = np.array([it["group"] for it in items])
    if task["metric"] == "balanced":
        p = np.array([it["present"] for it in items])
        w = np.where(p, 0.5 / p.sum(), 0.5 / (~p).sum()) * len(p)
    else:
        w = np.ones(len(items))
    best = max(names, key=lambda k: float(np.mean(s[k] * w)))
    counts = {k: pick.count(k) for k in names if pick.count(k)}
    return [fc._row("planner", key, f"n={len(items)}", "prior-only selector (best fixed chosen out of fold)",
                    task["metric"], chosen, best, s[best], groups if key == "d3" else None, weights=w,
                    note=f"choices {counts}")]


OPTION_NAMES = {   # option order of each task (letters A, B, ... in this order), as in recognition() etc.
    "recognition": ["specialist", "ensemble", "vlm"],
    "reasonseg": ["gdino", "siglip", "rewrite", "box"],
    "d3": ["specialist", "vlm", "vlm_think", "split"],
}


def reparse(planner_key: str, priors: bool, tasks: list[str]) -> None:
    """Re-parse the stored answers (no calls): reliable rows must keep their choice; unreliable ones are counted."""
    for key in tasks:
        path = CELL / (planner_key + ("-priors" if priors else "")) / f"{key}.jsonl"
        names = OPTION_NAMES["recognition" if key not in OPTION_NAMES else key]
        letters = "ABCDEFG"[:len(names)]
        rows = [r for r in fc._read(path) if "error" not in r]
        bad = [r for r in rows if unreliable(r)]
        changed = [r for r in rows if not unreliable(r)
                   and (names[letters.index(p)] if (p := parse_letter(r["raw"], letters)) else None) != r["choice"]]
        print(f"{path.relative_to(CELL)}: {len(rows)} answers, {len(bad)} unreliable (to re-ask), "
              f"{len(changed)} reliable answers whose choice changes")


def sensitivity(planner_key: str, tasks: list[str]) -> None:
    """Parser-audit sensitivity (no calls). The items re-asked by --reask-unreliable (identified in the
    <task>.jsonl.bak-unreliable backups) are scored three ways: as re-asked (the reported result), as an invalid
    answer (score 0), and with a deterministic fallback to the task's first, cheapest pipeline (the specialist).
    Output: outputs/results/planner_sensitivity.csv."""
    rows = []
    for priors in (False, True):
        run = planner_key + ("-priors" if priors else "")
        for key in tasks:
            task = reasonseg() if key == "reasonseg" else described() if key == "d3" else recognition(key)
            path = CELL / run / f"{key}.jsonl"
            picks = {r["id"]: r for r in fc._read(path) if "error" not in r}
            backup = path.with_name(path.name + ".bak-unreliable")
            reasked = {r["id"] for r in fc._read(backup) if unreliable(r)} if backup.is_file() else set()
            fallback = list(task["options"])[0]
            for variant, choice in (("re-asked", None), ("invalid", ""), ("fallback to " + fallback, fallback)):
                alt = {i: (dict(r, choice=choice or None) if variant != "re-asked" and i in reasked else r)
                       for i, r in picks.items()}
                r = evaluate(key, task, alt, run, None)[-1]
                r.update(subset=f"{variant}; {len(reasked)} items re-asked")
                rows.append(r)
                print(f"{run:<26} {key:<14} {variant:<24} {100 * r['value']:5.1f}  {100 * r['delta']:+.1f} "
                      f"[{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}] vs {r['ref']}  (n re-asked {len(reasked)})")
    with open(fc.OUT / "planner_sensitivity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "benchmark", "subset", "pipeline", "metric", "n", "value",
                                               "ref", "delta", "ci_lo", "ci_hi", "note"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    # supplementary table: difference to the best fixed pipeline, per task, run and treatment of the re-asked items
    label = {"fgvc_aircraft": "FGVC Aircraft", "cub200": "CUB-200", "reasonseg": "ReasonSeg val", "d3": "D$^3$"}
    runs = (planner_key, planner_key + "-priors")

    def find(key, run, variant):
        return next(x for x in rows if x["benchmark"] == key and x["pipeline"] == f"planner[{run}]"
                    and x["subset"].startswith(variant))

    body = []
    for key in tasks:
        n = " / ".join(find(key, run, "re-asked")["subset"].split("; ")[1].split()[0] for run in runs)
        cells = [find(key, run, v) for run in runs for v in ("re-asked", "invalid", "fallback")]
        body.append(f"{label[key]} ({n}) & " + " & ".join(
            f"${100 * r['delta']:+.1f}$ [${100 * r['ci_lo']:+.1f}$, ${100 * r['ci_hi']:+.1f}$]" for r in cells)
            + " \\\\")
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small",
           r"\caption{Sensitivity of the planner results (main paper, Table~\ref{main-tab:planner}) to the treatment "
           r"of the answers whose choice could not be read unambiguously (in brackets: their number, zero-shot / "
           r"+ priors). Re-asked: asked again with the same prompt (the reported result); invalid: scored 0; "
           r"fallback: "
           r"replaced by the task's first, cheapest pipeline (the specialist; Grounding DINO for ReasonSeg). "
           r"Difference to the best fixed pipeline, points, 95\% paired bootstrap CI. No call is made.}",
           r"\label{tab:s-planner-sensitivity}", r"\begin{adjustbox}{max width=\textwidth}",
           r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{Planner, zero-shot} & \multicolumn{3}{c}{Planner + priors} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Task & re-asked & invalid & fallback & re-asked & invalid & fallback \\", r"\midrule", *body,
           r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    sup = Path(__file__).resolve().parents[1] / "paper" / "supplementary" / "tab_s_planner_sensitivity.tex"
    if sup.parent.is_dir():
        sup.write_text("\n".join(tex) + "\n")
        print(f"-> {sup}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--planner", default="gemini25_flash_t0")
    parser.add_argument("--tasks", nargs="+", default=["fgvc_aircraft", "cub200", "reasonseg", "d3"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--priors", action="store_true",
                        help="tell the planner each pipeline's measured score on the other half of the items")
    parser.add_argument("--prior-only", action="store_true",
                        help="deterministic prior-only selector; no planner calls")
    parser.add_argument("--reask-unreliable", action="store_true",
                        help="ask again only the items whose stored answer is not a bare letter (parser audit), "
                             "replacing those rows; then evaluate as usual")
    parser.add_argument("--reparse", action="store_true",
                        help="no calls: re-parse every stored answer with parse_letter and report differences")
    parser.add_argument("--sensitivity", action="store_true",
                        help="no calls: score the planner with the re-asked items (parser audit) replaced by an "
                             "invalid answer (score 0) or by a deterministic fallback to the first, cheapest pipeline")
    args = parser.parse_args()
    if args.sensitivity:
        sensitivity(args.planner, args.tasks)
        return
    if args.reparse:
        reparse(args.planner, args.priors, args.tasks)
        return
    if args.prior_only:
        rows = []
        for key in args.tasks:
            task = reasonseg() if key == "reasonseg" else described() if key == "d3" else recognition(key)
            rows += prior_only(key, task)
            r = rows[-1]
            print(f"{key:<14} {100 * r['value']:5.1f}  {r['delta'] * 100:+.1f} [{r['ci_lo'] * 100:+.1f}, "
                  f"{r['ci_hi'] * 100:+.1f}] vs {r['ref']}  {r['note']}")
        with open(fc.OUT / "planner_prior_only.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["family", "benchmark", "subset", "pipeline", "metric", "n", "value",
                                                   "ref", "delta", "ci_lo", "ci_hi", "usd_per_1k", "note"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return
    planner = load_vlm(args.planner)
    price = fc.PRICES.get(load_config("models")["vlms"][args.planner]["hf_id"])
    rows = []
    for key in args.tasks:
        task = reasonseg() if key == "reasonseg" else described() if key == "d3" else recognition(key)
        picks = ask(planner, task, key, args.workers, args.priors, reask=args.reask_unreliable)
        out = evaluate(key, task, picks, args.planner + ("+priors" if args.priors else ""), price)
        rows += out
        for r in out:
            extra = (f"  {r['delta'] * 100:+.1f} [{r['ci_lo'] * 100:+.1f}, {r['ci_hi'] * 100:+.1f}] vs {r['ref']}"
                     if "delta" in r else "")
            print(f"{key:<14} {r['pipeline']:<34} {100 * r['value']:5.1f}{extra}  {r['note']}", flush=True)
    fc.OUT.mkdir(parents=True, exist_ok=True)
    with open(fc.OUT / f"planner_{args.planner}{'-priors' if args.priors else ''}.csv", "w", newline="") as f:
        fields = ["family", "benchmark", "subset", "pipeline", "metric", "n", "value", "ref", "delta", "ci_lo",
                  "ci_hi", "usd_per_1k", "note"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
