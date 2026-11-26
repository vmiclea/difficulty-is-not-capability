r"""Read-only audit of every VLM answer parser against the cached raw answers (no model or API call, no writes).

For each parser family it re-applies the parser the pipeline used to the cached raw text, checks that the stored
prediction is reproduced, and counts the answers that fall into a suspicious category (verbose answers, several
candidates named, no final answer, both "yes" and "no", negative / >1000 / inverted box coordinates, reasoning text
in the answer, ...). For the categories where the parser can disagree with the answer's final statement, an
independent final-answer reading (a boxed answer, the last line, an "answer is X" phrase) is compared with the
parser's decision; disagreements are listed per file with their effect on accuracy.

Families:
  1 recognition   src/vfmvlm/vlm.py parse_choice (final_answer -> match_label), via scripts/run_vlm.py
  2 yes/no        scripts/pope_cell.py, scripts/pope_handoff.py parse, scripts/d3_decouple.py presence
  3 multi-choice  scripts/depth_cell.py parse_option (CV-Bench, fresh depth, depth hand-off); scripts/planner.py
  4 grounding     scripts/d3_cell.py parse_boxes, scripts/seg_cell.py parse_box, scripts/handoff_tasks.py
                  boxes_clamped (D3, GroundingME, ReasonSeg)
  5 thinking      reasoning traces in the parsed text (Qwen3-VL thinking, Gemini thinking budgets)

Usage:
    python scripts/audit_parsers.py                 # counts from the cached answers only
    python scripts/audit_parsers.py --with-gt       # + box-order and score-impact checks against D3 / GroundingME
                                                    #   ground truth (needs ../d3 and the cached HF GroundingME)
    python scripts/audit_parsers.py --examples 5    # print up to 5 raw examples per suspicious category
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import d3_cell  # noqa: E402
from depth_cell import parse_option  # noqa: E402
from pope_handoff import parse as pope_handoff_parse  # noqa: E402

from vfmvlm.prompts import OPTION_LETTERS, candidate_options  # noqa: E402
from vfmvlm.vlm import _normalise, final_answer, match_label, parse_choice  # noqa: E402

SPECS = __import__("yaml").safe_load((ROOT / "configs" / "models.yaml").read_text())["vlms"]

OUT = ROOT / "outputs"
CELLS = OUT / "cells"
QUAD = re.compile(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]")
NEG = re.compile(r"[\[,]\s*-\d")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def files(pattern: str, base: Path = OUT) -> list[Path]:
    return sorted(p for p in base.glob(pattern) if not p.name.startswith("._"))


def rel(path: Path) -> str:
    return str(path.relative_to(OUT))


class Tally:
    """Counts per category plus a few raw examples of each."""

    def __init__(self, n_examples: int):
        self.counts, self.examples, self.n_examples = collections.Counter(), collections.defaultdict(list), n_examples

    def add(self, category: str, example=None, k: int = 1) -> None:
        self.counts[category] += k
        if example is not None and len(self.examples[category]) < self.n_examples:
            self.examples[category].append(example)

    def show(self, title: str) -> None:
        print(f"\n== {title}")
        for k, v in self.counts.items():
            print(f"  {k:<58} {v:>7}")
        for k, xs in self.examples.items():
            if not xs:
                continue
            print(f"  -- examples: {k}")
            for x in xs:
                print(f"     {x}")


def _short(text: str, n: int = 160) -> str:
    t = text.strip().replace("\n", " / ")
    return repr(t if len(t) <= n else t[: n // 3] + " ... " + t[-2 * n // 3:])


# --- independent final-answer reading (audit only; not used by any pipeline) -------------------------------------

def final_letter(text: str, letters: str) -> str | None:
    """The letter an answer finally states: boxed, "answer is X", a bare letter on the last line."""
    patterns = (rf"boxed\{{\s*\(?([{letters}])\)?\s*\}}",
                rf"answer(?: is)?\s*:?\s*\**\(?(?:option\s+)?([{letters}])\b")
    for pat in patterns:
        found = re.findall(pat, text, re.IGNORECASE)
        if found:
            return found[-1].upper()
    lines = [x for x in text.strip().splitlines() if x.strip()]
    if lines:
        m = re.fullmatch(rf"\W*(?:option\s+)?\(?([{letters}])\)?\W*", lines[-1], re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


def final_name(text: str, names: list[str]) -> str | None:
    """The candidate an answer finally states: the only candidate named on its last line, else its last bold name."""
    lines = [x for x in text.strip().splitlines() if x.strip()]
    if not lines:
        return None
    norm = _normalise(lines[-1])
    hits = [n for n in names if re.search(rf"\b{re.escape(_normalise(n))}\b", norm)]
    if len(hits) == 1:
        return hits[0]
    for bold in reversed(re.findall(r"\*\*([^*]+)\*\*", lines[-1])):
        m = match_label(bold, names)
        if m:
            return m
    return None


# --- family 1: recognition ---------------------------------------------------------------------------------------

_classes: dict[str, list[str]] = {}


def classes(dataset: str) -> list[str]:
    if dataset not in _classes:
        z = np.load(OUT / "stage0" / "siglip2_so400m16@384-lp-s42" / dataset / "test.npz", allow_pickle=True)
        _classes[dataset] = [str(c) for c in z["classes"]]
    return _classes[dataset]


def recognition_options(name: str, cands, names: list[str]) -> dict[str, int]:
    """The option strings run_vlm._ask showed for this file's prompt style, mapped to class indices."""
    if cands is None:
        return {c: i for i, c in enumerate(names)}
    if "+anon" in name:
        order = [names.index(n) for n in candidate_options(cands, names)]
        return {OPTION_LETTERS[i]: c for i, c in enumerate(order)}
    if "+poc" in name:
        return {names[c]: c for c in cands}
    return {n: names.index(n) for n in candidate_options(cands, names)}


def audit_recognition(n_ex: int) -> None:
    t = Tally(n_ex)
    impact = []
    for path in files("**/vlm/**/*.jsonl"):
        cls, name = classes(path.parent.name), path.name
        anon = "+anon" in name
        spec = SPECS.get(path.parent.parent.name, {})
        rows = jsonl(path)
        acc_stored = acc_final = 0
        for r in rows:
            raw = r["raw"]
            opts = recognition_options(name, r["candidates"], cls)
            text = final_answer(raw)   # current parser: run_vlm -> parse_choice (matches the final answer only)
            ans = parse_choice(raw, list(opts), ranked="+poc" in name, spec=spec)
            pred = opts[ans] if ans is not None else -1
            t.add("answers")
            if pred != r["pred"]:
                t.add("stored pred NOT reproduced", (rel(path), _short(raw)))
            if "<think>" in raw or "</think>" in raw:
                t.add("think tag in raw", (rel(path), _short(raw)))
            norm, keys = _normalise(text), [_normalise(k) for k in opts]
            contained = [k for k in keys if k and re.search(rf"\b{re.escape(k)}\b", norm)]
            cat = ("exact" if norm in keys else "no candidate (invalid)" if not contained
                   else "one candidate contained" if len(contained) == 1 else ">1 candidates contained (longest wins)")
            t.add(f"match: {cat}", None if cat == "exact" else (rel(path), _short(raw), ans, cls[r["label"]]))
            if "+poc" in name and re.fullmatch(r"(option\s*)?[1-9]\.?", raw.strip(), re.IGNORECASE):
                k = int(re.search(r"\d", raw).group()) - 1
                ok = k < len(r["candidates"]) and r["candidates"][k] == r["label"]
                t.add("POC answer is a rank number (scored invalid)", (rel(path), raw, "rank-1 correct" if ok else ""))
                t.add("POC rank-number answer whose rank is the true class", None, int(ok))
            if raw.strip().lower().startswith("none of the above") and ans is not None:
                t.add("'None of the above ...' mapped to a named candidate", (rel(path), _short(raw), ans))
            # verbose answers: does the parser's pick equal the answer's final statement?
            final = pred
            if len(raw) >= 80 and cat != "exact":
                t.add("verbose answer (>=80 chars, not an exact option)")
                ref = final_letter(raw, "".join(opts)) if anon else final_name(raw, list(opts))
                if ref is None:
                    t.add("verbose: no final answer stated (truncated / refusal)", (rel(path), _short(raw), ans))
                    final = -1
                elif ref != ans:
                    t.add("verbose: parser pick != final stated answer", (rel(path), _short(raw), ans, ref))
                    final = opts[ref]
            acc_stored += r["pred"] == r["label"]
            acc_final += final == r["label"]
        if acc_final != acc_stored or any(len(r["raw"]) >= 80 for r in rows):
            impact.append((rel(path), len(rows), 100 * acc_stored / len(rows), 100 * acc_final / len(rows)))
    t.show("1. Recognition (match_label / final_answer)")
    print("  -- per-file accuracy: stored vs final-stated answer (verbose no-answer -> invalid)")
    for f, n, a, b in impact:
        if abs(a - b) > 1e-9:
            print(f"     {f:<110} n={n:>4}  {a:5.1f} -> {b:5.1f}  ({b - a:+.1f})")


# --- family 2: yes / no -------------------------------------------------------------------------------------------

def yes_no(answer: str) -> int:
    """pope_cell.py / d3_decouple.py rule (inline in those scripts): yes anywhere wins, else no, else -1."""
    return 1 if re.search(r"\byes\b", answer) else 0 if re.search(r"\bno\b", answer) else -1


def audit_yes_no(n_ex: int) -> None:
    t = Tally(n_ex)
    paths = [p for p in files("cells/pope/**/*.jsonl") if p.name != "specialists.jsonl"]
    paths += files("cells/d3/*_presence.jsonl")
    for path in paths:
        handoff = path.parent.name == "handoff"
        cap = 80 if path.parent.name == "pope" else 120 if "presence" in path.name else None
        for r in jsonl(path):
            if "error" in r:
                t.add("error rows (not scored)")
                continue
            a, pred = r["raw"].lower(), r.get("pred", r.get("present"))
            t.add("answers")
            y, n = bool(re.search(r"\byes\b", a)), bool(re.search(r"\bno\b", a))
            first = (re.match(r"\W*(\w+)", a) or [None, ""])[1]
            if y and n:
                t.add("contains both 'yes' and 'no' (yes wins)", (rel(path), _short(a), pred))
            if not (y or n):
                t.add("contains neither", (rel(path), _short(a), pred))
            if first not in ("yes", "no"):
                t.add("first word is not yes/no", (rel(path), _short(a), pred))
            elif (first == "yes") != (pred == 1):
                t.add("first word disagrees with stored pred", (rel(path), _short(a), pred))
            expected = pope_handoff_parse(a) if handoff else yes_no(a)
            if cap and len(r["raw"]) >= cap - 1:
                t.add(f"raw stored truncated (cap {cap}); parse ran on the full text")
            elif expected != pred:
                t.add("stored pred NOT reproduced from stored raw", (rel(path), _short(a), pred, expected))
            if expected == -1 or pred == -1:
                t.add("unparseable (-1, scored wrong)", (rel(path), _short(a), pred))
    rec = sum(1 for p in files("cells/handoff/**/*verify*.jsonl"))
    t.add("handoff_sweep verify/conf_verify files (only pred cached, raw not stored)", None, rec)
    t.show("2. Yes / no (pope_cell, pope_handoff.parse, d3_decouple presence)")


# --- family 3: multiple choice ------------------------------------------------------------------------------------

def audit_multiple_choice(n_ex: int) -> None:
    t = Tally(n_ex)
    paths = files("cells/depth/**/*.jsonl") + files("cells/fresh_depth/*.jsonl")
    for path in paths:
        rows = jsonl(path)
        if not rows or "raw" not in rows[0]:
            continue
        for r in rows:
            if "error" in r:
                t.add("error rows")
                continue
            raw, p = r["raw"], parse_option(r["raw"])
            t.add("answers")
            if p != r["pred"]:
                t.add("stored pred NOT reproduced", (rel(path), _short(raw), r["pred"], p))
            s = raw.strip()
            kind = ("bare letter" if re.fullmatch(r"\W*\(?[AB]\)?\W*", s) else
                    "letter + object name" if re.fullmatch(r"\(?[AB]\)?\s+\w[\w ]*", s) else "verbose")
            t.add(f"form: {kind}")
            ref = final_letter(raw, "AB")
            if ref is not None and "AB".index(ref) != p:
                t.add("parse_option != final stated letter", (rel(path), _short(raw), p, ref))
            if kind == "verbose" and ref is None and p != -1:
                t.add("verbose, letter taken from the last '(X)' (no stated final answer)", (rel(path), _short(raw), p))
            if p == -1:
                why = "hit the token cap" if r.get("output_tokens") in (256, 511, 512) else "no letter given"
                t.add(f"invalid (-1): {why}", (rel(path), _short(raw)))
    t.show("3a. Multiple choice: CV-Bench / fresh depth / depth hand-off (depth_cell.parse_option)")

    t = Tally(n_ex)
    for path in files("**/planner/**/*.jsonl"):
        for r in jsonl(path):
            if "error" in r:
                continue
            t.add("planner answers")
            if len(r["raw"].strip()) > 1:
                t.add("verbose (first A-G letter of the upper-cased text is taken)", (rel(path), _short(r["raw"]),
                                                                                       r["choice"]))
                if len(r["raw"]) >= 199:
                    t.add("verbose and raw truncated at 200 chars (final choice not recoverable)")
    t.show("3b. Multiple choice: planner.py (first letter of the upper-cased answer)")


# --- family 4: grounding ------------------------------------------------------------------------------------------

def _box_files() -> list[Path]:
    out = files("cells/d3/*_boxes.jsonl") + files("cells/gme/*_boxes.jsonl")
    out += files("cells/d3/handoff/*.jsonl") + files("cells/gme/handoff/*.jsonl")
    out += files("cells/seg*/*_answers.jsonl") + files("cells/seg/handoff/*_reasonseg_*.jsonl")
    return [p for p in out if "qwen25_05b" not in p.name]


def audit_grounding(n_ex: int) -> None:
    import yaml
    spec = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["vlms"]
    t = Tally(n_ex)
    for path in _box_files():
        handoff = path.parent.name == "handoff"
        key = re.sub(r"_(boxes|answers|d3_pred|d3_conf|gme_pred|gme_conf|reasonseg_pred|reasonseg_conf)$", "",
                     path.stem)
        order = spec.get(key, {}).get("box_order", "yxyx")
        parser = "boxes_clamped" if handoff else "parse_box (first box)" if "answers" in path.name else "parse_boxes"
        t.add(f"files: {parser} [{order}]")
        for r in jsonl(path):
            if "error" in r:
                continue
            raw = r.get("raw", r.get("raw_box")) or ""
            quads = QUAD.findall(raw)
            t.add("answers")
            if not quads:
                s = raw.strip().strip("`").replace("json", "").strip()
                t.add("no box: explicit [] / {}" if s in ("[]", "{}") else "no box: text answer -> nothing",
                      None if s in ("[]", "{}") else (rel(path), _short(raw)))
            if len(quads) > 1:
                t.add("several boxes" + (" (parse_box keeps the first)" if "answers" in path.name or
                                         "reasonseg" in path.name else ""))
            if NEG.search(raw):
                t.add("negative coordinate" + (" (clamped)" if handoff else " (box DROPPED by base parser)"),
                      (rel(path), _short(raw)))
            if any(float(v) > 1000 for q in quads for v in q):
                t.add("coordinate > 1000 (kept / clamped in hand-off)", (rel(path), _short(raw)))
            if any(float(a) > float(c) or float(b) > float(d) for a, b, c, d in quads):
                t.add("inverted box (min > max; IoU 0)", (rel(path), _short(raw)))
            if raw.strip().lower().startswith(("got it", "let's", "okay")):
                t.add("REASONING TEXT parsed as the answer", (rel(path), r.get("output_tokens"), len(quads),
                                                              _short(raw)))
            if ("boxes" in r and len(raw) < 400 and not handoff
                    and len(d3_cell.parse_boxes(raw, 1000, 1000, order)) != len(r["boxes"])):
                t.add("stored box count NOT reproduced", (rel(path), _short(raw)))
    t.show("4. Grounding boxes (parse_boxes / parse_box / boxes_clamped)")


def _balanced(score: np.ndarray, present: np.ndarray) -> float:
    return 100 * (score[present].mean() + score[~present].mean()) / 2


def audit_grounding_gt() -> None:
    """Box order per model (mean best IoU with ground truth) and the score effect of boxes read from a truncated
    thinking trace (D3 and GroundingME; needs ../d3 and the cached HF GroundingME)."""
    import os

    from PIL import Image
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    q = d3_cell.load_queries(ROOT.parent / "d3", 240, 40, 42)
    d3q = {x["qid"]: x for x in q["calib"] + q["eval"]}
    data = load_dataset("lirang04/GroundingME", split="test")
    ids, bboxes, sub = data["id"], data["bbox"], data["subtask_l1"]
    gme = {}
    for idx in np.random.default_rng(42).permutation(len(data)):   # = gme_cell.load_items, without image writes
        idx = int(idx)
        gt = [] if sub[idx] == "Rejection" or not bboxes[idx] else [[float(v) for v in bboxes[idx]]]
        gme[str(ids[idx])] = {"gt": gt, "image": str(CELLS / "gme" / "images" / f"{ids[idx]}.jpg")}
    print("\n== 4b. Box order check: mean best IoU with ground truth on present / target items")
    for path, gt_items in [(p, d3q) for p in files("cells/d3/*_boxes.jsonl")] + [(p, gme) for p in
                                                                         files("cells/gme/*_boxes.jsonl")]:
        res = {"xyxy": [], "yxyx": []}
        for r in jsonl(path):
            if "error" in r or r["id"] not in gt_items or not gt_items[r["id"]]["gt"]:
                continue
            w, h = Image.open(gt_items[r["id"]]["image"]).size
            for o in res:
                b = d3_cell.parse_boxes(r["raw"], w, h, o)
                res[o].append(max([d3_cell.iou(p, g) for p in b for g in gt_items[r["id"]]["gt"]], default=0))
        if res["xyxy"]:
            print(f"  {rel(path):<52} n={len(res['xyxy']):>4}  xyxy {np.mean(res['xyxy']):.3f}  "
                  f"yxyx {np.mean(res['yxyx']):.3f}")
    print("\n== 5b. Qwen3-VL thinking: boxes parsed from a trace cut at the 2048-token cap (no </think>)")
    for path, gt_items in ((CELLS / "d3" / "qwen3vl_8b_thinking_boxes.jsonl", d3q),
                    (CELLS / "gme" / "qwen3vl_8b_thinking_boxes.jsonl", gme)):
        rows = [r for r in jsonl(path) if "error" not in r and r["id"] in gt_items]
        cut = [r["output_tokens"] >= 2048 for r in rows]
        present = np.array([bool(gt_items[r["id"]]["gt"]) for r in rows])
        stored = np.array([d3_cell.score(r["boxes"], gt_items[r["id"]]["gt"]) for r in rows])
        empty = np.array([0.0 if c else s for c, s in zip(cut, stored, strict=True)])   # no answer -> 0
        reject = np.array([d3_cell.score([], gt_items[r["id"]]["gt"]) if c else s
                           for r, c, s in zip(rows, cut, stored, strict=True)])         # no answer -> []
        n_boxes = sum(bool(r["boxes"]) for r, c in zip(rows, cut, strict=True) if c)
        print(f"  {rel(path):<52} n={len(rows)} cut={sum(cut)} (with parsed boxes {n_boxes})  balanced: stored "
              f"{_balanced(stored, present):.1f} | no answer = 0: {_balanced(empty, present):.1f} | "
              f"no answer = []: {_balanced(reject, present):.1f}")


# --- family 5: thinking -------------------------------------------------------------------------------------------

def audit_thinking(n_ex: int) -> None:
    t = Tally(n_ex)
    for path in files("cells/**/*thinking*.jsonl") + files("cells/**/gemini*_t*k*.jsonl"):
        for r in jsonl(path):
            if "error" in r:
                continue
            raw = r.get("raw", r.get("raw_box")) or ""
            t.add(f"answers in thinking-model files ({path.parent.name})")
            if "</think>" in raw or "<think>" in raw:
                t.add("think tag left in stored answer", (rel(path), _short(raw)))
            if "thinking" in path.name and r.get("output_tokens", 0) >= 2048:
                t.add("Qwen thinking: hit 2048-token cap, no </think> -> trace parsed as answer",
                      (rel(path), _short(raw)))
    for path in files("**/vlm/**/*.jsonl"):
        for r in jsonl(path):
            if "</think>" in r["raw"] or "<think>" in r["raw"]:
                t.add("recognition raw with think tag", (rel(path), _short(r["raw"])))
    t.add("recognition files of Gemini thinking budgets (t1k/t4k/t16k; parsed from the final answer since the fix)",
          None, len([p for p in files("**/vlm/gemini25_flash_t*k/**/*.jsonl")]))
    t.show("5. Thinking traces")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=int, default=0, help="raw examples printed per suspicious category")
    parser.add_argument("--with-gt", action="store_true", help="box-order and score checks against ground truth")
    args = parser.parse_args()
    audit_recognition(args.examples)
    audit_yes_no(args.examples)
    audit_multiple_choice(args.examples)
    audit_grounding(args.examples)
    audit_thinking(args.examples)
    if args.with_gt:
        audit_grounding_gt()


if __name__ == "__main__":
    main()
