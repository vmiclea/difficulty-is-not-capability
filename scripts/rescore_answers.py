r"""Re-score cached VLM answers in place with the fixed parsers (parser audit, 26 Nov 2026; docs/answer_parsing.md).

  recognition   every outputs/**/vlm/**/*.jsonl: pred = vfmvlm.vlm.parse_choice(raw) with the options the prompt
                showed (run_vlm._ask: class names, POC rank order with rank numbers, anon letters)
  thinking      cells/{d3,gme}/qwen3vl_8b_thinking_boxes.jsonl: an answer that hit the 2048-token cap without
                closing its trace (the stored text is the trace itself, not "\n\n" + answer) gets boxes=None, i.e.
                an invalid answer that scores 0 (d3_cell.score)

Each file that changes is first copied to --backup (same relative path). macOS "._*" files are skipped.
Prints a before/after accuracy table for every changed recognition file.

Usage:
    python scripts/rescore_answers.py --dry-run
    python scripts/rescore_answers.py
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vfmvlm.prompts import OPTION_LETTERS, candidate_options  # noqa: E402
from vfmvlm.vlm import parse_choice  # noqa: E402

OUT = ROOT / "outputs"
THINKING_BOXES = [OUT / "cells" / "d3" / "qwen3vl_8b_thinking_boxes.jsonl",
                  OUT / "cells" / "gme" / "qwen3vl_8b_thinking_boxes.jsonl"]
CAP = 2048


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _classes(dataset: str) -> list[str]:
    z = np.load(OUT / "stage0" / "siglip2_so400m16@384-lp-s42" / dataset / "test.npz", allow_pickle=True)
    return [str(c) for c in z["classes"]]


def options(name: str, cands, classes: list[str]) -> dict[str, int]:
    """The options run_vlm._ask showed for this file's prompt style, mapped to class indices (in shown order)."""
    if cands is None:
        return {c: i for i, c in enumerate(classes)}
    if "+anon" in name:
        order = [classes.index(n) for n in candidate_options(cands, classes)]
        return {OPTION_LETTERS[i]: c for i, c in enumerate(order)}
    if "+poc" in name:
        return {classes[c]: c for c in cands}
    return {n: classes.index(n) for n in candidate_options(cands, classes)}


def _save(path: Path, rows: list[dict], backup: Path, dry: bool) -> None:
    if dry:
        return
    target = backup / path.relative_to(ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():   # keep the first (original) copy if run twice
        shutil.copy2(path, target)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def recognition(backup: Path, dry: bool) -> None:
    specs = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["vlms"]
    cache: dict[str, list[str]] = {}
    print(f"{'file':<118} {'n':>5} {'changed':>7} {'acc before':>10} {'acc after':>9} {'invalid b/a':>11}")
    for path in sorted(OUT.glob("**/vlm/**/*.jsonl")):
        if path.name.startswith("._"):
            continue
        dataset, key = path.parent.name, path.parent.parent.name
        classes = cache.setdefault(dataset, _classes(dataset))
        rows, new = _read(path), []
        for r in rows:
            opts = options(path.name, r["candidates"], classes)
            answer = parse_choice(r["raw"], list(opts), ranked="+poc" in path.name, spec=specs.get(key, {}))
            new.append(dict(r, pred=opts[answer] if answer is not None else -1))
        changed = sum(a["pred"] != b["pred"] for a, b in zip(rows, new, strict=True))
        if not changed:
            continue
        acc = [100 * np.mean([r["pred"] == r["label"] for r in x]) for x in (rows, new)]
        inv = [sum(r["pred"] == -1 for r in x) for x in (rows, new)]
        print(f"{str(path.relative_to(OUT)):<118} {len(rows):>5} {changed:>7} {acc[0]:>10.2f} {acc[1]:>9.2f} "
              f"{inv[0]:>5}/{inv[1]:<5}")
        _save(path, new, backup, dry)


def thinking(backup: Path, dry: bool) -> None:
    for path in THINKING_BOXES:
        rows, changed = _read(path), 0
        for r in rows:
            cut = r.get("output_tokens", 0) >= CAP and not r["raw"].startswith("\n")
            if cut and r.get("boxes") is not None:
                r.update(boxes=None, invalid="thinking trace cut before </think>")
                changed += 1
        print(f"{path.relative_to(OUT)}: {changed} of {len(rows)} answers set to invalid (boxes=None)")
        if changed:
            _save(path, rows, backup, dry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backup", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "parser_backup")
    parser.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    args = parser.parse_args()
    recognition(args.backup, args.dry_run)
    thinking(args.backup, args.dry_run)


if __name__ == "__main__":
    main()
