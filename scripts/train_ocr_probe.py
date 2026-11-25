r"""Cheap-reader control for text-defined classes: a classifier on the OCR text shipped with FineGrainOCR.

If a VLM wins on products that differ by printed text, the fair question is whether reading is enough:
OCR (Google Vision, provided with the dataset) + TF-IDF over character n-grams + logistic regression,
C chosen on validation. Saved in the stage-0 format as "ocr-tfidf-lp-s42", so it can serve as an
ensemble partner (--ensemble-stage0) in analyze_m1.py / reasoning_curve.py, i.e. "encoder + OCR".

Usage:
    python scripts/train_ocr_probe.py --dataset finegrainocr
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from vfmvlm.artifacts import reports_dir, save_arrays, stage0_path, write_json
from vfmvlm.config import load_config
from vfmvlm.data import load_dataset
from vfmvlm.metrics import accuracy, summarize

C_GRID = (1.0, 3.0, 10.0, 30.0)
NAME = "ocr-tfidf-lp-s42"


def ocr_text(root: Path, split: str, image_id: str) -> str:
    """Full-image OCR reading (first Google Vision annotation); empty if the pack shows no text."""
    path = root / "ocr" / split / Path(image_id).with_suffix(".json")
    if not path.is_file():
        return ""
    annotations = json.loads(path.read_text(encoding="utf-8"))
    return annotations[0].get("description", "") if annotations else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="finegrainocr")
    args = parser.parse_args()

    root = Path(load_config("datasets")["datasets"][args.dataset]["root"])
    splits = {s: load_dataset(args.dataset, s) for s in ("train", "val", "test")}
    texts = {s: [ocr_text(root, s, i) for i in d.ids] for s, d in splits.items()}
    labels = {s: np.asarray(d.labels) for s, d in splits.items()}
    num_classes = splits["train"].num_classes

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True,
                                 min_df=2).fit(texts["train"])
    x = {s: vectorizer.transform(t) for s, t in texts.items()}
    best = None
    for c in C_GRID:
        model = LogisticRegression(C=c, max_iter=3000).fit(x["train"], labels["train"])
        val_acc = accuracy(labels["val"], model.predict(x["val"]))
        if best is None or val_acc > best[1]:
            best = (c, val_acc, model)
    c, val_acc, model = best

    report = {"stage0": NAME, "C": c, "empty_ocr_rate": {s: float(np.mean([not t for t in v])) for s, v in
                                                          texts.items()}}
    for split in ("val", "test"):
        probs = np.zeros((len(texts[split]), num_classes), dtype=np.float32)
        probs[:, model.classes_] = model.predict_proba(x[split])
        save_arrays(stage0_path(NAME, args.dataset, split), probs=probs, labels=labels[split],
                    ids=np.asarray(splits[split].ids), classes=np.asarray(splits[split].classes))
        report[split] = summarize(labels[split], probs.argmax(1), num_classes, probs)
    write_json(reports_dir() / f"stage0_{NAME}_{args.dataset}.json", report)
    print(f"{NAME} {args.dataset}: C={c} val acc={val_acc:.4f} test acc={report['test']['accuracy']:.4f} "
          f"test top-3={report['test']['top3_recall']:.4f} empty OCR={report['empty_ocr_rate']}")


if __name__ == "__main__":
    main()
