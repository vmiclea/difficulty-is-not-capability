"""Load every split of the configured datasets and report sizes, class balance and split overlap.

Usage:
    python scripts/check_datasets.py
    python scripts/check_datasets.py --datasets cub200
"""

import argparse
import json

from vfmvlm.config import OUTPUT_DIR
from vfmvlm.data import DATASET_NAMES, SPLITS, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()

    summary = {}
    for name in args.datasets:
        splits = {split: load_dataset(name, split) for split in SPLITS}
        classes = splits["train"].classes
        print(f"\n=== {name}: {len(classes)} classes")

        report = {"num_classes": len(classes), "classes": classes, "splits": {}}
        for split, dataset in splits.items():
            if dataset.classes != classes:
                raise ValueError(f"{name}/{split}: class list differs from train")
            counts = dataset.class_counts()
            first = dataset[0]["image"]
            print(
                f"  {split:<5} n={len(dataset):>6}  per-class min={min(counts):>4} max={max(counts):>4}"
                f"  first image {first.width}x{first.height}"
            )
            report["splits"][split] = {"n": len(dataset), "class_counts": counts}

        # The same id (class folder + file name, or source row) in two splits points to leakage.
        ids = {split: set(dataset.ids) for split, dataset in splits.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = ids[a] & ids[b]
            if shared:
                print(f"  WARNING: {len(shared)} ids appear in both {a} and {b}, e.g. {sorted(shared)[:3]}")
            report[f"shared_ids_{a}_{b}"] = len(shared)

        total = sum(report["splits"][s]["n"] for s in SPLITS)
        print(f"  total={total}")
        summary[name] = report

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "datasets_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
