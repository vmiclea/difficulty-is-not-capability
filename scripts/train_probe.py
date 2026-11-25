"""Train a linear-probe stage 0 on cached frozen embeddings and save it in the stage-0 format.

The output is a drop-in stage 0 for run_vlm.py and the evaluation scripts:
  "<encoder>-lp-s<seed>"                     full training set
  "<encoder>-lp<shots>shot-s<seed>"          n training images per class (data-regime axis)
  "<enc1>_<enc2>-lp-s<seed>"                 concatenated embeddings (two-encoder ensemble baseline)
kNN statistics come from the first encoder's frozen embeddings, as in train_stage0.py.
Runs on CPU in minutes; needs extract_embeddings.py first.

Usage:
    python scripts/train_probe.py --encoders dinov2_vitb14@518
    python scripts/train_probe.py --encoders dinov2_vitb14@518 --shots 4 --datasets stanford_cars cub200
    python scripts/train_probe.py --encoders dinov2_vitb14@518 siglip2_so400m16@384
"""

import argparse

from vfmvlm.artifacts import embeddings_path, load_arrays, reports_dir, save_arrays, stage0_path, write_json
from vfmvlm.data import DATASET_NAMES
from vfmvlm.metrics import summarize
from vfmvlm.probe import few_shot_indices, fit_probe, predict_proba, prepare
from vfmvlm.retrieval import knn_statistics, nearest_neighbors

KNN_K = 10   # as in train_stage0.py


def probe_name(encoders: list[str], shots: int, seed: int) -> str:
    regime = f"lp{shots}shot" if shots > 0 else "lp"
    return f"{'_'.join(encoders)}-{regime}-s{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoders", nargs="+", required=True, help="frozen encoder tags, e.g. dinov2_vitb14@518")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--shots", type=int, default=0, help="training images per class; 0 = all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stage0 = probe_name(args.encoders, args.shots, args.seed)
    report = {"stage0": stage0, "encoders": args.encoders, "shots": args.shots, "datasets": {}}
    for name in args.datasets:
        emb = {s: [load_arrays(embeddings_path(e, name, s)) for e in args.encoders] for s in ("train", "val", "test")}
        for split, arrays in emb.items():
            if any(a["ids"].tolist() != arrays[0]["ids"].tolist() for a in arrays):
                raise ValueError(f"{name}/{split}: encoders were extracted on different image lists")
        labels = {s: emb[s][0]["labels"] for s in emb}
        x = {s: prepare([a["embeddings"] for a in emb[s]]) for s in emb}
        num_classes = len(emb["train"][0]["classes"])

        keep = few_shot_indices(labels["train"], args.shots, args.seed)
        probe = fit_probe(x["train"][keep], labels["train"][keep], x["val"], labels["val"], num_classes)

        # Retrieval statistics use only the training images the probe saw.
        ref = emb["train"][0]
        for split in ("val", "test"):
            probs = predict_proba(probe["model"], probe["scaler"], x[split], num_classes)
            neighbors, sims = nearest_neighbors(emb[split][0]["embeddings"], ref["embeddings"][keep], KNN_K)
            stats = knn_statistics(neighbors, sims, ref["labels"][keep], probs.argmax(1))
            save_arrays(stage0_path(stage0, name, split), probs=probs, labels=labels[split],
                        ids=emb[split][0]["ids"], classes=emb[split][0]["classes"], **stats)

        val_probs = predict_proba(probe["model"], probe["scaler"], x["val"], num_classes)
        val = summarize(labels["val"], val_probs.argmax(1), num_classes, val_probs)
        report["datasets"][name] = {"C": probe["C"], "sweep": probe["sweep"], "n_train": int(len(keep)), "val": val}
        print(f"{stage0} {name}: C={probe['C']}  n_train={len(keep)}  val acc={val['accuracy']:.4f}  "
              f"val top-3 recall={val['top3_recall']:.4f}")

    path = reports_dir() / f"stage0_{stage0}.json"
    write_json(path, report)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
