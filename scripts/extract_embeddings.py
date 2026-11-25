"""Encode every split once with a frozen VFM and cache the embeddings.

The frozen embeddings provide the retrieval statistics of stage 0 and the reference images shown
to the VLM. Results are stored under the encoder tag "<vfm>@<image_size>".
Existing files are skipped, so the script can be re-run after a Colab disconnect.

Usage:
    python scripts/extract_embeddings.py --vfm dinov2_vitb14      # baseline, 518 px
    python scripts/extract_embeddings.py --vfm dinov3_vitb16      # step 7, second encoder
"""

import argparse

from vfmvlm.artifacts import embeddings_path, save_arrays
from vfmvlm.data import DATASET_NAMES, SPLITS, load_dataset
from vfmvlm.features import extract_embeddings
from vfmvlm.models import list_vfms, load_vfm
from vfmvlm.vfm import POOLINGS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vfm", default="dinov2_vitb14", choices=list_vfms())
    parser.add_argument("--image-size", type=int, help="override the configured resolution")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4,
                        help="image-decoding workers; needs fork (Linux/Colab), use 0 on Windows")
    parser.add_argument("--pooling", default="cls", choices=POOLINGS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    encoder = load_vfm(args.vfm, load_weights=False, image_size=args.image_size)
    todo = [
        (name, split) for name in args.datasets for split in args.splits
        if args.overwrite or not embeddings_path(encoder.tag, name, split).is_file()
    ]
    if not todo:
        print(f"All {encoder.tag} embeddings already exist; use --overwrite to recompute.")
        return

    encoder.load()
    for name, split in todo:
        dataset = load_dataset(name, split)
        arrays = extract_embeddings(encoder, dataset, args.batch_size, args.num_workers, args.pooling)
        path = embeddings_path(encoder.tag, name, split)
        save_arrays(path, **arrays)
        print(f"{name}/{split}: {arrays['embeddings'].shape} -> {path}")
    encoder.unload()


if __name__ == "__main__":
    main()
