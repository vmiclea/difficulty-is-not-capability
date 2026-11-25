r"""Fetch a class-balanced subset of FineGrainOCR (CC0; Pettersson et al., MVA 2024) without the 54 GB zip.

FineGrainOCR has 256 grocery SKUs (labelled by EAN barcode) whose variants differ mainly by printed text,
plus Google Vision OCR for every image: the "text-defined classes" boundary experiment. Only the needed
members are kept: the file index is read once with a range request (remotezip), then the archive is streamed
end to end (stream-unzip, ~15 min at 75 MB/s) and everything else is discarded, so nothing extra is stored.
Parallel range requests are throttled by Dropbox, hence the single stream. Splits (seeded):
  train / val  <- the official train split  (--train per class, --val per class)
  test         <- the official val split    (--test per class)
Images are downscaled to --max-side px (JPEG q=92); the OCR JSON is kept as is.
Layout: <out>/{train,val,test}/<EAN>/<name>.jpg and <out>/ocr/{train,val,test}/<EAN>/<name>.json

Usage:
    python scripts/fetch_finegrainocr.py --out $VFMVLM_DATA_ROOT/finegrainocr
"""

import argparse
import io
import random
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image
from remotezip import RemoteZip
from stream_unzip import stream_unzip
from tqdm.auto import tqdm

URL = ("https://www.dropbox.com/scl/fi/jraqxgrg0z7carmj7anxs/FineGrainOCR.zip"
       "?rlkey=qq9p7orig0csxo7s1vq1htc5r&dl=1")
ROOT = "FineGrainOCR"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=20)
    parser.add_argument("--val", type=int, default=5)
    parser.add_argument("--test", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with RemoteZip(URL) as archive:
        names = [n for n in archive.namelist() if n.endswith(".jpg")]
    by_class = {"train": defaultdict(list), "val": defaultdict(list)}
    for name in names:
        _, _, official, ean, file = name.split("/")
        by_class[official][ean].append(file)

    rng = random.Random(args.seed)
    jobs = []   # (official split, ean, file, our split)
    for ean, files in sorted(by_class["train"].items()):
        files = sorted(files)
        rng.shuffle(files)
        jobs += [("train", ean, f, "train") for f in files[:args.train]]
        jobs += [("train", ean, f, "val") for f in files[args.train:args.train + args.val]]
    for ean, files in sorted(by_class["val"].items()):
        files = sorted(files)
        rng.shuffle(files)
        jobs += [("val", ean, f, "test") for f in files[:args.test]]
    # Member name in the zip -> where it goes; images and their OCR JSON are both kept.
    wanted = {}
    for official, ean, file, split in jobs:
        stem = file[:-4]
        wanted[f"{ROOT}/Images/{official}/{ean}/{file}"] = args.out / split / ean / file
        wanted[f"{ROOT}/Text/{official}/{ean}/{stem}.json"] = args.out / "ocr" / split / ean / f"{stem}.json"
    wanted = {k: v for k, v in wanted.items() if not v.is_file()}
    print(f"{len(by_class['train'])} classes; {len(jobs)} images; {len(wanted)} files still to write")

    with requests.get(URL, stream=True, timeout=120) as response, tqdm(total=len(wanted)) as bar:
        response.raise_for_status()
        for name, _, chunks in stream_unzip(response.iter_content(chunk_size=1 << 20)):
            target = wanted.get(name.decode())
            if target is None:
                for _ in chunks:   # members must be consumed to advance the stream
                    pass
                continue
            data = b"".join(chunks)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".jpg":
                image = Image.open(io.BytesIO(data)).convert("RGB")
                image.thumbnail((args.max_side, args.max_side))
                image.save(target, quality=92)
            else:
                target.write_bytes(data)
            bar.update(1)


if __name__ == "__main__":
    main()
