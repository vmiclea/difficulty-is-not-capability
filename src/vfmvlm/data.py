"""Unified closed-set dataset loading for Dermatology, Stanford Cars, CUB-200-2011, FGVC Aircraft
and Oxford-IIIT Pets.

Every split is returned as a ClassificationDataset that yields PIL images, so each
VFM and VLM can apply its own native preprocessing to the same pixels.
"""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from vfmvlm.config import load_config

# Every dataset in configs/datasets.yaml, in file order: a new imagefolder or huggingface dataset
# needs only a YAML entry (M0: "run a new dataset without special code").
DATASET_NAMES = tuple(load_config("datasets")["datasets"])
SPLITS = ("train", "val", "test")

# FGVC Aircraft images carry a 20-pixel copyright banner at the bottom.
AIRCRAFT_BANNER_PX = 20

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
CUB_MD5 = "97eceeb196236b17998738112f37df78"


class ClassificationDataset(Dataset):
    """One split of a closed-set dataset: items are {"image": PIL RGB, "label": int, "id": str}."""

    def __init__(
        self,
        name: str,
        split: str,
        classes: list[str],
        labels: list[int],
        ids: list[str],
        image_loader: Callable[[int], Image.Image],
    ):
        if len(labels) != len(ids):
            raise ValueError(f"{name}/{split}: {len(labels)} labels but {len(ids)} ids")
        self.name = name
        self.split = split
        self.classes = list(classes)
        self.labels = [int(label) for label in labels]
        self.ids = list(ids)
        self._image_loader = image_loader

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        image = self._image_loader(index).convert("RGB")
        return {"image": image, "label": self.labels[index], "id": self.ids[index]}

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def class_counts(self) -> list[int]:
        return np.bincount(self.labels, minlength=self.num_classes).tolist()


def stratified_split(labels: list[int], val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified train/val split of indices."""
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_fraction, stratify=labels, random_state=seed
    )
    return np.sort(train_idx), np.sort(val_idx)


def stratified_subset(labels: list[int], n: int, seed: int) -> np.ndarray:
    """Deterministic class-stratified subset of n indices; all indices when n <= 0 or n >= len(labels).

    Used to cap VLM cost: the subset is a stratified random sample of the split, so metrics
    on it are unbiased estimates for the whole split.
    """
    if n <= 0 or n >= len(labels):
        return np.arange(len(labels))
    indices = np.arange(len(labels))
    subset, _ = train_test_split(indices, train_size=n, stratify=labels, random_state=seed)
    return np.sort(subset)


def _load_imagefolder(name: str, split: str, spec: dict) -> ClassificationDataset:
    from torchvision.datasets import ImageFolder

    root = Path(spec["root"])
    split_root = root / spec["splits"][split]
    if not split_root.is_dir():
        raise FileNotFoundError(
            f"{name}: split folder not found: {split_root}. "
            "Put the data under dataset/, set VFMVLM_DATA_ROOT, or edit configs/datasets.yaml."
        )
    folder = ImageFolder(str(split_root))

    # The class list must be identical in every split, otherwise label indices shift.
    train_root = root / spec["splits"]["train"]
    if split != "train" and train_root.is_dir():
        train_classes = ImageFolder(str(train_root)).classes
        if folder.classes != train_classes:
            raise ValueError(f"{name}/{split}: classes {folder.classes} differ from train {train_classes}")

    paths = [path for path, _ in folder.samples]
    return ClassificationDataset(
        name=name,
        split=split,
        classes=folder.classes,
        labels=[label for _, label in folder.samples],
        ids=[str(Path(path).relative_to(split_root).as_posix()) for path in paths],
        image_loader=lambda i: Image.open(paths[i]),
    )


@lru_cache(maxsize=4)
def _hf_split(hf_id: str, split: str, cache_dir: str | None, data_files: str | None):
    import datasets as hf_datasets

    # `split=` alone still downloads every split of the repository. data_files restricts the
    # download to the one needed: tanganke/stanford_cars also ships 7 corrupted copies of the
    # test set (~6 GB in total) that this study does not use. The split check is then skipped,
    # since the repository card still lists the splits that were not downloaded.
    if not data_files:
        return hf_datasets.load_dataset(hf_id, split=split, cache_dir=cache_dir)
    return hf_datasets.load_dataset(hf_id, data_files={split: data_files}, split=split, cache_dir=cache_dir,
                                    verification_mode="no_checks")


def _load_huggingface(name: str, split: str, spec: dict, seed: int) -> ClassificationDataset:
    source_split = "test" if split == "test" else "train"
    data_files = spec.get("data_files", {}).get(source_split)
    source = _hf_split(spec["hf_id"], source_split, spec.get("cache_dir"), data_files)
    image_column, label_column = spec.get("image_column", "image"), spec.get("label_column", "label")
    label_feature = source.features[label_column]
    if not hasattr(label_feature, "names"):
        raise ValueError(f"{name}: column {label_column!r} is not a ClassLabel, so class names are unknown")
    classes = label_feature.names
    all_labels = list(source[label_column])

    if split == "test":
        indices = np.arange(len(all_labels))
    else:
        train_idx, val_idx = stratified_split(all_labels, spec["val_fraction"], seed)
        indices = train_idx if split == "train" else val_idx

    return ClassificationDataset(
        name=name,
        split=split,
        classes=classes,
        labels=[all_labels[i] for i in indices],
        ids=[f"{source_split}/{i}" for i in indices],
        image_loader=lambda i: source[int(indices[i])][image_column],
    )


def _load_fgvc_aircraft(name: str, split: str, spec: dict) -> ClassificationDataset:
    from torchvision.datasets import FGVCAircraft

    source = FGVCAircraft(
        root=spec["root"],
        split=split,
        annotation_level=spec.get("annotation_level", "variant"),
        download=True,
    )
    # Read labels and file names without decoding every image.
    labels = list(source._labels)
    ids = [Path(path).name for path in source._image_files]
    crop_banner = spec.get("crop_banner", True)

    def load(i: int) -> Image.Image:
        image = source[i][0]
        if crop_banner:
            image = image.crop((0, 0, image.width, image.height - AIRCRAFT_BANNER_PX))
        return image

    return ClassificationDataset(
        name=name, split=split, classes=source.classes, labels=labels, ids=ids, image_loader=load
    )


def _load_oxford_pets(name: str, split: str, spec: dict, seed: int) -> ClassificationDataset:
    from torchvision.datasets import OxfordIIITPet

    # Official split: 3,680 trainval / 3,669 test, 37 breeds; validation is carved out of trainval.
    source = OxfordIIITPet(
        root=spec["root"], split="test" if split == "test" else "trainval", target_types="category", download=True
    )
    all_labels = list(source._labels)
    if split == "test":
        indices = np.arange(len(all_labels))
    else:
        train_idx, val_idx = stratified_split(all_labels, spec["val_fraction"], seed)
        indices = train_idx if split == "train" else val_idx

    paths = [Path(source._images[i]) for i in indices]
    return ClassificationDataset(
        name=name,
        split=split,
        classes=source.classes,
        labels=[all_labels[i] for i in indices],
        ids=[path.name for path in paths],
        image_loader=lambda i: Image.open(paths[i]),
    )


def _read_pairs(path: Path) -> dict[int, str]:
    """Read a CUB metadata file of "<id> <value>" lines."""
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, value = line.strip().split(" ", 1)
            pairs[int(key)] = value
    return pairs


def cub_class_name(raw: str) -> str:
    """Turn "001.Black_footed_Albatross" into "Black footed Albatross" for VLM prompts."""
    return raw.split(".", 1)[-1].replace("_", " ")


def _load_cub200(name: str, split: str, spec: dict, seed: int) -> ClassificationDataset:
    root = Path(spec["root"])
    data_dir = root / "CUB_200_2011"
    if not (data_dir / "images.txt").is_file():
        from torchvision.datasets.utils import download_and_extract_archive

        download_and_extract_archive(CUB_URL, str(root), filename="CUB_200_2011.tgz", md5=CUB_MD5)

    image_paths = _read_pairs(data_dir / "images.txt")
    image_labels = {k: int(v) - 1 for k, v in _read_pairs(data_dir / "image_class_labels.txt").items()}
    is_train = {k: v == "1" for k, v in _read_pairs(data_dir / "train_test_split.txt").items()}
    raw_classes = _read_pairs(data_dir / "classes.txt")
    classes = [cub_class_name(raw_classes[k]) for k in sorted(raw_classes)]

    # Official split: 5,994 train / 5,794 test. Validation is carved out of train, as for Cars.
    source_ids = [k for k in sorted(image_paths) if is_train[k] == (split != "test")]
    source_labels = [image_labels[k] for k in source_ids]
    if split == "test":
        chosen = source_ids
    else:
        train_idx, val_idx = stratified_split(source_labels, spec["val_fraction"], seed)
        chosen = [source_ids[i] for i in (train_idx if split == "train" else val_idx)]

    paths = [data_dir / "images" / image_paths[k] for k in chosen]
    return ClassificationDataset(
        name=name,
        split=split,
        classes=classes,
        labels=[image_labels[k] for k in chosen],
        ids=[image_paths[k] for k in chosen],
        image_loader=lambda i: Image.open(paths[i]),
    )


def load_dataset(name: str, split: str, config: dict | None = None) -> ClassificationDataset:
    """Load one split ("train", "val" or "test") of a configured dataset."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    config = config or load_config("datasets")
    if name not in config["datasets"]:
        raise KeyError(f"Unknown dataset {name!r}; configured: {sorted(config['datasets'])}")
    spec = config["datasets"][name]
    seed = config.get("seed", 42)

    if spec["source"] == "imagefolder":
        return _load_imagefolder(name, split, spec)
    if spec["source"] == "huggingface":
        return _load_huggingface(name, split, spec, seed)
    if spec["source"] == "torchvision" and name == "fgvc_aircraft":
        return _load_fgvc_aircraft(name, split, spec)
    if spec["source"] == "caltech" and name == "cub200":
        return _load_cub200(name, split, spec, seed)
    if spec["source"] == "torchvision" and name == "oxford_pets":
        return _load_oxford_pets(name, split, spec, seed)
    raise ValueError(f"{name}: unsupported source {spec['source']!r}")
