"""Frozen-encoder feature extraction: each image is encoded once and the result cached."""

import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from vfmvlm.data import ClassificationDataset
from vfmvlm.vfm import VisualEncoder


def _collate(items: list[dict]) -> list[dict]:
    # Keep PIL images: the encoder applies its own transform.
    return items


def extract_embeddings(
    encoder: VisualEncoder,
    dataset: ClassificationDataset,
    batch_size: int = 64,
    num_workers: int = 4,
    pooling: str = "cls",
) -> dict[str, np.ndarray]:
    """Encode every image of a split; returns arrays ready for artifacts.save_arrays."""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate
    )
    chunks = []
    for batch in tqdm(loader, desc=f"{encoder.tag}/{dataset.name}/{dataset.split}"):
        chunks.append(encoder.encode([item["image"] for item in batch], pooling=pooling).numpy())
    return {
        "embeddings": np.concatenate(chunks).astype(np.float32),
        "labels": np.asarray(dataset.labels, dtype=np.int64),
        "ids": np.asarray(dataset.ids),
        "classes": np.asarray(dataset.classes),
    }
