"""Seeding, device selection and GPU memory helpers."""

import gc
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**3


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def balanced_indices(labels: list[int], n: int, seed: int = 42) -> list[int]:
    """Pick up to n indices, cycling over classes so that small samples cover many classes."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        by_class.setdefault(label, []).append(index)
    for indices in by_class.values():
        rng.shuffle(indices)

    classes = sorted(by_class)
    rng.shuffle(classes)
    picked: list[int] = []
    depth = 0
    while len(picked) < min(n, len(labels)):
        for label in classes:
            if depth < len(by_class[label]) and len(picked) < n:
                picked.append(by_class[label][depth])
        depth += 1
    return picked
