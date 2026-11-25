"""Cosine nearest-neighbour search over frozen embeddings.

The reference set is always the training split, so validation and test images never
retrieve each other (the pilot's leakage guard).
"""

import numpy as np

RETRIEVAL_POLICIES = ("none", "knn", "class_aware")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nearest_neighbors(
    query: np.ndarray, reference: np.ndarray, k: int, chunk_size: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the k most similar reference rows, most similar first."""
    query, reference = l2_normalize(query), l2_normalize(reference)
    k = min(k, len(reference))
    indices = np.empty((len(query), k), dtype=np.int64)
    sims = np.empty((len(query), k), dtype=np.float32)
    for start in range(0, len(query), chunk_size):
        block = query[start:start + chunk_size] @ reference.T
        top = np.argpartition(-block, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        indices[start:start + chunk_size] = np.take_along_axis(top, order, axis=1)
        sims[start:start + chunk_size] = np.take_along_axis(top_sims, order, axis=1)
    return indices, sims


def knn_statistics(
    neighbor_idx: np.ndarray, neighbor_sims: np.ndarray, ref_labels: np.ndarray, pred: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-image retrieval statistics logged with stage 0, router features for 5.2.

    knn_agreement: share of neighbours whose label equals the stage-0 prediction.
    knn_top_sim:   cosine similarity to the nearest training image.
    """
    return {
        "knn_agreement": np.mean(ref_labels[neighbor_idx] == np.asarray(pred)[:, None], axis=1).astype(np.float32),
        "knn_top_sim": neighbor_sims[:, 0].astype(np.float32),
    }


def class_aware_neighbors(
    query: np.ndarray, reference: np.ndarray, ref_labels: np.ndarray, classes
) -> list[tuple[int, float]]:
    """(index, cosine similarity) of the most similar reference image of each given class, in order.

    One nearest labelled neighbour per candidate class.
    """
    sims = l2_normalize(reference) @ l2_normalize(query[None])[0]
    picked = []
    for cls in classes:
        members = np.flatnonzero(ref_labels == cls)
        if len(members):
            best = int(members[np.argmax(sims[members])])
            picked.append((best, float(sims[best])))
    return picked
