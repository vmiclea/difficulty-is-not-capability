"""Linear-probe stage 0 on frozen embeddings: the standard VFM evaluation protocol (DINOv2 paper).

Two roles in the study:
  - a strong, conventional first stage, so a VLM gain cannot be blamed on an under-trained encoder;
  - the data-regime axis: the same probe trained on n images per class ("shots"), which is cheap
    because only the logistic regression is refitted.
Concatenating several encoders' embeddings gives the two-encoder ensemble baseline.
The regularisation strength C is chosen on validation accuracy only.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from vfmvlm.metrics import accuracy
from vfmvlm.retrieval import l2_normalize

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def few_shot_indices(labels: np.ndarray, shots: int, seed: int) -> np.ndarray:
    """Up to `shots` training images per class, drawn without replacement; 0 keeps every image."""
    labels = np.asarray(labels)
    if shots <= 0:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    picked = [rng.permutation(np.flatnonzero(labels == c))[:shots] for c in np.unique(labels)]
    return np.sort(np.concatenate(picked))


def prepare(embeddings: list[np.ndarray]) -> np.ndarray:
    """L2-normalise each encoder's embedding, then concatenate (one encoder = no concatenation)."""
    return np.concatenate([l2_normalize(e.astype(np.float32)) for e in embeddings], axis=1)


def fit_probe(
    train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
    num_classes: int, c_grid=C_GRID, max_iter: int = 2000,
) -> dict:
    """Multinomial logistic regression; returns the val-selected model and the whole C sweep."""
    scaler = StandardScaler().fit(train_x)
    tx = scaler.transform(train_x)
    sweep, best = [], None
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=max_iter).fit(tx, train_y)
        val_acc = accuracy(val_y, predict_proba(model, scaler, val_x, num_classes).argmax(1))
        sweep.append({"C": c, "val_accuracy": val_acc})
        if best is None or val_acc > best["val_accuracy"]:
            best = {"C": c, "val_accuracy": val_acc, "model": model}
    return {"model": best["model"], "scaler": scaler, "C": best["C"], "val_accuracy": best["val_accuracy"],
            "sweep": sweep}


def predict_proba(model: LogisticRegression, scaler: StandardScaler, x: np.ndarray, num_classes: int) -> np.ndarray:
    """Class probabilities over all classes, also those absent from a few-shot training set."""
    probs = np.zeros((len(x), num_classes), dtype=np.float32)
    probs[:, model.classes_] = model.predict_proba(scaler.transform(x))
    return probs
