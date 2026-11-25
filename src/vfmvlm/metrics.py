"""Classification metrics.

A prediction of INVALID (-1) marks an unparseable VLM answer and counts as an error.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import f1_score

INVALID = -1


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    # Restricting labels to the real classes makes INVALID count as a missed prediction
    # of the true class without creating a spurious extra class.
    return float(f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall over the classes present in y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]
    return float(np.mean(recalls))


def top_k_recall(probs: np.ndarray, y_true: np.ndarray, k: int) -> float:
    """Share of samples whose true class is among the k highest-probability classes."""
    top_k = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([label in row for label, row in zip(y_true, top_k, strict=True)]))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE of the top-1 confidence with equal-width bins."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def invalid_rate(y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_pred) == INVALID))


def summarize(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int, probs: np.ndarray | None = None
) -> dict:
    """Headline metrics for one prediction set; probability-based metrics only when probs is given."""
    summary = {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, num_classes),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "invalid_rate": invalid_rate(y_pred),
    }
    if probs is not None:
        summary["top3_recall"] = top_k_recall(probs, y_true, 3)
        summary["top5_recall"] = top_k_recall(probs, y_true, 5)
        summary["ece"] = expected_calibration_error(probs, y_true)
    return summary


def paired_bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Difference metric(a) - metric(b) with a 95% percentile CI from paired resampling."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    deltas = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        deltas[i] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
    low, high = np.percentile(deltas, [2.5, 97.5])
    delta = metric(y_true, pred_a) - metric(y_true, pred_b)
    return {"delta": float(delta), "ci_low": float(low), "ci_high": float(high)}


def mean_std(values: list[float]) -> dict:
    """Aggregate a metric over seeds."""
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(v) for v in values],
    }
