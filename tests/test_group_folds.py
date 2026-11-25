"""Guards against the nested-bootstrap leakage fixed on 2026-11-25: copies of a resampled image must never fall in
different cross-fitting folds (one copy would help choose the budget while another is scored)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from freeze_cells import _group_folds  # noqa: E402
from freeze_classification import _stratified_group_folds  # noqa: E402


def _one_fold_per_key(keys, fold) -> bool:
    return all(len(set(fold[np.asarray(keys) == k].tolist())) == 1 for k in np.unique(keys))


def test_group_folds_keep_duplicates_together():
    rng = np.random.default_rng(0)
    for _ in range(50):
        images = rng.integers(0, 40, 200)                   # a bootstrap resample with many duplicate images
        keys = np.repeat(images, 3)                          # several queries per image
        assert _one_fold_per_key(keys, _group_folds(keys, rng))


def test_stratified_group_folds_keep_duplicates_together():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 300)
    for _ in range(50):
        ix = rng.integers(0, 300, 300)                       # resampled original indices
        fold = _stratified_group_folds(ix, y, rng)
        assert _one_fold_per_key(ix, fold)
        assert 0.3 < fold.mean() < 0.7                       # still a split, roughly balanced
