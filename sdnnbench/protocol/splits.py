"""Subject-grouped folds for learned methods (task 4.3).

Folds come from ``src.splits.grouped_kfold`` with the protocol's ``folds.n_folds`` and
``folds.seed``. Only HRV-Lab units are split. The five public rows are test-only: they
get no fold, and :func:`check_training_units` refuses any training set that holds one
of their units or a unit of the held-out fold.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.splits import LeakageError, check_no_leakage, grouped_kfold

TRAIN_DATASET = "HRV-Lab"
NO_FOLD = -1


class TrainingSetError(LeakageError):
    """A training set would hold a public-row unit or a unit of the held-out fold."""


def lab_folds(subject_ids: Sequence[str], n_folds: int, seed: int) -> np.ndarray:
    """Fold index per lab unit, parallel to ``subject_ids``. All units of a subject share a fold."""
    fold = np.full(len(subject_ids), NO_FOLD, dtype=int)
    for f, (_, test_idx) in enumerate(grouped_kfold(list(subject_ids), n_folds=n_folds, seed=seed)):
        fold[test_idx] = f
    return fold


def subject_folds(lab_subjects, cfg: dict) -> dict[str, int]:
    """Fold per lab subject, from every lab subject (not only those with a kept unit), so a
    subject has the same fold in every unit type."""
    subjects = sorted(set(lab_subjects))
    return dict(zip(subjects, lab_folds(subjects, cfg["folds"]["n_folds"], cfg["folds"]["seed"]).tolist()))


def assign_folds(datasets: Sequence[str], subject_ids: Sequence[str], fold_of: dict[str, int]) -> np.ndarray:
    """Fold per unit: lab units by subject, every public unit :data:`NO_FOLD`."""
    return np.array([fold_of[s] if d == TRAIN_DATASET else NO_FOLD for d, s in zip(datasets, subject_ids)], dtype=int)


def train_test_indices(datasets, fold: np.ndarray, test_fold: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Training and test unit indices.

    ``test_fold`` = a lab fold: train on the other lab folds, test on that fold.
    ``test_fold`` = ``None``: train on every lab unit, test on every public unit.
    """
    datasets = np.asarray(datasets, dtype=object)
    lab = datasets == TRAIN_DATASET
    if test_fold is None:
        return np.flatnonzero(lab), np.flatnonzero(~lab)
    return np.flatnonzero(lab & (fold != test_fold)), np.flatnonzero(lab & (fold == test_fold))


def check_training_units(datasets, subject_ids, fold, train_idx, test_idx) -> None:
    """Raise if a training set holds a public unit, or shares a subject or fold with its test set."""
    datasets = np.asarray(datasets, dtype=object)
    train_idx = np.asarray(train_idx, dtype=int)
    bad = sorted(set(datasets[train_idx]) - {TRAIN_DATASET})
    if bad:
        raise TrainingSetError(f"training set holds units from test-only rows: {bad}")
    if (np.asarray(fold)[train_idx] == NO_FOLD).any():
        raise TrainingSetError("training set holds a unit with no lab fold")
    keys = [f"{d}|{s}" for d, s in zip(datasets, subject_ids)]
    check_no_leakage(keys, list(train_idx), list(test_idx))
