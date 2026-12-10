"""Subject-grouped splitting.

The corpus has many recordings per subject (2-10 in the project's own data),
and subject identity explains a large share of SDNN variance. Splitting over
recordings therefore puts the same person on both sides of a split and inflates
every metric computed from it. Every split in this package goes through here.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Hashable, Iterable, Sequence


class LeakageError(RuntimeError):
    """Raised when a split would place one subject on both sides."""


def _stable_order(groups: Iterable[Hashable]) -> list:
    """Unique group keys in first-appearance order (deterministic, no sorting
    surprises for mixed types)."""
    return list(OrderedDict.fromkeys(groups))


def _group_rank(group: Hashable, seed: int) -> str:
    """Deterministic pseudo-random rank for a group key.

    Hashing the key with the seed rather than shuffling a list means the
    assignment depends only on (key, seed) - it does not drift when records are
    added, reordered, or filtered upstream.
    """
    payload = f"{seed}:{group!r}".encode()
    return hashlib.sha256(payload).hexdigest()


def assign_groups_to_folds(
    groups: Sequence[Hashable], n_folds: int = 5, seed: int = 53
) -> "OrderedDict[Hashable, int]":
    """Map each unique group key to a fold index in ``[0, n_folds)``.

    Groups are ordered by a seeded hash and dealt round-robin, which keeps fold
    sizes balanced in group count while staying independent of input order.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    unique = _stable_order(groups)
    if len(unique) < n_folds:
        raise ValueError(
            f"cannot build {n_folds} folds from {len(unique)} groups; "
            "reduce n_folds or group more coarsely"
        )

    ordered = sorted(unique, key=lambda g: _group_rank(g, seed))
    return OrderedDict((g, i % n_folds) for i, g in enumerate(ordered))


def grouped_kfold(
    groups: Sequence[Hashable], n_folds: int = 5, seed: int = 53
) -> list[tuple[list[int], list[int]]]:
    """Yield ``(train_idx, test_idx)`` per fold, grouped by ``groups[i]``.

    ``groups`` is parallel to the records: ``groups[i]`` is the group key of
    record ``i``. Raises :class:`LeakageError` if any produced split shares a
    group across sides, so the invariant is enforced here rather than trusted.
    """
    assignment = assign_groups_to_folds(groups, n_folds=n_folds, seed=seed)

    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        test_idx = [i for i, g in enumerate(groups) if assignment[g] == f]
        train_idx = [i for i, g in enumerate(groups) if assignment[g] != f]
        check_no_leakage(groups, train_idx, test_idx)
        folds.append((train_idx, test_idx))
    return folds


def check_no_leakage(
    groups: Sequence[Hashable], train_idx: Sequence[int], test_idx: Sequence[int]
) -> None:
    """Raise :class:`LeakageError` if any group appears on both sides."""
    shared = {groups[i] for i in train_idx} & {groups[i] for i in test_idx}
    if shared:
        raise LeakageError(
            f"{len(shared)} group(s) appear in both train and test: "
            f"{sorted(map(str, shared))[:5]}"
        )
