"""Scoring (task 4.4).

Per table cell (one method on one dataset row and unit):

* MAE with a 95% CI from a subject-level cluster bootstrap: resample subjects with
  replacement, pool their units' absolute errors, take the mean; percentiles 2.5/97.5;
* Bland-Altman bias (mean of prediction - reference) and limits of agreement
  (bias +- 1.96 SD of the differences, ddof=1);
* Pearson r;
* the 2.5th and 97.5th percentiles of the differences;
* unit and subject counts, and coverage (share of kept units where the method gave an
  output; the rest are scored with the training-fold mean).

Calibration is affine (protocol ``calibration.type``): ``ref = a + b * pred`` by least
squares on training units only. Paired comparisons: the per-unit difference of
absolute errors between two methods on the same units, with the same subject bootstrap.

Each bootstrap starts its own generator from the protocol seed, so a cell's CI does not
depend on which cells were computed before it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _subject_groups(values, subjects) -> list[np.ndarray]:
    s = pd.Series(np.asarray(values, dtype=np.float64)).groupby(np.asarray(subjects, dtype=object), sort=True)
    return [g.to_numpy() for _, g in s]


def cluster_bootstrap_ci(values, subjects, n_resamples: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """CI of the mean of ``values`` from resampling subjects with replacement."""
    groups = _subject_groups(values, subjects)
    if not groups:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    counts = np.array([g.size for g in groups])
    idx = rng.integers(0, len(groups), size=(int(n_resamples), len(groups)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo = (1 - level) / 2 * 100
    return float(np.percentile(means, lo)), float(np.percentile(means, 100 - lo))


def fill_abstentions(pred, fallback: float) -> tuple[np.ndarray, np.ndarray]:
    """Replace missing predictions with ``fallback`` (the training-fold mean).

    Returns the filled predictions and a mask of the units the method answered.
    """
    pred = np.asarray(pred, dtype=np.float64)
    answered = np.isfinite(pred)
    return np.where(answered, pred, fallback), answered


def fit_affine(pred, ref) -> tuple[float, float]:
    """``(a, b)`` with ``ref ~ a + b * pred`` by least squares. A constant prediction gets
    ``b = 0`` and ``a = mean(ref)``."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(ref)
    p, r = pred[ok], ref[ok]
    if p.size == 0:
        return float("nan"), float("nan")
    if p.size < 2 or np.ptp(p) == 0:
        return float(r.mean()), 0.0
    b, a = np.polyfit(p, r, 1)
    return float(a), float(b)


def apply_affine(pred, ab: tuple[float, float]) -> np.ndarray:
    a, b = ab
    return a + b * np.asarray(pred, dtype=np.float64)


def cell_stats(pred, ref, subjects, answered=None, n_resamples: int = 2000, seed: int = 0) -> dict:
    """All statistics for one cell. ``pred`` must already have abstentions filled."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    subjects = np.asarray(subjects, dtype=object)
    answered = np.ones(pred.size, bool) if answered is None else np.asarray(answered, bool)
    d = pred - ref
    n = int(d.size)
    out = {"n_units": n, "n_subjects": int(pd.unique(subjects).size),
           "coverage": float(answered.mean()) if n else float("nan")}
    if n == 0:
        return {**out, **{k: float("nan") for k in ("mae", "mae_ci_low", "mae_ci_high", "bias", "loa_low",
                                                    "loa_high", "r", "diff_p2_5", "diff_p97_5")}}
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    lo, hi = cluster_bootstrap_ci(np.abs(d), subjects, n_resamples, seed)
    r = float(np.corrcoef(pred, ref)[0, 1]) if n > 1 and np.ptp(pred) > 0 and np.ptp(ref) > 0 else float("nan")
    return {**out, "mae": float(np.abs(d).mean()), "mae_ci_low": lo, "mae_ci_high": hi,
            "bias": float(d.mean()), "loa_low": float(d.mean() - 1.96 * sd), "loa_high": float(d.mean() + 1.96 * sd),
            "r": r, "diff_p2_5": float(np.percentile(d, 2.5)), "diff_p97_5": float(np.percentile(d, 97.5))}


def paired_difference(pred_a, pred_b, ref, subjects, n_resamples: int = 2000, seed: int = 0) -> dict:
    """MAE(A) - MAE(B) on the same units, with a subject-level bootstrap CI.

    Negative means A is closer to the reference.
    """
    ref = np.asarray(ref, dtype=np.float64)
    dd = np.abs(np.asarray(pred_a, float) - ref) - np.abs(np.asarray(pred_b, float) - ref)
    lo, hi = cluster_bootstrap_ci(dd, subjects, n_resamples, seed)
    return {"n_units": int(dd.size), "n_subjects": int(pd.unique(np.asarray(subjects, dtype=object)).size),
            "mae_difference": float(dd.mean()) if dd.size else float("nan"), "ci_low": lo, "ci_high": hi}
