"""Uniform-grid resampling to a dataset's nominal integer rate (design D11).

Two reasons this exists:

1. NeuroKit2's ``charlton`` / ``charlton2024`` (MSPTDfast) detectors raise
   ``TypeError`` unless ``sampling_rate`` is a Python ``int`` - even ``100.0``
   fails - so a float rate cannot be passed through.
2. Several corpora are not uniformly sampled. The project's own Bangle PPG has
   instantaneous rates spanning 45.45-50 Hz around a 47.6 Hz median, so there is
   no single true rate to declare; rounding it while leaving samples on their
   original irregular grid would apply a time-base error to every interval and
   bias SDNN directly.

Each dataset is resampled to **its own** nominal integer rate, never to a shared
rate: the per-dataset sampling rate is the experimental variable behind the
robustness argument and must be preserved.
"""

from __future__ import annotations

import numpy as np

NOMINAL_FS = {
    "hrv_pin": 48,
    "galaxy_ppg": 25,
    "galaxy_ppg_e4": 64,
    "bidmc": 125,
    "mimic_perform": 125,
    "capnobase": 300,
}
"""Nominal integer rate per logical dataset."""


def estimate_fs(t_ms: np.ndarray) -> float:
    """Native sampling rate in Hz from timestamps in milliseconds."""
    t_ms = np.asarray(t_ms, dtype=np.float64)
    if t_ms.size < 2:
        raise ValueError("need >= 2 timestamps to estimate a sampling rate")
    dt = np.diff(t_ms)
    dt = dt[dt > 0]
    if dt.size == 0:
        raise ValueError("timestamps are non-increasing")
    return 1000.0 / float(np.median(dt))


def to_uniform_grid(t_ms: np.ndarray, x: np.ndarray, fs: int):
    """Resample ``x`` sampled at times ``t_ms`` onto a uniform ``fs`` Hz grid.

    Linear interpolation is used. For a band-limited pulse wave already filtered
    to <= 8 Hz, the resampling ratio here is near 1 (e.g. 47.6 -> 48 Hz), so
    interpolation error is far below the peak-timing jitter under study.

    Returns ``(t_uniform_ms, x_uniform)``.
    """
    if not isinstance(fs, (int, np.integer)) or isinstance(fs, bool):
        raise TypeError(f"fs must be int, got {type(fs).__name__}")

    t_ms = np.asarray(t_ms, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if t_ms.shape != x.shape:
        raise ValueError(f"timestamp/signal length mismatch: {t_ms.shape} vs {x.shape}")
    if t_ms.size < 2:
        raise ValueError("need >= 2 samples to resample")

    order = np.argsort(t_ms, kind="stable")
    t_ms, x = t_ms[order], x[order]
    keep = np.concatenate(([True], np.diff(t_ms) > 0))
    t_ms, x = t_ms[keep], x[keep]

    step_ms = 1000.0 / fs
    n = int(np.floor((t_ms[-1] - t_ms[0]) / step_ms)) + 1
    t_uniform = t_ms[0] + np.arange(n, dtype=np.float64) * step_ms
    return t_uniform, np.interp(t_uniform, t_ms, x)


def gap_mask(t_uniform_ms: np.ndarray, removed_regions, ) -> np.ndarray:
    """Boolean mask, True where a uniform-grid sample falls in a removed region.

    Removed regions are time ranges the operator excised as unusable; intervals
    spanning them must not become RR intervals.
    """
    mask = np.zeros(t_uniform_ms.shape, dtype=bool)
    for lo, hi in np.asarray(removed_regions, dtype=np.float64).reshape(-1, 2):
        mask |= (t_uniform_ms >= lo) & (t_uniform_ms <= hi)
    return mask
