"""Shared signal helpers: contiguous segmentation and gap-aware SDNN.

SDNN itself is defined once, in ``src.metrics``; :func:`sdnn_ms` routes
through it so labels and predictions never use two different definitions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_rr_intervals, hrv_metrics  # noqa: E402

MAX_DROPOUT_MS = 250.0
"""Largest sample gap bridged by interpolation.

Below roughly half an inter-beat interval, so a bridged gap cannot conceal a
whole beat. Corpus-wide, 99.8% of gaps in the project's own PPG are single-sample
dropouts (~20 ms); the rest reach 63 s and must split the signal instead.
"""


def contiguous_segments(t_ms, max_dropout_ms: float = MAX_DROPOUT_MS):
    """Index ranges ``[(i0, i1), ...]`` between gaps larger than the threshold.

    Windows are cut from these segments rather than from the raw array, so no
    analysis window can straddle a removed region. Interpolating across a
    multi-second gap would fabricate a flat stretch, which destroys peak
    detection and biases SDNN downward.
    """
    t_ms = np.asarray(t_ms, dtype=np.float64)
    if t_ms.size < 2:
        return [(0, t_ms.size)] if t_ms.size else []

    dt = np.diff(t_ms)
    step = float(np.median(dt))
    breaks = np.flatnonzero(dt - step > max_dropout_ms)

    segments, start = [], 0
    for b in breaks:
        segments.append((start, int(b) + 1))
        start = int(b) + 1
    segments.append((start, t_ms.size))
    return [(a, b) for a, b in segments if b - a >= 2]


def gaps_as_regions(t_ms, max_dropout_ms: float = MAX_DROPOUT_MS):
    """Data gaps expressed as ``(start_ms, end_ms)`` exclusion regions.

    Lets a gap in the ECG series be treated exactly like an operator-removed
    region when forming RR intervals.
    """
    t_ms = np.asarray(t_ms, dtype=np.float64)
    if t_ms.size < 2:
        return []
    dt = np.diff(t_ms)
    step = float(np.median(dt))
    idx = np.flatnonzero(dt - step > max_dropout_ms)
    return [(float(t_ms[i]), float(t_ms[i + 1])) for i in idx]


def rr_intervals_ms(peak_times_ms, exclude_regions=()) -> np.ndarray:
    """RR intervals in ms, dropping any interval spanning an excluded region."""
    peak_times_ms = np.asarray(peak_times_ms, dtype=np.float64)
    if peak_times_ms.size < 2:
        return np.empty(0)
    regions = [tuple(map(float, r)) for r in np.asarray(
        list(exclude_regions), dtype=np.float64).reshape(-1, 2)] if len(exclude_regions) else []
    return np.asarray(compute_rr_intervals(peak_times_ms, regions), dtype=np.float64)


def sdnn_ms(peak_times_ms, exclude_regions=(), min_intervals: int = 4) -> float:
    """SDNN in ms from peak times, or ``nan`` when too few valid intervals.

    Delegates to ``src.metrics.hrv_metrics`` so there is exactly one definition
    of SDNN in the project.
    """
    rr = rr_intervals_ms(peak_times_ms, exclude_regions)
    if rr.size < min_intervals:
        return float("nan")
    _, sdnn, _, _ = hrv_metrics(rr)
    return float(sdnn)


SNAP_MS = 100.0
"""Search half-width when moving a peak onto the filtered signal's maximum.

Zero-phase filtering adds no lag, but reshaping the pulse moves its maximum:
on CapnoBase and BIDMC the filtered peak sits a median 8-17 ms from the raw one
(IQR ~16 ms), varying beat to beat. 100 ms covers that while staying under
half the shortest RR interval (300 ms at 200 bpm), so a peak cannot jump beats.
"""


def snap_to_max(x, idx, fs, half_ms: float = SNAP_MS) -> np.ndarray:
    """Move each peak index to the local maximum of ``x`` within ``half_ms``.

    Used to carry peaks annotated or detected on a raw signal onto the filtered
    signal a method actually sees, keeping which beats exist unchanged.
    """
    x = np.asarray(x, dtype=np.float64)
    half = max(1, int(round(half_ms / 1000.0 * fs)))
    out = []
    for p in np.asarray(idx, dtype=np.int64):
        lo, hi = max(p - half, 0), min(p + half + 1, x.size)
        out.append(lo + int(np.argmax(x[lo:hi])) if hi > lo else p)
    return np.asarray(out, dtype=np.int64)
