"""Upslope timing, defined once (spec "Upslope timing is defined once").

A beat is timed at the maximum of the PPG's first derivative within the
``search_ms`` (protocol ``upslope.search_ms``, 350 ms) before the beat's systolic
peak, refined to sub-sample precision with a parabola through the derivative.

The systolic peak is first located on the uniform grid: the grid maximum within
``repeak_ms`` (60 ms) of the given beat time. For curated beats that moves a peak
stored at a native sample onto the grid's own maximum; for a detector's peaks, found
on the same grid, it is normally the same sample.

The function works on each contiguous (finite) stretch of the grid separately and
never searches across a gap; near a stretch's start the search window is cut at the
stretch's second sample. This is the procedure behind the measured re-timed curated
beats (``reference-scripts/hand_anchored.py``, ``retime``).
"""

from __future__ import annotations

import numpy as np

from ..records.resample import GridSignal

REPEAK_MS = 60.0


def finite_runs(x: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    """Index ranges ``[(i0, i1), ...]`` (``i1`` exclusive) of consecutive finite samples."""
    ok = np.isfinite(np.asarray(x, dtype=np.float64))
    if not ok.any():
        return []
    d = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_len]


def parabolic_offset(y: np.ndarray, j: int) -> float:
    """Sub-sample offset (in samples, within ±0.5) of the extremum at ``y[j]``."""
    y0, y1, y2 = y[j - 1], y[j], y[j + 1]
    den = y0 - 2.0 * y1 + y2
    return float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den != 0 else 0.0


def _retime_run(t: np.ndarray, x: np.ndarray, beats: np.ndarray, rate_hz: float, search_ms: float,
                repeak_ms: float) -> tuple[list[float], list[float]]:
    step = 1000.0 / rate_hz
    n = x.size
    dx = np.gradient(x)
    r = int(round(repeak_ms * rate_hz / 1000.0))
    s = int(search_ms * rate_hz / 1000.0)
    peaks, ups = [], []
    for tp in beats:
        if tp < t[0] or tp > t[-1]:
            continue
        p = int(round((tp - t[0]) / step))
        a, b = max(p - r, 1), min(p + r + 1, n - 1)
        if b <= a:
            continue
        q = a + int(np.argmax(x[a:b]))
        if 1 <= q < n - 1:
            peaks.append(t[q] + parabolic_offset(x, q) * step)
        lo = max(q - s, 1)
        if q - lo < 2:
            continue
        j = lo + int(np.argmax(dx[lo:q]))
        if 1 <= j < n - 1:
            ups.append(t[j] + parabolic_offset(dx, j) * step)
    return peaks, ups


def retime(grid: GridSignal, beats_ms, search_ms: float = 350.0,
           repeak_ms: float = REPEAK_MS) -> tuple[np.ndarray, np.ndarray]:
    """``(peak_ms, upslope_ms)``: each beat re-found as the grid's systolic peak, and
    timed on the upslope. Beats outside every finite stretch are dropped."""
    beats = np.sort(np.asarray(beats_ms, dtype=np.float64))
    t, x = np.asarray(grid.t_ms, dtype=np.float64), np.asarray(grid.x, dtype=np.float64)
    P, U = [], []
    for i0, i1 in finite_runs(x, min_len=3):
        tt, xx = t[i0:i1], x[i0:i1]
        inside = beats[(beats >= tt[0]) & (beats <= tt[-1])]
        if inside.size:
            p, u = _retime_run(tt, xx, inside, grid.rate_hz, search_ms, repeak_ms)
            P += p
            U += u
    return np.sort(np.asarray(P, dtype=np.float64)), np.sort(np.asarray(U, dtype=np.float64))


def upslope_times(grid: GridSignal, beats_ms, search_ms: float = 350.0, repeak_ms: float = REPEAK_MS) -> np.ndarray:
    """Beat times (ms) on the upslope: max first derivative within ``search_ms`` before
    each beat's systolic peak, parabolic sub-sample refinement."""
    return retime(grid, beats_ms, search_ms, repeak_ms)[1]
