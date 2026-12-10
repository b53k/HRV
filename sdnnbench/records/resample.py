"""Timestamp-based resampling onto a uniform grid (task 2.3, protocol requirement
"PPG is placed on a uniform grid from its timestamps").

* Interpolation uses each sample's own timestamp, never its index at an assumed rate.
* Interpolation happens before any filtering.
* Raw lab PPG: PCHIP, then the project's Chebyshev-II 0.528-8 Hz band-pass
  (``src.filters.cheby2_bandpass``) at the grid rate, which is the signal's true rate.
* Public filtered PPG: cubic spline (it is already filtered).
* No interpolation across a gap longer than ``gap_ms``: the grid holds NaN there
  and the gap is returned as an exclusion region.

``src.resample.to_uniform_grid`` is deliberately not used: it interpolates linearly,
which flattens pulse upslopes (design D4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from src.filters import cheby2_bandpass

MIN_SEGMENT_MS = 1000.0
"""A run of samples shorter than this between two gaps is too short to interpolate
and band-pass; it is treated as part of the gap. It cannot hold a full pulse anyway."""


def _finite(t_ms, x):
    t_ms = np.asarray(t_ms, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(t_ms) & np.isfinite(x)
    t_ms, x = t_ms[ok], x[ok]
    # Strictly increasing timestamps: keep the first of any repeated stamp.
    keep = np.concatenate(([True], np.diff(t_ms) > 0)) if t_ms.size else np.zeros(0, bool)
    return t_ms[keep], x[keep]


def usable_segments(t_ms, gap_ms: float = 250.0, min_segment_ms: float = MIN_SEGMENT_MS):
    """Index ranges ``[(i0, i1), ...]`` (``i1`` exclusive) of contiguous samples.

    A new segment starts after any step longer than ``gap_ms``. Segments shorter than
    ``min_segment_ms`` are dropped (they become part of the surrounding gap).
    """
    t_ms = np.asarray(t_ms, dtype=np.float64)
    if t_ms.size == 0:
        return []
    brk = np.flatnonzero(np.diff(t_ms) > gap_ms)
    starts = np.concatenate(([0], brk + 1))
    ends = np.concatenate((brk + 1, [t_ms.size]))
    return [(int(a), int(b)) for a, b in zip(starts, ends)
            if b - a >= 2 and t_ms[b - 1] - t_ms[a] >= min_segment_ms]


def gap_regions(t_ms, gap_ms: float = 250.0, min_segment_ms: float = MIN_SEGMENT_MS):
    """Stretches between usable segments as ``(start_ms, end_ms)`` exclusion regions.

    Every step longer than ``gap_ms`` is a gap; a segment too short to use is folded
    into the gaps around it. Leading or trailing unusable stretches are included.
    """
    t_ms = np.asarray(t_ms, dtype=np.float64)
    if t_ms.size == 0:
        return []
    segs = usable_segments(t_ms, gap_ms, min_segment_ms)
    if not segs:
        return [(float(t_ms[0]), float(t_ms[-1]))]
    out = []
    if segs[0][0] > 0:
        out.append((float(t_ms[0]), float(t_ms[segs[0][0]])))
    for (_, b0), (a1, _) in zip(segs[:-1], segs[1:]):
        out.append((float(t_ms[b0 - 1]), float(t_ms[a1])))
    if segs[-1][1] < t_ms.size:
        out.append((float(t_ms[segs[-1][1] - 1]), float(t_ms[-1])))
    return out


@dataclass
class GridSignal:
    """PPG on a uniform grid. ``x`` is NaN wherever nothing was interpolated."""

    t_ms: np.ndarray
    x: np.ndarray
    rate_hz: float
    gaps: list[tuple[float, float]] = field(default_factory=list)
    segments: list[tuple[int, int]] = field(default_factory=list)   # grid index ranges


def to_grid(t_ms, x, rate_hz: float = 100.0, gap_ms: float = 250.0, method: str = "pchip",
            bandpass: bool = False, min_segment_ms: float = MIN_SEGMENT_MS) -> GridSignal:
    """Interpolate ``x`` sampled at ``t_ms`` onto ``t0 + k / rate_hz``.

    ``method``: ``"pchip"`` (raw lab PPG) or ``"cubic_spline"`` (public filtered PPG).
    ``bandpass``: apply ``src.filters.cheby2_bandpass`` at ``rate_hz`` to each
    interpolated segment, after interpolation.
    NaN samples are treated as missing; a missing stretch longer than ``gap_ms`` is a gap.
    """
    interp = {"pchip": PchipInterpolator, "cubic_spline": CubicSpline, "spline": CubicSpline}.get(method)
    if interp is None:
        raise ValueError(f"unknown interpolation method {method!r}")
    t, v = _finite(t_ms, x)
    step = 1000.0 / rate_hz
    if t.size < 2:
        return GridSignal(np.empty(0), np.empty(0), rate_hz, gap_regions(t, gap_ms, min_segment_ms), [])
    n = int(np.floor((t[-1] - t[0]) / step)) + 1
    grid_t = t[0] + np.arange(n) * step
    grid_x = np.full(n, np.nan)
    grid_segments = []
    for a, b in usable_segments(t, gap_ms, min_segment_ms):
        ts, xs = t[a:b], v[a:b]
        i0 = int(np.ceil((ts[0] - t[0]) / step - 1e-9))
        i1 = int(np.floor((ts[-1] - t[0]) / step + 1e-9)) + 1
        if i1 - i0 < 2:
            continue
        seg = interp(ts, xs)(grid_t[i0:i1])
        if bandpass:
            seg = cheby2_bandpass(seg, rate_hz)
        grid_x[i0:i1] = seg
        grid_segments.append((i0, i1))
    return GridSignal(grid_t, grid_x, rate_hz, gap_regions(t, gap_ms, min_segment_ms), grid_segments)
