"""BIDMC fiducial re-anchoring (design D3, task 3.4).

In a few negative-QRS records the stored R-peak marks land on different points of the
QRS from beat to beat. For the listed records only, each stored beat is moved to the
same point on its own QRS by matching the record's QRS template on the ECG derivative
(Woody's method). Beat membership never changes: every stored beat is kept and moved
by at most min(250 ms, 40% of the record's median R-R).

Beats inside exclusion regions play no part: they neither shape the template nor move.

Separately, ECG stretches pinned at the amplifier rail (saturation) in bidmc_27
are added to the ECG exclusions, so a beat missed there is excluded rather than
invented.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REANCHOR = ("bidmc_15", "bidmc_27", "bidmc_31", "bidmc_32", "bidmc_44")
# bidmc_31 is not listed: its ECG never reaches a rail. Its one missed beat (8.44-9.86 s)
# sits on an ordinary, unclipped QRS; the stored beats are kept as they are and the
# record is flagged (user decision, task 3.4).
SATURATION_RECORDS = ("bidmc_27",)

SEARCH_MS = 250.0
SEARCH_FRAC_RR = 0.40
TEMPLATE_HALF_MS = 100.0
ITERATIONS = 4
SATURATION_MIN_MS = 200.0   # a rail run at least this long is a saturated stretch


def move_limit_ms(beats_ms, regions=()) -> float:
    """min(250 ms, 40% of the median R-R), the median taken over intervals outside regions."""
    from ..protocol.intervals import intervals

    rr = intervals(beats_ms, regions).rr
    rrmed = float(np.median(rr if rr.size else np.diff(np.sort(beats_ms))))
    return min(SEARCH_MS, SEARCH_FRAC_RR * rrmed)


def _in_regions(t, regions) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros(t.size, dtype=bool)
    for a, b in regions:
        out |= (t >= a) & (t <= b)
    return out


def reanchor(ecg_t_ms, ecg_x, beats_ms, regions=()):
    """Return (new_beats_ms, moved_mask). Same length and order as ``beats_ms``."""
    t = np.asarray(ecg_t_ms, dtype=np.float64)
    x = np.asarray(ecg_x, dtype=np.float64)
    e = np.sort(np.asarray(beats_ms, dtype=np.float64))
    dt = float(np.median(np.diff(t)))
    h = int(np.floor(move_limit_ms(e, regions) / dt + 1e-9))      # floor: never beyond the limit
    L = int(round(TEMPLATE_HALF_MS / dt))
    d = np.convolve(np.gradient(x), np.ones(3) / 3, "same")
    idx = np.searchsorted(t, e)
    ok = (idx > h + L + 1) & (idx < x.size - h - L - 2) & ~_in_regions(e, regions)
    out = e.copy()
    if ok.sum() < 3:
        return out, np.zeros(e.size, dtype=bool)
    ii = idx[ok]
    seg = np.stack([d[i - h - L:i + h + L + 1] for i in ii])
    xs = np.stack([x[i - h:i + h + 1] for i in ii])
    base = np.median(xs, axis=1, keepdims=True)
    shift = np.abs(xs - base).argmax(axis=1) - h              # start: dominant deflection
    win = sliding_window_view(seg, 2 * L + 1, axis=1)
    for _ in range(ITERATIONS):
        tpl = np.median(np.stack([win[k, s + h] for k, s in enumerate(shift)]), axis=0)
        tpl = tpl - tpl.mean()
        shift = (win @ tpl).argmax(axis=1) - h
    out[ok] = t[ii + shift]
    moved = np.zeros(e.size, dtype=bool)
    moved[ok] = shift != 0
    return out, moved


def saturated_stretches(ecg_t_ms, ecg_x, min_ms: float = SATURATION_MIN_MS):
    """Stretches where the ECG sits at its own maximum or minimum value (the rail)
    for at least ``min_ms``, as ``(start_ms, end_ms)``."""
    t = np.asarray(ecg_t_ms, dtype=np.float64)
    x = np.asarray(ecg_x, dtype=np.float64)
    out = []
    for rail in (np.max(x), np.min(x)):
        at = np.isclose(x, rail)
        edges = np.diff(np.concatenate(([0], at.astype(int), [0])))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if t[b - 1] - t[a] >= min_ms:
                out.append((float(t[a]), float(t[b - 1])))
    return sorted(out)
