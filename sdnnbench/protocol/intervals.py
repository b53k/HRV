"""The shared interval path: exclusions, NN rule, SDNN.

Intervals come from ``src.metrics.compute_rr_intervals``, which stays the single source
of interval logic: an interval is dropped if it touches any exclusion region. The NN
rule is one function, used for reference and prediction alike (group 4 adds the harness
around it; the reference build uses it now).

NN rule (protocol ``nn_rule``): keep intervals within [min_ms, max_ms] whose deviation
from the running median of ``median_length`` intervals is at most ``max_rel_deviation``
of that median. The running median is ``scipy.ndimage.median_filter`` over the
concatenated kept-interval series with ``mode=median_edge_mode`` (``"nearest"``), the
same edge handling as the measurement scripts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from src.metrics import compute_rr_intervals

DEFAULT_NN = {"min_ms": 250, "max_ms": 2000, "max_rel_deviation": 0.30,
              "median_length": 5, "median_edge_mode": "nearest"}


def _regions(regions) -> list[tuple[float, float]]:
    return sorted((float(a), float(b)) for a, b in regions)


@dataclass
class Intervals:
    """Kept intervals of a beat series: start and end beat times and their length (ms)."""

    start_ms: np.ndarray
    end_ms: np.ndarray

    @property
    def rr(self) -> np.ndarray:
        return self.end_ms - self.start_ms

    def __len__(self) -> int:
        return int(self.start_ms.size)

    def select(self, mask) -> "Intervals":
        return Intervals(self.start_ms[mask], self.end_ms[mask])


def intervals(beats_ms, regions=()) -> Intervals:
    """Intervals between consecutive beats that touch no region.

    Each pair is tested with ``compute_rr_intervals`` itself, so the rule cannot drift
    from the project's; the values equal ``compute_rr_intervals(beats, regions)``.
    """
    b = np.sort(np.asarray(beats_ms, dtype=np.float64))
    regs = _regions(regions)
    if b.size < 2:
        return Intervals(np.empty(0), np.empty(0))
    keep = np.array([len(compute_rr_intervals(b[i:i + 2], regs)) == 1 for i in range(b.size - 1)])
    return Intervals(b[:-1][keep], b[1:][keep])


def nn_keep(rr, nn: dict | None = None) -> np.ndarray:
    """Boolean mask of intervals that pass the NN rule."""
    nn = DEFAULT_NN if nn is None else nn
    rr = np.asarray(rr, dtype=np.float64)
    if rr.size == 0:
        return np.zeros(0, dtype=bool)
    med = median_filter(rr, size=int(nn["median_length"]), mode=nn["median_edge_mode"])
    return ((rr >= nn["min_ms"]) & (rr <= nn["max_ms"])
            & (np.abs(rr - med) <= nn["max_rel_deviation"] * med))


@dataclass
class Cleaned:
    """Output of :func:`clean`: the intervals left after exclusions and which pass the NN rule."""

    iv: Intervals
    keep: np.ndarray

    @property
    def removed_fraction(self) -> float:
        """Fraction of post-exclusion intervals the NN rule removed (NaN if none)."""
        return float(1.0 - self.keep.mean()) if self.keep.size else float("nan")


def clean(beats_ms, regions=(), nn: dict | None | bool = None) -> Cleaned:
    """The one interval path for reference and prediction (task 4.2).

    Exclusions (``src.metrics.compute_rr_intervals``, via :func:`intervals`), then the NN
    rule over the whole concatenated series. ``nn=False`` keeps every interval (the
    no-rule sensitivity analysis). Windowing happens after this, on the result.
    """
    iv = intervals(beats_ms, regions)
    if nn is False:
        return Cleaned(iv, np.ones(len(iv), dtype=bool))
    return Cleaned(iv, nn_keep(iv.rr, None if nn is True else nn))


def sdnn(rr) -> float:
    rr = np.asarray(rr, dtype=np.float64)
    return float(np.std(rr, ddof=1)) if rr.size >= 2 else float("nan")


def sdnn_from_beats(beats_ms, regions=(), nn: dict | None | bool = None) -> float:
    """SDNN of beats after exclusions; ``nn=False`` skips the NN rule."""
    rr = intervals(beats_ms, regions).rr
    if nn is False:
        return sdnn(rr)
    return sdnn(rr[nn_keep(rr, None if nn is True else nn)])
