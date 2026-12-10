"""Fixed evaluation windows (design D4).

Non-overlapping windows of ``length_s`` start at the recording start (0 ms on the
reference clock). An interval belongs to a window if both of its beats fall inside it.
Coverage = sum of the window's retained reference intervals (after exclusions and the
NN rule) / window length; a window is kept if coverage >= ``min_coverage``.

The reference build uses this for its window SDNN table; the harness (group 4) reuses it.
"""

from __future__ import annotations

import numpy as np

from .intervals import Intervals, sdnn


def window_rows(iv: Intervals, keep: np.ndarray, end_ms: float, length_s: float,
                min_coverage: float, start_ms: float = 0.0) -> list[dict]:
    L = float(length_s) * 1000.0
    rows = []
    n = int(np.ceil((end_ms - start_ms) / L)) if end_ms > start_ms else 0
    for w in range(n):
        a, b = start_ms + w * L, start_ms + (w + 1) * L
        inside = (iv.start_ms >= a) & (iv.end_ms < b)
        kept = inside & keep
        rr = iv.rr[kept]
        cov = float(rr.sum() / L)
        rows.append({"window": w, "start_ms": a, "end_ms": b, "n_intervals": int(inside.sum()),
                     "n_intervals_nn": int(kept.sum()), "coverage": cov, "sdnn_ms": sdnn(rr),
                     "kept": bool(cov >= min_coverage)})
    return rows
