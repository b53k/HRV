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


# ------------------------------------------------------------------ evaluation units (task 4.1)

WHOLE = "whole"


def unit_name(length_s) -> str:
    return WHOLE if length_s is None else f"{int(length_s)}s"


def units_from_protocol(cfg: dict) -> tuple[str, list[str]]:
    """The primary unit and the declared sensitivity units, e.g. ``("120s", ["60s", "whole"])``."""
    w = cfg["window"]
    sens = [unit_name(s) for s in w["sensitivity_lengths_s"]]
    if w["whole_recording_sensitivity"]:
        sens.append(WHOLE)
    return unit_name(w["length_s"]), sens


def unit_length_s(unit: str) -> float | None:
    return None if unit == WHOLE else float(unit.rstrip("s"))


def unit_bounds(unit: str, end_ms: float, start_ms: float = 0.0) -> list[tuple[int, float, float]]:
    """``(index, a, b)`` for every unit of a recording.

    Fixed windows are non-overlapping, start at the recording start and cover it up to
    ``end_ms`` (the last one may be partial, and then fails the coverage test). The
    whole-recording unit is one unbounded window, so it holds every interval.
    """
    L = unit_length_s(unit)
    if L is None:
        return [(0, -np.inf, np.inf)]
    L *= 1000.0
    n = int(np.ceil((end_ms - start_ms) / L)) if end_ms > start_ms else 0
    return [(w, start_ms + w * L, start_ms + (w + 1) * L) for w in range(n)]


def in_unit(iv: Intervals, a: float, b: float) -> np.ndarray:
    """Intervals that belong to ``[a, b)``: both beats inside it."""
    return (iv.start_ms >= a) & (iv.end_ms < b)


def unit_values(cleaned, bounds) -> list[dict]:
    """SDNN and counts per unit from one :func:`~.intervals.clean` result.

    Used identically for reference and prediction: the NN rule has already run over the
    whole series, and each unit takes the intervals whose both beats lie inside it.
    """
    iv, keep = cleaned.iv, cleaned.keep
    out = []
    for w, a, b in bounds:
        inside = in_unit(iv, a, b)
        kept = inside & keep
        rr = iv.rr[kept]
        out.append({"window": w, "start_ms": a, "end_ms": b, "n_intervals": int(inside.sum()),
                    "n_intervals_nn": int(kept.sum()),
                    "nn_removed_fraction": float(1 - kept.sum() / inside.sum()) if inside.any() else np.nan,
                    "covered_ms": float(rr.sum()), "sdnn_ms": sdnn(rr)})
    return out


def keep_unit(unit: str, covered_ms: float, sdnn_ms: float, min_coverage: float) -> tuple[float, bool]:
    """Coverage of a unit and whether it is kept.

    Fixed windows: coverage = retained reference intervals / window length, kept if
    >= ``min_coverage``. Whole recordings (a sensitivity unit): coverage is reported
    against the recording length by the caller; every recording with a defined
    reference SDNN is kept, as in the measurements the golden numbers come from.
    """
    L = unit_length_s(unit)
    if L is None:
        return float("nan"), bool(np.isfinite(sdnn_ms))
    cov = covered_ms / (L * 1000.0)
    return cov, bool(cov >= min_coverage and np.isfinite(sdnn_ms))
