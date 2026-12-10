"""HRV-Lab loader (task 2.1).

Discovery goes through ``src.exclusions.find_project_recordings`` (``Day_*`` cohort
allowlist plus the At-Home guard) and identity through ``src.identity.subject_id``.
Only the ``.npz`` files are opened. ``hrv_log.txt`` is read only by
:func:`logged_ecg_sdnn`, which exists to check the references against the log; it is
never a reference source. ``at-Home-sdnn.csv``, ``polarHRM.csv`` and anything under
``At_Home`` are refused.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from src.exclusions import assert_allowed, find_project_recordings
from src.identity import subject_id

from .. import REPO_ROOT
from . import Record
from .resample import gap_regions, usable_segments

LAB_ROOT = REPO_ROOT / "data" / "raw_data"
FORBIDDEN_NAMES = {"at-home-sdnn.csv", "polarhrm.csv"}
GAP_MS = 250.0


def _guard(path: Path) -> Path:
    assert_allowed(path)
    if path.name.lower() in FORBIDDEN_NAMES:
        raise PermissionError(f"refusing to read {path.name}")
    return path


def recording_id(npz: Path) -> str:
    """``Day_1_Mom/HRV102M/anticipatory`` for ``.../Day_1_Mom/HRV102M/anticipatory/x.npz``."""
    return "/".join(Path(npz).parts[-4:-1])


def lab_npz_files(root: Path = LAB_ROOT) -> list[Path]:
    return [_guard(p) for p in find_project_recordings(root)]


def _regions(arr) -> list[tuple[float, float]]:
    a = np.asarray(arr, dtype=np.float64)
    return [(float(s), float(e)) for s, e in a.reshape(-1, 2)] if a.size else []


def effective_rate_hz(t_ms, gap_ms: float = GAP_MS) -> float:
    """Samples per second over the contiguous stretches (gaps excluded)."""
    t_ms = np.asarray(t_ms, dtype=np.float64)
    segs = usable_segments(t_ms, gap_ms, min_segment_ms=0.0)
    n = sum(b - a - 1 for a, b in segs)
    dur = sum(t_ms[b - 1] - t_ms[a] for a, b in segs)
    return float(n / (dur / 1000.0)) if dur > 0 else float("nan")


def load_lab(root: Path = LAB_ROOT, gap_ms: float = GAP_MS, skipped: dict | None = None) -> Iterator[Record]:
    """Yield one record per lab recording with corrected ECG peaks and non-empty PPG."""
    for npz in lab_npz_files(root):
        with np.load(_guard(npz), allow_pickle=True) as d:
            if "corrected_peak_times_ecg" not in d.files:
                if skipped is not None:
                    skipped["no ECG peaks"] = skipped.get("no ECG peaks", 0) + 1
                continue
            t = np.asarray(d["time_ppg_masked"], dtype=np.float64)
            if t.size == 0:
                if skipped is not None:
                    skipped["empty PPG"] = skipped.get("empty PPG", 0) + 1
                continue
            x = np.asarray(d["ppg_masked"], dtype=np.float64)
            ppg_beats = np.sort(np.asarray(d["corrected_ppg_peak_times"], dtype=np.float64))
            ecg_beats = np.sort(np.asarray(d["corrected_peak_times_ecg"], dtype=np.float64))
            ecg_auto = np.sort(np.asarray(d["peak_times_ecg_masked"], dtype=np.float64))
            ecg_t = np.asarray(d["time_ecg_masked"], dtype=np.float64)
            ecg_x = np.asarray(d["ecg_masked"], dtype=np.float64)
            mask = _regions(d["mask_regions"])
        ecg_rate = (ecg_t.size - 1) / ((ecg_t[-1] - ecg_t[0]) / 1000.0) if ecg_t.size > 1 else float("nan")
        yield Record(
            dataset="HRV-Lab",
            recording_id=recording_id(npz),
            subject_id=subject_id(npz),
            native_rate_hz=effective_rate_hz(t, gap_ms),
            ppg_t_ms=t,
            ppg_x=x,
            ppg_is_filtered=False,
            ppg_beats_ms=ppg_beats,
            ecg_beats_ms=ecg_beats,
            # Mask regions were drawn on the PPG during curation; the project applies
            # them to the ECG too, and so does the reference. There are no separate
            # ECG regions. Gaps are PPG sampling gaps longer than gap_ms.
            exclusions={"ppg": mask, "ecg": [], "gap": gap_regions(t, gap_ms)},
            ecg_t_ms=ecg_t,
            ecg_x=ecg_x,
            ecg_rate_hz=float(ecg_rate),
            ecg_beats_auto_ms=ecg_auto,
            source_files=(Path(npz),),
            meta={"cohort": Path(npz).parts[-4], "condition": Path(npz).parts[-2]},
        )


def _last_finite(text: str, key: str):
    for raw in reversed(re.findall(rf"{re.escape(key)}:\s*(\S+)", text)):
        try:
            v = float(raw)
        except ValueError:
            continue
        if math.isfinite(v):
            return v
    return None


def logged_ecg_sdnn(recording: str, root: Path = LAB_ROOT) -> float | None:
    """Last finite ``ECG SDNN`` in a recording's ``hrv_log.txt`` (for checks only)."""
    log = _guard(Path(root) / recording / "hrv_log.txt")
    return _last_finite(log.read_text(), "ECG SDNN") if log.exists() else None


def all_logged_ecg_sdnn(recording: str, root: Path = LAB_ROOT) -> list[float]:
    """Every ``ECG SDNN`` value in the log, oldest first (for checks only)."""
    log = _guard(Path(root) / recording / "hrv_log.txt")
    out = []
    for raw in re.findall(r"ECG SDNN:\s*(\S+)", log.read_text()):
        try:
            out.append(float(raw))
        except ValueError:
            out.append(float("nan"))
    return out
