"""GalaxyPPG chunk-boundary repair (design D3, task 3.3).

The curation script found R-peaks with NeuroKit2 in non-overlapping 300 s pieces of
each subject's whole-session ECG (``review_galaxy.ecg_peaks``). The detector cannot
place a beat right at a piece's edge, so a beat is sometimes missing at a boundary.

For each boundary inside a unit:
  1. find the reference interval spanning it; skip it if it touches any exclusion region;
  2. if it is at least 1.6x the local median interval, re-run the same detector
     (``nk.ecg_clean`` + ``nk.ecg_peaks``, then the same +-40 ms snap to the raw ECG
     maximum) on a 20 s window centred on the boundary;
  3. add each detected R that lies inside that interval, at least 300 ms from its
     neighbours (the curation's own minimum R-R).
Curated beats are never moved or removed.

Boundaries are placed from the unit's info file: ``alignment.*.t0_ms`` is the subject's
ECG start on the common clock, ``ecg_fs`` its measured rate; piece k starts at subject
sample ``k * int(300 * ecg_fs)``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..protocol.intervals import intervals

CHUNK_S = 300
WINDOW_S = 20.0
SEARCH_MS = 40.0          # review_galaxy.SEARCH_MS
MIN_RR_MS = 300.0         # review_galaxy.MIN_RR_MS
RATIO = 1.6
LOCAL_N = 5               # kept intervals on each side for the local median


def chunk_boundaries_ms(rec) -> list[float]:
    """Detection-piece boundaries inside the unit, on the record's (unit-relative) clock."""
    m = rec.meta
    fs = m["ecg_fs_info"]
    n = int(CHUNK_S * fs)
    i0 = int(round((m["ecg_t0_abs_ms"] - m["subject_ecg_t0_abs_ms"]) * fs / 1000.0))
    size = rec.ecg_t_ms.size
    out = []
    k = max(1, -(-i0 // n))
    while k * n - i0 < size:
        j = k * n - i0
        if j > 0:
            out.append(float(rec.ecg_t_ms[j]))
        k += 1
    return out


def detect_r(t_ms, x, fs: float) -> np.ndarray:
    """The curation detector on one window: NeuroKit2 R-peaks snapped to the raw maximum."""
    import neurokit2 as nk

    sr = int(round(fs))
    h = int(round(SEARCH_MS / 1000.0 * fs))
    if x.size < 2 * sr:
        return np.empty(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_peaks(nk.ecg_clean(x, sampling_rate=sr), sampling_rate=sr)
    idx = []
    for q in np.asarray(info["ECG_R_Peaks"], dtype=int):
        lo = max(q - h, 0)
        idx.append(lo + int(np.argmax(x[lo:q + h + 1])))
    return np.unique(np.asarray(t_ms)[np.asarray(idx, dtype=int)]) if idx else np.empty(0)


def repair(rec, beats_ms, regions):
    """Return (beats_ms with additions, [log entries], [unresolved boundary notes])."""
    beats = np.sort(np.asarray(beats_ms, dtype=np.float64))
    iv = intervals(beats, regions)
    rr = iv.rr
    added, log, unresolved = [], [], []
    fs = rec.meta["ecg_fs_info"]
    for b in chunk_boundaries_ms(rec):
        j = np.searchsorted(beats, b)
        if j == 0 or j == beats.size:
            continue
        t1, t2 = beats[j - 1], beats[j]
        k = np.flatnonzero(iv.start_ms == t1)
        if k.size == 0 or iv.end_ms[k[0]] != t2:
            continue                                   # interval touches an exclusion region
        k = int(k[0])
        neigh = np.concatenate((rr[max(k - LOCAL_N, 0):k], rr[k + 1:k + 1 + LOCAL_N]))
        if neigh.size < 3:
            continue
        local = float(np.median(neigh))
        if rr[k] < RATIO * local:
            continue
        m = (rec.ecg_t_ms >= b - WINDOW_S * 500) & (rec.ecg_t_ms <= b + WINDOW_S * 500)
        cand = detect_r(rec.ecg_t_ms[m], rec.ecg_x[m], fs)
        cand = cand[(cand > t1 + MIN_RR_MS) & (cand < t2 - MIN_RR_MS)]
        keep = []
        for c in cand:
            if not keep or c - keep[-1] >= MIN_RR_MS:
                keep.append(float(c))
        if not keep:
            unresolved.append({"boundary_ms": b, "interval_start_ms": t1, "interval_end_ms": t2,
                               "rr_ms": float(rr[k]), "local_median_ms": local})
            continue
        for c in keep:
            added.append(c)
            log.append({"action": "added", "original_ms": np.nan, "new_ms": c, "reason": "chunk-boundary",
                        "detail": f"boundary {b:.0f} ms; interval {t1:.0f}-{t2:.0f} ms "
                                  f"({rr[k]:.0f} ms = {rr[k] / local:.2f}x local median {local:.0f} ms)"})
    if added:
        beats = np.sort(np.concatenate((beats, added)))
    return beats, log, unresolved
