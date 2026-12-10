"""HRV-Lab review list (design D3, task 3.5): flag only, never change.

A recording is flagged when its reference has intervals outside the exclusion regions
that fail the NN rule. Each failing interval gets a suspected cause from its R-R pattern
and the ECG waveform around it:

label error (for manual review in the correction GUI)
    missed beat     - an unlabelled QRS-sized deflection inside a long interval
    displaced label - a label far (>50 ms) from where it usually sits on its beat, or on
                      a low-energy wave
    extra beat      - two short intervals that sum to one
    long-then-short - a long interval followed by a short one summing to two
physiological-looking (ectopy / pause)
    premature beat + compensatory pause, a pause with nothing inside, an abrupt change

The waveform evidence uses the ECG stored in the ``.npz`` (``ecg_masked``), band-passed
8-40 Hz per contiguous stretch.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..protocol.intervals import intervals, nn_keep

LABEL_ERROR_KINDS = ("missed beat", "displaced label", "extra beat", "long-then-short")
QRS_BAND_HZ = (8.0, 40.0)


def segment_ids(beats_ms, kept_start_ms) -> np.ndarray:
    """Contiguous-run id for each kept interval: a new run starts after any dropped interval."""
    b = np.sort(np.asarray(beats_ms, dtype=np.float64))
    pos = np.searchsorted(b, kept_start_ms)
    return np.concatenate(([0], np.cumsum(np.diff(pos) != 1))) if pos.size else np.zeros(0, int)


def segment_local_median(rr, seg, k: int = 5) -> np.ndarray:
    """Median of k intervals around each one, the window kept inside its own run."""
    out = np.empty(rr.size)
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        x = rr[idx]
        n = x.size
        for j in range(n):
            if n <= k:
                out[idx[j]] = np.median(x)
            else:
                lo = min(max(j - k // 2, 0), n - k)
                out[idx[j]] = np.median(x[lo:lo + k])
    return out


def failing(rr, seg, nn, median: str = "protocol"):
    """(fail mask, local median) under the protocol NN rule, or with the median kept
    inside each contiguous run (``median="segment"``)."""
    if median == "protocol":
        from scipy.ndimage import median_filter
        lm = median_filter(rr, size=int(nn["median_length"]), mode=nn["median_edge_mode"]) if rr.size else rr
        return ~nn_keep(rr, nn), lm
    lm = segment_local_median(rr, seg, int(nn["median_length"]))
    ok = (rr >= nn["min_ms"]) & (rr <= nn["max_ms"]) & (np.abs(rr - lm) <= nn["max_rel_deviation"] * lm)
    return ~ok, lm


def _qrs_energy(rec):
    """|8-40 Hz band-passed ECG| on the stored ECG, filtered per contiguous stretch."""
    t, x = rec.ecg_t_ms, rec.ecg_x
    fs = rec.ecg_rate_hz
    sos = butter(2, QRS_BAND_HZ, btype="bandpass", fs=fs, output="sos")
    out = np.zeros_like(x)
    brk = np.concatenate(([0], np.flatnonzero(np.diff(t) > 250) + 1, [t.size]))
    for a, b in zip(brk[:-1], brk[1:]):
        if b - a > 30:
            out[a:b] = np.abs(sosfiltfilt(sos, x[a:b]))
    return out, fs


def classify(rec, beats_ms, regions, nn, median: str = "protocol"):
    """Return a list of suspect intervals (dicts), empty if the recording passes."""
    beats = np.sort(np.asarray(beats_ms, dtype=np.float64))
    iv = intervals(beats, regions)
    rr = iv.rr
    if rr.size == 0:
        return []
    seg = segment_ids(beats, iv.start_ms)
    fail, lm = failing(rr, seg, nn, median)
    if not fail.any():
        return []
    ah, fs = _qrs_energy(rec)
    t = rec.ecg_t_ms
    idx = np.clip(np.searchsorted(t, beats), 0, t.size - 1)
    w4, w40, w150 = round(0.031 * fs), round(0.31 * fs), round(0.15 * fs)
    amp = np.array([ah[max(i - w4, 0):i + w4 + 1].max() for i in idx])
    off = np.array([-(np.argmax(ah[max(i - w40, 0):min(i + w40 + 1, ah.size)]) - (i - max(i - w40, 0)))
                    for i in idx]) * 1000.0 / fs
    # typical QRS amplitude and label offset from beats outside the exclusion regions only
    outside = np.ones(beats.size, dtype=bool)
    for r0, r1 in regions:
        outside &= ~((beats >= r0) & (beats <= r1))
    ref = outside if outside.any() else np.ones(beats.size, dtype=bool)
    qamp = float(np.median(amp[ref]))
    displaced = (np.abs(off - np.median(off[ref])) > 50) | (amp < 0.4 * qamp)
    auto = rec.ecg_beats_auto_ms if rec.ecg_beats_auto_ms is not None else np.empty(0)
    hand = np.array([np.min(np.abs(auto - b)) > 1e-6 if auto.size else True for b in beats])
    rows = []
    for i in np.flatnonzero(fail):
        k = int(np.searchsorted(beats, iv.start_ms[i]))
        r = rr[i] / lm[i]
        nxt = rr[i + 1] / lm[i] if i + 1 < rr.size and seg[i + 1] == seg[i] else np.nan
        prv = rr[i - 1] / lm[i] if i > 0 and seg[i - 1] == seg[i] else np.nan
        a, b = idx[k] + w150, idx[k + 1] - w150
        inner = float(ah[a:b].max() / qamp) if b > a else np.nan
        disp = bool(displaced[k] or displaced[k + 1])
        if r >= 1.3:
            if np.isfinite(inner) and inner >= 0.6:
                kind = "missed beat"
            elif disp:
                kind = "displaced label"
            elif np.isfinite(prv) and prv < 0.8 and 1.8 <= r + prv <= 2.2:
                kind = "premature beat + compensatory pause"
            elif np.isfinite(nxt) and nxt < 0.8 and 1.8 <= r + nxt <= 2.2:
                kind = "long-then-short"
            else:
                kind = "pause / abrupt slowing"
        else:
            if disp:
                kind = "displaced label"
            elif any(np.isfinite(o) and o < 0.8 and 0.8 <= r + o <= 1.2 for o in (nxt, prv)):
                kind = "extra beat"
            elif np.isfinite(nxt) and nxt > 1.2 and 1.8 <= r + nxt <= 2.2:
                kind = "premature beat + compensatory pause"
            elif np.isfinite(prv) and prv > 1.2 and 1.8 <= r + prv <= 2.2:
                kind = "long-then-short"
            else:
                kind = "premature beat / abrupt speeding"
        rows.append({
            "start_ms": float(iv.start_ms[i]), "end_ms": float(iv.end_ms[i]), "rr_ms": float(rr[i]),
            "local_median_ms": float(lm[i]), "ratio": float(r), "prev_ratio": float(prv), "next_ratio": float(nxt),
            "inner_qrs_ratio": inner, "displaced_label": disp, "hand_edited": bool(hand[k] or hand[k + 1]),
            "kind": kind, "cause": "label error" if kind in LABEL_ERROR_KINDS else "ectopy/pause",
        })
    return rows
