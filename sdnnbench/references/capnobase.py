"""CapnoBase: the reference is the dataset's expert R-peaks (design D3, task 3.2).

This is the one dataset not on the hand-curated ECG peaks. The report lists, for every
record, the hand-curated SDNN beside the expert SDNN (artifact regions ignored, NN rule
applied), how many beats outside artifact regions differ by more than 20 ms, and the
reason for the choice.
"""

from __future__ import annotations

import numpy as np

from ..protocol.intervals import sdnn_from_beats

AGREE_MS = 0.5
MATCH_MS = 20.0

REASON = (
    "Reference = dataset expert R-peaks (ecg_peak_x_expert). Outside artifact regions, with the "
    "NN rule, hand-curated and expert SDNN agree within 0.5 ms in 39 of 42 records. In 0142, 0147 "
    "and 0329 they differ; the ECG at every disagreeing beat favours the expert marks (0147: several "
    "curated marks sit on the slope or T-wave after the QRS; 0329: the expert marks clean beats at "
    "410-480 s that the curated set lacks). The choice is made on the ECG trace, not on agreement "
    "with the PPG, so the PPG stays out of the answer key."
)


def _unmatched(a, b, regions) -> int:
    a, b = np.sort(a), np.sort(b)
    if b.size == 0:
        return int(a.size)
    j = np.clip(np.searchsorted(b, a), 1, b.size - 1)
    gap = np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[j]))
    inside = np.zeros(a.size, bool)
    for r0, r1 in regions:
        inside |= (a >= r0) & (a <= r1)
    return int(((gap > MATCH_MS) & ~inside).sum())


def report_row(rec, nn) -> dict:
    regs = rec.artifact_regions()
    hand, expert = rec.ecg_beats_ms, rec.ecg_beats_expert_ms
    s_hand = sdnn_from_beats(hand, regs, nn)
    s_exp = sdnn_from_beats(expert, regs, nn)
    return {
        "recording_id": rec.recording_id,
        "sdnn_hand_curated_ms": s_hand,
        "sdnn_expert_ms": s_exp,
        "difference_ms": s_hand - s_exp,
        "agree_within_0p5_ms": bool(abs(s_hand - s_exp) <= AGREE_MS),
        "hand_beats_without_expert_match": _unmatched(hand, expert, regs),
        "expert_beats_without_hand_match": _unmatched(expert, hand, regs),
        "n_hand": int(hand.size),
        "n_expert": int(expert.size),
    }
