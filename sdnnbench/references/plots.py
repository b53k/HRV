"""Review figures for the reference repairs. Written under ``ref-vN/review/``."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..protocol.intervals import intervals, sdnn  # noqa: E402

C_CUR, C_NEW, C_AUTO, C_ECG = "#257de0", "#00a37a", "#f47230", "#3a3a3a"
GRID, TEXT2, SHADE = "#e6e6e6", "#666666", "#e9e9e9"


def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _shade(ax, regions, a, b, scale=1000.0):
    for r0, r1 in regions:
        if r1 > a and r0 < b:
            ax.axvspan(max(r0, a) / scale, min(r1, b) / scale, color=SHADE, lw=0, zorder=0)


def galaxy_added_beat(path: Path, rec, beat_ms: float, boundary_ms: float, curated, devices: str, detail: str):
    """ECG +-4 s around one added beat: curated beats, the added beat, the chunk boundary."""
    a, b = beat_ms - 4000, beat_ms + 4000
    m = (rec.ecg_t_ms >= a) & (rec.ecg_t_ms <= b)
    t, x = rec.ecg_t_ms[m], rec.ecg_x[m]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    _shade(ax, rec.all_exclusions(), a, b)
    ax.plot(t / 1000, x, color=C_ECG, lw=0.9)
    sel = curated[(curated >= a) & (curated <= b)]
    ax.plot(sel / 1000, np.interp(sel, rec.ecg_t_ms, rec.ecg_x), "x", color=C_CUR, ms=8, mew=2, label="curated R-peaks")
    ax.plot([beat_ms / 1000], [np.interp(beat_ms, rec.ecg_t_ms, rec.ecg_x)], "^", color=C_NEW, ms=11,
            mec="white", label="added (chunk-boundary)")
    ax.axvline(boundary_ms / 1000, color=C_AUTO, ls="--", lw=1, label="300 s detection boundary")
    ax.set_xlim(a / 1000, b / 1000)
    ax.set_xlabel("time in unit (s)", fontsize=9, color=TEXT2)
    ax.set_title(f"{rec.recording_id}  ({devices})  added beat at {beat_ms / 1000:.2f} s\n{detail}", fontsize=9.5, loc="left")
    ax.legend(fontsize=8, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _rr_series(beats, regions):
    iv = intervals(beats, regions)
    return iv.end_ms / 1000, iv.rr


def bidmc_reanchor(path: Path, rec, curated, anchored, moved, regions, added_regions, sdnn_vals: dict, limit_ms: float):
    """Whole-record interval series, then the 8 s where re-anchoring moved beats most."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5))
    auto = rec.ecg_beats_auto_ms if rec.ecg_beats_auto_ms is not None else np.empty(0)
    for lab, pk, c in (("automatic R-peaks", auto, C_AUTO), ("curated R-peaks", curated, C_CUR),
                       ("re-anchored (reference)", anchored, C_NEW)):
        if pk.size > 1:
            tt, rr = _rr_series(pk, regions)
            ax1.plot(tt, rr, color=c, lw=1.2, label=lab)
    _shade(ax1, regions, -np.inf, np.inf)
    for r0, r1 in added_regions:
        ax1.axvspan(r0 / 1000, r1 / 1000, color="#f6d7b0", lw=0, zorder=0)
    ax1.set_ylabel("R-R (ms)", fontsize=9, color=TEXT2)
    ax1.set_title("A. Whole record. Grey = exclusions; orange = saturated stretches added by the build", fontsize=9.5, loc="left")
    ax1.legend(fontsize=8, loc="upper right")
    _style(ax1)
    shift = anchored - curated
    rel = np.where(moved, shift - (np.median(shift[moved]) if moved.any() else 0.0), 0.0)
    W = 8000.0
    starts = np.arange(rec.ecg_t_ms[0], rec.ecg_t_ms[-1] - W, 1000.0)
    cnt = [np.sum((np.abs(rel) > 20) & (curated >= s) & (curated < s + W)) for s in starts]
    z0 = starts[int(np.argmax(cnt))] if len(starts) else rec.ecg_t_ms[0]
    m = (rec.ecg_t_ms >= z0) & (rec.ecg_t_ms <= z0 + W)
    ax2.plot(rec.ecg_t_ms[m] / 1000, rec.ecg_x[m], color=C_ECG, lw=0.9)
    span = np.ptp(rec.ecg_x[m]) if m.any() else 1.0
    for pk, c, mk, lab, off in ((curated, C_CUR, "x", "curated", 0.1), (anchored, C_NEW, "^", "re-anchored", -0.1)):
        sel = pk[(pk >= z0) & (pk <= z0 + W)]
        ax2.scatter(sel / 1000, np.interp(sel, rec.ecg_t_ms, rec.ecg_x) + off * span, color=c, marker=mk, s=60, label=lab, zorder=3)
    _shade(ax2, regions, z0, z0 + W)
    ax2.set_xlim(z0 / 1000, (z0 + W) / 1000)
    ax2.set_xlabel("time (s)", fontsize=9, color=TEXT2)
    ax2.set_title("B. 8 s where re-anchoring moves beats most relative to the rest (markers offset: curated above, re-anchored below)",
                  fontsize=9.5, loc="left")
    ax2.legend(fontsize=8, loc="upper right")
    _style(ax2)
    fig.suptitle(f"{rec.recording_id}   SDNN, no NN rule: curated {sdnn_vals['curated_no_nn']:.1f} -> re-anchored "
                 f"{sdnn_vals['anchored_no_nn']:.1f} ms;   NN rule: {sdnn_vals['curated_nn']:.1f} -> {sdnn_vals['anchored_nn']:.1f} ms\n"
                 f"{len(curated)} beats before and after; largest move {np.max(np.abs(anchored - curated)):.0f} ms "
                 f"(limit {limit_ms:.0f} ms)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
