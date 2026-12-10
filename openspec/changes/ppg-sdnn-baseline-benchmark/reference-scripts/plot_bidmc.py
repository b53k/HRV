"""BIDMC records proposed for re-anchoring: automatic vs hand-corrected vs re-anchored R-peaks.
Read-only on the repo. One PNG per record."""
import sys, os, warnings
os.environ["MPLBACKEND"] = "Agg"; warnings.simplefilter("ignore")
REPO = "/Users/bipin/Documents/Projects/HRV"; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/preprocess_external_data")
import numpy as np, matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view as swv
from src.metrics import compute_rr_intervals
import visualize_updated as vu

C_HAND, C_AUTO, C_ANCH, C_PPG = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

def woody(x, t, e, search_ms=250, tpl_ms=100, iters=4):
    """Re-time each labelled beat onto the record's common QRS template (ECG derivative). Beat membership unchanged."""
    dt = float(np.median(np.diff(t[:500]))); rrmed = float(np.median(np.diff(e)))
    h = int(round(min(search_ms, 0.40 * rrmed) / dt)); L = int(round(tpl_ms / dt))
    d = np.convolve(np.gradient(x), np.ones(3) / 3, "same")
    idx = np.searchsorted(t, e); ok = (idx > h + L + 1) & (idx < len(x) - h - L - 2); ii = idx[ok]
    seg = np.stack([d[i - h - L:i + h + L + 1] for i in ii])
    xs = np.stack([x[i - h:i + h + 1] for i in ii]); base = np.median(xs, 1, keepdims=True)
    shift = np.abs(xs - base).argmax(1) - h
    win = swv(seg, 2 * L + 1, axis=1)
    for _ in range(iters):
        tpl = np.median(np.stack([win[k, s + h] for k, s in enumerate(shift)]), 0); tpl -= tpl.mean()
        shift = (win @ tpl).argmax(1) - h
    out = e.copy(); out[ok] = e[ok] + shift * dt
    return out

def sdnn(pk, regs):
    rr = compute_rr_intervals(np.sort(pk), regs); return float(np.std(rr, ddof=1)) if len(rr) > 1 else np.nan

def rr_series(pk, regs):
    pk = np.sort(pk); rr = np.diff(pk); mid = pk[1:]
    keep = np.ones(len(rr), bool)
    for a, b in regs: keep &= ~((pk[:-1] <= b) & (pk[1:] >= a))
    return mid[keep] / 1000.0, rr[keep]

def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)

for rec in ["bidmc_15", "bidmc_27", "bidmc_31", "bidmc_32", "bidmc_44"]:
    d = vu.load("bidmc", rec); E, P = d["panels"][0], d["panels"][1]
    t = E["t"] * 1000.0; x = np.asarray(E["x"], float)
    hand = np.sort(t[E["peaks"]]); auto = np.sort(t[E["auto"]]); anch = np.sort(woody(x, t, hand))
    tp = P["t"] * 1000.0; ppg = np.sort(tp[P["peaks"]])
    regs = [(a * 1000, b * 1000) for a, b, _ in E["regions"]] + [(a * 1000, b * 1000) for a, b, _ in P["regions"]]
    s = {k: sdnn(v, regs) for k, v in (("auto", auto), ("hand", hand), ("anch", anch), ("ppg", ppg))}
    # zoom: 8 s window with the most hand-vs-auto or hand-vs-anchored disagreements (>20 ms)
    def nearest_gap(a, b):
        j = np.clip(np.searchsorted(b, a), 1, len(b) - 1); return np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[j]))
    dv = anch - hand; dv = dv - np.median(dv)
    flag = (nearest_gap(hand, auto) > 20) | (np.abs(dv) > 20)
    W = 8000.0; starts = np.arange(t[0], t[-1] - W, 1000.0)
    edit = nearest_gap(hand, auto) > 20; rel = np.abs(dv) > 20
    def best(f):
        cnt = np.array([np.sum(f & (hand >= a0) & (hand < a0 + W)) for a0 in starts])
        return (starts[int(np.argmax(cnt))], int(cnt.max())) if cnt.max() > 0 else (None, 0)
    zE, _ = best(edit); zR, _ = best(rel)
    if zR is None:   # nothing re-anchoring changes: show the longest interval instead
        i = int(np.argmax(np.diff(hand))); zR = max(t[0], hand[i] - W / 2)
    n_moved = int(edit.sum()); n_reanch = int(rel.sum()); off = float(np.median(anch - hand))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 10.5), gridspec_kw={"height_ratios": [1, 1, 1]})
    fig.patch.set_facecolor("white")
    for lab, pk, c in (("PPG pulse intervals (your hand-corrected PPG peaks)", ppg, C_PPG),
                       ("Automatic R-peaks (before your edits)", auto, C_AUTO),
                       ("Your hand-corrected R-peaks (current label)", hand, C_HAND),
                       ("Re-anchored on the QRS (what the plan would use)", anch, C_ANCH)):
        tt, rr = rr_series(pk, regs); ax1.plot(tt, rr, color=c, lw=1.3 if c != C_PPG else 1.1, label=lab, alpha=0.95 if c != C_PPG else 0.8)
    for a0, b0 in regs: ax1.axvspan(a0 / 1000, b0 / 1000, color="#f0f0f0", lw=0, zorder=0)
    if zE is not None: ax1.axvspan(zE / 1000, (zE + W) / 1000, color="#dbe9fa", lw=0, zorder=0)
    ax1.axvspan(zR / 1000, (zR + W) / 1000, color="#d6f3ec", lw=0, zorder=0)
    ax1.set_ylabel("R-R / pulse interval (ms)", fontsize=9, color=TEXT2); ax1.set_xlabel("time (s)", fontsize=9, color=TEXT2)
    ax1.set_title("A. Whole record: beat-to-beat intervals.  Grey bands = artifact regions; light blue = zoom B; light green = zoom C", fontsize=9.5, color=TEXT, loc="left")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, edgecolor=GRID, ncol=2); style(ax1)

    def zoom(ax, z0, title):
        z1 = z0 + W; m = (t >= z0) & (t <= z1); ax.plot(t[m] / 1000, x[m], color="#4a4a4a", lw=1.0, zorder=1)
        span = np.ptp(x[m])
        for pk, c, mk, lab, off_ in ((auto, C_AUTO, "o", "Automatic", 0.12), (hand, C_HAND, "x", "Your hand-corrected", 0.0), (anch, C_ANCH, "^", "Re-anchored", -0.12)):
            sel = pk[(pk >= z0) & (pk <= z1)]
            ax.scatter(sel / 1000, np.interp(sel, t, x) + off_ * span, s=70, color=c, marker=mk, label=lab, zorder=3,
                       edgecolor="white" if mk != "x" else None, linewidth=1)
        for a0, b0 in regs:
            if b0 > z0 and a0 < z1: ax.axvspan(max(a0, z0) / 1000, min(b0, z1) / 1000, color="#f0f0f0", lw=0, zorder=0)
        ax.set_xlim(z0 / 1000, z1 / 1000); ax.set_xlabel("time (s)", fontsize=9, color=TEXT2); ax.set_ylabel("ECG (lead II)", fontsize=9, color=TEXT2)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left"); ax.legend(loc="upper right", fontsize=8, frameon=True, edgecolor=GRID); style(ax)
    if zE is not None:
        zoom(ax2, zE, "B. 8 s where YOUR EDITS differ most from the automatic labels (markers offset vertically: automatic above, re-anchored below)")
    else:
        ax2.axis("off"); ax2.text(0.5, 0.5, "B. No beats in this record were edited by hand (>20 ms): your label equals the automatic one.",
                                  ha="center", va="center", fontsize=11, color=TEXT, transform=ax2.transAxes)
    zoom(ax3, zR, "C. 8 s where RE-ANCHORING differs most from your labels" + ("" if n_reanch else " (none do; showing the longest interval)"))
    fig.suptitle(f"{rec}    SDNN (ms):  automatic {s['auto']:.1f}   ·   your hand-corrected {s['hand']:.1f}   ·   re-anchored {s['anch']:.1f}   ·   PPG {s['ppg']:.1f}\n"
                 f"Your edits moved {n_moved} of {len(hand)} beats by >20 ms.  Re-anchoring would move {n_reanch} beats by >20 ms relative to the rest;\n"
                 f"it also shifts every beat by a constant {off:+.0f} ms (a different point on the same QRS), which does not change SDNN.",
                 fontsize=10.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{rec}.png", dpi=130); plt.close(fig)
    print(rec, {k: round(v, 1) for k, v in s.items()}, "moved_by_you>20ms:", n_moved, "re-anchor_moves>20ms(rel):", n_reanch, "const_shift:", round(off), "beats:", len(hand), len(auto))
