import sys, math, os
sys.path.insert(0, "/Users/bipin/Documents/Projects/HRV"); sys.path.insert(0, "/Users/bipin/Documents/Projects/HRV/preprocess_external_data")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import visualize_updated as vu
from src.metrics import compute_rr_intervals
from scipy.ndimage import median_filter

YOU, EXP, ECG, GRID, TEXT2, ART = "#257de0", "#f47230", "#3a3a3a", "#e6e6e6", "#6b6b6b", "#ececec"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)

def nn(rr):
    rr = np.asarray(rr, float); m = median_filter(rr, 5, mode="nearest")
    return rr[(rr >= 250) & (rr <= 2000) & (np.abs(rr - m) <= 0.3 * m)]
def sdnn(pk, regs): return float(np.std(nn(compute_rr_intervals(np.sort(pk), regs)), ddof=1))
def gap(a, b):
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1); return np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[j]))
def rr_series(pk, regs):
    pk = np.sort(pk); rr = np.diff(pk); keep = np.ones(len(rr), bool)
    for a, b in regs: keep &= ~((pk[:-1] <= b) & (pk[1:] >= a))
    return pk[1:][keep] / 1000, rr[keep]
def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)

for rec in ["0142", "0147", "0329"]:
    d = vu.load("capnobase", f"{rec}_8min"); E, P = d["panels"]
    t = E["t"] * 1000.0; x = np.asarray(E["x"], float)
    regs = [(a * 1000, b * 1000) for a, b, _ in E["regions"]] + [(a * 1000, b * 1000) for a, b, _ in P["regions"]]
    inart = lambda v: any(a <= v <= b for a, b in regs)
    yi, ei = np.sort(E["peaks"]), np.sort(E["auto"]); y, e = t[yi], t[ei]
    yo = np.array([v for v, g in zip(y, gap(y, e)) if g > 20 and not inart(v)])
    eo = np.array([v for v, g in zip(e, gap(e, y)) if g > 20 and not inart(v)])
    diffs = np.sort(np.concatenate([yo, eo])) / 1000
    # group differing spots into zoom windows (<=10 s each)
    groups = []
    for v in diffs:
        if groups and v - groups[-1][0] <= 8: groups[-1][1] = v
        else: groups.append([v, v])
    wins = [((a + b) / 2 - max(3.5, (b - a) / 2 + 1.5), (a + b) / 2 + max(3.5, (b - a) / 2 + 1.5)) for a, b in groups]
    s_you, s_exp = sdnn(y, regs), sdnn(e, regs)
    nz = len(wins); ncol = 1 if nz <= 3 else 2; nrow = math.ceil(nz / ncol)
    fig = plt.figure(figsize=(16, 3.6 + 2.6 * nrow))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1.25] + [1] * nrow, hspace=0.6, wspace=0.12)
    fig.suptitle(f"CapnoBase {rec}    ECG SDNN (artifact regions ignored, interval filter applied):  yours {s_you:.1f} ms  ·  expert {s_exp:.1f} ms\n"
                 f"Outside artifact regions: {len(yo)} of your beats have no expert beat within 20 ms; {len(eo)} expert beats have none of yours within 20 ms.  "
                 f"PPG deliberately not shown: the ECG alone decides.", x=0.01, ha="left", fontsize=11, y=0.995)
    ax = fig.add_subplot(gs[0, :]); style(ax)
    for a, b in regs: ax.axvspan(a / 1000, b / 1000, color=ART, zorder=0)
    for a, b in wins: ax.axvspan(a, b, color="#d6e6fb", zorder=0)
    tx, rx = rr_series(e, regs); ax.plot(tx, rx, color=EXP, lw=1.3, label="Expert R-peaks (dataset)")
    tx, rx = rr_series(y, regs); ax.plot(tx, rx, color=YOU, lw=1.3, label="Your R-peaks")
    ax.set_title("A. Beat-to-beat intervals, whole record.  Grey = artifact regions (ignored).  Light blue = the zooms below.", loc="left", fontsize=10)
    ax.set_xlabel("time (s)", fontsize=9, color=TEXT2); ax.set_ylabel("R-R interval (ms)", fontsize=9, color=TEXT2)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    for k, (a, b) in enumerate(wins):
        ax = fig.add_subplot(gs[1 + k // ncol, k % ncol]); style(ax)
        m = (t / 1000 >= a) & (t / 1000 <= b)
        for ra, rb in regs:
            if rb / 1000 > a and ra / 1000 < b: ax.axvspan(max(a, ra / 1000), min(b, rb / 1000), color=ART, zorder=0)
        ax.plot(t[m] / 1000, x[m], color=ECG, lw=0.9)
        lo, hi = np.nanmin(x[m]), np.nanmax(x[m]); r = hi - lo
        ty, te = hi + 0.12 * r, lo - 0.12 * r
        for pk, yy, c, mk, ls, lab in ((e, te, EXP, "o", "--", "Expert"), (y, ty, YOU, "x", ":", "Yours")):
            sel = pk[(pk / 1000 >= a) & (pk / 1000 <= b)] / 1000
            ax.vlines(sel, te, ty, colors=c, linestyles=ls, lw=0.8, alpha=0.7)
            ax.scatter(sel, np.full(len(sel), yy), color=c, marker=mk, s=40 if mk == "o" else 55, lw=1.6, zorder=3, label=lab)
        nyo = int(((yo / 1000 >= a) & (yo / 1000 <= b)).sum()); neo = int(((eo / 1000 >= a) & (eo / 1000 <= b)).sum())
        ax.set_title(f"{'BCDEFGHIJKLMNOP'[k]}. {a:.1f}–{b:.1f} s:  {nyo} only-yours, {neo} only-expert", loc="left", fontsize=9.5)
        ax.set_xlim(a, b); ax.set_ylim(te - 0.08 * r, ty + 0.08 * r)
        if k == 0: ax.legend(fontsize=8, loc="lower right", ncol=2, frameon=True)
    fig.savefig(f"{OUT}/capnobase_{rec}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    print(rec, f"yours {s_you:.1f} expert {s_exp:.1f}", "zooms:", [(round(a, 1), round(b, 1)) for a, b in wins])
