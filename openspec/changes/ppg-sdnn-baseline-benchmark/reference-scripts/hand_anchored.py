"""Keep the hand-corrected beats; only re-time each one on the upslope (max first derivative) of the
PPG resampled from timestamps to 100 Hz. No new manual work. Read-only on the repo."""
import sys, os, glob, re, warnings
import numpy as np, pandas as pd
os.environ.setdefault("MPLBACKEND", "Agg")
REPO = "/Users/bipin/Documents/Projects/HRV"; S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/preprocess_external_data"); sys.path.insert(0, S)
warnings.simplefilter("ignore")
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import cheby2, sosfiltfilt
from src.metrics import compute_rr_intervals
from lab_pipelines import segments, gaps, COHORTS
import visualize_updated as vu
FS = 100
def sd(rr): rr = np.asarray(rr, float); return float(np.std(rr, ddof=1)) if rr.size >= 2 else np.nan
def nn_rule(rr, lo=250.0, hi=2000.0):
    rr = np.asarray(rr, float)
    if rr.size < 5: return rr
    pad = np.pad(rr, (2, 2), mode="edge"); med = np.array([np.median(pad[i:i+5]) for i in range(rr.size)])
    return rr[(rr >= lo) & (rr <= hi) & (np.abs(rr - med) <= 0.30 * med)]
def parab(y, j):
    y0, y1, y2 = y[j-1], y[j], y[j+1]; den = y0 - 2*y1 + y2
    return float(np.clip(0.5*(y0-y2)/den, -0.5, 0.5)) if den != 0 else 0.0
def retime(tu, xu, hand):
    """hand peak times (ms) -> (re-peaked on 100 Hz grid, max-upslope) times."""
    dx = np.gradient(xu); P, U = [], []
    for tp in hand:
        if tp < tu[0] or tp > tu[-1]: continue
        p = int(round((tp - tu[0]) * FS / 1000.0))
        a, b = max(p - 6, 1), min(p + 7, xu.size - 1)                      # re-peak within +-60 ms
        q = a + int(np.argmax(xu[a:b])); 
        if 1 <= q < xu.size - 1: P.append(tu[q] + parab(xu, q) * 1000.0 / FS)
        lo = max(q - int(0.35 * FS), 1)                                     # steepest rise in the 350 ms before the peak
        if q - lo < 2: continue
        j = lo + int(np.argmax(dx[lo:q]))
        if 1 <= j < dx.size - 1: U.append(tu[j] + parab(dx, j) * 1000.0 / FS)
    return np.asarray(P), np.asarray(U)

rows = []
# ---- HRV-Lab: raw PPG + timestamps -> per-segment PCHIP to 100 Hz -> cheby2 0.528-8 Hz at the TRUE rate
sos = cheby2(4, 40, [0.528, 8.0], btype="bandpass", fs=FS, output="sos")
for coh in COHORTS:
    for npz in sorted(glob.glob(f"{REPO}/data/raw_data/{coh}/HRV*/*/*.npz")):
        d = np.load(npz, allow_pickle=True)
        if "corrected_peak_times_ecg" not in d.files: continue
        t = np.asarray(d["time_ppg_masked"], float); x = np.asarray(d["ppg_masked"], float)
        if t.size < 500: continue
        mask = [tuple(map(float, r)) for r in np.asarray(d["mask_regions"], float).reshape(-1, 2)]
        excl = mask + gaps(t); hand = np.sort(np.asarray(d["corrected_ppg_peak_times"], float))
        P, U = [], []
        for a, b in segments(t):
            ts, xs = t[a:b], x[a:b]
            if ts.size < 50: continue
            tu = np.arange(ts[0], ts[-1], 1000.0 / FS); xu = sosfiltfilt(sos, PchipInterpolator(ts, xs)(tu))
            p, u = retime(tu, xu, hand[(hand >= ts[0]) & (hand <= ts[-1])]); P.append(p); U.append(u)
        cat = lambda L: np.sort(np.concatenate(L)) if L else np.empty(0)
        ecg = np.sort(np.asarray(d["corrected_peak_times_ecg"], float))
        rows.append({"row": "HRV-Lab", "subject": npz.split("/")[-3],
                     "ecg_nn": sd(nn_rule(compute_rr_intervals(ecg, excl))),
                     "hand_nn": sd(nn_rule(compute_rr_intervals(hand, excl))),
                     "hand_repeak_nn": sd(nn_rule(compute_rr_intervals(cat(P), excl))),
                     "hand_upslope_nn": sd(nn_rule(compute_rr_intervals(cat(U), excl)))})
# ---- external: author's filtered PPG (spline to 100 Hz per finite run), author's regions, hand peaks
def subj(name, rec):
    if name == "BIDMC":
        f = glob.glob(f"{REPO}/preprocess_external_data/updated/BIDMC/{rec}_Fix.txt")
        return re.search(r"matched wdb ID:\s*(s\d+)", open(f[0]).read()).group(1) if f else rec
    return rec.split("_")[0] if name.startswith("Galaxy") else rec
for corpus in ("bidmc", "mimic", "capnobase", "galaxy"):
    for rec in vu.records(corpus):
        data = vu.load(corpus, rec); ecg = data["panels"][0]; te = np.sort(ecg["t"][ecg["peaks"]] * 1000.0)
        for pp in data["panels"][1:]:
            name = {"bidmc": "BIDMC", "mimic": "MIMIC PERform", "capnobase": "CapnoBase"}.get(corpus) or ("Galaxy Watch" if "Watch" in pp["name"] else "Galaxy E4")
            regs = [(a*1000.0, b*1000.0) for a, b, _ in ecg["regions"]] + [(a*1000.0, b*1000.0) for a, b, _ in pp["regions"]]
            t_ms = pp["t"]*1000.0; x = np.asarray(pp["x"], float)
            hand = np.sort(t_ms[pp["peaks"][(pp["peaks"] >= 0) & (pp["peaks"] < len(t_ms))]])
            fin = np.flatnonzero(np.isfinite(x)); brk = np.flatnonzero(np.diff(fin) > 1)
            st = np.concatenate(([fin[0]], fin[brk+1])); en = np.concatenate((fin[brk], [fin[-1]]))
            gp = [(float(t_ms[en[k]]), float(t_ms[st[k+1]])) for k in range(len(st)-1)]; excl = regs + gp
            P, U = [], []
            for a, b in zip(st, en):
                ts, xs = t_ms[a:b+1], x[a:b+1]
                if ts.size < 50: continue
                tu = np.arange(ts[0], ts[-1], 1000.0/FS); xu = CubicSpline(ts, xs)(tu)
                p, u = retime(tu, xu, hand[(hand >= ts[0]) & (hand <= ts[-1])]); P.append(p); U.append(u)
            cat = lambda L: np.sort(np.concatenate(L)) if L else np.empty(0)
            rows.append({"row": name, "subject": subj(name, rec),
                         "ecg_nn": sd(nn_rule(compute_rr_intervals(te, excl))),
                         "hand_nn": sd(nn_rule(compute_rr_intervals(hand, excl))),
                         "hand_repeak_nn": sd(nn_rule(compute_rr_intervals(cat(P), excl))),
                         "hand_upslope_nn": sd(nn_rule(compute_rr_intervals(cat(U), excl)))})
df = pd.DataFrame(rows); os.makedirs(S + "/out", exist_ok=True); df.to_csv(S + "/out/hand_anchored.csv", index=False)
rng = np.random.default_rng(0)
def cell(d, c):
    e = pd.DataFrame({"e": (d[c] - d.ecg_nn).abs(), "s": d.subject}).dropna(); g = [v.to_numpy() for _, v in e.groupby("s").e]
    bs = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(2000)]
    dd = (d[c] - d.ecg_nn).dropna()
    return f"{e.e.mean():.1f} [{np.percentile(bs,2.5):.1f},{np.percentile(bs,97.5):.1f}] bias {dd.mean():+.1f}"
out = [{"row": r, "n": len(d), **{c: cell(d, c) for c in ("hand_nn", "hand_repeak_nn", "hand_upslope_nn")}} for r, d in df.groupby("row", sort=False)]
pd.set_option("display.width", 250); print(pd.DataFrame(out).to_string(index=False))
