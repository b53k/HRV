"""Measured comparison of PPG->SDNN pipelines on the lab set (Day_* cohorts ONLY).
Read-only on the repo; writes a CSV next to this script.
No cross-device alignment is attempted: each stream keeps its own zero-based clock, exactly as the project's labels do."""
import sys, time, warnings, glob, os
import numpy as np, pandas as pd
REPO = "/Users/bipin/Documents/Projects/HRV"
sys.path.insert(0, REPO)
warnings.simplefilter("ignore")
from scipy.signal import cheby2, sosfiltfilt, find_peaks
from scipy.interpolate import PchipInterpolator
from src.metrics import compute_rr_intervals
import neurokit2 as nk
import heartpy as hp

COHORTS = ["Day_1_Mom", "Day_1_Teen", "Day_2_Mom", "Day_2_Teen"]   # explicit allowlist
GAP_MS = 250.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)

def sd(rr):
    rr = np.asarray(rr, float)
    return float(np.std(rr, ddof=1)) if rr.size >= 2 else np.nan

def nn_rule(rr):
    """Drop intervals outside 300-2000 ms or >30% from the local median of 5."""
    rr = np.asarray(rr, float)
    if rr.size < 5:
        return rr
    ok = (rr >= 300) & (rr <= 2000)
    pad = np.pad(rr, (2, 2), mode="edge")
    med = np.array([np.median(pad[i:i+5]) for i in range(rr.size)])
    ok &= np.abs(rr - med) <= 0.30 * med
    return rr[ok]

def segments(t):
    brk = np.flatnonzero(np.diff(t) > GAP_MS)
    s, out = 0, []
    for b in brk:
        out.append((s, b + 1)); s = b + 1
    out.append((s, t.size))
    return out

def gaps(t):
    i = np.flatnonzero(np.diff(t) > GAP_MS)
    return [(float(t[k]), float(t[k+1])) for k in i]

def detect(xf, fs, method):
    if method == "elgendi":
        return np.asarray(nk.ppg_findpeaks(xf, sampling_rate=fs, method="elgendi")["PPG_Peaks"], int)
    if method == "msptdfast2":
        return np.asarray(nk.ppg_findpeaks(xf, sampling_rate=fs, method="charlton")["PPG_Peaks"], int)
    if method == "scipy":
        return find_peaks(xf, height=np.mean(xf), distance=max(1, int(round(0.3 * fs))))[0]
    if method == "heartpy":
        wd, _ = hp.process(xf, sample_rate=float(fs))
        return np.asarray([p for p, ok in zip(wd["peaklist"], wd["binary_peaklist"])], int)
    raise ValueError(method)

def auto_peaks(t, x, fs, method, parabolic=False):
    """Per contiguous segment: PCHIP -> uniform grid -> cheby2 0.528-8 Hz zero-phase -> detector. Returns peak times (ms)."""
    out = []
    sos = cheby2(4, 40, [0.528, 8.0], btype="bandpass", fs=fs, output="sos")
    for a, b in segments(t):
        ts, xs = t[a:b], x[a:b]
        if ts[-1] - ts[0] < 10_000:
            continue
        keep = np.concatenate(([True], np.diff(ts) > 0))
        ts, xs = ts[keep], xs[keep]
        tu = np.arange(ts[0], ts[-1], 1000.0 / fs)
        xf = sosfiltfilt(sos, PchipInterpolator(ts, xs)(tu))
        try:
            pk = detect(xf, fs, method)
        except Exception:
            continue
        pk = pk[(pk > 0) & (pk < xf.size - 1)]
        tt = tu[pk]
        if parabolic and pk.size:
            y0, y1, y2 = xf[pk - 1], xf[pk], xf[pk + 1]
            den = (y0 - 2 * y1 + y2)
            off = np.where(den != 0, 0.5 * (y0 - y2) / den, 0.0)
            tt = tt + np.clip(off, -0.5, 0.5) * 1000.0 / fs
        out.append(tt)
    return np.concatenate(out) if out else np.empty(0)

if __name__ == "__main__":
    rows = []
    t_start = time.time()
    for cohort in COHORTS:
        for npz in sorted(glob.glob(f"{REPO}/data/raw_data/{cohort}/HRV*/*/*.npz")):
            assert "at_home" not in npz.lower() and "at-home" not in npz.lower()
            d = np.load(npz, allow_pickle=True)
            if "corrected_peak_times_ecg" not in d.files or "time_ecg_masked" not in d.files:
                continue
            t = np.asarray(d["time_ppg_masked"], float); x = np.asarray(d["ppg_masked"], float)
            if t.size < 500:
                continue
            mask = [tuple(map(float, r)) for r in np.asarray(d["mask_regions"], float).reshape(-1, 2)]
            excl = mask + gaps(t)
            ecg = np.sort(np.asarray(d["corrected_peak_times_ecg"], float))
            hand = np.sort(np.asarray(d["corrected_ppg_peak_times"], float))
            rec = {"path": npz.replace(REPO + "/data/raw_data/", ""), "subject": npz.split("/")[-3].upper(),
                   "dur_s": (t[-1] - t[0]) / 1000, "n_mask": len(mask), "n_gap": len(excl) - len(mask),
                   "eff_fs": (t.size - 1) / ((t[-1] - t[0]) / 1000) if not excl else np.nan,
                   "n_ecg": ecg.size, "n_hand": hand.size}
            rr_e_lab = compute_rr_intervals(ecg, mask)          # label recipe (mask only)
            rr_e = compute_rr_intervals(ecg, excl)              # same exclusions as the automatic pipelines
            rec["ecg_label"] = sd(rr_e_lab); rec["ecg"] = sd(rr_e); rec["ecg_nn"] = sd(nn_rule(rr_e))
            rr_h = compute_rr_intervals(hand, mask)
            rec["hand_label"] = sd(rr_h); rec["hand_nn"] = sd(nn_rule(rr_h))
            # project's automatic detector in index space on the stored filtered signal, native timestamps
            xf_native = np.asarray(d["filtered_ppg_masked"], float)
            fs_modal = 1000.0 / np.median(np.diff(t))
            pk = find_peaks(xf_native, height=np.mean(xf_native), distance=max(1, int(round(0.3 * fs_modal))))[0]
            rr = compute_rr_intervals(t[pk], excl)
            rec["native_scipy"] = sd(rr); rec["native_scipy_nn"] = sd(nn_rule(rr)); rec["n_native_scipy"] = pk.size
            for fs in (50, 100, 200):
                for m in ("scipy", "elgendi", "msptdfast2", "heartpy"):
                    if m == "heartpy" and fs != 50:
                        continue
                    pt = auto_peaks(t, x, fs, m)
                    rr = compute_rr_intervals(pt, excl) if pt.size > 2 else []
                    rec[f"{m}_{fs}"] = sd(rr); rec[f"{m}_{fs}_nn"] = sd(nn_rule(rr)); rec[f"n_{m}_{fs}"] = pt.size
            pt = auto_peaks(t, x, 50, "elgendi", parabolic=True)
            rr = compute_rr_intervals(pt, excl) if pt.size > 2 else []
            rec["elgendi_50par"] = sd(rr); rec["elgendi_50par_nn"] = sd(nn_rule(rr))
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/lab_pipelines.csv", index=False)
    print("recordings with ECG:", len(df), "subjects:", df.subject.nunique(), "elapsed s:", round(time.time() - t_start, 1))

    def summ(pred, truth, name):
        ok = np.isfinite(pred) & np.isfinite(truth)
        p, y = pred[ok].to_numpy(), truth[ok].to_numpy()
        dlt = p - y
        return {"pipeline": name, "n": int(ok.sum()), "bias": dlt.mean(), "sd": dlt.std(ddof=1),
                "loa_lo": dlt.mean() - 1.96 * dlt.std(ddof=1), "loa_hi": dlt.mean() + 1.96 * dlt.std(ddof=1),
                "mae": np.abs(dlt).mean(), "medae": np.median(np.abs(dlt)), "r": np.corrcoef(p, y)[0, 1],
                "pct_over": 100 * (dlt > 0).mean()}
    out = [summ(df["hand_label"], df["ecg_label"], "hand peaks vs ECG label (project recipe)")]
    out.append(summ(df["hand_nn"], df["ecg_nn"], "hand peaks, NN rule both sides"))
    for c in ["native_scipy", "scipy_50", "scipy_100", "scipy_200", "elgendi_50", "elgendi_50par", "elgendi_100", "elgendi_200",
              "msptdfast2_50", "msptdfast2_100", "msptdfast2_200", "heartpy_50"]:
        out.append(summ(df[c], df["ecg"], f"{c} (no NN rule)"))
        out.append(summ(df[c + "_nn"], df["ecg_nn"], f"{c} + NN rule both sides"))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
    print(pd.DataFrame(out).round(2).to_string(index=False))
