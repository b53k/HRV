"""
    Plot one record of a cleaned corpus in preprocess_external_data/updated/:
    ECG and filtered PPG as stacked subplots on one time axis, with the final
    (corrected) peaks and the artifact regions.

        python preprocess_external_data/visualize_updated.py bidmc                  # list records
        python preprocess_external_data/visualize_updated.py bidmc bidmc_01
        python preprocess_external_data/visualize_updated.py mimic mimic_perform_train_all_002
        python preprocess_external_data/visualize_updated.py capnobase 0009_8min
        python preprocess_external_data/visualize_updated.py galaxy P02_baseline
        ... --start 60 --window 30     open zoomed to 60-90 s (toolbar pans/zooms all panels)
        ... --auto                     also show the automatic peaks (hollow circles)
        ... --raw                      raw PPG faint behind the filtered one, on its own scale
        ... --save out.png             write a PNG instead of opening a window

    What each corpus stores and how it is read:
        BIDMC      bidmc_NN_Signals.csv (II, PLETH; 125 Hz)
                   bidmc_NN_Peaks.csv, bidmc_NN_Artifacts.csv
        MIMIC      ..._data.csv (ECG, PPG; Hz from ..._fix.txt)
                   ..._Peaks.csv, ..._Artifacts.csv
        CapnoBase  NNNN_8min_signal.csv (ecg_y, pleth_y; Hz from _param.csv)
                   NNNN_8min_labels.csv: ecg_peak_x, pleth_peak_x_filtered,
                   ecg_artif_x / pleth_artif_x (flat start/end pairs)
        GalaxyPPG  <unit>_ecg.csv, <unit>_e4.csv, <unit>_watch.csv (t_ms, on one
                   common clock), <unit>_peaks.csv, <unit>_artifacts.csv
                   (source manual | gap; gaps drawn hatched)

    BIDMC, MIMIC and CapnoBase ship raw pleth. It is filtered here with the
    benchmark's zero-phase Chebyshev-II band-pass (src/filters.py), the
    same filter the PPG peaks were placed on. GalaxyPPG stores ppg_filtered.
    Every index in updated/ is 0-based; artifact end_sample is inclusive.
    Time is taken from the sample index / fs (BIDMC's Time column is rounded).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.filters import cheby2_bandpass  # noqa: E402

ROOT = REPO / "preprocess_external_data" / "updated"
DIRS = {
    "bidmc": ROOT / "BIDMC",
    "mimic": ROOT / "MIMIC PERform",
    "capnobase": ROOT / "CapnoBase" / "data" / "csv",
    "galaxy": ROOT / "GalaxyPPG",
}
SHADE = {"ecg": "grey", "ppg": "purple", "e4": "teal", "watch": "purple"}


# ------------------------------------------------------------------ loading
# Each loader returns {"title": str, "panels": [panel, ...]}, ECG first, where
#   panel = {"name", "t" (s), "x", "raw" or None, "peaks", "auto" (indices),
#            "regions": [(t0_s, t1_s, source), ...], "shade"}

def records(corpus):
    d = DIRS[corpus]
    if corpus == "galaxy":
        return sorted(p.name.removesuffix("_info.json") for p in d.glob("*/*_info.json"))
    suffix = {"bidmc": "_Signals.csv", "mimic": "_data.csv", "capnobase": "_signal.csv"}[corpus]
    return sorted(p.name.removesuffix(suffix) for p in d.glob(f"*{suffix}"))


def column(df, name):
    """One peak column without the NaN padding of shorter columns."""
    if name not in df:
        return np.empty(0, dtype=int)
    return df[name].dropna().to_numpy(dtype=int)


def finite(x):
    x = np.asarray(x, dtype=float)
    return np.where(np.isfinite(x), x, np.nanmedian(x))


def panel(name, x, fs, peaks, auto, regions, raw=None, t=None, shade=None):
    t = np.arange(len(x)) / fs if t is None else t
    spans = []
    for a, b, src in regions:
        a, b = int(np.clip(a, 0, len(t) - 1)), int(np.clip(b, 0, len(t) - 1))
        spans.append((t[a], t[b], src))
    return {"name": name, "t": t, "x": x, "raw": raw, "peaks": peaks, "auto": auto,
            "regions": spans, "shade": shade or "grey"}


def artifact_rows(path, signal):
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df[df["signal"] == signal]
    src = df["source"] if "source" in df else ["manual"] * len(df)
    return list(zip(df["start_sample"], df["end_sample"], src))


def load_bidmc_like(corpus, rec):
    d = DIRS[corpus]
    if corpus == "bidmc":
        sig = pd.read_csv(d / f"{rec}_Signals.csv")
        sig.columns = sig.columns.str.strip()          # headers have leading spaces
        ecg, ppg_raw, fs = finite(sig["II"]), finite(sig["PLETH"]), 125
        pk, art = d / f"{rec}_Peaks.csv", d / f"{rec}_Artifacts.csv"
    else:
        sig = pd.read_csv(d / f"{rec}_data.csv")
        ecg, ppg_raw = finite(sig["ECG"]), finite(sig["PPG"])
        fix = (d / f"{rec}_fix.txt").read_text()
        fs = int(re.search(r"Sampling frequency:\s*(\d+)", fix).group(1))
        pk, art = d / f"{rec}_Peaks.csv", d / f"{rec}_Artifacts.csv"
    peaks = pd.read_csv(pk)
    return {"title": f"{corpus.upper()} {rec}  ({fs} Hz)", "panels": [
        panel("ECG", ecg, fs,
              column(peaks, "ECG peaks [signal sample no]"),
              column(peaks, "ECG peaks, automatic [signal sample no]"),
              artifact_rows(art, "ecg"), shade=SHADE["ecg"]),
        panel("PPG (filtered)", cheby2_bandpass(ppg_raw, fs), fs,
              column(peaks, "PPG peaks, filtered [signal sample no]"),
              column(peaks, "PPG peaks, filtered, automatic [signal sample no]"),
              artifact_rows(art, "ppg"), raw=ppg_raw, shade=SHADE["ppg"]),
    ]}


def load_capnobase(rec):
    d = DIRS["capnobase"]
    sig = pd.read_csv(d / f"{rec}_signal.csv")
    lab = pd.read_csv(d / f"{rec}_labels.csv")
    fs = int(pd.read_csv(d / f"{rec}_param.csv")["samplingrate_pleth"][0])

    def idx(col):                    # one space-separated string; already 0-based in updated/
        if col not in lab or not lab[col].notna().any():
            return np.empty(0, dtype=int)
        return np.array(str(lab[col].dropna().iloc[0]).split(), dtype=float).astype(int)

    def regions(col):                # flat start/end pairs
        p = idx(col)
        return [(a, b, "manual") for a, b in p[: len(p) // 2 * 2].reshape(-1, 2)]

    ecg, ppg_raw = finite(sig["ecg_y"]), finite(sig["pleth_y"])
    return {"title": f"CapnoBase {rec}  ({fs} Hz)", "panels": [
        panel("ECG", ecg, fs, idx("ecg_peak_x"), idx("ecg_peak_x_expert"),
              regions("ecg_artif_x"), shade=SHADE["ecg"]),
        panel("PPG (filtered)", cheby2_bandpass(ppg_raw, fs), fs,
              idx("pleth_peak_x_filtered"), idx("pleth_peak_x"),
              regions("pleth_artif_x"), raw=ppg_raw, shade=SHADE["ppg"]),
    ]}


def load_galaxy(rec):
    d = DIRS["galaxy"] / rec.split("_")[0]
    info = json.loads((d / f"{rec}_info.json").read_text())
    peaks = pd.read_csv(d / f"{rec}_peaks.csv")
    art = d / f"{rec}_artifacts.csv"
    ecg = pd.read_csv(d / f"{rec}_ecg.csv")
    t0 = ecg["t_ms"].iloc[0]                          # all files share one clock
    unreliable = []
    panels = [panel("ECG (Polar H10)", ecg["ecg"].to_numpy(float), info["ecg_fs"],
                    column(peaks, "ecg peaks"), column(peaks, "ecg peaks, automatic"),
                    artifact_rows(art, "ecg"), t=(ecg["t_ms"].to_numpy() - t0) / 1000,
                    shade=SHADE["ecg"])]
    for dev in ("watch", "e4"):
        if dev not in info["devices"]:
            continue
        w = pd.read_csv(d / f"{rec}_{dev}.csv")
        al = info["alignment"][dev]
        label = {"watch": "Galaxy Watch PPG", "e4": "E4 PPG"}[dev]
        if not al.get("reliable", True):
            unreliable.append(dev)
        panels.append(panel(f"{label} (filtered)", w["ppg_filtered"].to_numpy(float), None,
                            column(peaks, f"{dev} peaks"), column(peaks, f"{dev} peaks, automatic"),
                            artifact_rows(art, dev), raw=w["ppg_raw"].to_numpy(float),
                            t=(w["t_ms"].to_numpy() - t0) / 1000, shade=SHADE[dev]))
    title = f"GalaxyPPG {rec}  (kept: {info['decision']})"
    if unreliable:
        title += f"  - alignment unreliable: {', '.join(unreliable)}"
    return {"title": title, "panels": panels}


def load(corpus, rec):
    if corpus in ("bidmc", "mimic"):
        return load_bidmc_like(corpus, rec)
    return load_capnobase(rec) if corpus == "capnobase" else load_galaxy(rec)


# ------------------------------------------------------------------ plotting

def plot(data, start=None, window=None, show_auto=False, show_raw=False):
    panels = data["panels"]
    fig, axes = plt.subplots(len(panels), 1, sharex=True, squeeze=False,
                             figsize=(15, 2.8 * len(panels) + 0.6))
    axes = axes[:, 0]
    for ax, p in zip(axes, panels):
        t, x = p["t"], p["x"]
        if show_raw and p["raw"] is not None:
            twin = ax.twinx()
            twin.plot(t, p["raw"], color="0.75", lw=0.6, zorder=0)
            twin.set_yticks([])
            ax.set_zorder(twin.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.plot(t, x, color="black", lw=0.7)
        pk = p["peaks"][(p["peaks"] >= 0) & (p["peaks"] < len(x))]
        ax.plot(t[pk], x[pk], "x", color="red", ms=6, mew=1.5, label=f"peaks ({pk.size})")
        if show_auto:
            au = p["auto"][(p["auto"] >= 0) & (p["auto"] < len(x))]
            ax.plot(t[au], x[au], "o", mfc="none", color="tab:green", ms=8,
                    label=f"automatic ({au.size})")
        for a, b, src in p["regions"]:
            ax.axvspan(a, b, color=p["shade"], alpha=0.25, lw=0,
                       hatch="//" if src == "gap" else None)
        if p["regions"]:
            ax.plot([], [], "s", color=p["shade"], alpha=0.4, ms=10,
                    label=f"artifact ({len(p['regions'])})")
        ax.set_ylabel(p["name"], fontsize=9)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("time (s)")
    if start is not None or window is not None:
        s = start or 0
        axes[-1].set_xlim(s, s + (window or 30))
        for ax, p in zip(axes, panels):            # fit y to the clean signal in view
            m = (p["t"] >= s) & (p["t"] <= s + (window or 30)) & np.isfinite(p["x"])
            clean = m.copy()
            for a, b, _ in p["regions"]:
                clean &= (p["t"] < a) | (p["t"] > b)
            m = clean if clean.any() else m
            if m.any():
                lo, hi = p["x"][m].min(), p["x"][m].max()
                pad = 0.05 * (hi - lo or 1)
                ax.set_ylim(lo - pad, hi + pad)
    fig.suptitle(data["title"])
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=list(DIRS))
    ap.add_argument("record", nargs="?", help="omit to list the corpus's records")
    ap.add_argument("--start", type=float, help="initial view start (s)")
    ap.add_argument("--window", type=float, help="initial view length (s), default 30 with --start")
    ap.add_argument("--auto", action="store_true", help="also show automatic peaks")
    ap.add_argument("--raw", action="store_true", help="raw PPG faint behind the filtered PPG")
    ap.add_argument("--save", type=Path, help="write a PNG instead of showing a window")
    args = ap.parse_args()

    if args.record is None:
        print("\n".join(records(args.corpus)))
        return
    fig = plot(load(args.corpus, args.record), args.start, args.window, args.auto, args.raw)
    if args.save:
        fig.savefig(args.save, dpi=130)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
