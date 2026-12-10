"""Build a versioned ECG reference (design D3, tasks 3.1-3.5).

Writes, under ``outputs/references/<version>/``:

    beats.csv              reference beat times per record, with each beat's origin
    exclusions.csv         the fixed exclusion list per record (source: ppg, ecg, gap)
    sdnn.csv               per-record SDNN (protocol and sensitivity variants)
    sdnn_windows.csv       per 120 s window SDNN and coverage
    changes.csv            change log: every added or moved beat, every added exclusion
    flags.csv              recordings whose reference has intervals failing the NN rule
    capnobase_report.csv/.md   hand-curated vs expert SDNN for every CapnoBase record
    lab_review.csv/.md     HRV-Lab suspect intervals and their suspected cause
    manifest.json          version, protocol, software, SHA-256 of every curated input
    review/                one figure per GalaxyPPG added beat and per re-anchored BIDMC record

Curated inputs are hashed before and after; the build fails if any changed.
"""

from __future__ import annotations

import copy
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import OUTPUTS, __version__
from ..protocol import config_hash, load_protocol
from ..protocol.intervals import intervals, nn_keep, sdnn
from ..protocol.windows import window_rows
from ..records import DATASETS, load_dataset
from ..records.hashing import changed, curated_input_files, hash_inputs, sha256_file
from . import bidmc, capnobase, galaxy, lab_review

REF_VERSION = "ref-v2"   # ref-v1: inputs before the HRV-Lab GUI review (task 3.6)
LAB_REVIEW_DECISION = (
    "reviewed in the correction GUI (task 3.6). 20 flagged ref-v1 recordings were edited: "
    "9 of the 11 suspected label errors and 11 NN-rule-failure recordings. "
    "Day_2_Mom/HRV123M/physical_stress and Day_2_Teen/HRV134T/physical_stress were left as "
    "labelled; all other recordings are unchanged.")

SOURCES = {
    "HRV-Lab": "hand-curated ECG peaks as stored in the .npz (corrected_peak_times_ecg); mask regions applied",
    "BIDMC": "hand-curated ECG peaks (*_Peaks.csv); bidmc_15/27/31/32/44 re-anchored on the QRS template",
    "MIMIC PERform": "hand-curated ECG peaks (*_Peaks.csv)",
    "CapnoBase": "dataset expert R-peaks (ecg_peak_x_expert)",
    "GalaxyPPG Watch": "hand-curated ECG peaks (*_peaks.csv); beats added at 300 s detection-chunk boundaries",
    "GalaxyPPG E4": "hand-curated ECG peaks (*_peaks.csv); beats added at 300 s detection-chunk boundaries",
}


def default_out_dir(version: str = REF_VERSION) -> Path:
    return OUTPUTS / "references" / version


def _software() -> dict:
    import matplotlib
    import neurokit2
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "neurokit2": neurokit2.__version__, "matplotlib": matplotlib.__version__,
            "sdnnbench": __version__}


def reference_for(rec, cfg):
    """Return (beats, origin, exclusions-by-source, change rows, notes) for one record."""
    nn = cfg["nn_rule"]
    excl = copy.deepcopy(rec.exclusions)
    excl_origin = {k: ["curated" if k != "gap" else "sampling gap"] * len(v) for k, v in excl.items()}
    log, notes = [], {}
    if rec.dataset == "CapnoBase":
        beats = np.sort(rec.ecg_beats_expert_ms)
        origin = np.array(["expert"] * beats.size, dtype=object)
    else:
        beats = np.sort(rec.ecg_beats_ms)
        origin = np.array(["curated"] * beats.size, dtype=object)

    if rec.dataset == "BIDMC" and rec.recording_id in bidmc.SATURATION_RECORDS:
        sat = bidmc.saturated_stretches(rec.ecg_t_ms, rec.ecg_x)
        notes["saturated"] = sat
        for a, b in sat:
            excl["ecg"].append((a, b))
            excl_origin["ecg"].append("ref-build: ECG saturation")
            log.append({"action": "excluded", "original_ms": a, "new_ms": b, "reason": "saturation",
                        "detail": f"ECG at its rail for {b - a:.0f} ms; added to ECG exclusions"})

    if rec.dataset == "BIDMC" and rec.recording_id in bidmc.REANCHOR:
        regs = sorted(r for v in excl.values() for r in v)
        new, moved = bidmc.reanchor(rec.ecg_t_ms, rec.ecg_x, beats, regs)
        notes["reanchor"] = {"before": beats.copy(), "after": new.copy(), "moved": moved.copy(),
                             "limit_ms": bidmc.move_limit_ms(beats, regs)}
        for o, n in zip(beats[moved], new[moved]):
            log.append({"action": "moved", "original_ms": float(o), "new_ms": float(n), "reason": "re-anchor",
                        "detail": f"{n - o:+.0f} ms"})
        origin = np.where(moved, "re-anchored", origin)
        beats = new

    if rec.dataset.startswith("GalaxyPPG"):
        regs = sorted(r for v in excl.values() for r in v)
        before = beats
        beats, glog, unresolved = galaxy.repair(rec, beats, regs)
        added = set(e["new_ms"] for e in glog)
        origin = np.array(["added:chunk-boundary" if b in added else "curated" for b in beats], dtype=object)
        log += glog
        notes["galaxy"] = {"before": before, "log": glog, "unresolved": unresolved}

    order = np.argsort(beats, kind="stable")
    return beats[order], origin[order], excl, excl_origin, log, notes


def _sdnn_row(rec, beats, excl, cfg, notes):
    nn = cfg["nn_rule"]
    all_regs = sorted(r for v in excl.values() for r in v)
    art_regs = sorted(excl["ppg"] + excl["ecg"])
    iv = intervals(beats, all_regs)
    keep = nn_keep(iv.rr, nn)
    row = {
        "dataset": rec.dataset, "recording_id": rec.recording_id, "subject_id": rec.subject_id,
        "duration_s": float((rec.ecg_t_ms[-1] - rec.ecg_t_ms[0]) / 1000.0),
        "n_beats": int(beats.size), "n_intervals": len(iv), "n_intervals_nn": int(keep.sum()),
        "nn_removed_fraction": float(1 - keep.mean()) if len(iv) else np.nan,
        "sdnn_ms": sdnn(iv.rr[keep]),                                  # protocol: all exclusions + NN rule
        "sdnn_no_nn_ms": sdnn(iv.rr),                                  # all exclusions, no rule
        "sdnn_artifact_regions_no_nn_ms": sdnn(intervals(beats, art_regs).rr),   # lab label recipe
    }
    before = None
    if "reanchor" in notes:
        before = notes["reanchor"]["before"]
    elif "galaxy" in notes and notes["galaxy"]["log"]:
        before = notes["galaxy"]["before"]
    if before is not None:
        ivb = intervals(before, all_regs)
        row["sdnn_before_repair_ms"] = sdnn(ivb.rr[nn_keep(ivb.rr, nn)])
        row["sdnn_before_repair_no_nn_ms"] = sdnn(ivb.rr)
    return row, iv, keep


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, float) and np.isfinite(v) else str(v) for v in r]
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


class VersionConflict(RuntimeError):
    """The curated inputs differ from those an existing reference version was built from."""


def inputs_changed_since(version_dir: Path, current: dict[str, str] | None = None) -> list[str]:
    """Input paths whose hash differs from the manifest of an existing build."""
    old = json.loads((Path(version_dir) / "manifest.json").read_text())["inputs_sha256"]
    if current is None:
        current = hash_inputs(curated_input_files(DATASETS))
    return changed(old, current)


def build_references(out_dir: Path | None = None, version: str = REF_VERSION, protocol: str = "protocol-v1",
                     plots: bool = True, datasets=DATASETS, lab_review_decision: str = LAB_REVIEW_DECISION,
                     previous: Path | None = None) -> dict:
    cfg = load_protocol(protocol)
    nn = cfg["nn_rule"]
    out = Path(out_dir) if out_dir is not None else default_out_dir(version)
    files = curated_input_files(datasets)
    hashes_before = hash_inputs(files)
    # A version is tied to its inputs: never overwrite one whose inputs have since changed.
    if (out / "manifest.json").exists():
        diff = inputs_changed_since(out, hashes_before)
        if diff:
            raise VersionConflict(
                f"{out} was built from different curated inputs ({len(diff)} files changed, e.g. "
                f"{diff[:4]}); build a new reference version instead (--version ref-vN)")
    out.mkdir(parents=True, exist_ok=True)
    review = out / "review"
    if plots:
        review.mkdir(exist_ok=True)

    beat_rows, excl_rows, sdnn_rows, win_rows, change_rows, flag_rows = [], [], [], [], [], []
    capno_rows, lab_rows, ppg_vs_ref = [], [], []
    galaxy_added = {}     # (unit, beat) -> (rec, boundary, detail, devices)
    counts = {}

    for name in datasets:
        n = 0
        for rec in load_dataset(name):
            n += 1
            beats, origin, excl, excl_origin, log, notes = reference_for(rec, cfg)
            for b, o in zip(beats, origin):
                beat_rows.append((name, rec.recording_id, float(b), o))
            for src in ("ppg", "ecg", "gap"):
                for (a, b), o in zip(excl[src], excl_origin[src]):
                    excl_rows.append((name, rec.recording_id, src, a, b, o))
            for e in log:
                change_rows.append({"dataset": name, "recording_id": rec.recording_id, **e})

            row, iv, keep = _sdnn_row(rec, beats, excl, cfg, notes)
            sdnn_rows.append(row)
            for w in window_rows(iv, keep, float(rec.ecg_t_ms[-1]), cfg["window"]["length_s"],
                                 cfg["window"]["min_coverage"]):
                win_rows.append({"dataset": name, "recording_id": rec.recording_id, "subject_id": rec.subject_id, **w})

            # hand-curated PPG beats against this reference, whole record (for the CapnoBase check)
            ivp = intervals(rec.ppg_beats_ms, sorted(r for v in excl.values() for r in v))
            ppg_vs_ref.append({"dataset": name, "recording_id": rec.recording_id,
                               "ppg_sdnn_ms": sdnn(ivp.rr[nn_keep(ivp.rr, nn)]), "ref_sdnn_ms": row["sdnn_ms"]})

            fails = int((~keep).sum())
            if name == "HRV-Lab":
                suspects = lab_review.classify(rec, beats, sorted(r for v in excl.values() for r in v), nn)
                for s in suspects:
                    lab_rows.append({"recording_id": rec.recording_id, **s})
                if suspects:
                    causes = sorted({s["cause"] for s in suspects})
                    flag_rows.append({"dataset": name, "recording_id": rec.recording_id,
                                      "flag": "label error suspected" if "label error" in causes else "nn-rule failure",
                                      "n_failing_intervals": len(suspects), "detail": "; ".join(causes)})
            elif fails:
                flag_rows.append({"dataset": name, "recording_id": rec.recording_id, "flag": "nn-rule failure",
                                  "n_failing_intervals": fails, "detail": ""})

            if name == "CapnoBase":
                capno_rows.append(capnobase.report_row(rec, nn))

            if plots and "reanchor" in notes:
                ra = notes["reanchor"]
                art = sorted(excl["ppg"] + excl["ecg"])
                vals = {"curated_no_nn": sdnn(intervals(ra["before"], art).rr),
                        "anchored_no_nn": sdnn(intervals(ra["after"], art).rr),
                        "curated_nn": row.get("sdnn_before_repair_ms", np.nan), "anchored_nn": row["sdnn_ms"]}
                from .plots import bidmc_reanchor
                bidmc_reanchor(review / f"bidmc_reanchor_{rec.recording_id}.png", rec, ra["before"], ra["after"], ra["moved"],
                               sorted(r for v in excl.values() for r in v), notes.get("saturated", []), vals, ra["limit_ms"])
            if "galaxy" in notes:
                for e in notes["galaxy"]["log"]:
                    k = (rec.recording_id, round(e["new_ms"], 3))
                    dev = rec.meta["device"]
                    if k in galaxy_added:
                        galaxy_added[k]["devices"].append(dev)
                    else:
                        b = float(e["detail"].split("boundary ")[1].split(" ms")[0])
                        galaxy_added[k] = {"rec": rec, "beat": e["new_ms"], "boundary": b, "detail": e["detail"],
                                           "curated": notes["galaxy"]["before"], "devices": [dev]}
                for u in notes["galaxy"]["unresolved"]:
                    flag_rows.append({"dataset": name, "recording_id": rec.recording_id,
                                      "flag": "chunk-boundary gap, no QRS found", "n_failing_intervals": 1,
                                      "detail": json.dumps(u)})
        counts[name] = n

    if plots:
        from .plots import galaxy_added_beat
        for (unit, _), g in sorted(galaxy_added.items(), key=lambda kv: kv[0]):
            galaxy_added_beat(review / f"galaxy_{unit}_{g['beat'] / 1000:.2f}s.png", g["rec"], g["beat"], g["boundary"],
                              g["curated"], "+".join(sorted(g["devices"])), g["detail"])

    hashes_after = hash_inputs(files)
    diff = changed(hashes_before, hashes_after)
    if diff:
        raise RuntimeError(f"curated inputs changed during the build: {diff[:5]}")

    beats_df = pd.DataFrame(beat_rows, columns=["dataset", "recording_id", "beat_ms", "origin"])
    excl_df = pd.DataFrame(excl_rows, columns=["dataset", "recording_id", "source", "start_ms", "end_ms", "origin"])
    sdnn_df = pd.DataFrame(sdnn_rows)
    flagged = {(f["dataset"], f["recording_id"]) for f in flag_rows}
    sdnn_df["flagged"] = [(d, r) in flagged for d, r in zip(sdnn_df.dataset, sdnn_df.recording_id)]
    win_df = pd.DataFrame(win_rows)
    change_df = pd.DataFrame(change_rows, columns=["dataset", "recording_id", "action", "original_ms", "new_ms", "reason", "detail"])
    flag_df = pd.DataFrame(flag_rows, columns=["dataset", "recording_id", "flag", "n_failing_intervals", "detail"])
    capno_df = pd.DataFrame(capno_rows)
    lab_df = pd.DataFrame(lab_rows)
    ppg_df = pd.DataFrame(ppg_vs_ref)

    beats_df.to_csv(out / "beats.csv", index=False)
    excl_df.to_csv(out / "exclusions.csv", index=False)
    sdnn_df.to_csv(out / "sdnn.csv", index=False)
    win_df.to_csv(out / "sdnn_windows.csv", index=False)
    change_df.to_csv(out / "changes.csv", index=False)
    flag_df.to_csv(out / "flags.csv", index=False)

    capno_summary = {}
    if not capno_df.empty:
        capno_df.to_csv(out / "capnobase_report.csv", index=False)
        capno_summary = _write_capnobase_md(out, capno_df, ppg_df[ppg_df.dataset == "CapnoBase"])
    if "HRV-Lab" in datasets:
        if not lab_df.empty:
            lab_df.to_csv(out / "lab_review.csv", index=False)
        _write_lab_review_md(out, lab_df, sdnn_df[sdnn_df.dataset == "HRV-Lab"], lab_review_decision)

    change_summary = (change_df.groupby(["dataset", "action"]).agg(n=("recording_id", "size"), records=("recording_id", "nunique"))
                      .reset_index().to_dict(orient="records")) if not change_df.empty else []
    manifest = {
        "reference_version": version,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_version": cfg["protocol_version"],
        "protocol_sha256": config_hash(cfg),
        "nn_rule": nn,
        "software": _software(),
        "sources": {d: SOURCES[d] for d in datasets},
        "record_counts": counts,
        "change_summary": change_summary,
        "flag_counts": flag_df.groupby(["dataset", "flag"]).size().rename("n").reset_index().to_dict(orient="records"),
        "capnobase": capno_summary,
        "lab_review_decision": lab_review_decision,
        "inputs_unchanged_during_build": True,
        "n_inputs": len(hashes_before),
        "changed_since_previous": None if previous is None else {
            "version": Path(previous).name,
            "files": inputs_changed_since(previous, hashes_before),
            "recordings": sorted({str(Path(p).parent) for p in inputs_changed_since(previous, hashes_before)}),
        },
        "inputs_sha256": hashes_before,
        "outputs_sha256": {p.name: sha256_file(p) for p in sorted(out.glob("*.csv")) + sorted(out.glob("*.md"))},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    return {"out_dir": out, "manifest": manifest, "beats": beats_df, "exclusions": excl_df, "sdnn": sdnn_df,
            "windows": win_df, "changes": change_df, "flags": flag_df, "capnobase": capno_df, "lab_review": lab_df,
            "ppg_vs_ref": ppg_df}


def _loa(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    m, s = d.mean(), d.std(ddof=1)
    return {"n": int(d.size), "bias": float(m), "loa_low": float(m - 1.96 * s), "loa_high": float(m + 1.96 * s),
            "mae": float(np.abs(d).mean())}


def _write_capnobase_md(out: Path, capno: pd.DataFrame, ppg: pd.DataFrame) -> dict:
    m = capno.merge(ppg, on="recording_id")
    vs_expert = _loa(m.ppg_sdnn_ms - m.sdnn_expert_ms)
    vs_hand = _loa(m.ppg_sdnn_ms - m.sdnn_hand_curated_ms)
    disagree = capno.loc[~capno.agree_within_0p5_ms, "recording_id"].tolist()
    t = capno[["recording_id", "sdnn_hand_curated_ms", "sdnn_expert_ms", "difference_ms", "agree_within_0p5_ms",
               "hand_beats_without_expert_match", "expert_beats_without_hand_match"]]
    text = [
        "# CapnoBase: hand-curated vs expert ECG SDNN", "",
        capnobase.REASON, "",
        "SDNN in ms, artifact regions ignored, NN rule applied (protocol nn_rule). "
        "Beat counts are beats outside artifact regions with no match within 20 ms in the other set.", "",
        f"Records where the two disagree by more than 0.5 ms: {', '.join(disagree) or 'none'}.", "",
        "Hand-curated PPG SDNN against the ECG reference, whole records, NN rule on both sides:", "",
        f"- against the expert reference (used): bias {vs_expert['bias']:+.1f}, limits of agreement "
        f"[{vs_expert['loa_low']:.1f}, {vs_expert['loa_high']:+.1f}] ms, MAE {vs_expert['mae']:.1f} ms (n = {vs_expert['n']})",
        f"- against the hand-curated ECG peaks (not used): bias {vs_hand['bias']:+.1f}, limits of agreement "
        f"[{vs_hand['loa_low']:.1f}, {vs_hand['loa_high']:+.1f}] ms, MAE {vs_hand['mae']:.1f} ms", "",
        _md_table(t), "",
    ]
    (out / "capnobase_report.md").write_text("\n".join(text))
    return {"disagreeing_records": disagree, "ppg_vs_expert": vs_expert, "ppg_vs_hand_curated": vs_hand}


def _write_lab_review_md(out: Path, lab: pd.DataFrame, sdnn_lab: pd.DataFrame, decision: str):
    lines = ["# HRV-Lab review list", "",
             "Recordings whose reference ECG has intervals outside the exclusion regions that fail the NN rule. "
             "Nothing here changes a label; review the **label error** recordings in the correction GUI (task 3.6).", "",
             f"Decision recorded in the manifest: {decision}.", ""]
    if lab.empty:
        lines.append("No recording is flagged.")
        (out / "lab_review.md").write_text("\n".join(lines))
        return
    per = lab.groupby("recording_id").agg(n=("kind", "size"), label_err=("cause", lambda c: int((c == "label error").sum())))
    per = per.join(sdnn_lab.set_index("recording_id")[["sdnn_ms", "sdnn_no_nn_ms"]])
    per = per.sort_values(["label_err", "sdnn_no_nn_ms"], ascending=False)
    n_err = int((per.label_err > 0).sum())
    lines += [f"{len(per)} recordings flagged; {n_err} with a suspected label error (marked **REVIEW**).", ""]
    for rid, p in per.iterrows():
        tag = "**REVIEW** " if p.label_err else ""
        lines.append(f"## {tag}{rid}")
        lines.append(f"Reference SDNN {p.sdnn_no_nn_ms:.1f} ms without the NN rule, {p.sdnn_ms:.1f} ms with it.")
        lines.append("")
        for _, s in lab[lab.recording_id == rid].iterrows():
            lines.append(f"- {s.start_ms / 1000:.2f}-{s.end_ms / 1000:.2f} s: R-R {s.rr_ms:.0f} ms "
                         f"({s.ratio:.2f}x local median {s.local_median_ms:.0f} ms) - {s.kind} [{s.cause}]"
                         + (" (hand-edited label)" if s.hand_edited else ""))
        lines.append("")
    (out / "lab_review.md").write_text("\n".join(lines))
