"""Public-dataset loaders on top of ``preprocess_external_data/visualize_updated.load`` (task 2.2).

Each dataset row gets the shared record shape:

* BIDMC: subject = MIMIC II subject id from ``*_Fix.txt`` (50 records, 43 subjects).
* MIMIC PERform, CapnoBase: subject = record id.
* GalaxyPPG: one record per (unit, wrist device); subject = ``Pnn``. The ECG is shared
  by the Watch and E4 records of a unit; exclusions combine the unit's ECG regions with
  that device's PPG regions.

Exclusions are split by source: ``ecg`` and ``ppg`` hold the curated (manual) artifact
regions; ``gap`` holds the GalaxyPPG gap rows of the artifact files plus every stretch
of missing PPG samples longer than the protocol gap threshold.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

from .. import REPO_ROOT
from . import Record
from .resample import gap_regions

VU_PATH = REPO_ROOT / "preprocess_external_data" / "visualize_updated.py"
GAP_MS = 250.0

CORPUS = {"BIDMC": "bidmc", "MIMIC PERform": "mimic", "CapnoBase": "capnobase",
          "GalaxyPPG Watch": "galaxy", "GalaxyPPG E4": "galaxy"}
GALAXY_DEVICE = {"GalaxyPPG Watch": ("watch", "Galaxy Watch PPG"), "GalaxyPPG E4": ("e4", "E4 PPG")}

_vu = None


def vu():
    """The curated-data reader module, imported once from its file (it is not a package)."""
    global _vu
    if _vu is None:
        os.environ.setdefault("MPLBACKEND", "Agg")
        spec = importlib.util.spec_from_file_location("visualize_updated", VU_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("visualize_updated", mod)
        spec.loader.exec_module(mod)
        _vu = mod
    return _vu


def source_files(corpus: str, rec: str) -> list[Path]:
    """Every curated file ``visualize_updated.load`` (and this module) reads for a record."""
    d = vu().DIRS[corpus]
    if corpus == "bidmc":
        names = ["_Signals.csv", "_Peaks.csv", "_Artifacts.csv", "_Fix.txt"]
    elif corpus == "mimic":
        names = ["_data.csv", "_fix.txt", "_Peaks.csv", "_Artifacts.csv"]
    elif corpus == "capnobase":
        names = ["_signal.csv", "_labels.csv", "_param.csv"]
    else:
        d = d / rec.split("_")[0]
        names = ["_info.json", "_peaks.csv", "_artifacts.csv", "_ecg.csv", "_watch.csv", "_e4.csv"]
    return [d / f"{rec}{n}" for n in names if (d / f"{rec}{n}").exists()]


def bidmc_subject(rec: str) -> str:
    fix = vu().DIRS["bidmc"] / f"{rec}_Fix.txt"
    m = re.search(r"matched wdb ID:\s*(s\d+)", fix.read_text())
    if not m:
        raise ValueError(f"no MIMIC subject id in {fix}")
    return m.group(1)


def subject_for(dataset: str, rec: str) -> str:
    if dataset == "BIDMC":
        return bidmc_subject(rec)
    if dataset.startswith("GalaxyPPG"):
        return rec.split("_")[0]
    return rec


def _ms(panel, idx) -> np.ndarray:
    t = panel["t"] * 1000.0
    idx = np.asarray(idx, dtype=int)
    idx = idx[(idx >= 0) & (idx < t.size)]
    return np.sort(t[idx])


def _split_regions(panel, own: str):
    manual, gaps = [], []
    for a, b, src in panel["regions"]:
        (gaps if src == "gap" else manual).append((float(a) * 1000.0, float(b) * 1000.0))
    return manual, gaps


def _rate(t_ms) -> float:
    t_ms = np.asarray(t_ms, dtype=np.float64)
    return float(1000.0 / np.median(np.diff(t_ms))) if t_ms.size > 1 else float("nan")


def _record(dataset, rec, data, ppg_panel, files, extra_meta=None) -> Record:
    E, P = data["panels"][0], ppg_panel
    ecg_manual, ecg_gap = _split_regions(E, "ecg")
    ppg_manual, ppg_gap = _split_regions(P, "ppg")
    t_ms = P["t"] * 1000.0
    x = np.asarray(P["x"], dtype=np.float64)
    ok = np.isfinite(x)
    missing = gap_regions(t_ms[ok], GAP_MS) if ok.any() else [(float(t_ms[0]), float(t_ms[-1]))]
    if ok.any():   # missing stretches at the very start or end of the PPG
        if t_ms[ok][0] - t_ms[0] > GAP_MS:
            missing.insert(0, (float(t_ms[0]), float(t_ms[ok][0])))
        if t_ms[-1] - t_ms[ok][-1] > GAP_MS:
            missing.append((float(t_ms[ok][-1]), float(t_ms[-1])))
    corpus = CORPUS[dataset]
    expert = _ms(E, E["auto"]) if corpus == "capnobase" else None
    return Record(
        dataset=dataset,
        recording_id=rec,
        subject_id=subject_for(dataset, rec),
        native_rate_hz=_rate(t_ms),
        ppg_t_ms=t_ms,
        ppg_x=x,
        ppg_is_filtered=True,
        ppg_beats_ms=_ms(P, P["peaks"]),
        ecg_beats_ms=_ms(E, E["peaks"]),
        exclusions={"ppg": sorted(ppg_manual), "ecg": sorted(ecg_manual),
                    "gap": sorted(ecg_gap + ppg_gap + missing)},
        ecg_t_ms=E["t"] * 1000.0,
        ecg_x=np.asarray(E["x"], dtype=np.float64),
        ecg_rate_hz=_rate(E["t"] * 1000.0),
        ecg_beats_auto_ms=None if corpus == "capnobase" else _ms(E, E["auto"]),
        ecg_beats_expert_ms=expert,
        source_files=tuple(files),
        meta={"corpus": corpus, **(extra_meta or {})},
    )


def galaxy_meta(rec: str) -> dict:
    """Absolute ECG start (common clock, ms) and the subject-level detection settings."""
    import json
    d = vu().DIRS["galaxy"] / rec.split("_")[0]
    info = json.loads((d / f"{rec}_info.json").read_text())
    with open(d / f"{rec}_ecg.csv") as f:
        f.readline()
        t0 = float(f.readline().split(",")[0])
    al = next(iter(info["alignment"].values()))
    return {"ecg_t0_abs_ms": t0, "subject_ecg_t0_abs_ms": float(al["t0_ms"]),
            "ecg_fs_info": float(info["ecg_fs"]), "devices": info["devices"]}


def load_public(dataset: str) -> Iterator[Record]:
    if dataset not in CORPUS:
        raise ValueError(f"unknown public dataset {dataset!r}")
    corpus = CORPUS[dataset]
    for rec in vu().records(corpus):
        files = source_files(corpus, rec)
        if corpus != "galaxy":
            data = vu().load(corpus, rec)
            yield _record(dataset, rec, data, data["panels"][1], files)
            continue
        dev, label = GALAXY_DEVICE[dataset]
        meta = galaxy_meta(rec)
        if dev not in meta["devices"]:
            continue
        data = vu().load(corpus, rec)
        panel = next(p for p in data["panels"][1:] if p["name"].startswith(label))
        yield _record(dataset, rec, data, panel, files, {**meta, "device": dev})
