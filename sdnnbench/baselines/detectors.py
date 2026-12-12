"""Classical training-free beat detectors (design D6).

All run on the window's uniform-grid PPG at the protocol grid rate (100 Hz), on each
contiguous stretch of at least :data:`MIN_STRETCH_S` separately (a detector cannot run
across a gap):

* **Elgendi, peak**: NeuroKit2 ``ppg_findpeaks(method="elgendi")``; each beat at its
  detected grid sample (systolic peak).
* **Elgendi, upslope**: the same beats, timed with the shared
  :func:`~.upslope.upslope_times`.
* **MSPTDfast v2, upslope**: NeuroKit2 ``method="charlton"`` (MSPTDfast v2, Charlton
  et al. 2025), at 100 Hz only (at 200 Hz it emits near-duplicate beats), timed on the
  upslope. Designed on BIDMC, CapnoBase and MIMIC PERform.
* **HeartPy**: ``heartpy.process``; every detected peak is returned and goes through
  the harness's shared exclusions and NN rule. HeartPy's own rejection and its own
  ``sdnn`` are not used.

NeuroKit2 is pinned (:data:`NEUROKIT2_PINNED`); a different installed version is
refused, because detector behaviour changes between versions.

Detections are cached per (recording, unit, window), so methods built on the same
detector (the Elgendi-upslope beats feed three baselines) detect once per window.
"""

from __future__ import annotations

import warnings

import numpy as np

from .interface import BeatTimes, Method, protocol_setting
from .upslope import finite_runs, upslope_times

NEUROKIT2_PINNED = "0.2.12"
MIN_STRETCH_S = 10.0
"""Shortest contiguous PPG stretch a detector is run on (as in the measured detector
pipelines, ``reference-scripts/lab_pipelines.py``)."""

MSPTDFAST_DESIGN_SETS = ["BIDMC", "CapnoBase", "MIMIC PERform"]


def neurokit2():
    import neurokit2 as nk

    if nk.__version__ != NEUROKIT2_PINNED:
        raise RuntimeError(f"neurokit2 {nk.__version__} installed; the baselines are pinned to {NEUROKIT2_PINNED}")
    return nk


def heartpy():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import heartpy as hp
    return hp


def _run_nk(x: np.ndarray, rate: int, method: str) -> np.ndarray:
    return np.asarray(neurokit2().ppg_findpeaks(x, sampling_rate=rate, method=method)["PPG_Peaks"], dtype=int)


def _run_heartpy(x: np.ndarray, rate: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wd, _ = heartpy().process(x, sample_rate=float(rate))
    return np.asarray(wd["peaklist"], dtype=int)


DETECTORS = {"elgendi": lambda x, fs: _run_nk(x, fs, "elgendi"),
             "msptdfast2": lambda x, fs: _run_nk(x, fs, "charlton"),
             "heartpy": _run_heartpy}

_cache: dict = {}
_CACHE_MAX = 200_000


def detect(window, detector: str) -> np.ndarray:
    """Peak times (ms) of one detector on the window's grid PPG, per contiguous stretch."""
    key = (detector, window.dataset, window.recording_id, window.unit, window.index, window.start_ms)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    g = window.ppg
    rate = int(round(g.rate_hz))
    if rate != g.rate_hz:
        raise ValueError(f"detectors need an integer grid rate, got {g.rate_hz}")
    min_len = int(MIN_STRETCH_S * rate)
    out = []
    for i0, i1 in finite_runs(g.x, min_len=min_len):
        x = g.x[i0:i1]
        try:
            pk = DETECTORS[detector](x, rate)
        except Exception:      # a detector failing on one stretch gives no beats there
            continue
        pk = pk[(pk > 0) & (pk < x.size - 1)]
        out.append(g.t_ms[i0:i1][pk])
    beats = np.sort(np.concatenate(out)) if out else np.empty(0)
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = beats
    return beats


def upslope_beats(window, detector: str, search_ms: float) -> np.ndarray:
    key = ("upslope:" + detector, search_ms, window.dataset, window.recording_id, window.unit, window.index,
           window.start_ms)
    hit = _cache.get(key)
    if hit is None:
        hit = upslope_times(window.ppg, detect(window, detector), search_ms)
        _cache[key] = hit
    return hit


class _Detector(Method):
    detector = ""
    upslope = False

    def __init__(self, protocol: str = "protocol-v1"):
        self.search_ms = float(protocol_setting("upslope", "search_ms", protocol))

    def predict(self, window):
        if self.upslope:
            return BeatTimes(upslope_beats(window, self.detector, self.search_ms))
        return BeatTimes(detect(window, self.detector))


NK = f"neurokit2 {NEUROKIT2_PINNED}"


class ElgendiPeak(_Detector):
    name = "Elgendi, peak"
    version = f"1 ({NK})"
    citation = "Elgendi M et al. PLoS ONE 8:e76585 (2013); NeuroKit2 ppg_findpeaks(method='elgendi')"
    detector = "elgendi"


class ElgendiUpslope(_Detector):
    name = "Elgendi, upslope"
    version = f"1 ({NK})"
    citation = ElgendiPeak.citation + "; upslope timing (sdnnbench.baselines.upslope)"
    detector = "elgendi"
    upslope = True


class MSPTDfastUpslope(_Detector):
    name = "MSPTDfast v2, upslope"
    version = f"1 ({NK})"
    citation = ("Charlton PH et al. MSPTDfast v2 (2025); NeuroKit2 ppg_findpeaks(method='charlton'); "
                "upslope timing (sdnnbench.baselines.upslope)")
    trained_on = {"designed": MSPTDFAST_DESIGN_SETS}
    detector = "msptdfast2"
    upslope = True


class HeartPy(_Detector):
    name = "HeartPy"
    citation = "van Gent P et al. Transp Res Part F 66:368-378 (2019); heartpy.process"
    detector = "heartpy"

    @property
    def version(self):
        from importlib import metadata

        return f"1 (heartpy {metadata.version('heartpy')})"
