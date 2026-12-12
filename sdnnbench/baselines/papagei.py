"""PaPaGei-S probe: frozen foundation-model embeddings with a ridge head (design D6).

* **Model**: ``ResNet1DMoE`` from the vendored ``external/papagei`` (commit in
  ``external/PROVENANCE.md``) with the published PaPaGei-S configuration and weights
  ``external/papagei/weights/papagei_s.pt``, loaded with ``map_location="cpu"`` (the
  checkpoint was saved on CUDA; see ``external/DEVIATIONS.md``). Inference runs on the
  CPU only, never CUDA.
* **Preprocessing** (the published notebook's order), on each contiguous stretch of the
  window's grid PPG of at least one segment:

  1. z-score the stretch;
  2. band-pass: Chebyshev II, order 4, 20 dB stop-band, 0.5-12 Hz, zero-phase
     (``filtfilt``), then the 20 ms moving-average smoothing pyPPG applies at rates of
     75 Hz and above. This re-implements ``pyPPG.preproc`` (the published code imports
     pyPPG 1.0.41; the environment has 1.0.14), stated as a deviation in
     ``external/DEVIATIONS.md``;
  3. resample to 125 Hz (``scipy.signal.resample_poly``, as the published
     ``resample_batch_signal``);
  4. cut into non-overlapping 10 s segments (1250 samples) from the stretch start; a
     partial last segment is dropped.

* **Window embedding**: the mean of the window's segment embeddings (512-d). A window
  with no full segment abstains.
* **Head**: standardise + RidgeCV, fitted on the lab training units only, with the
  penalty chosen on subject-grouped inner folds (as the feature regression).

PaPaGei-S was pre-trained on a pool that includes BIDMC and MIMIC PERform data, so it
declares ``pretrained`` on those two rows.

Embeddings are cached per (recording, unit, window), so the six fits of one unit type
embed each window once.
"""

from __future__ import annotations

import importlib.util
import sys

import numpy as np

from .. import REPO_ROOT
from .features import fit_grouped_ridge
from .interface import Method, Sdnn
from .upslope import finite_runs

PAPAGEI_DIR = REPO_ROOT / "external" / "papagei"
WEIGHTS = PAPAGEI_DIR / "weights" / "papagei_s.pt"
MODEL_CONFIG = {"base_filters": 32, "kernel_size": 3, "stride": 2, "groups": 1, "n_block": 18,
                "n_classes": 512, "n_experts": 3}
FS_TARGET = 125
SEGMENT_S = 10
BAND_HZ = (0.5, 12.0)
ORDER, STOP_DB = 4, 20
SMOOTH_S = 0.02
BATCH = 256
PRETRAINED_ON = ["BIDMC", "MIMIC PERform"]

_model = None


def load_model():
    """The PaPaGei-S model on the CPU, in eval mode, with the published weights (strict load)."""
    global _model
    if _model is None:
        import torch

        spec = importlib.util.spec_from_file_location("papagei_resnet", PAPAGEI_DIR / "models" / "resnet.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("papagei_resnet", mod)
        spec.loader.exec_module(mod)
        model = mod.ResNet1DMoE(in_channels=1, **MODEL_CONFIG)
        state = torch.load(WEIGHTS, map_location="cpu")
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model.to("cpu").eval()
        _model = model
    return _model


def preprocess_stretch(x: np.ndarray, fs: float) -> np.ndarray:
    """Steps 1-3 above: z-score, Chebyshev II 0.5-12 Hz + 20 ms smoothing, resample to 125 Hz."""
    from fractions import Fraction
    from math import gcd

    from scipy.signal import cheby2, filtfilt, resample_poly

    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    x = (x - x.mean()) / sd if sd > 0 else x - x.mean()
    b, a = cheby2(ORDER, STOP_DB, list(BAND_HZ), btype="bandpass", fs=fs)
    x = filtfilt(b, a, x)
    if fs >= 75:
        win = round(fs * SMOOTH_S)
        x = filtfilt(np.ones(win) / win, 1, x)
    up, down = Fraction(FS_TARGET).limit_denominator(), Fraction(fs).limit_denominator()
    lcm = np.lcm(up.denominator, down.denominator)
    u, d = int(up * lcm), int(down * lcm)
    g = gcd(u, d)
    return resample_poly(x, u // g, d // g)


def segments(window) -> np.ndarray:
    """``(n, 1250)`` preprocessed 10 s segments of the window's grid PPG."""
    g = window.ppg
    fs = float(g.rate_hz)
    n_src = int(np.ceil(SEGMENT_S * fs))
    seg_len = SEGMENT_S * FS_TARGET
    out = []
    for i0, i1 in finite_runs(g.x, min_len=n_src):
        y = preprocess_stretch(g.x[i0:i1], fs)
        k = y.size // seg_len
        if k:
            out.append(y[:k * seg_len].reshape(k, seg_len))
    return np.vstack(out) if out else np.empty((0, seg_len))


def embed(segs: np.ndarray) -> np.ndarray:
    import torch

    model = load_model()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(segs), BATCH):
            xb = torch.as_tensor(segs[i:i + BATCH], dtype=torch.float32).unsqueeze(1)
            outs.append(model(xb)[0].numpy())
    return np.vstack(outs)


class PaPaGeiS(Method):
    name = "PaPaGei-S + ridge"
    citation = ("Pillai A et al. PaPaGei: Open Foundation Models for Optical Physiological Signals. ICLR 2025; "
                "weights Zenodo 13983110 (papagei_s.pt)")
    trained_on = {"pretrained": PRETRAINED_ON}
    trainable = True

    def __init__(self):
        self.model = None
        self._emb: dict = {}

    @property
    def version(self):
        import torch

        return f"1 (papagei 0c537da, papagei_s.pt; torch {torch.__version__}, CPU)"

    def embedding(self, window) -> np.ndarray | None:
        key = (window.dataset, window.recording_id, window.unit, window.index, window.start_ms)
        if key not in self._emb:
            segs = segments(window)
            self._emb[key] = embed(segs).mean(axis=0) if len(segs) else None
        return self._emb[key]

    def fit(self, train_windows):
        X, y, g = [], [], []
        for w in train_windows:
            e = self.embedding(w)
            if e is not None and np.isfinite(w.target_sdnn_ms):
                X.append(e)
                y.append(w.target_sdnn_ms)
                g.append(w.subject_id)
        self.model = fit_grouped_ridge(np.asarray(X), np.asarray(y), g)

    def predict(self, window):
        e = self.embedding(window)
        if e is None or self.model is None:
            return None
        return Sdnn(float(self.model.predict(e[None, :])[0]))
