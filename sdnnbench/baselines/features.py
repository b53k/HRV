"""Pulse-interval features from Elgendi-upslope beats, and the regression on them (design D6).

Intervals: the window's Elgendi-upslope beats through the harness's own interval path
(:func:`sdnnbench.protocol.intervals.clean`: the window's exclusion list, then the
protocol NN rule), so the features see the same cleaning as the scored SDNN.

Features: mean, SD, RMSSD, pNN50, IQR and count of those intervals. RMSSD and pNN50
use only successive differences of adjacent intervals (sharing a beat).

The regression is ridge on standardised features, fitted on lab training folds only.
Its penalty is chosen by RidgeCV with subject-grouped inner folds (GroupKFold over the
training windows' subjects), so tuning never sees two windows of one subject on both
sides of a split.
"""

from __future__ import annotations

import numpy as np

from ..protocol import intervals as _iv
from .detectors import NK, upslope_beats
from .interface import Method, Sdnn, protocol_setting

FEATURES = ("mean_ms", "sd_ms", "rmssd_ms", "pnn50", "iqr_ms", "count")
ALPHAS = np.logspace(-3, 4, 15)
INNER_FOLDS = 5
MIN_INTERVALS = 3


def window_intervals(window, beats_ms, nn: dict) -> _iv.Intervals:
    """Intervals of ``beats_ms`` inside the window that survive exclusions and the NN rule."""
    c = _iv.clean(beats_ms, window.regions, nn)
    iv = c.iv.select(c.keep)
    return iv.select((iv.start_ms >= window.start_ms) & (iv.end_ms < window.end_ms))


def interval_features(iv: _iv.Intervals) -> np.ndarray | None:
    rr = iv.rr
    if rr.size < MIN_INTERVALS:
        return None
    adjacent = np.isclose(iv.end_ms[:-1], iv.start_ms[1:])
    sd = np.diff(rr)[adjacent]
    rmssd = float(np.sqrt(np.mean(sd ** 2))) if sd.size else 0.0
    pnn50 = float(np.mean(np.abs(sd) > 50.0)) if sd.size else 0.0
    q75, q25 = np.percentile(rr, [75, 25])
    return np.array([rr.mean(), rr.std(ddof=1), rmssd, pnn50, q75 - q25, rr.size], dtype=np.float64)


def fit_grouped_ridge(X: np.ndarray, y: np.ndarray, groups) -> object:
    """Standardise + RidgeCV, with the penalty chosen on subject-grouped inner folds."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    groups = np.asarray(groups, dtype=object)
    k = min(INNER_FOLDS, len(set(groups)))
    cv = list(GroupKFold(n_splits=k).split(X, y, groups)) if k >= 2 else None
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=cv))
    return model.fit(X, y)


class _ElgendiUpslopeFeatures(Method):
    trainable = True

    def __init__(self, protocol: str = "protocol-v1"):
        from ..protocol import load_protocol

        cfg = load_protocol(protocol)
        self.nn = cfg["nn_rule"]
        self.search_ms = float(protocol_setting("upslope", "search_ms", protocol))
        self.model = None

    def features(self, window) -> np.ndarray | None:
        return interval_features(window_intervals(window, upslope_beats(window, "elgendi", self.search_ms), self.nn))

    def columns(self, f: np.ndarray) -> np.ndarray:
        return f

    def _xy(self, train_windows):
        X, y, g = [], [], []
        for w in train_windows:
            f = self.features(w)
            if f is not None and np.isfinite(w.target_sdnn_ms):
                X.append(self.columns(f))
                y.append(w.target_sdnn_ms)
                g.append(w.subject_id)
        return np.asarray(X), np.asarray(y), g

    def predict(self, window):
        f = self.features(window)
        if f is None or self.model is None:
            return None
        return Sdnn(float(self.model.predict(self.columns(f)[None, :])[0]))


class PulseIntervalRegression(_ElgendiUpslopeFeatures):
    name = "Pulse-interval feature regression"
    version = f"1 (ridge, grouped inner CV; {NK})"
    citation = "Ridge regression on pulse-interval statistics of Elgendi-upslope beats (this benchmark)"

    def fit(self, train_windows):
        X, y, g = self._xy(train_windows)
        self.model = fit_grouped_ridge(X, y, g)
