"""Anchors (design D6): what a method must beat to show it learned anything.

* **Predict the training-fold mean**: the mean reference SDNN of the training units.
  On the public rows, which are test-only, that is the mean over all HRV-Lab units.
* **Heart-rate-only regression**: ordinary least squares of SDNN on the mean pulse
  interval of the window's Elgendi-upslope beats (after the shared exclusions and NN
  rule). It needs no curated beats, so it applies to every row. A window with fewer than
  three intervals abstains (scored with the training-fold mean by the harness).
"""

from __future__ import annotations

import numpy as np

from .detectors import NK
from .features import _ElgendiUpslopeFeatures
from .interface import Method, Sdnn


class TrainingMean(Method):
    name = "Predict training mean"
    version = "1"
    citation = "Anchor: mean reference SDNN of the training units"
    trainable = True

    def __init__(self):
        self.mean = None

    def fit(self, train_windows):
        y = np.array([w.target_sdnn_ms for w in train_windows], dtype=np.float64)
        self.mean = float(np.mean(y[np.isfinite(y)]))

    def predict(self, window):
        return None if self.mean is None else Sdnn(self.mean)


class HeartRateOnly(_ElgendiUpslopeFeatures):
    name = "Heart-rate-only regression"
    version = f"1 (OLS on mean Elgendi-upslope interval; {NK})"
    citation = "Anchor: linear regression of SDNN on mean pulse interval (this benchmark)"

    def columns(self, f):
        return f[:1]          # mean interval only

    def fit(self, train_windows):
        from sklearn.linear_model import LinearRegression

        X, y, _ = self._xy(train_windows)
        self.model = LinearRegression().fit(X, y)
