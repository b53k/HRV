"""PPG conditioning, matched across corpora.

The project's own PPG is stored already filtered with a Chebyshev type-II
band-pass (0.528-8 Hz, the Charlton band) by ``src/peak_correction.py``. The
external corpora ship raw pleth. Feeding one dataset filtered and another raw
would make the sampling-rate ladder confound with conditioning, so every corpus
that is not already filtered gets the same filter with the same coefficients.

Passband and order mirror ``src.utils.Filters.cheby2_filter`` exactly; this
module exists only to apply them without that class's printing and timestamp
re-derivation.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import cheby2, sosfiltfilt

BAND_HZ = (0.528, 8.0)
ORDER = 4
STOPBAND_ATTEN_DB = 40


def cheby2_bandpass(x: np.ndarray, fs: int) -> np.ndarray:
    """Zero-phase Chebyshev-II band-pass, identical to the project's own filter.

    Zero-phase (``sosfiltfilt``) matters here: any group delay would shift peak
    times, and peak timing is the quantity under study.
    """
    x = np.asarray(x, dtype=np.float64)
    nyq = fs / 2.0
    if BAND_HZ[1] >= nyq:
        raise ValueError(
            f"upper cutoff {BAND_HZ[1]} Hz >= Nyquist {nyq} Hz at fs={fs}"
        )
    sos = cheby2(ORDER, STOPBAND_ATTEN_DB, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def condition(x: np.ndarray, fs: int, already_filtered: bool) -> np.ndarray:
    """Apply the shared filter unless the corpus stores pre-filtered signal."""
    return np.asarray(x, dtype=np.float64) if already_filtered else cheby2_bandpass(x, fs)
