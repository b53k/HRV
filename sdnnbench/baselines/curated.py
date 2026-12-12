"""Reference columns from the hand-curated PPG beats (human-in-the-loop).

* **Curated beats, as-is**: the curated PPG beats at their stored times.
* **Curated beats, upslope**: the same beats, none added or removed, each re-timed on
  the pulse upslope with the shared :func:`~.upslope.upslope_times`. This is the bar
  later methods are compared against (paired differences in the harness).

Both use hand curation of the very recordings they are scored on, so both are labelled
human-in-the-loop. They are not ceilings.
"""

from __future__ import annotations

from .interface import BeatTimes, Method, protocol_setting
from .upslope import upslope_times

CURATION = "Hand-curated PPG beats of this project (HRV-Lab .npz; preprocess_external_data/updated/)"


class CuratedAsIs(Method):
    name = "Curated beats, as-is (human-in-the-loop)"
    version = "1"
    citation = CURATION
    human_in_the_loop = True

    def predict(self, window):
        return BeatTimes(window.ppg_beats_ms)


class CuratedUpslope(Method):
    name = "Curated beats, upslope (human-in-the-loop)"
    version = "1"
    citation = CURATION + "; upslope timing as in Peralta et al. 2019"
    human_in_the_loop = True

    def __init__(self, protocol: str = "protocol-v1"):
        self.search_ms = float(protocol_setting("upslope", "search_ms", protocol))

    def predict(self, window):
        return BeatTimes(upslope_times(window.ppg, window.ppg_beats_ms, self.search_ms))
