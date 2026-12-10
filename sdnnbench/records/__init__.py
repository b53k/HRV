"""Records layer: one in-memory shape for all six datasets (design D2).

Every loader yields :class:`Record` objects. Times are milliseconds on the
recording's own clock (lab PPG and ECG each start near 0 on their own clocks; the
public datasets share one clock between ECG and PPG). Nothing here writes a file.

The records carry the curated inputs as stored. The reference ECG beats that methods
are scored against are derived from them by :mod:`sdnnbench.references`, which applies
the documented departures (CapnoBase expert peaks, GalaxyPPG and BIDMC repairs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

DATASETS = ("HRV-Lab", "BIDMC", "MIMIC PERform", "CapnoBase", "GalaxyPPG Watch", "GalaxyPPG E4")
EXCLUSION_SOURCES = ("ppg", "ecg", "gap")

Region = tuple[float, float]


@dataclass
class Record:
    dataset: str
    recording_id: str
    subject_id: str
    native_rate_hz: float               # PPG rate (lab: effective rate from timestamps)
    ppg_t_ms: np.ndarray
    ppg_x: np.ndarray
    ppg_is_filtered: bool               # lab: raw PPG; public: curated filtered PPG
    ppg_beats_ms: np.ndarray            # curated PPG beats, as stored
    ecg_beats_ms: np.ndarray            # hand-curated ECG beats, as stored
    exclusions: dict[str, list[Region]]  # split by source: ppg, ecg, gap
    ecg_t_ms: np.ndarray | None = None
    ecg_x: np.ndarray | None = None
    ecg_rate_hz: float = float("nan")
    ecg_beats_auto_ms: np.ndarray | None = None    # automatic ECG peaks before hand edits
    ecg_beats_expert_ms: np.ndarray | None = None  # CapnoBase only: ecg_peak_x_expert
    source_files: tuple[Path, ...] = ()
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return (self.dataset, self.recording_id)

    def artifact_regions(self) -> list[Region]:
        """Curated PPG and ECG artifact regions (no sampling gaps)."""
        return sorted(self.exclusions.get("ppg", []) + self.exclusions.get("ecg", []))

    def all_exclusions(self) -> list[Region]:
        """The shared exclusion list: PPG regions, ECG regions and sampling gaps."""
        return sorted(r for s in EXCLUSION_SOURCES for r in self.exclusions.get(s, []))


def load_dataset(name: str) -> Iterator[Record]:
    """Yield every record of one dataset (one of :data:`DATASETS`)."""
    if name == "HRV-Lab":
        from .lab import load_lab
        yield from load_lab()
        return
    from .public import load_public
    yield from load_public(name)


def load_all(datasets=DATASETS) -> Iterator[Record]:
    for name in datasets:
        yield from load_dataset(name)
