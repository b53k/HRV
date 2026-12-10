"""SDNN benchmark: records, reference labels, evaluation protocol and baselines.

Layout (design D1):
    records     one in-memory record shape for all six datasets, plus resampling
                and the curated-input hash check
    references  versioned ECG reference beats and SDNN (``outputs/references/ref-vN``)
    protocol    the versioned protocol config and the shared interval path
    baselines   comparison methods behind one interface
    scripts     command-line entry points
    tests       pytest suite

Nothing here writes to curated inputs; everything derived goes under ``outputs/``.
The helpers in ``src/`` are reused unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

# ``src`` is a namespace package at the repo root; make it importable however
# sdnnbench itself was found (pytest, scripts, notebooks).
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
