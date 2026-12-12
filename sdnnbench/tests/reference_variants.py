"""Test-only reference variants (never written next to the real references).

``write_unrepaired_reference`` writes a copy of a reference build whose beats are the
hand-curated ECG peaks exactly as stored (``Record.ecg_beats_ms``) and whose exclusions
drop the rows the reference build added (BIDMC saturation). This is the reference the
measurements in ``PROMPT_BASELINE.md`` and ``reference-scripts/hand_anchored.py`` were
scored against: no GalaxyPPG chunk-boundary beats, no BIDMC re-anchoring, and CapnoBase
on its curated (not expert) ECG peaks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BUILD_ADDED_EXCLUSION = "ref-build"


def write_unrepaired_reference(ref_dir: Path, out_dir: Path, records_by_dataset: dict) -> Path:
    ref_dir, out_dir = Path(ref_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"dataset": r.dataset, "recording_id": r.recording_id, "beat_ms": float(b), "origin": "curated"}
            for recs in records_by_dataset.values() for r in recs for b in sorted(r.ecg_beats_ms)]
    pd.DataFrame(rows).to_csv(out_dir / "beats.csv", index=False)
    ex = pd.read_csv(ref_dir / "exclusions.csv")
    ex[~ex.origin.astype(str).str.startswith(BUILD_ADDED_EXCLUSION)].to_csv(out_dir / "exclusions.csv", index=False)
    man = json.loads((ref_dir / "manifest.json").read_text())
    man["reference_version"] = f"{man['reference_version']}-unrepaired"
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    return out_dir
