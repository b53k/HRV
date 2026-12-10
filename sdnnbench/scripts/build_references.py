"""Build a reference version.

    .venv/bin/python -m sdnnbench.scripts.build_references --previous outputs/references/ref-v1   # outputs/references/ref-v2
    .venv/bin/python -m sdnnbench.scripts.build_references --no-plots
    .venv/bin/python -m sdnnbench.scripts.build_references --check outputs/references/ref-v2
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from sdnnbench.references.build import LAB_REVIEW_DECISION, REF_VERSION, build_references, default_out_dir, inputs_changed_since


def same_sdnn(a: Path, b: Path) -> bool:
    x = pd.read_csv(a / "sdnn.csv").sort_values(["dataset", "recording_id"]).reset_index(drop=True)
    y = pd.read_csv(b / "sdnn.csv").sort_values(["dataset", "recording_id"]).reset_index(drop=True)
    cols = [c for c in x.columns if c.startswith("sdnn")]
    return x[["dataset", "recording_id"]].equals(y[["dataset", "recording_id"]]) and all(
        np.array_equal(x[c].to_numpy(), y[c].to_numpy(), equal_nan=True) for c in cols)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=REF_VERSION)
    ap.add_argument("--out", type=Path, help="output directory (default outputs/references/<version>)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--decision", default=LAB_REVIEW_DECISION, help="HRV-Lab review decision to record")
    ap.add_argument("--previous", type=Path, help="earlier version to record changed inputs against")
    ap.add_argument("--check", type=Path, help="rebuild into a temporary directory and compare SDNN with this build")
    a = ap.parse_args(argv)
    if a.check:
        diff = inputs_changed_since(a.check)
        if diff:
            recs = sorted({str(Path(p).parent) for p in diff})
            print(f"curated inputs changed since {a.check.name}: {len(diff)} files in {len(recs)} recordings")
            print("\n".join("  " + r for r in recs))
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            build_references(Path(tmp) / a.version, a.version, plots=False, lab_review_decision=a.decision)
            ok = same_sdnn(a.check, Path(tmp) / a.version)
        print("identical SDNN values" if ok else "SDNN values DIFFER")
        return 0 if ok else 1
    res = build_references(a.out or default_out_dir(a.version), a.version, plots=not a.no_plots,
                           lab_review_decision=a.decision, previous=a.previous)
    m = res["manifest"]
    print(f"{a.version} -> {res['out_dir']}")
    print("records:", m["record_counts"])
    print("changes:", m["change_summary"])
    if m["changed_since_previous"]:
        c = m["changed_since_previous"]
        print(f"changed since {c['version']}: {len(c['files'])} files in {len(c['recordings'])} recordings")
    print(f"inputs hashed: {m['n_inputs']}, unchanged during build: {m['inputs_unchanged_during_build']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
