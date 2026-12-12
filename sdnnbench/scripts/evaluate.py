"""Run methods through the harness and write a results directory.

    .venv/bin/python -m sdnnbench.scripts.evaluate --method pkg.module:MethodClass [--method ...] \
        [--reference outputs/references/ref-v2] [--units 120s 60s whole] [--pair A B] [--out DIR]

Each ``--method`` is an import path to a class (instantiated with no arguments) or an
instance. ``--pair A B`` adds the paired MAE difference A - B on every row.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import pandas as pd

from sdnnbench import OUTPUTS
from sdnnbench.protocol.harness import Harness
from sdnnbench.protocol.tables import write_results
from sdnnbench.references.build import REF_VERSION, default_out_dir


def load_method(path: str):
    mod, _, attr = path.partition(":")
    obj = getattr(importlib.import_module(mod), attr)
    return obj() if isinstance(obj, type) else obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True)
    ap.add_argument("--reference", type=Path, default=default_out_dir(REF_VERSION))
    ap.add_argument("--protocol", default="protocol-v1")
    ap.add_argument("--units", nargs="+", help="default: the primary unit and every sensitivity unit")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    h = Harness(a.reference, a.protocol)
    units = a.units or [h.primary_unit] + h.sensitivity_units
    methods = [load_method(m) for m in a.method]
    preds = pd.concat([h.run(m, u) for m in methods for u in units], ignore_index=True)
    by = {n: g for n, g in preds.groupby("method")}
    paired = pd.concat([h.paired(by[x], by[y], v) for x, y in a.pair for v in ("raw", "calibrated")],
                       ignore_index=True) if a.pair else None
    out = a.out or OUTPUTS / "results" / f"{h.cfg['protocol_version']}_{h.reference_version}"
    res = write_results(out, h, methods, preds, paired)
    print(f"{res['out_dir']}: {len(methods)} methods, units {units}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
