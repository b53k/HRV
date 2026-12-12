"""Supplementary tables for a results directory written by ``scripts.evaluate``.

    .venv/bin/python -m sdnnbench.scripts.baseline_supplement outputs/results/protocol-v1_ref-v2

It reads ``predictions.csv`` and ``run.json`` (nothing is re-predicted) and writes, next
to them:

* ``bidmc_without_reanchored.csv``: the BIDMC row with and without the five re-anchored
  records (bidmc_15, 27, 31, 32, 44; design risks), raw and calibrated, every unit;
* ``per_fold.csv``: MAE of every method on each lab test fold, every unit and variant;
* ``supplement.md``: both, as Markdown.

Cell statistics come from :func:`sdnnbench.protocol.scoring.cell_stats` with the
protocol's bootstrap settings, so these cells are computed exactly as the main table's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from sdnnbench.protocol import load_protocol
from sdnnbench.protocol.scoring import cell_stats
from sdnnbench.protocol.tables import cell_text
from sdnnbench.references.bidmc import REANCHOR

VARIANTS = {"raw": "pred_ms", "calibrated": "pred_calibrated_ms"}


def bidmc_without_reanchored(preds: pd.DataFrame, boot: dict) -> pd.DataFrame:
    rows = []
    b = preds[preds.dataset == "BIDMC"]
    for subset, d0 in (("all 50 records", b), (f"without {', '.join(REANCHOR)}", b[~b.recording_id.isin(REANCHOR)])):
        for (m, unit), d in d0.groupby(["method", "unit"], sort=False):
            for variant, col in VARIANTS.items():
                st = cell_stats(d[col], d.ref_sdnn_ms, d.subject_id, d.answered, boot["n_resamples"], boot["seed"])
                rows.append({"method": m, "unit": unit, "variant": variant, "subset": subset,
                             "n_recordings": int(d.recording_id.nunique()), **st})
    return pd.DataFrame(rows)


def per_fold(preds: pd.DataFrame) -> pd.DataFrame:
    lab = preds[preds.test_plan == "lab fold"]
    rows = []
    for (m, unit, fold), d in lab.groupby(["method", "unit", "fold"], sort=False):
        r = {"method": m, "unit": unit, "fold": int(fold), "n_units": len(d), "n_subjects": d.subject_id.nunique()}
        for variant, col in VARIANTS.items():
            r[f"mae_{variant}"] = float((d[col] - d.ref_sdnn_ms).abs().mean())
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["unit", "method", "fold"], kind="stable")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    a = ap.parse_args(argv)
    run = json.loads((a.results / "run.json").read_text())
    boot = load_protocol(run["protocol_version"])["bootstrap"]
    preds = pd.read_csv(a.results / "predictions.csv")
    bid = bidmc_without_reanchored(preds, boot)
    pf = per_fold(preds)
    bid.to_csv(a.results / "bidmc_without_reanchored.csv", index=False)
    pf.to_csv(a.results / "per_fold.csv", index=False)

    methods = list(run["methods"])
    lines = [f"# Supplement: {run['protocol_version']}, {run['reference_version']}", "",
             "## BIDMC with and without the five re-anchored records", ""]
    for unit in run["units"]:
        for variant in VARIANTS:
            d = bid[(bid.unit == unit) & (bid.variant == variant)]
            t = d.assign(text=[cell_text(r) for r in d.to_dict(orient="records")]).pivot(
                index="method", columns="subset", values="text").reindex([m for m in methods if m in set(d.method)])
            lines += [f"### {unit} units, {variant}", "", "| Method | " + " | ".join(t.columns) + " |",
                      "|---|" + "---|" * len(t.columns)]
            lines += ["| " + " | ".join([str(i)] + list(r)) + " |" for i, r in t.iterrows()] + [""]
    lines += ["## Lab MAE per test fold (raw)", ""]
    for unit in run["units"]:
        t = pf[pf.unit == unit].pivot(index="method", columns="fold", values="mae_raw").reindex(
            [m for m in methods if m in set(pf.method)])
        lines += [f"### {unit} units", "", "| Method | " + " | ".join(f"fold {c}" for c in t.columns) + " |",
                  "|---|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join([str(i)] + [f"{v:.1f}" for v in r]) + " |" for i, r in t.iterrows()] + [""]
    (a.results / "supplement.md").write_text("\n".join(lines))
    print(f"{a.results}: bidmc_without_reanchored.csv, per_fold.csv, supplement.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
