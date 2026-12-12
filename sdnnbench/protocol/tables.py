"""Results tables (task 4.5) and the protocol freeze (task 4.6).

``write_results`` writes, into one results directory:

    cells.csv        every statistic per (method, dataset, unit, variant), with flags
    predictions.csv  every scored unit: reference, raw, filled and calibrated prediction
    paired.csv       paired MAE differences, if any pairs were requested
    unit_counts.csv  units formed and kept per dataset, and recordings excluded
    table.md         the results tables, stating protocol, reference and package versions
    run.json         the same versions, the protocol hash and each method's declarations

Not-held-out flags come only from each method's ``trained_on``. A results directory is
written only for a frozen protocol whose hash matches its registered value
(``protocol/frozen.json``), and never over results of another protocol or reference version.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from ..records import DATASETS
from . import PROTOCOL_DIR, config_hash

FROZEN_REGISTRY = PROTOCOL_DIR / "frozen.json"
FLAG_MARKS = {"designed": "†", "pretrained": "‡", "trained": "§"}
FLAG_TEXT = {"designed": "designed or tuned on this dataset", "pretrained": "pre-trained on this dataset",
             "trained": "trained on this dataset"}
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "neurokit2", "heartpy", "torch")


class ProtocolNotFrozen(RuntimeError):
    """The protocol settings differ from the frozen version, or the version was never frozen."""


class VersionMixing(RuntimeError):
    """A results directory already holds results of another protocol or reference version."""


# ------------------------------------------------------------------ freeze (task 4.6)


def frozen_registry(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else FROZEN_REGISTRY
    return json.loads(p.read_text()) if p.exists() else {}


def assert_frozen(cfg: dict, registry: Path | None = None) -> str:
    """Return the config hash, or raise if it is not the frozen hash of its version."""
    version = cfg["protocol_version"]
    h = config_hash(cfg)
    entry = frozen_registry(registry).get(version)
    if entry is None:
        raise ProtocolNotFrozen(f"{version} is not frozen; freeze it (add it to {FROZEN_REGISTRY.name}) "
                                "before writing results")
    if entry["sha256"] != h:
        raise ProtocolNotFrozen(f"{version} settings differ from the frozen version (hash {h[:12]} != "
                                f"{entry['sha256'][:12]}); a changed protocol needs a new version (protocol-vN)")
    return h


# ------------------------------------------------------------------ flags


def check_trained_on(trained_on: dict) -> dict[str, list[str]]:
    """Validate a method's declaration: known kinds and dataset names only."""
    trained_on = trained_on or {}
    bad_kind = set(trained_on) - set(FLAG_MARKS)
    if bad_kind:
        raise ValueError(f"unknown trained_on kinds {sorted(bad_kind)}; use {list(FLAG_MARKS)}")
    for kind, ds in trained_on.items():
        bad = set(ds) - set(DATASETS)
        if bad:
            raise ValueError(f"trained_on[{kind!r}] names unknown datasets {sorted(bad)}; use {list(DATASETS)}")
    return {k: list(v) for k, v in trained_on.items()}


def not_held_out(trained_on: dict, dataset: str) -> list[str]:
    """The kinds of not-held-out overlap a method has with one dataset row."""
    return [k for k in FLAG_MARKS if dataset in check_trained_on(trained_on).get(k, ())]


# ------------------------------------------------------------------ versions


def package_versions() -> dict:
    out = {"python": platform.python_version(), "sdnnbench": __version__}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


# ------------------------------------------------------------------ formatting


def _f(x, fmt="{:.1f}", signed=False):
    if x is None or not np.isfinite(x):
        return "–"
    return ("{:+.1f}" if signed else fmt).format(x)


def cell_text(c) -> str:
    marks = "".join(FLAG_MARKS[k] for k in FLAG_MARKS if c.get(f"flag_{k}", False))
    s = (f"{_f(c['mae'])} [{_f(c['mae_ci_low'])}, {_f(c['mae_ci_high'])}]; bias {_f(c['bias'], signed=True)}, "
         f"LoA [{_f(c['loa_low'])}, {_f(c['loa_high'])}], r {_f(c['r'], '{:.2f}')}")
    return s + (f" {marks}" if marks else "")


def wide_table(cells: pd.DataFrame, unit: str, variant: str, methods: list[str]) -> pd.DataFrame:
    d = cells[(cells.unit == unit) & (cells.variant == variant)]
    t = d.assign(text=[cell_text(r) for r in d.to_dict(orient="records")]).pivot(
        index="dataset", columns="method", values="text")
    return t.reindex(index=[x for x in DATASETS if x in t.index], columns=[m for m in methods if m in t.columns])


def _md(df: pd.DataFrame, index_name: str) -> str:
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + ["–" if pd.isna(v) else str(v) for v in r]) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ writing


def write_results(out_dir: Path, harness, methods: list, preds: pd.DataFrame, paired: pd.DataFrame | None = None,
                  registry: Path | None = None, title: str = "SDNN from PPG: results") -> dict:
    """Write one results directory. ``methods`` are the method objects run; ``preds`` their
    concatenated :meth:`Harness.run` outputs."""
    cfg = harness.cfg
    phash = assert_frozen(cfg, registry)
    out = Path(out_dir)
    run_json = out / "run.json"
    if run_json.exists():
        old = json.loads(run_json.read_text())
        if (old["protocol_version"], old["protocol_sha256"], old["reference_version"]) != (
                cfg["protocol_version"], phash, harness.reference_version):
            raise VersionMixing(f"{out} holds results for {old['protocol_version']} / {old['reference_version']}; "
                                "write to a new directory")
    out.mkdir(parents=True, exist_ok=True)

    decl = {m.name: check_trained_on(getattr(m, "trained_on", {})) for m in methods}
    names = [m.name for m in methods]
    cells = harness.cells(preds)
    for kind in FLAG_MARKS:
        cells[f"flag_{kind}"] = [ds in decl[m].get(kind, ()) for m, ds in zip(cells.method, cells.dataset)]
    cells["not_held_out"] = cells[[f"flag_{k}" for k in FLAG_MARKS]].any(axis=1)
    versions = package_versions()

    units = list(dict.fromkeys(preds.unit))
    counts = pd.concat([harness.unit_counts(u).assign(unit=u) for u in units]).reset_index()
    cells.to_csv(out / "cells.csv", index=False)
    preds.to_csv(out / "predictions.csv", index=False)
    counts.to_csv(out / "unit_counts.csv", index=False)
    if paired is not None and not paired.empty:
        paired.to_csv(out / "paired.csv", index=False)

    header = [f"# {title}", "",
              f"- Protocol: **{cfg['protocol_version']}** (sha256 `{phash[:16]}`)",
              f"- Reference: **{harness.reference_version}**",
              "- Packages: " + ", ".join(f"{k} {v}" for k, v in versions.items() if v), "",
              "Each cell: MAE [95% CI, subject-level cluster bootstrap]; Bland–Altman bias and limits of "
              "agreement; Pearson r. All in ms against ECG SDNN, exclusions and the NN rule applied to both sides. "
              "Abstentions are scored with the training-fold mean.", "",
              "Not held out: " + "; ".join(f"{FLAG_MARKS[k]} {FLAG_TEXT[k]}" for k in FLAG_MARKS) + ".", ""]
    body = []
    order = [harness.primary_unit] + [u for u in harness.sensitivity_units]
    for unit in [u for u in order if u in units] + [u for u in units if u not in order]:
        for variant in ("raw", "calibrated", "no NN rule"):
            t = wide_table(cells, unit, variant, names)
            if t.empty:
                continue
            kind = "primary" if unit == harness.primary_unit and variant == "raw" else "sensitivity"
            body += [f"## {unit} units, {variant} ({kind})", "", _md(t, "Dataset"), ""]
    supp = cells[["method", "dataset", "unit", "variant", "n_units", "n_subjects", "coverage", "diff_p2_5",
                  "diff_p97_5", "nn_removed_fraction_ref", "nn_removed_fraction_pred"]].round(3)
    body += ["## Supplement: counts, coverage, difference percentiles, NN-rule removal", "",
             _md(supp.set_index("method"), "Method"), "",
             "## Units formed and kept", "", _md(counts.set_index("dataset"), "Dataset"), ""]
    if paired is not None and not paired.empty:
        p = paired.assign(text=[f"{_f(r.mae_difference, signed=True)} [{_f(r.ci_low)}, {_f(r.ci_high)}]"
                                for r in paired.itertuples()])
        body += ["## Paired MAE differences (A − B; negative = A closer)", "",
                 _md(p[["method_a", "method_b", "dataset", "unit", "variant", "n_units", "text"]].set_index("method_a"),
                     "Method A"), ""]
    (out / "table.md").write_text("\n".join(header + body))

    run = {"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "protocol_version": cfg["protocol_version"], "protocol_sha256": phash,
           "reference_version": harness.reference_version,
           "reference_inputs_sha256_of_manifest": config_hash(harness.reference_manifest["inputs_sha256"]),
           "packages": versions, "methods": {m.name: {"version": getattr(m, "version", None),
                                                       "citation": getattr(m, "citation", None),
                                                       "trained_on": decl[m.name]} for m in methods},
           "units": units}
    run_json.write_text(json.dumps(run, indent=1))
    return {"out_dir": out, "cells": cells, "run": run}
