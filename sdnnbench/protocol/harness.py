"""The evaluation harness (tasks 4.1-4.4): one fixed path from a method's output to scores.

Inputs are fixed before any method runs:

* the protocol (``load_protocol``);
* a reference version (``outputs/references/ref-vN``): its beats and its exclusion
  list per recording. The harness refuses to run if any curated input changed since
  that build, so the curated PPG beats and the reference always come from the same files;
* the records (PPG and curated PPG beats), from :mod:`sdnnbench.records`.

Units (:mod:`.windows`): 120 s windows (primary), 60 s windows and whole recordings
(sensitivity). The kept set of each unit type is fixed by the reference (coverage and
the NN rule) and is the same for every method.

Methods: any object with ``name``, ``trained_on`` (``{"designed"|"pretrained"|"trained":
[dataset, ...]}``), ``fit(train_windows)`` and ``predict(window)`` returning
:class:`BeatTimes`, :class:`Sdnn` or ``None`` (abstain). ``trainable = False`` marks a
method whose ``fit`` is a no-op, so its predictions are computed once instead of per
fold. (The formal interface, with ``version`` and ``citation``, is task 5.1.)

Beat outputs are scored exactly like the reference: the method's beats from every unit
of a recording are concatenated and passed to :func:`~.intervals.clean` with the same
exclusion list and NN rule, then cut into units with :func:`~.windows.unit_values`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..records import DATASETS, EXCLUSION_SOURCES, Record, load_dataset
from ..records.resample import GridSignal, to_grid
from . import intervals as _iv
from . import load_protocol
from .scoring import apply_affine, cell_stats, fill_abstentions, fit_affine, paired_difference
from .splits import NO_FOLD, TRAIN_DATASET, assign_folds, check_training_units, subject_folds, train_test_indices
from .windows import WHOLE, keep_unit, unit_bounds, unit_values, units_from_protocol

NOT_HELD_OUT_KINDS = ("designed", "pretrained", "trained")


class ReferenceMismatch(RuntimeError):
    """The curated inputs changed since the reference version was built."""


# ------------------------------------------------------------------ method outputs


@dataclass
class BeatTimes:
    """Beat times in ms on the recording's PPG clock."""

    beats_ms: np.ndarray


@dataclass
class Sdnn:
    """A direct SDNN estimate in ms."""

    value_ms: float


# ------------------------------------------------------------------ prepared windows


class RecordContext:
    """One recording with its fixed reference beats and exclusion list."""

    def __init__(self, rec: Record, ref_beats_ms: np.ndarray, exclusions: dict[str, list], cfg: dict):
        self.rec = rec
        self.ref_beats_ms = np.sort(np.asarray(ref_beats_ms, dtype=np.float64))
        self.exclusions = exclusions
        self.regions = sorted(r for s in EXCLUSION_SOURCES for r in exclusions.get(s, []))
        self.cfg = cfg
        self.end_ms = float(rec.ecg_t_ms[-1])
        self.duration_ms = float(rec.ecg_t_ms[-1] - rec.ecg_t_ms[0])

    @cached_property
    def grid(self) -> GridSignal:
        g = self.cfg["grid"]
        if self.rec.ppg_is_filtered:
            return to_grid(self.rec.ppg_t_ms, self.rec.ppg_x, g["rate_hz"], g["gap_ms"], g["public_interpolation"])
        return to_grid(self.rec.ppg_t_ms, self.rec.ppg_x, g["rate_hz"], g["gap_ms"], g["lab_interpolation"],
                       bandpass=True)

    def drop_grid(self):
        self.__dict__.pop("grid", None)


@dataclass
class Window:
    """What a method sees for one unit. No reference value, except ``target_sdnn_ms`` on
    training windows passed to ``fit``."""

    dataset: str
    recording_id: str
    subject_id: str
    unit: str
    index: int
    start_ms: float
    end_ms: float
    native_rate_hz: float
    exclusions: dict[str, list] = field(repr=False)
    _ctx: RecordContext = field(repr=False)
    target_sdnn_ms: float | None = None

    @property
    def regions(self) -> list[tuple[float, float]]:
        """The recording's fixed exclusion list (PPG, ECG and gap regions)."""
        return self._ctx.regions

    @property
    def ppg(self) -> GridSignal:
        """Uniform-grid PPG inside the window (NaN in gaps). Grid rate from the protocol."""
        g = self._ctx.grid
        m = (g.t_ms >= self.start_ms) & (g.t_ms < self.end_ms)
        gaps = [(a, b) for a, b in g.gaps if b > self.start_ms and a < self.end_ms]
        return GridSignal(g.t_ms[m], g.x[m], g.rate_hz, gaps)

    @property
    def ppg_beats_ms(self) -> np.ndarray:
        """Curated PPG beats inside the window, at their stored times."""
        b = self._ctx.rec.ppg_beats_ms
        return b[(b >= self.start_ms) & (b < self.end_ms)]


# ------------------------------------------------------------------ reference version


def read_reference(ref_dir: Path) -> tuple[dict, dict, dict]:
    """(beats per record, exclusions per record by source, manifest) of a reference build."""
    ref_dir = Path(ref_dir)
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    beats = {k: g.beat_ms.to_numpy() for k, g in pd.read_csv(ref_dir / "beats.csv").groupby(["dataset", "recording_id"])}
    excl: dict = {}
    for r in pd.read_csv(ref_dir / "exclusions.csv").itertuples(index=False):
        excl.setdefault((r.dataset, r.recording_id), {s: [] for s in EXCLUSION_SOURCES})[r.source].append(
            (float(r.start_ms), float(r.end_ms)))
    return beats, excl, manifest


# ------------------------------------------------------------------ harness


class Harness:
    def __init__(self, reference_dir: Path, protocol: str | Path = "protocol-v1", datasets=DATASETS,
                 check_inputs: bool = True, records: dict | None = None):
        from ..references.build import inputs_changed_since

        self.cfg = load_protocol(protocol)
        self.nn = self.cfg["nn_rule"]
        self.boot = self.cfg["bootstrap"]
        self.reference_dir = Path(reference_dir)
        if check_inputs:
            diff = inputs_changed_since(self.reference_dir)
            if diff:
                raise ReferenceMismatch(f"{len(diff)} curated inputs changed since {self.reference_dir.name} "
                                        f"was built (e.g. {diff[:3]}); build a new reference version")
        beats, excl, self.reference_manifest = read_reference(self.reference_dir)
        self.reference_version = self.reference_manifest["reference_version"]
        self.datasets = tuple(datasets)
        self.contexts: dict[tuple[str, str], RecordContext] = {}
        for name in self.datasets:
            recs = records[name] if records is not None else load_dataset(name)
            for rec in recs:
                if rec.key not in beats:
                    raise ReferenceMismatch(f"{rec.key} has no beats in {self.reference_version}")
                self.contexts[rec.key] = RecordContext(rec, beats[rec.key],
                                                       excl.get(rec.key, {s: [] for s in EXCLUSION_SOURCES}), self.cfg)
        self.subject_fold = subject_folds([c.rec.subject_id for (d, _), c in self.contexts.items()
                                           if d == TRAIN_DATASET], self.cfg) if any(
            d == TRAIN_DATASET for d, _ in self.contexts) else {}
        self.primary_unit, self.sensitivity_units = units_from_protocol(self.cfg)
        self._units: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------- units (task 4.1)

    def _score_beats(self, ctx: RecordContext, beats_ms, unit: str, nn) -> list[dict]:
        """The shared path, for reference and prediction alike."""
        return unit_values(_iv.clean(beats_ms, ctx.regions, nn), unit_bounds(unit, ctx.end_ms))

    def units(self, unit: str | None = None) -> pd.DataFrame:
        """Every unit of every recording, with the reference values and whether it is kept."""
        unit = unit or self.primary_unit
        if unit in self._units:
            return self._units[unit]
        rows = []
        for (dataset, rid), ctx in self.contexts.items():
            with_nn = self._score_beats(ctx, ctx.ref_beats_ms, unit, self.nn)
            no_nn = self._score_beats(ctx, ctx.ref_beats_ms, unit, False)
            for v, v0 in zip(with_nn, no_nn):
                cov, kept = keep_unit(unit, v["covered_ms"], v["sdnn_ms"], self.cfg["window"]["min_coverage"])
                if unit == WHOLE:
                    cov = v["covered_ms"] / ctx.duration_ms if ctx.duration_ms > 0 else np.nan
                rows.append({"dataset": dataset, "recording_id": rid, "subject_id": ctx.rec.subject_id,
                             "unit": unit, "window": v["window"], "start_ms": v["start_ms"], "end_ms": v["end_ms"],
                             "n_intervals_ref": v["n_intervals"], "n_intervals_nn_ref": v["n_intervals_nn"],
                             "nn_removed_fraction_ref": v["nn_removed_fraction"], "coverage": cov, "kept": kept,
                             "ref_sdnn_ms": v["sdnn_ms"], "ref_sdnn_no_nn_ms": v0["sdnn_ms"]})
        df = pd.DataFrame(rows)
        df["fold"] = NO_FOLD
        k = df.kept.to_numpy()
        df.loc[k, "fold"] = assign_folds(df.dataset[k].tolist(), df.subject_id[k].tolist(), self.subject_fold)
        self._units[unit] = df
        return df

    def unit_counts(self, unit: str | None = None) -> pd.DataFrame:
        """Per dataset: recordings, units formed and kept, and recordings with no kept unit."""
        u = self.units(unit)
        g = u.groupby("dataset", sort=False)
        per_rec = u.groupby(["dataset", "recording_id"], sort=False).kept.any().groupby("dataset", sort=False)
        out = pd.DataFrame({"recordings": g.recording_id.nunique(), "units": g.size(), "kept_units": g.kept.sum(),
                            "kept_subjects": u[u.kept].groupby("dataset", sort=False).subject_id.nunique(),
                            "recordings_with_kept_unit": per_rec.sum(),
                            "recordings_excluded": per_rec.apply(lambda s: int((~s).sum()))})
        return out.reindex([d for d in self.datasets if d in out.index]).fillna(0).astype(int)

    def _units_by_record(self, unit: str) -> dict:
        cache = self.__dict__.setdefault("_by_record", {})
        if unit not in cache:
            cache[unit] = {k: g for k, g in self.units(unit).groupby(["dataset", "recording_id"], sort=False)}
        return cache[unit]

    def window(self, row, with_target: bool = False) -> Window:
        ctx = self.contexts[(row.dataset, row.recording_id)]
        return Window(row.dataset, row.recording_id, row.subject_id, row.unit, int(row.window), float(row.start_ms),
                      float(row.end_ms), float(ctx.rec.native_rate_hz), ctx.exclusions, ctx,
                      float(row.ref_sdnn_ms) if with_target else None)

    # ---------------------------------------------------------- predictions

    def _predict_records(self, method, unit: str, keys) -> pd.DataFrame:
        """Method output for every unit of the given recordings (kept or not), scored by the shared path."""
        rows = []
        for key in keys:
            ctx = self.contexts[key]
            bounds = unit_bounds(unit, ctx.end_ms)
            sub = self._units_by_record(unit)[key]
            direct = {}
            beat_parts = []
            for row in sub.itertuples(index=False):
                out = method.predict(self.window(row))
                if isinstance(out, BeatTimes):
                    b = np.asarray(out.beats_ms, dtype=np.float64)
                    beat_parts.append(b[(b >= row.start_ms) & (b < row.end_ms)])
                elif isinstance(out, Sdnn):
                    direct[int(row.window)] = float(out.value_ms)
                elif out is not None:
                    raise TypeError(f"{method.name}.predict returned {type(out).__name__}; "
                                    "expected BeatTimes, Sdnn or None")
            beats = np.concatenate(beat_parts) if beat_parts else np.empty(0)
            with_nn = self._score_beats(ctx, beats, unit, self.nn) if beat_parts else None
            no_nn = self._score_beats(ctx, beats, unit, False) if beat_parts else None
            for i, (w, _, _) in enumerate(bounds):
                r = {"dataset": key[0], "recording_id": key[1], "window": w, "pred_sdnn_ms": np.nan,
                     "pred_sdnn_no_nn_ms": np.nan, "nn_removed_fraction_pred": np.nan, "output": "none"}
                if w in direct:
                    r.update(pred_sdnn_ms=direct[w], pred_sdnn_no_nn_ms=direct[w], output="sdnn")
                elif with_nn is not None:
                    r.update(pred_sdnn_ms=with_nn[i]["sdnn_ms"], pred_sdnn_no_nn_ms=no_nn[i]["sdnn_ms"],
                             nn_removed_fraction_pred=with_nn[i]["nn_removed_fraction"], output="beats")
                rows.append(r)
            ctx.drop_grid()
        return pd.DataFrame(rows)

    def run(self, method, unit: str | None = None) -> pd.DataFrame:
        """Score one method on every kept unit of one unit type.

        Per plan (each lab fold as test, then all lab -> public rows): fit on the
        training units, predict, fill abstentions with the training mean, and fit the
        affine calibration on the training units' predictions.
        """
        unit = unit or self.primary_unit
        units = self.units(unit)
        kept = units[units.kept].reset_index(drop=True)
        ds, subj, fold = kept.dataset.to_numpy(), kept.subject_id.tolist(), kept.fold.to_numpy()
        trainable = getattr(method, "trainable", True)
        key_cols = ["dataset", "recording_id", "window"]

        cache = None
        if not trainable:
            keys = list(dict.fromkeys(zip(kept.dataset, kept.recording_id)))
            cache = kept[key_cols].merge(self._predict_records(method, unit, keys), on=key_cols, how="left")

        n_folds = self.cfg["folds"]["n_folds"]
        out = []
        for test_fold in list(range(n_folds)) + [None]:
            tr, te = train_test_indices(ds, fold, test_fold)
            if te.size == 0:
                continue
            check_training_units(ds, subj, fold, tr, te)
            if trainable:
                method.fit([self.window(r, with_target=True) for r in kept.iloc[tr].itertuples(index=False)])
                keys = list(dict.fromkeys(zip(kept.dataset.iloc[np.r_[tr, te]], kept.recording_id.iloc[np.r_[tr, te]])))
                preds = kept[key_cols].merge(self._predict_records(method, unit, keys), on=key_cols, how="left")
            else:
                preds = cache
            ref, ref0 = kept.ref_sdnn_ms.to_numpy(), kept.ref_sdnn_no_nn_ms.to_numpy()
            p, p0 = preds.pred_sdnn_ms.to_numpy(), preds.pred_sdnn_no_nn_ms.to_numpy()
            fallback, fallback0 = float(np.mean(ref[tr])), float(np.mean(ref0[tr]))
            pf, answered = fill_abstentions(p, fallback)
            pf0, _ = fill_abstentions(p0, fallback0)
            ab = fit_affine(pf[tr], ref[tr])
            part = kept.iloc[te].copy()
            part["test_plan"] = "lab fold" if test_fold is not None else "all lab -> public"
            part["pred_raw_ms"] = p[te]
            part["output"] = preds.output.to_numpy()[te]
            part["answered"] = answered[te]
            part["fallback_ms"] = fallback
            part["pred_ms"] = pf[te]
            part["pred_calibrated_ms"] = apply_affine(pf[te], ab)
            part["calibration_a"], part["calibration_b"] = ab
            part["pred_no_nn_ms"] = pf0[te]
            part["nn_removed_fraction_pred"] = preds.nn_removed_fraction_pred.to_numpy()[te]
            out.append(part)
        res = pd.concat(out, ignore_index=True)
        res.insert(0, "method", method.name)
        return res

    # ---------------------------------------------------------- cells (task 4.4)

    def cells(self, preds: pd.DataFrame) -> pd.DataFrame:
        """One row per (method, dataset, unit, variant): raw, calibrated and no-NN-rule."""
        rows = []
        n, seed = self.boot["n_resamples"], self.boot["seed"]
        for (m, unit, dataset), d in preds.groupby(["method", "unit", "dataset"], sort=False):
            for variant, pred_col, ref_col in (("raw", "pred_ms", "ref_sdnn_ms"),
                                               ("calibrated", "pred_calibrated_ms", "ref_sdnn_ms"),
                                               ("no NN rule", "pred_no_nn_ms", "ref_sdnn_no_nn_ms")):
                st = cell_stats(d[pred_col], d[ref_col], d.subject_id, d.answered, n, seed)
                rows.append({"method": m, "dataset": dataset, "unit": unit, "variant": variant, **st,
                             "nn_removed_fraction_ref": float(d.nn_removed_fraction_ref.mean()),
                             "nn_removed_fraction_pred": float(d.nn_removed_fraction_pred.mean())})
        return pd.DataFrame(rows)

    def paired(self, preds_a: pd.DataFrame, preds_b: pd.DataFrame, variant: str = "raw") -> pd.DataFrame:
        """MAE(A) - MAE(B) per dataset row on the units both were scored on."""
        col = {"raw": "pred_ms", "calibrated": "pred_calibrated_ms"}[variant]
        keys = ["dataset", "recording_id", "unit", "window"]
        m = preds_a[keys + ["subject_id", "ref_sdnn_ms", col]].merge(preds_b[keys + [col]], on=keys, suffixes=("_a", "_b"))
        a, b = preds_a.method.iloc[0], preds_b.method.iloc[0]
        rows = []
        for (unit, dataset), d in m.groupby(["unit", "dataset"], sort=False):
            st = paired_difference(d[col + "_a"], d[col + "_b"], d.ref_sdnn_ms, d.subject_id,
                                   self.boot["n_resamples"], self.boot["seed"])
            rows.append({"method_a": a, "method_b": b, "dataset": dataset, "unit": unit, "variant": variant, **st})
        return pd.DataFrame(rows)
