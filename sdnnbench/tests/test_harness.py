"""Group 4: the evaluation harness (tasks 4.1-4.6)."""

from __future__ import annotations

import copy
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from sdnnbench import REPO_ROOT
from sdnnbench.protocol import config_hash, load_protocol, protocol_path
from sdnnbench.protocol import intervals as iv_mod
from sdnnbench.protocol.harness import BeatTimes, Harness, Sdnn
from sdnnbench.protocol.intervals import clean, nn_keep
from sdnnbench.protocol.scoring import (apply_affine, cell_stats, cluster_bootstrap_ci, fill_abstentions, fit_affine,
                                        paired_difference)
from sdnnbench.protocol.splits import NO_FOLD, TrainingSetError, check_training_units, train_test_indices
from sdnnbench.protocol.tables import (FROZEN_REGISTRY, ProtocolNotFrozen, VersionMixing, assert_frozen,
                                       check_trained_on, write_results)
from sdnnbench.protocol.windows import keep_unit, unit_bounds, unit_values
from sdnnbench.records import DATASETS, EXCLUSION_SOURCES, Record
from src.metrics import compute_rr_intervals

CFG = load_protocol("protocol-v1")
NN = CFG["nn_rule"]


# ------------------------------------------------------------------ synthetic harness


def _beats(duration_s, seed, mean_rr=800.0, sd=40.0):
    rng = np.random.default_rng(seed)
    rr = mean_rr + sd * rng.standard_normal(int(duration_s * 1000 / mean_rr) + 5)
    b = 300.0 + np.cumsum(rr)
    return b[b < duration_s * 1000 - 100]


def _record(dataset, rid, subject, duration_s, seed, regions=()):
    t = np.arange(0.0, duration_s * 1000.0, 10.0)
    beats = _beats(duration_s, seed)
    excl = {s: [] for s in EXCLUSION_SOURCES}
    excl["ppg"] = list(regions)
    return Record(dataset=dataset, recording_id=rid, subject_id=subject, native_rate_hz=100.0, ppg_t_ms=t,
                  ppg_x=np.sin(2 * np.pi * t / 800.0), ppg_is_filtered=True, ppg_beats_ms=beats.copy(),
                  ecg_beats_ms=beats.copy(), exclusions=excl, ecg_t_ms=t.copy())


def synthetic_harness(tmp_path, records: list[Record], version="ref-test") -> Harness:
    ref = tmp_path / version
    ref.mkdir(parents=True, exist_ok=True)
    (ref / "manifest.json").write_text(json.dumps({"reference_version": version, "inputs_sha256": {}}))
    pd.DataFrame([(r.dataset, r.recording_id, b, "curated") for r in records for b in r.ecg_beats_ms],
                 columns=["dataset", "recording_id", "beat_ms", "origin"]).to_csv(ref / "beats.csv", index=False)
    pd.DataFrame([(r.dataset, r.recording_id, s, a, b, "curated") for r in records for s in EXCLUSION_SOURCES
                  for a, b in r.exclusions[s]],
                 columns=["dataset", "recording_id", "source", "start_ms", "end_ms", "origin"]).to_csv(
        ref / "exclusions.csv", index=False)
    by = {d: [r for r in records if r.dataset == d] for d in DATASETS}
    return Harness(ref, datasets=[d for d in DATASETS if by[d]], check_inputs=False, records=by)


def _fillers(n=5):
    return [_record("HRV-Lab", f"filler{i}", f"HRV9{i:02d}T", 250, 500 + i) for i in range(n)]


def six_row_records():
    recs = [_record("HRV-Lab", f"lab{s}_{k}", f"HRV{s:03d}M", 260, 100 * s + k,
                    regions=[(130_000.0 + 1000 * s, 131_500.0 + 1000 * s)] if k else [])
            for s in range(10) for k in range(2)]
    for i, d in enumerate(DATASETS[1:]):
        recs += [_record(d, f"{d[:4]}_{k}", f"{d[:4]}_{k}", 250, 1000 * i + k) for k in range(3)]
    return recs


class Abstain:
    name, trained_on, trainable = "abstain", {}, False

    def fit(self, windows):
        pass

    def predict(self, window):
        return None


class CuratedBeats:
    """Returns the curated PPG beats inside each window (equal to the reference in the synthetic records)."""

    name, trained_on, trainable = "curated-as-is", {}, False

    def fit(self, windows):
        pass

    def predict(self, window):
        return BeatTimes(window.ppg_beats_ms)


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return synthetic_harness(tmp_path_factory.mktemp("syn"), six_row_records())


@pytest.fixture(scope="module")
def lab_harness(reference_build, records_by_dataset):
    return Harness(reference_build["out_dir"], records=records_by_dataset)


# ------------------------------------------------------------------ 4.1 windowing


def test_90s_recording_yields_no_120s_window(tmp_path):
    rec = _record("HRV-Lab", "short", "HRV001M", 90, 1)
    c = clean(rec.ecg_beats_ms, [], NN)
    vals = unit_values(c, unit_bounds("120s", 90_000.0))
    assert len(vals) == 1
    assert not any(keep_unit("120s", v["covered_ms"], v["sdnn_ms"], 0.8)[1] for v in vals)
    # through the harness: formed, not kept, and counted as an excluded recording
    h = synthetic_harness(tmp_path, [rec] + _fillers())
    u = h.units("120s")
    assert not u[u.recording_id == "short"].kept.any()
    counts = h.unit_counts("120s").loc["HRV-Lab"]
    assert counts.recordings == 6 and counts.recordings_excluded == 1 and counts.kept_units == 10


def test_windows_start_at_recording_start_and_do_not_overlap():
    b = unit_bounds("120s", 300_000.0)
    assert [(w, a, e) for w, a, e in b] == [(0, 0.0, 120_000.0), (1, 120_000.0, 240_000.0), (2, 240_000.0, 360_000.0)]
    assert [(a, e) for _, a, e in unit_bounds("60s", 130_000.0)] == [(0, 60_000), (60_000, 120_000), (120_000, 180_000)]


def test_interval_belongs_to_window_only_if_both_beats_inside():
    c = clean([119_000.0, 119_800.0, 120_600.0, 121_400.0], [], False)
    v = unit_values(c, unit_bounds("120s", 240_000.0))
    assert v[0]["n_intervals"] == 1 and v[1]["n_intervals"] == 1     # the 119.8 -> 120.6 s interval is in neither


def test_coverage_threshold(tmp_path):
    # a region over 30 s of the first window drops its coverage below 80%
    rec = _record("HRV-Lab", "r", "HRV001M", 250, 3, regions=[(10_000.0, 40_000.0)])
    h = synthetic_harness(tmp_path, [rec, _record("HRV-Lab", "q", "HRV002M", 250, 4)] + _fillers())
    u = h.units("120s").set_index(["recording_id", "window"])
    assert u.loc[("r", 0), "coverage"] < 0.8 and not u.loc[("r", 0), "kept"]
    assert u.loc[("r", 1), "kept"] and u.loc[("q", 0), "kept"]


def test_lab_window_counts_reported(lab_harness, reference_build):
    for unit in ("120s", "60s", "whole"):
        c = lab_harness.unit_counts(unit)
        assert list(c.index) == list(DATASETS)
        assert c.loc["HRV-Lab", "recordings"] == 401
        assert (c.kept_units <= c.units).all()
        print(f"\n{unit} units\n{c.to_string()}")
    c = lab_harness.unit_counts("120s").loc["HRV-Lab"]
    assert (c.units, c.kept_units, c.kept_subjects, c.recordings_excluded) == (756, 340, 47, 61)
    assert (lab_harness.unit_counts("whole").kept_units == lab_harness.unit_counts("whole").recordings).all()


def test_harness_reference_equals_reference_build(lab_harness, reference_build):
    """The harness recomputes the reference through the shared path; it must equal the build's tables."""
    m = lab_harness.units("120s").merge(reference_build["windows"], on=["dataset", "recording_id", "window"])
    assert len(m) == len(reference_build["windows"])
    assert np.allclose(m.ref_sdnn_ms, m.sdnn_ms, equal_nan=True) and (m.kept_x == m.kept_y).all()
    w = lab_harness.units("whole").merge(reference_build["sdnn"], on=["dataset", "recording_id"])
    assert len(w) == len(reference_build["sdnn"])
    assert np.allclose(w.ref_sdnn_ms, w.sdnn_ms, equal_nan=True)
    assert np.allclose(w.ref_sdnn_no_nn_ms, w.sdnn_no_nn_ms, equal_nan=True)


# ------------------------------------------------------------------ 4.2 shared interval path


@pytest.mark.parametrize("rr,expected", [
    ([800, 800, 249, 800, 800], [1, 1, 0, 1, 1]),            # below 250 ms
    ([1000, 1000, 250, 1000, 1000], [1, 1, 0, 1, 1]),        # 250 kept by bounds, fails 30% of 1000
    ([250, 250, 250, 250, 250], [1, 1, 1, 1, 1]),            # 250 inclusive
    ([2000, 2000, 2000, 2000, 2000], [1, 1, 1, 1, 1]),       # 2000 inclusive
    ([2001, 2001, 2001, 2001, 2001], [0, 0, 0, 0, 0]),       # above 2000
    ([1000, 1000, 1300, 1000, 1000], [1, 1, 1, 1, 1]),       # exactly 30% from the median: kept
    ([1000, 1000, 1301, 1000, 1000], [1, 1, 0, 1, 1]),       # just over 30%: removed
    ([1000, 1000, 699, 1000, 1000], [1, 1, 0, 1, 1]),
    ([400, 1000, 1000, 1000, 1000], [1, 1, 1, 1, 1]),        # first interval sets its own median (nearest edge)
])
def test_nn_rule_edge_cases(rr, expected):
    assert nn_keep(np.array(rr, float), NN).astype(int).tolist() == expected


def test_nn_rule_empty_and_single():
    assert nn_keep([], NN).size == 0
    # Pinned behaviour, not a design choice: scipy's median_filter returns 0 for a length-1
    # input, so a lone interval fails the rule. One interval has no SDNN either way, and it
    # cannot fill 80% of a window, so no score depends on it.
    assert nn_keep([800.0], NN).tolist() == [False]
    assert nn_keep([800.0, 800.0], NN).tolist() == [True, True]
    c = clean([1000.0], [], NN)
    assert len(c.iv) == 0 and np.isnan(c.removed_fraction)


def test_clean_uses_compute_rr_intervals_and_records_removed_fraction():
    beats = np.array([0, 800, 1600, 2400, 2700, 3500, 4300, 5100, 5900, 6700], float)
    regions = [(1700.0, 1800.0)]
    c = clean(beats, regions, NN)
    assert np.allclose(c.iv.rr, compute_rr_intervals(beats, regions))
    assert c.keep.sum() == len(c.iv) - 1                       # the 300 ms interval fails the rule
    assert c.removed_fraction == pytest.approx(1 / len(c.iv))
    assert clean(beats, regions, False).keep.all()


def test_same_function_on_both_sides(syn, monkeypatch):
    calls = []
    real = iv_mod.clean

    def spy(beats, regions=(), nn=None):
        calls.append((np.asarray(beats).copy(), list(regions), nn))
        return real(beats, regions, nn)

    monkeypatch.setattr(iv_mod, "clean", spy)
    syn._units.pop("120s", None)
    syn.units("120s")
    ref_calls = list(calls)
    assert len(ref_calls) == 2 * len(syn.contexts)             # with and without the NN rule, per record
    calls.clear()
    syn.run(CuratedBeats(), "120s")
    pred_calls = list(calls)
    # same function, same regions and same rule for every recording; in the synthetic records the
    # curated PPG beats equal the reference beats, so even the inputs match
    key = lambda c: (tuple(c[0].round(6)), tuple(c[1]), json.dumps(c[2], sort_keys=True))
    assert sorted(map(key, pred_calls)) == sorted(map(key, ref_calls))
    assert any(c[1] for c in pred_calls)                        # some recordings do have exclusions


def test_identical_beats_score_zero_and_removed_fractions_recorded(syn):
    p = syn.run(CuratedBeats(), "120s")
    assert np.allclose(p.pred_ms, p.ref_sdnn_ms) and np.allclose(p.pred_no_nn_ms, p.ref_sdnn_no_nn_ms)
    assert np.allclose(p.nn_removed_fraction_pred, p.nn_removed_fraction_ref, equal_nan=True)
    c = syn.cells(p)
    assert (c.mae.abs() < 1e-9).all()
    assert {"nn_removed_fraction_ref", "nn_removed_fraction_pred"} <= set(c.columns)


# ------------------------------------------------------------------ 4.3 splits


def test_lab_folds_subject_grouped_and_seeded(lab_harness):
    u = lab_harness.units("120s")
    k = u[u.kept]
    lab = k[k.dataset == "HRV-Lab"]
    assert set(lab.fold) == set(range(CFG["folds"]["n_folds"]))
    assert (lab.groupby("subject_id").fold.nunique() == 1).all()
    assert (k[k.dataset != "HRV-Lab"].fold == NO_FOLD).all()
    assert (u[~u.kept].fold == NO_FOLD).all()
    # the assignment is fixed by the recorded seed: the same per subject in every unit type
    whole = lab_harness.units("whole")
    a = lab.groupby("subject_id").fold.first()
    b = whole[whole.dataset == "HRV-Lab"].groupby("subject_id").fold.first()
    assert (a == b.reindex(a.index)).all()


def test_no_public_unit_in_any_training_set(lab_harness):
    seen = []

    class Spy(Abstain):
        name, trainable = "spy", True

        def fit(self, windows):
            seen.append(windows)

    p = lab_harness.run(Spy(), "120s")
    assert len(seen) == CFG["folds"]["n_folds"] + 1
    u = lab_harness.units("120s").set_index(["dataset", "recording_id", "window"])
    for i, windows in enumerate(seen):
        assert windows and {w.dataset for w in windows} == {"HRV-Lab"}
        assert all(w.target_sdnn_ms is not None for w in windows)
        if i < CFG["folds"]["n_folds"]:
            train_subj = {w.subject_id for w in windows}
            test_subj = set(p[(p.dataset == "HRV-Lab") & (p.fold == i)].subject_id)
            assert not train_subj & test_subj
            assert {u.loc[(w.dataset, w.recording_id, w.index), "fold"] for w in windows} == set(range(5)) - {i}
    # predict windows never carry the reference
    assert lab_harness.window(next(lab_harness.units("120s").itertuples())).target_sdnn_ms is None


def test_training_set_check_refuses_public_units():
    ds = np.array(["HRV-Lab", "HRV-Lab", "BIDMC"], dtype=object)
    subj = ["A", "B", "C"]
    fold = np.array([0, 1, NO_FOLD])
    tr, te = train_test_indices(ds, fold, None)
    assert list(tr) == [0, 1] and list(te) == [2]
    check_training_units(ds, subj, fold, tr, te)
    with pytest.raises(TrainingSetError):
        check_training_units(ds, subj, fold, [0, 2], [1])
    with pytest.raises(Exception):
        check_training_units(ds, ["A", "A", "C"], fold, [0], [1])     # one subject on both sides


# ------------------------------------------------------------------ 4.4 scoring


def test_cell_stats_toy_example():
    pred, ref = np.array([10.0, 20, 30, 40]), np.array([12.0, 18, 33, 40])
    st = cell_stats(pred, ref, ["s1", "s2", "s3", "s4"], n_resamples=500, seed=0)
    # by hand: d = [-2, 2, -3, 0]
    assert st["mae"] == pytest.approx(1.75)
    assert st["bias"] == pytest.approx(-0.75)
    sd = np.sqrt(14.75 / 3)
    assert st["loa_low"] == pytest.approx(-0.75 - 1.96 * sd) and st["loa_high"] == pytest.approx(-0.75 + 1.96 * sd)
    assert st["r"] == pytest.approx(np.corrcoef(pred, ref)[0, 1])
    assert st["diff_p2_5"] == pytest.approx(np.percentile([-2, 2, -3, 0], 2.5))
    assert (st["n_units"], st["n_subjects"], st["coverage"]) == (4, 4, 1.0)


def test_cluster_bootstrap_resamples_subjects():
    # subject A has errors [1, 3], B has [5]: possible means 2 (AA), 3 (AB/BA), 5 (BB, p = 1/4)
    lo, hi = cluster_bootstrap_ci([1.0, 3.0, 5.0], ["A", "A", "B"], 4000, 0)
    assert (lo, hi) == (2.0, 5.0)
    # one subject: no spread
    assert cluster_bootstrap_ci([1.0, 3.0], ["A", "A"], 100, 0) == (2.0, 2.0)
    # reproducible from the seed
    assert cluster_bootstrap_ci([1, 2, 7, 4], list("abcd"), 300, 5) == cluster_bootstrap_ci([1, 2, 7, 4], list("abcd"), 300, 5)


def test_abstentions_fallback_and_coverage():
    filled, answered = fill_abstentions([10.0, np.nan, 30.0, np.nan], 21.0)
    assert filled.tolist() == [10.0, 21.0, 30.0, 21.0] and answered.tolist() == [True, False, True, False]
    st = cell_stats(filled, [10.0, 20.0, 30.0, 40.0], list("abcd"), answered, 100, 0)
    assert st["coverage"] == 0.5 and st["mae"] == pytest.approx((0 + 1 + 0 + 19) / 4)


def test_affine_calibration():
    ref = np.array([10.0, 20.0, 30.0, 45.0])
    pred = 2 * ref + 1
    ab = fit_affine(pred, ref)
    assert ab == pytest.approx((-0.5, 0.5))
    assert np.allclose(apply_affine(pred, ab), ref)
    assert fit_affine([5.0, 5.0], [1.0, 3.0]) == (2.0, 0.0)


def test_paired_difference_toy():
    ref = np.array([10.0, 20.0, 30.0])
    st = paired_difference(ref + [1, -2, 0], ref + [3, 3, -3], ref, ["a", "b", "c"], 200, 0)
    assert st["mae_difference"] == pytest.approx(((1 - 3) + (2 - 3) + (0 - 3)) / 3)
    assert st["ci_low"] <= st["mae_difference"] <= st["ci_high"]


def test_harness_fallback_is_training_fold_mean_and_calibration_uses_training_only(syn):
    p = syn.run(Abstain(), "120s")
    u = syn.units("120s")
    k = u[u.kept]
    for f in range(5):
        train = k[(k.dataset == "HRV-Lab") & (k.fold != f)]
        test = p[(p.dataset == "HRV-Lab") & (p.fold == f)]
        assert np.allclose(test.pred_ms, train.ref_sdnn_ms.mean())
    pub = p[p.dataset != "HRV-Lab"]
    assert np.allclose(pub.pred_ms, k[k.dataset == "HRV-Lab"].ref_sdnn_ms.mean())
    assert (~p.answered).all()
    assert (syn.cells(p).coverage == 0).all()
    # every kept unit is scored exactly once
    assert len(p) == len(k) and not p.duplicated(["dataset", "recording_id", "window"]).any()


def test_direct_and_beat_methods_both_scored(syn):
    class Direct(Abstain):
        name = "direct"

        def predict(self, window):
            return Sdnn(42.0)

    a, b = syn.run(Direct(), "120s"), syn.run(CuratedBeats(), "120s")
    assert (a.output == "sdnn").all() and np.allclose(a.pred_ms, 42.0)
    assert (b.output == "beats").all()
    assert len(a) == len(b)
    pd_ = syn.paired(b, a)
    assert (pd_.mae_difference < 0).all()


def test_lab_predict_the_mean_anchor(lab_harness):
    """Abstaining everywhere is predicting the training-fold mean: measured 17.9-18.4 ms on whole lab records."""
    p = lab_harness.run(Abstain(), "whole")
    c = lab_harness.cells(p).set_index(["dataset", "variant"])
    mae = c.loc[("HRV-Lab", "raw"), "mae"]
    print(f"\nlab predict-the-mean MAE, whole records: {mae:.2f} ms")
    assert 17.9 <= mae <= 18.4
    assert c.loc[("HRV-Lab", "raw"), "n_units"] == 401 and c.loc[("HRV-Lab", "raw"), "n_subjects"] == 48


# ------------------------------------------------------------------ 4.5 tables and flags


class Fake(Abstain):
    name, version, citation = "fake", "0", "none"
    trained_on = {"designed": ["BIDMC"]}


def test_fake_designed_on_bidmc_flags_exactly_that_cell(syn, tmp_path):
    preds = pd.concat([syn.run(Fake(), "120s"), syn.run(CuratedBeats(), "120s")], ignore_index=True)
    res = write_results(tmp_path / "res", syn, [Fake(), CuratedBeats()], preds)
    c = res["cells"]
    flagged = c[c.not_held_out]
    assert set(zip(flagged.method, flagged.dataset)) == {("fake", "BIDMC")}
    assert flagged.flag_designed.all() and not flagged.flag_pretrained.any() and not flagged.flag_trained.any()
    md = (tmp_path / "res" / "table.md").read_text()
    primary = md.split("## 120s units, raw (primary)")[1].split("##")[0]
    rows = {line.split("|")[1].strip(): line for line in primary.splitlines() if line.startswith("| ") and "Dataset" not in line}
    assert "†" in rows["BIDMC"] and all("†" not in v for k, v in rows.items() if k != "BIDMC")
    # versions embedded
    run = json.loads((tmp_path / "res" / "run.json").read_text())
    assert run["protocol_version"] == "protocol-v1" and run["reference_version"] == "ref-test"
    assert run["packages"]["numpy"] and run["packages"]["sdnnbench"]
    assert run["methods"]["fake"]["trained_on"] == {"designed": ["BIDMC"]}
    assert "protocol-v1" in md and "ref-test" in md and "numpy" in md
    for f in ("cells.csv", "predictions.csv", "unit_counts.csv"):
        assert (tmp_path / "res" / f).exists()


def test_trained_on_declarations_validated():
    with pytest.raises(ValueError):
        check_trained_on({"designed": ["MIMIC"]})
    with pytest.raises(ValueError):
        check_trained_on({"seen": ["BIDMC"]})
    assert check_trained_on({"pretrained": ["BIDMC", "MIMIC PERform"]}) == {"pretrained": ["BIDMC", "MIMIC PERform"]}


# ------------------------------------------------------------------ 4.6 freeze


def test_protocol_v1_is_frozen():
    assert assert_frozen(CFG) == json.loads(FROZEN_REGISTRY.read_text())["protocol-v1"]["sha256"]


def test_frozen_hash_matches_git_tag():
    r = subprocess.run(["git", "show", "protocol-v1:sdnnbench/protocol/protocol-v1.json"], cwd=REPO_ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git tag protocol-v1 not present")
    assert config_hash(json.loads(r.stdout)) == json.loads(FROZEN_REGISTRY.read_text())["protocol-v1"]["sha256"]


def test_changed_protocol_refused_without_version_bump(syn, tmp_path):
    preds = syn.run(Abstain(), "120s")
    h = copy.copy(syn)
    h.cfg = copy.deepcopy(syn.cfg)
    h.cfg["window"]["min_coverage"] = 0.7
    with pytest.raises(ProtocolNotFrozen, match="new version"):
        write_results(tmp_path / "a", h, [Abstain()], preds)
    assert not (tmp_path / "a").exists()
    # a version bump alone is not enough: the new version must itself be frozen
    h.cfg["protocol_version"] = "protocol-v2"
    with pytest.raises(ProtocolNotFrozen, match="not frozen"):
        write_results(tmp_path / "a", h, [Abstain()], preds)
    reg = tmp_path / "frozen.json"
    reg.write_text(json.dumps({"protocol-v2": {"sha256": config_hash(h.cfg)}}))
    write_results(tmp_path / "b", h, [Abstain()], preds, registry=reg)
    assert json.loads((tmp_path / "b" / "run.json").read_text())["protocol_version"] == "protocol-v2"


def test_results_of_different_versions_not_mixed(syn, tmp_path):
    preds = syn.run(Abstain(), "120s")
    write_results(tmp_path / "r", syn, [Abstain()], preds)
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    run["reference_version"] = "ref-v1"
    (tmp_path / "r" / "run.json").write_text(json.dumps(run))
    with pytest.raises(VersionMixing):
        write_results(tmp_path / "r", syn, [Abstain()], preds)


def test_protocol_file_unchanged_since_freeze():
    assert config_hash(json.loads(protocol_path("protocol-v1").read_text())) == \
        json.loads(FROZEN_REGISTRY.read_text())["protocol-v1"]["sha256"]
