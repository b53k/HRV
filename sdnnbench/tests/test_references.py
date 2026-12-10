"""Group 3: reference labels (current version, REF_VERSION; ref-v1 frozen in outputs/).

The ``reference_build`` fixture (conftest) builds the references once into a temporary
directory; these tests read its tables.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from sdnnbench.protocol import load_protocol
from sdnnbench.protocol.intervals import intervals, sdnn_from_beats
from sdnnbench import OUTPUTS
from sdnnbench.records import load_dataset
from sdnnbench.records.lab import all_logged_ecg_sdnn, logged_ecg_sdnn
from sdnnbench.references import bidmc
from sdnnbench.references.build import REF_VERSION, _sdnn_row, reference_for

NN = load_protocol()["nn_rule"]


def _sdnn(build, dataset, rid):
    s = build["sdnn"]
    return s[(s.dataset == dataset) & (s.recording_id == rid)].iloc[0]


def _beats(build, dataset, rid):
    b = build["beats"]
    return b[(b.dataset == dataset) & (b.recording_id == rid)]


# ---------------------------------------------------------------- 3.1

def test_outputs_written(reference_build):
    out = reference_build["out_dir"]
    for f in ("beats.csv", "exclusions.csv", "sdnn.csv", "sdnn_windows.csv", "changes.csv", "flags.csv", "manifest.json"):
        assert (out / f).exists(), f
    m = reference_build["manifest"]
    assert m["reference_version"] == REF_VERSION and m["protocol_version"] == "protocol-v1"
    assert m["inputs_unchanged_during_build"] and m["n_inputs"] == len(m["inputs_sha256"]) > 1000


def test_lab_reference_without_nn_rule_matches_logged_final_values(reference_build):
    lab = reference_build["sdnn"][reference_build["sdnn"].dataset == "HRV-Lab"]
    assert len(lab) == 401   # ref-v2 inputs; 403 in ref-v1 (test_ref_v1_lab_counts)
    diffs = [abs(r.sdnn_artifact_regions_no_nn_ms - logged_ecg_sdnn(r.recording_id)) for r in lab.itertuples()]
    assert max(diffs) < 0.01


def test_lab_reference_ignores_stale_log_blocks(reference_build):
    # A recording whose log holds two annotation blocks with different ECG SDNN values.
    lab = list(load_dataset("HRV-Lab"))
    stale = [r for r in lab if len({round(v, 3) for v in all_logged_ecg_sdnn(r.recording_id) if np.isfinite(v)}) > 1]
    assert stale
    for rec in stale[:5]:
        from src.metrics import compute_rr_intervals
        recomputed = float(np.std(compute_rr_intervals(np.sort(rec.ecg_beats_ms), rec.artifact_regions()), ddof=1))
        ref = _sdnn(reference_build, "HRV-Lab", rec.recording_id).sdnn_artifact_regions_no_nn_ms
        assert ref == pytest.approx(recomputed, abs=1e-9)
        blocks = all_logged_ecg_sdnn(rec.recording_id)
        assert any(abs(b - ref) > 0.01 for b in blocks if np.isfinite(b))   # an older block disagrees


@pytest.mark.parametrize("dataset", ["MIMIC PERform", "BIDMC"])
def test_curated_peaks_used_unchanged(reference_build, dataset):
    ch = reference_build["changes"]
    for rec in load_dataset(dataset):
        if rec.recording_id in bidmc.REANCHOR:
            continue
        got = _beats(reference_build, dataset, rec.recording_id).beat_ms.to_numpy()
        assert np.array_equal(got, rec.ecg_beats_ms)
        assert ch[(ch.dataset == dataset) & (ch.recording_id == rec.recording_id)].empty


def test_lab_reference_is_npz_peaks(reference_build):
    for rec in list(load_dataset("HRV-Lab"))[:40]:
        assert np.array_equal(_beats(reference_build, "HRV-Lab", rec.recording_id).beat_ms.to_numpy(), rec.ecg_beats_ms)


def test_window_table(reference_build):
    w = reference_build["windows"]
    assert set(w.dataset) == set(reference_build["sdnn"].dataset)
    assert (w.coverage <= 1.0 + 1e-9).all()
    assert (w.kept == (w.coverage >= 0.8)).all()


# ---------------------------------------------------------------- artifact regions play no part

def _with_extra_beats_in_region(rec, n=3):
    regs = rec.artifact_regions()
    a, b = max(regs, key=lambda r: r[1] - r[0])
    extra = np.linspace(a, b, n + 2)[1:-1]
    r2 = copy.copy(rec)
    r2.ecg_beats_ms = np.sort(np.concatenate((rec.ecg_beats_ms, extra)))
    if rec.ecg_beats_expert_ms is not None:
        r2.ecg_beats_expert_ms = np.sort(np.concatenate((rec.ecg_beats_expert_ms, extra)))
    return r2


@pytest.mark.parametrize("dataset,rid", [
    ("HRV-Lab", None), ("MIMIC PERform", None), ("CapnoBase", "0147_8min"),
    ("BIDMC", "bidmc_44"), ("BIDMC", "bidmc_27"), ("GalaxyPPG Watch", "P07_meditation-1"),
])
def test_extra_beats_inside_artifact_region_change_nothing(dataset, rid):
    from sdnnbench.references import lab_review

    cfg = load_protocol()
    recs = [r for r in load_dataset(dataset) if (rid is None and r.artifact_regions()) or r.recording_id == rid]
    rec = recs[0]
    if not rec.artifact_regions():
        pytest.skip("record has no artifact region")
    rec2 = _with_extra_beats_in_region(rec)

    def run(r):
        beats, origin, excl, _, log, notes = reference_for(r, cfg)
        row, _, _ = _sdnn_row(r, beats, excl, cfg, notes)
        regs = sorted(x for v in excl.values() for x in v)
        flags = lab_review.classify(r, beats, regs, cfg["nn_rule"]) if dataset == "HRV-Lab" else None
        outside = np.ones(beats.size, bool)
        for a, b in r.artifact_regions():
            outside &= ~((beats >= a) & (beats <= b))
        return row, [(e["action"], e["new_ms"]) for e in log if e["action"] != "excluded"], flags, beats[outside]

    r1, l1, f1, b1 = run(rec)
    r2, l2, f2, b2 = run(rec2)
    for k in ("sdnn_ms", "sdnn_no_nn_ms", "sdnn_artifact_regions_no_nn_ms", "n_intervals", "n_intervals_nn"):
        assert r1[k] == r2[k] or (np.isnan(r1[k]) and np.isnan(r2[k])), k
    assert l1 == [x for x in l2 if not any(a <= x[1] <= b for a, b in rec.artifact_regions())]
    assert np.array_equal(b1, b2)
    assert f1 == f2


# ---------------------------------------------------------------- 3.2 CapnoBase

def test_capnobase_uses_expert_peaks(reference_build):
    for rec in load_dataset("CapnoBase"):
        assert np.array_equal(_beats(reference_build, "CapnoBase", rec.recording_id).beat_ms.to_numpy(),
                              np.sort(rec.ecg_beats_expert_ms))


def test_capnobase_report(reference_build):
    c = reference_build["capnobase"].set_index("recording_id")
    assert len(c) == 42
    assert c.loc["0147_8min", "sdnn_expert_ms"] == pytest.approx(13.2, abs=0.05)
    assert c.loc["0147_8min", "sdnn_hand_curated_ms"] == pytest.approx(35.8, abs=0.1)
    assert sorted(c.index[~c.agree_within_0p5_ms]) == ["0142_8min", "0147_8min", "0329_8min"]
    assert (reference_build["out_dir"] / "capnobase_report.md").exists()


def test_capnobase_hand_ppg_limits_of_agreement(reference_build):
    loa = reference_build["manifest"]["capnobase"]["ppg_vs_expert"]
    assert loa["n"] == 42
    assert loa["loa_low"] == pytest.approx(-3.3, abs=0.1)
    assert loa["loa_high"] == pytest.approx(6.6, abs=0.1)


# ---------------------------------------------------------------- 3.3 GalaxyPPG

@pytest.mark.parametrize("dataset", ["GalaxyPPG Watch", "GalaxyPPG E4"])
def test_galaxy_repair_only_adds_outside_regions(reference_build, dataset):
    ch = reference_build["changes"]
    ch = ch[ch.dataset == dataset]
    assert len(ch) > 0 and set(ch.action) == {"added"} and set(ch.reason) == {"chunk-boundary"}
    for rec in load_dataset(dataset):
        got = _beats(reference_build, dataset, rec.recording_id)
        added = ch[ch.recording_id == rec.recording_id].new_ms.to_numpy()
        assert np.isin(rec.ecg_beats_ms, got.beat_ms).all()               # every curated beat kept, unmoved
        assert len(got) == rec.ecg_beats_ms.size + added.size
        for t in added:
            assert not any(a <= t <= b for a, b in rec.all_exclusions())
        assert set(got[got.origin == "added:chunk-boundary"].beat_ms.round(6)) == set(np.round(added, 6))


def test_galaxy_review_plot_per_added_beat(tmp_path):
    from sdnnbench.references.build import build_references

    res = build_references(out_dir=tmp_path / "ref", plots=True, datasets=("GalaxyPPG Watch", "GalaxyPPG E4"))
    ch = res["changes"]
    unique = {(r, round(t, 3)) for r, t in zip(ch.recording_id, ch.new_ms)}
    pngs = list((tmp_path / "ref" / "review").glob("galaxy_*.png"))
    assert len(pngs) == len(unique) > 0


def test_p18_screen_reading_e4_reference_drops(reference_build):
    row = _sdnn(reference_build, "GalaxyPPG E4", "P18_screen-reading")
    assert row.sdnn_before_repair_no_nn_ms == pytest.approx(87, abs=1.0)
    assert row.sdnn_no_nn_ms == pytest.approx(44, abs=1.0)


# ---------------------------------------------------------------- 3.4 BIDMC

def test_bidmc_15_reanchored(reference_build):
    row = _sdnn(reference_build, "BIDMC", "bidmc_15")
    assert row.sdnn_before_repair_no_nn_ms == pytest.approx(98.0, abs=0.1)
    assert row.sdnn_no_nn_ms == pytest.approx(8, abs=0.5)


def test_bidmc_31_stays_near_hand_corrected(reference_build):
    rec = next(r for r in load_dataset("BIDMC") if r.recording_id == "bidmc_31")
    b = _beats(reference_build, "BIDMC", "bidmc_31").beat_ms.to_numpy()
    s = sdnn_from_beats(b, rec.artifact_regions(), nn=False)
    assert s == pytest.approx(31, abs=1.0)                  # not the automatic 151.2 ms
    assert sdnn_from_beats(rec.ecg_beats_ms, rec.artifact_regions(), nn=False) == pytest.approx(36.3, abs=0.05)


@pytest.mark.parametrize("rid", bidmc.REANCHOR)
def test_bidmc_reanchor_keeps_beats_and_limit(reference_build, rid):
    rec = next(r for r in load_dataset("BIDMC") if r.recording_id == rid)
    got = _beats(reference_build, "BIDMC", rid).beat_ms.to_numpy()
    assert got.size == rec.ecg_beats_ms.size
    excl = reference_build["exclusions"]
    regs = [(a, b) for a, b in excl[(excl.dataset == "BIDMC") & (excl.recording_id == rid)][["start_ms", "end_ms"]].to_numpy()]
    limit = bidmc.move_limit_ms(rec.ecg_beats_ms, regs)
    assert np.max(np.abs(got - rec.ecg_beats_ms)) <= limit + 1e-9
    # each beat stays within the limit of its own stored beat (hand edits kept)
    ch = reference_build["changes"]
    moved = ch[(ch.dataset == "BIDMC") & (ch.recording_id == rid) & (ch.action == "moved")]
    assert len(moved) == int(np.sum(got != rec.ecg_beats_ms))
    assert (moved.reason == "re-anchor").all()


def test_bidmc_saturated_stretches_excluded(reference_build):
    assert bidmc.SATURATION_RECORDS == ("bidmc_27",)
    excl = reference_build["exclusions"]
    sat = excl[(excl.dataset == "BIDMC") & (excl.origin == "ref-build: ECG saturation")]
    assert set(sat.recording_id) == {"bidmc_27"}
    # the missed beat at 226.62-226.88 s lies on a saturated stretch
    s27 = sat[sat.recording_id == "bidmc_27"]
    assert ((s27.start_ms <= 226_700) & (s27.end_ms >= 226_700)).any()


def test_bidmc_31_kept_as_is_and_flagged(reference_build):
    # user decision (3.4): no saturation in bidmc_31, beats kept, record flagged
    f = reference_build["flags"]
    assert ((f.dataset == "BIDMC") & (f.recording_id == "bidmc_31")).any()
    ch = reference_build["changes"]
    assert not ((ch.recording_id == "bidmc_31") & (ch.action != "moved")).any()


# ---------------------------------------------------------------- 3.5 HRV-Lab review list
# The counts belong to ref-v1, i.e. to the curated inputs before the 3.6 GUI edits, so
# they are checked on the frozen ref-v1 build in outputs/, not on a build of the live
# inputs. HRV117M/anticipatory is not listed under the pinned rule: its suspect interval
# is the first of the series, which median_filter(mode="nearest") cannot flag (user
# decision, task 3.5: keep the rule as pinned).

REF_V1 = OUTPUTS / "references" / "ref-v1"
needs_ref_v1 = pytest.mark.skipif(not (REF_V1 / "manifest.json").exists(), reason="no frozen ref-v1 build in outputs/")


@needs_ref_v1
def test_ref_v1_lab_counts():
    """2.1 and 3.1 on the pre-review inputs: 403 lab recordings from 48 subjects."""
    s = pd.read_csv(REF_V1 / "sdnn.csv")
    lab = s[s.dataset == "HRV-Lab"]
    assert len(lab) == 403 and lab.subject_id.nunique() == 48
    assert {"Day_1_Teen/HRV127T/physical_stress", "Day_2_Teen/HRV130T/physical_stress"} <= set(lab.recording_id)


@needs_ref_v1
def test_lab_review_list():
    text = (REF_V1 / "lab_review.md").read_text()
    assert "Day_1_Mom/HRV123M/baseline" in text


@needs_ref_v1
def test_lab_review_counts():
    f = pd.read_csv(REF_V1 / "flags.csv")
    lab = f[f.dataset == "HRV-Lab"]
    assert len(lab) == 38
    assert int((lab.flag == "label error suspected").sum()) == 11


def test_lab_review_entries_have_times_and_cause(reference_build):
    lab = reference_build["lab_review"]
    assert {"start_ms", "end_ms", "rr_ms", "kind", "cause"} <= set(lab.columns)
    assert set(lab.cause) <= {"label error", "ectopy/pause"}


# ---------------------------------------------------------------- 3.7

def test_rebuild_reproduces_identical_sdnn(reference_build, tmp_path):
    from sdnnbench.references.build import build_references
    from sdnnbench.scripts.build_references import same_sdnn

    build_references(out_dir=tmp_path / "ref-v1", plots=False)
    assert same_sdnn(reference_build["out_dir"], tmp_path / "ref-v1")


# ---------------------------------------------------------------- versioning (3.6, 3.7)

def test_build_refuses_to_overwrite_version_with_changed_inputs(tmp_path):
    import json

    from sdnnbench.references.build import VersionConflict, build_references

    out = tmp_path / "ref-vX"
    build_references(out_dir=out, plots=False, datasets=("CapnoBase",))
    m = json.loads((out / "manifest.json").read_text())
    k = next(iter(m["inputs_sha256"]))
    m["inputs_sha256"][k] = "0" * 64
    (out / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(VersionConflict):
        build_references(out_dir=out, plots=False, datasets=("CapnoBase",))


@needs_ref_v1
def test_references_change_only_where_inputs_changed(reference_build):
    """3.6: against frozen ref-v1, SDNN and flags differ only for recordings whose inputs changed."""
    import json
    from pathlib import Path

    from sdnnbench.records.hashing import changed

    old = json.loads((REF_V1 / "manifest.json").read_text())["inputs_sha256"]
    new = json.loads((reference_build["out_dir"] / "manifest.json").read_text())["inputs_sha256"]
    edited = {str(Path(p).parent.relative_to("data/raw_data")) for p in changed(old, new)}

    key = ["dataset", "recording_id"]
    a = pd.read_csv(REF_V1 / "sdnn.csv").set_index(key)
    b = reference_build["sdnn"].set_index(key)
    cols = [c for c in a.columns if c.startswith("sdnn")]
    differ = {rid for (_, rid) in a.index.symmetric_difference(b.index)}   # recordings added or dropped
    differ |= {rid for (ds, rid) in a.index.intersection(b.index)
               if not np.allclose(a.loc[(ds, rid), cols].to_numpy(float),
                                  b.loc[(ds, rid), cols].to_numpy(float), equal_nan=True)}
    fa = set(map(tuple, pd.read_csv(REF_V1 / "flags.csv")[key + ["flag"]].to_numpy()))
    fb = set(map(tuple, reference_build["flags"][key + ["flag"]].to_numpy()))
    differ |= {t[1] for t in fa ^ fb}
    assert differ <= edited
