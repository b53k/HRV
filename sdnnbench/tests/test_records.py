"""Tasks 2.1, 2.2 and 2.4: record counts, record shape, forbidden files, input hashes."""

import numpy as np
import pytest

from sdnnbench.records import DATASETS, EXCLUSION_SOURCES, load_all
from sdnnbench.records.hashing import changed, curated_input_files, hash_inputs
from sdnnbench.records.lab import FORBIDDEN_NAMES, _guard

EXPECTED = {  # dataset: (records, subjects) for the current curated inputs (ref-v2)
    # HRV-Lab: 403 before the 3.6 GUI review (ref-v1, checked in test_references); the user
    # masked Day_1_Teen/HRV127T/physical_stress and Day_2_Teen/HRV130T/physical_stress end
    # to end in that review, so the empty-PPG rule drops them.
    "HRV-Lab": (401, 48),
    "BIDMC": (50, 43),
    "MIMIC PERform": (93, 93),
    "CapnoBase": (42, 42),
    "GalaxyPPG Watch": (259, 23),
    "GalaxyPPG E4": (267, 24),
}


@pytest.mark.parametrize("name", DATASETS)
def test_record_and_subject_counts(records_by_dataset, name):
    recs = records_by_dataset[name]
    n_rec, n_sub = EXPECTED[name]
    assert len(recs) == n_rec
    assert len({r.subject_id for r in recs}) == n_sub
    assert len({r.recording_id for r in recs}) == n_rec


@pytest.mark.parametrize("name", DATASETS)
def test_shared_record_shape(records_by_dataset, name):
    for r in records_by_dataset[name]:
        assert r.dataset == name and r.recording_id and r.subject_id
        assert r.ppg_t_ms.shape == r.ppg_x.shape and r.ppg_t_ms.size > 0
        assert np.all(np.diff(r.ecg_beats_ms) >= 0) and np.all(np.diff(r.ppg_beats_ms) >= 0)
        assert set(r.exclusions) == set(EXCLUSION_SOURCES)
        for regs in r.exclusions.values():
            assert all(a <= b for a, b in regs)
        assert r.native_rate_hz > 0 and r.source_files


def test_lab_details(records_by_dataset):
    recs = records_by_dataset["HRV-Lab"]
    assert all(r.recording_id.split("/")[0].startswith("Day_") for r in recs)
    assert all(not r.ppg_is_filtered for r in recs)
    # irregular ~44 Hz effective rate, not the nominal 50 Hz
    assert 40 < np.median([r.native_rate_hz for r in recs]) < 47
    assert sum(len(r.exclusions["gap"]) > 0 for r in recs) > 0
    for r in recs:
        assert all("at_home" not in str(f).lower() for f in r.source_files)
        assert [f.suffix for f in r.source_files] == [".npz"]


def test_public_details(records_by_dataset):
    bidmc = records_by_dataset["BIDMC"]
    assert all(r.subject_id.startswith("s") for r in bidmc)
    for name in ("GalaxyPPG Watch", "GalaxyPPG E4"):
        assert all(r.subject_id == r.recording_id.split("_")[0] for r in records_by_dataset[name])
    assert {round(r.native_rate_hz) for r in records_by_dataset["GalaxyPPG Watch"]} == {25}
    assert {round(r.native_rate_hz) for r in records_by_dataset["GalaxyPPG E4"]} == {64}
    capno = records_by_dataset["CapnoBase"]
    assert all(r.ecg_beats_expert_ms is not None and r.ecg_beats_expert_ms.size for r in capno)


@pytest.mark.parametrize("name", ["at-Home-sdnn.csv", "polarHRM.csv"])
def test_forbidden_files_refused(tmp_path, name):
    from src.exclusions import ForbiddenDataError

    assert name.lower() in FORBIDDEN_NAMES
    with pytest.raises((PermissionError, ForbiddenDataError)):
        _guard(tmp_path / name)


def test_at_home_paths_refused(tmp_path):
    from src.exclusions import ForbiddenDataError

    with pytest.raises(ForbiddenDataError):
        _guard(tmp_path / "At_Home" / "x.npz")


def test_loading_leaves_curated_hashes_unchanged():
    files = curated_input_files()
    assert len(files) > 1000
    names = {f.name.lower() for f in files}
    assert not names & {"at-home-sdnn.csv", "polarhrm.csv"}
    before = hash_inputs(files)
    n = sum(1 for _ in load_all())
    assert n == sum(v[0] for v in EXPECTED.values())
    assert changed(before, hash_inputs(files)) == []
