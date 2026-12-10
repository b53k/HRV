"""Task 2.3: timestamp-based resampling, synthetic signals."""

import numpy as np
import pytest

from sdnnbench.records.resample import gap_regions, to_grid


def _irregular_times(duration_ms=60_000, step=20.0, drop=0.1, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_ms, step)
    keep = rng.random(t.size) > drop      # dropped samples: doubled intervals
    keep[[0, -1]] = True
    return t[keep] + rng.normal(0, 0.5, keep.sum())


# PCHIP is shape-preserving: it slightly flattens extrema between samples, so its
# worst-case error is larger than the spline's; both track the signal closely.
@pytest.mark.parametrize("method,max_err,rms_err", [("pchip", 0.05, 0.005), ("cubic_spline", 0.005, 0.001)])
def test_sinusoid_with_dropped_samples_recovered(method, max_err, rms_err):
    f_hz = 1.2
    t = np.sort(_irregular_times())
    x = np.sin(2 * np.pi * f_hz * t / 1000)
    g = to_grid(t, x, rate_hz=100, method=method)
    assert np.allclose(np.diff(g.t_ms), 10.0)
    assert g.gaps == [] and np.isfinite(g.x).all()
    err = g.x - np.sin(2 * np.pi * f_hz * g.t_ms / 1000)
    assert np.max(np.abs(err)) < max_err and np.sqrt(np.mean(err ** 2)) < rms_err


def test_grid_follows_timestamps_not_indices():
    # Same samples, but one interval doubled: index timing at an assumed rate would
    # put every later sample 20 ms early. Timestamp interpolation must not.
    t = np.arange(0, 10_000, 20.0)
    t = np.delete(t, 100)
    x = np.sin(2 * np.pi * 1.0 * t / 1000)
    g = to_grid(t, x, rate_hz=100, method="pchip")
    truth = np.sin(2 * np.pi * 1.0 * g.t_ms / 1000)
    assert np.max(np.abs(g.x - truth)) < 0.05


def test_300ms_gap_becomes_exclusion_and_is_not_interpolated():
    t = np.arange(0, 20_000, 20.0)
    t = t[(t <= 10_000) | (t >= 10_300)]           # one 300 ms gap
    x = np.sin(2 * np.pi * 1.0 * t / 1000)
    g = to_grid(t, x, rate_hz=100, method="pchip")
    assert g.gaps == [(10_000.0, 10_300.0)]
    inside = (g.t_ms > 10_000) & (g.t_ms < 10_300)
    assert inside.any() and np.isnan(g.x[inside]).all()
    assert np.isfinite(g.x[~inside]).all()
    assert len(g.segments) == 2


def test_gap_at_threshold_is_bridged():
    t = np.arange(0, 20_000, 20.0)
    t = t[(t <= 10_000) | (t >= 10_240)]           # 240 ms: below the 250 ms threshold
    g = to_grid(t, np.sin(t / 300.0), rate_hz=100, method="pchip")
    assert g.gaps == [] and np.isfinite(g.x).all()


def test_nan_samples_are_missing():
    t = np.arange(0, 20_000, 40.0)
    x = np.sin(2 * np.pi * t / 1000)
    x[(t > 5_000) & (t < 6_000)] = np.nan
    g = to_grid(t, x, rate_hz=100, method="cubic_spline")
    assert len(g.gaps) == 1 and g.gaps[0][0] <= 5_000 and g.gaps[0][1] >= 6_000


def test_lab_path_bandpasses_after_interpolation():
    t = np.sort(_irregular_times(duration_ms=60_000))
    pulse = np.sin(2 * np.pi * 1.2 * t / 1000)
    drift = 5.0 * t / t[-1]                        # baseline wander, removed by the band-pass
    g = to_grid(t, pulse + drift, rate_hz=100, method="pchip", bandpass=True)
    mid = slice(500, -500)
    truth = np.sin(2 * np.pi * 1.2 * g.t_ms / 1000)
    assert np.corrcoef(g.x[mid], truth[mid])[0, 1] > 0.99


def test_short_segment_folded_into_gap():
    t = np.concatenate([np.arange(0, 5_000, 20.0), np.arange(6_000, 6_400, 20.0), np.arange(8_000, 12_000, 20.0)])
    regs = gap_regions(t, 250.0)
    assert len(regs) == 1 and regs[0][0] < 6_000 and regs[0][1] >= 8_000


def test_lab_records_grid_gaps_match_record_exclusions(records_by_dataset):
    recs = [r for r in records_by_dataset["HRV-Lab"] if r.exclusions["gap"]][:20]
    assert recs
    for r in recs:
        g = to_grid(r.ppg_t_ms, r.ppg_x, rate_hz=100, method="pchip", bandpass=True)
        assert np.allclose(np.diff(g.t_ms), 10.0)
        assert g.gaps == r.exclusions["gap"]
        for a, b in g.gaps:
            inside = (g.t_ms > a) & (g.t_ms < b)
            assert np.isnan(g.x[inside]).all()
