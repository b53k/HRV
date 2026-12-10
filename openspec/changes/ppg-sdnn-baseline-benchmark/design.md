# Design

## Context

See `proposal.md` for the motivation and `PROMPT_BASELINE.md` (Results) for the measurements this plan rests on. The scripts that produced those measurements are in `reference-scripts/` in this change folder (see its README): use them to check reproduced numbers, not as package code.

**Current state:**
- **HRV-Lab:**
  - `.npz` per recording under `data/raw_data/Day_*`, holding raw PPG with millisecond timestamps, curated PPG peak times, corrected ECG peak times and mask regions (ms).
  - The stored `filtered_ppg_masked` was filtered assuming 1/(modal dt) Hz, which is wrong for this irregular, ~44 Hz signal.
  - `src/dataset.py` reads labels from `hrv_log.txt` and depends on `src.exclusions`, `src.identity` and `src.splits`.
- **Public datasets:**
  - Curated copies in `preprocess_external_data/updated/` hold filtered PPG, curated PPG peaks, ECG peaks and artifact regions.
  - The readers in `preprocess_external_data/visualize_updated.py` (`records()`, `load()`) return every panel with times, signals, peaks and regions.
  - CapnoBase files also hold `ecg_peak_x_expert`. The curated `ecg_peak_x` started as a copy of it and was hand-edited in 18 of 42 records.
  - BIDMC `*_Fix.txt` files hold the MIMIC subject ID.
- **Helpers moved into `src/` from the deleted old harness (`hrvbench/`, removed 2026-12-08; backup outside the repo):**
  - `filters.cheby2_bandpass`: the filter behind the curated public filtered PPG.
  - `signals`: contiguous segments, gap regions, `sdnn_ms`, `snap_to_max`.
  - `resample.to_uniform_grid`: linear interpolation, used by `review_galaxy.py`.
  - `splits.grouped_kfold`: subject-grouped folds; raises on leakage.
  - `exclusions`: `Day_*` allowlist recording discovery and At-Home guard.
  - `identity.subject_id`.
  The curation scripts in `preprocess_external_data/` import `filters`, `signals` and `resample`.
- **`src/metrics.py`:** `compute_rr_intervals(peaks_ms, regions)` drops intervals touching a region. It is the project's interval primitive and stays the single source of interval logic.
- **Constraints:**
  - No PPG–ECG clock synchronisation.
  - No At-Home data; polarHRM.csv is ignored.
  - Apple-silicon CPU/MPS only.
  - Curated files are never written by the pipeline.

## Goals / Non-Goals

**Goals:**
- One loader layer that gives every dataset the same in-memory record shape, so references, harness, baselines and any later method share it.
- A protocol fully described by one versioned config file, so freezing it is a single act.
- A fixed bar for any later method: the re-timed curated-beats baseline, with paired-difference CIs against it available from the harness.

**Non-Goals:**
- Changing the existing `src/` helpers. `src/dataset.py` and the curation scripts depend on them, and the curated filtered PPG was produced with `src/filters.py`.
- Changing `src/dataset.py` labels or training loop.
- Beat-level scoring against ECG on HRV-Lab (needs clock sync).
- Re-curating any public dataset by hand.

## Decisions

### D1. New package `sdnnbench/` alongside `src/`
- **Layout:** a top-level package with modules `records`, `references`, `protocol`, `baselines/`, plus `scripts/` and `tests/`.
- **Alternative rejected:** putting the benchmark inside `src/`. `src/` holds the training loader and the helpers the curated data depend on; keeping the benchmark separate means it can never change their behaviour.
- **Reuse, unchanged:**
  - `src.metrics.compute_rr_intervals` for intervals;
  - `src.splits.grouped_kfold` for subject-grouped folds;
  - `src.exclusions.find_project_recordings` and `assert_allowed` for lab discovery and the At-Home guard;
  - `src.identity.subject_id`;
  - `visualize_updated.load` for the public datasets.
- **Not reused:** `src.resample.to_uniform_grid` (linear interpolation; see D4).

### D2. One record shape for all six datasets
Each loader yields records with:
- `dataset`, `recording_id`, `subject_id`, `native_rate_hz`;
- PPG times (ms) and values;
- curated PPG beat times (ms);
- reference ECG beat times (ms);
- exclusion regions (ms) split by source (ppg, ecg, gap).

What each dataset supplies:

| Dataset | PPG signal | subject_id |
|---|---|---|
| HRV-Lab | Raw PPG, filtered later at the true rate (Chebyshev II 0.528–8 Hz) after resampling | Folder ID (HRVnnnM/T) |
| Public datasets | Curated filtered PPG | BIDMC: MIMIC subject ID from `*_Fix.txt` (50 records → 43 subjects); GalaxyPPG: `Pnn`; MIMIC PERform and CapnoBase: record ID |

### D3. References are derived artifacts with a change log and manifest
`references` writes, per dataset:
- a beat table;
- a per-recording SDNN table (whole recording and 120 s windows);
- a change log (added / removed / moved beats with reasons);
- a flag list.

A manifest holds the reference version (`ref-vN`) and SHA-256 of every input file. The output goes under `outputs/references/ref-vN/`.

**Sources:** the hand-curated ECG peaks, as stored, for HRV-Lab, BIDMC, MIMIC PERform and GalaxyPPG. CapnoBase alone uses `ecg_peak_x_expert`:
- Outside artifact regions, with the NN rule, hand-curated and expert SDNN agree within 0.5 ms in 39 of 42 records.
- In 0142, 0147 and 0329 they differ (18.8 vs 16.7, 35.8 vs 13.2, 74.7 vs 82.6 ms). Plots of the ECG at every disagreeing beat favour the expert marks: in 0147 several curated marks sit on the slope or T-wave after the QRS, and in 0329 the expert marks clean beats at 410–480 s that the curated set lacks.
- Choosing by the ECG trace, not by agreement with PPG, keeps the PPG out of the answer key.
- The reference report lists the hand-curated SDNN beside the expert SDNN for every CapnoBase record.

**Artifact regions:** beats inside ECG or PPG artifact regions never affect reference SDNN, repairs or flags. Intervals touching a region are dropped via `compute_rr_intervals`, and repair and flag checks look only outside regions.

**Repairs:**
- **GalaxyPPG:**
  1. For each 300 s detection-chunk boundary inside a unit, re-run the same NeuroKit2 R detector on a 20 s window centred on the boundary.
  2. If the reference has an interval ≥1.6× the local median spanning the boundary, add the detected R inside it.
  3. Manual edits are never touched.
- **BIDMC** (only bidmc_15, 27, 31, 32, 44):
  1. Build the record's QRS template on the ECG derivative.
  2. Re-time each beat to the best template correlation within ±250 ms or ±40% of the median R-R, whichever is smaller, so no beat can jump to a neighbour.

  Beat membership is unchanged. For bidmc_27, the missed beat on a saturated stretch is covered by adding the saturated stretches to the ECG exclusions, not by inventing a beat. bidmc_31 has no saturated stretch; its one missed beat is left as stored and the record is flagged.
- **HRV-Lab:** flag only. The 38 recordings with NN-rule failures under the pinned rule are flagged, and the 11 suspected label errors are listed for manual review in the existing GUI (`ref-v1`). After the review, `ref-v2` flags 29 recordings, 3 with suspected label errors, and has 401 lab recordings (two were masked end to end).
  - If the user edits `.npz` files there, the input hashes change and the next build is a new reference version.
  - Rejected alternative: auto-fixing lab labels, because the curation is the user's and the evidence is heuristic.

### D4. Protocol as a versioned config file
A JSON file `protocol/protocol-vN.json` holds every setting:
- grid rate (100 Hz) and gap threshold (250 ms);
- window length (120 s) and coverage threshold (80%);
- NN rule (250–2000 ms, 30%, median of 5);
- upslope search window (350 ms);
- fold count and seed (5, recorded);
- bootstrap resamples and seed (2000, recorded);
- calibration type (affine).

The harness reads only this file. Results embed the protocol version and reference version.

**Windowing:**
- Windows start at recording start.
- An interval belongs to a window if both beats fall inside it.
- Coverage = sum of kept reference intervals / 120 s.

**Interpolation:** PCHIP for raw lab PPG, cubic spline for the already-filtered public PPG, matching the measurements in `PROMPT_BASELINE.md`. Rejected alternative: linear interpolation (`src.resample.to_uniform_grid`), because it flattens pulse upslopes. That function stays as it is for `review_galaxy.py`, and the protocol does not use it.

### D5. Method interface
A baseline is an object with:
- `name`, `version`, `citation`;
- `trained_on`, using values `designed | pretrained | trained`;
- `fit(train_windows)`, a no-op for training-free methods;
- `predict(window)`, returning `BeatTimes` or `Sdnn`.

The harness turns `BeatTimes` into SDNN through the shared exclusion and NN-rule path. Not-held-out flags are computed from `trained_on`. Upslope timing is one function used by every upslope baseline and available to any later method. A new method is added by implementing this interface and declaring `trained_on`; no harness change is needed.

### D6. Baseline specifics
- **HR-only regression:** uses the mean interval of Elgendi-upslope beats, so it needs no curated beats and applies to every row.
- **MSPTDfast v2:** NeuroKit2 `method="charlton"`, pinned version, run at 100 Hz only (measured duplicate beats at 200 Hz).
- **HeartPy:** its peaks go through the shared NN rule; its own `sdnn` is not used.
- **PaPaGei-S:**
  - Vendored `external/papagei` weights loaded with `map_location="cpu"`.
  - Published preprocessing: 0.5–12 Hz, 125 Hz, 10 s segments, z-score.
  - Segment embeddings are averaged per 120 s window.
  - RidgeCV is fitted on lab training folds.
- **Feature regression:** ridge or gradient-boosted trees on pulse-interval statistics from Elgendi-upslope beats (mean, SD, RMSSD, pNN50, IQR, count), fitted on lab folds.
- **Calibrated variants:** affine fits on lab training folds. For the public rows, the fit is on all lab windows.

### D7. Tests
`pytest` under `sdnnbench/tests/`.
- **Synthetic-signal tests:** known beat times, irregular sampling with dropped samples, gaps, and NN-rule edge cases.
- **Golden tests:**
  - whole-record re-timed curated beats reproduce lab 4.0 / E4 5.4 / Watch 5.6 ms within 0.5 ms on `ref-v2` (lab 4.2 on the pre-review `ref-v1` inputs);
  - lab hand-peak SDNN reproduces the logged values;
  - CapnoBase expert-label SDNN for 0147 is ≈13.2 ms.
- **Invariance test:** curated input hashes are unchanged after a reference build.

## Risks / Trade-offs

- [Manual lab review changes labels after the protocol freezes] → References are versioned. The table states its reference version, and results from different versions are never mixed. Schedule the review before freezing.
- [GalaxyPPG boundary repair adds a wrong beat] → Only add inside a ≥1.6× interval spanning a boundary; log every addition; review the 13–23 affected units by plot.
- [BIDMC re-anchoring is a heuristic] → Limited to 5 listed records. Report BIDMC with and without them.
- [120 s windows drop recordings] → ~45 lab recordings and 18 short GalaxyPPG units drop out. Report whole-recording results as a sensitivity table and list the exclusions.
- [PaPaGei preprocessing needs pyPPG 1.0.41 while the env has 1.0.14] → Re-implement its band-pass (Chebyshev II order 4, 0.5–12 Hz) and state it as a deviation.
- [NeuroKit2 version changes detector behaviour] → Pin the version in results; tests catch drift through the golden numbers.

## Migration Plan

Additive only. New package, config, outputs and tests. Nothing existing is modified or removed, so rollback is deleting `sdnnbench/` and `outputs/`.
