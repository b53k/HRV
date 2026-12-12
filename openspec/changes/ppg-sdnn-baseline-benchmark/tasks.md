# Tasks

## 1. Setup

- [x] 1.1 Create the `sdnnbench/` package skeleton (`records`, `references`, `protocol`, `baselines/`, `scripts/`, `tests/`) and an `outputs/` directory, and add `outputs/` to `.gitignore`. Verify `python -c "import sdnnbench"` succeeds.
- [x] 1.2 Add `pytest` as a dev dependency with `uv`, and verify `.venv/bin/pytest --version` runs and an empty `sdnnbench/tests` run passes.
- [x] 1.3 Write `protocol/protocol-v1.json` with every setting in design D4 (grid 100 Hz, gap 250 ms, window 120 s, coverage 80%, NN rule 250–2000 ms / 30% / median of 5, upslope 350 ms, 5 folds, bootstrap 2000, seeds, affine calibration). Write a loader that rejects missing keys, and verify a test loads it and fails on a file with a key removed.

## 2. Records layer

- [x] 2.1 Implement the HRV-Lab loader using `src.exclusions.find_project_recordings` and `src.identity.subject_id`: `Day_*` cohorts only, recordings with ECG peaks and non-empty PPG, millisecond timestamps, curated PPG beats, corrected ECG beats, mask regions and sampling gaps over 250 ms. Never open `At_Home`, `at-Home-sdnn.csv` or `polarHRM.csv`. Verify a test yields 403 records from 48 subjects in ref-v1 and 401 from 48 in ref-v2 (two recordings masked end to end in the 3.6 review, user decision).
- [x] 2.2 Implement the public-dataset loaders on top of `visualize_updated.load`. They return the shared record shape with exclusions split by source, BIDMC subject IDs read from `*_Fix.txt`, and GalaxyPPG `Pnn` IDs. Verify a test reports BIDMC 50 records / 43 subjects, MIMIC 93, CapnoBase 42, Watch 259 units / 23 subjects and E4 267 / 24.
- [x] 2.3 Implement timestamp-based resampling to the uniform grid (not `src.resample.to_uniform_grid`, which is linear): PCHIP for raw lab PPG followed by Chebyshev II 0.528–8 Hz at the true rate, cubic spline for public filtered PPG, and no interpolation across gaps. Verify with synthetic tests: a sinusoid with dropped samples is recovered on the grid, and a 300 ms gap becomes an exclusion region.
- [x] 2.4 Write a curated-input hash check (SHA-256 of every file the loaders read), and verify a test confirms that loading all six datasets leaves every hash unchanged.

## 3. Reference labels (`ref-v1`; `ref-v2` after the 3.6 review)

- [x] 3.1 Build references from the hand-curated ECG peaks as stored (lab `.npz` corrected ECG peaks, never `hrv_log.txt`; BIDMC, MIMIC PERform and GalaxyPPG curated peak files), with beats inside ECG or PPG artifact regions ignored, and write the beat table, SDNN table, flag list and manifest to `outputs/references/ref-v1/`. Verify a test shows lab reference SDNN without the NN rule matches the logged final values for all lab recordings within 0.01 ms (403 in ref-v1, 401 in ref-v2).
- [x] 3.2 Use `ecg_peak_x_expert` as the CapnoBase reference (the only dataset not on the curated ECG peaks), and write a per-record report of hand-curated vs expert SDNN with the reason from design D3. Verify that 0147 SDNN is ≈13.2 ms, that hand-curated and expert agree within 0.5 ms in every record except 0142, 0147 and 0329, and that hand PPG vs reference limits of agreement reproduce about [−3.3, +6.6] ms on whole records.
- [x] 3.3 Implement the GalaxyPPG chunk-boundary repair (design D3), outside artifact regions only and leaving every curated beat in place, with change-log entries, and save one plot per added beat under `outputs/references/ref-v1/review/`. Verify by inspecting the plots that each added beat sits on a QRS, and that P18_screen-reading's E4-pair reference drops from about 87 ms toward about 44 ms.
- [x] 3.4 Implement BIDMC re-anchoring for bidmc_15, 27, 31, 32 and 44, and add the saturated ECG stretches in 27 to the ECG exclusions (bidmc_31 has no saturated stretch; its beats are kept and it is flagged, user decision). Verify that bidmc_15 reference SDNN falls from 98.0 to about 8 ms, that bidmc_31 stays near the hand-corrected value (about 31 ms), that each record keeps its beat count with no move beyond the design D3 limit, and that the change log lists every moved beat.
- [x] 3.5 Write the HRV-Lab review list (38 NN-rule-flagged recordings under the pinned rule, the 11 suspected label errors highlighted, suspect interval times and cause). Verify the file lists `Day_1_Mom/HRV123M/baseline`. (The earlier audit's 44/13, which included `Day_1_Mom/HRV117M/anticipatory`, used a median taken inside each stretch; the user chose to keep the pinned rule.)
- [x] 3.6 (Manual, user) Review the highlighted lab recordings in the existing correction GUI and fix any confirmed label errors. Then rebuild the references and verify the manifest's input hashes and version changed for exactly the edited recordings. Skip if the user decides to leave labels as they are; record the decision in the manifest.
- [x] 3.7 Document the reference build (sources, repairs, flags, versioning) in `sdnnbench/README.md`, and verify the documented command rebuilds `ref-v1` with identical SDNN values.

## 4. Evaluation harness

- [x] 4.1 Implement 120 s windowing with 80% reference coverage, plus whole-recording and 60 s sensitivity units. Verify a synthetic test (a 90 s recording yields no 120 s window) and a lab test (counts of kept windows are reported).
- [x] 4.2 Implement the shared interval path: exclusions via `src.metrics.compute_rr_intervals`, the NN rule in one function applied to both reference and prediction, and removed fractions recorded. Verify unit tests for rule edge cases and for symmetry (the same function is called on both sides).
- [x] 4.3 Implement subject-grouped 5-fold splits with the recorded seed via `src.splits.grouped_kfold`. Verify a test that no subject appears in two folds and that no public-row window can enter a training set.
- [x] 4.4 Implement scoring: MAE with subject-cluster bootstrap CI, bias, limits of agreement, r, difference percentiles, counts, coverage, training-fold-mean fallback for abstentions, affine calibration, and paired-difference CIs. Verify against a hand-computed toy example and against the measured lab anchor (predict-the-mean MAE about 18 ms).
- [x] 4.5 Implement table output (CSV plus Markdown) with automatic not-held-out flags from `trained_on`, and embed protocol, reference and package versions. Verify a test with a fake method declaring `designed: [BIDMC]` flags exactly that cell.
- [x] 4.6 Freeze the protocol: tag `protocol-v1` after 3.6, document the freeze rule in `sdnnbench/README.md`, and verify the harness refuses to write results whose config hash differs from the tagged version without a version bump.

## 5. Baselines

- [ ] 5.1 Implement the method interface (design D5) and the shared upslope-timing function. Verify the golden test: curated beats re-timed on the upslope, whole records, `ref-v2` without repairs, reproduce lab 4.0, Watch 5.6 and E4 5.4 ms within 0.5 ms (lab was 4.2 on the pre-review ref-v1 inputs).
- [ ] 5.2 Implement the anchors: predict the training-fold mean, and HR-only regression on Elgendi-upslope mean interval. Verify they run on all six rows and that lab MAE lies within the measured 16–19 ms range.
- [ ] 5.3 Implement the curated-beat references (as-is and upslope-retimed), labelled human-in-the-loop. Verify the as-is lab MAE is about 12.4 ms under the NN rule on whole records (12.5 on the pre-review ref-v1 inputs).
- [ ] 5.4 Implement Elgendi with peak and upslope timing, and MSPTDfast v2 with upslope timing at 100 Hz, with pinned NeuroKit2. Verify whole-record lab MAE of about 11.2, 5.5 and 4.3 ms, and that MSPTDfast declares `designed` on BIDMC, CapnoBase and MIMIC PERform.
- [ ] 5.5 Implement HeartPy (its peaks through the shared NN rule). Verify it runs on all rows and that lab MAE is about 13.9 ms on whole records.
- [ ] 5.6 Implement the PaPaGei-S probe (vendored weights, CPU load, published preprocessing with the band-pass re-implemented, window-mean embeddings, RidgeCV on lab folds) with `pretrained: [BIDMC, MIMIC PERform]`. Verify the lab MAE is near the measured 16.9 ms and the flags appear on exactly those two rows.
- [ ] 5.7 Implement the pulse-interval feature regression on Elgendi-upslope beats. Verify it runs under subject-grouped folds and reports per-fold results.
- [ ] 5.8 Document in `sdnnbench/README.md` how to add a new method (implement the interface, declare `trained_on`, run the harness). Verify by adding a toy method exactly as documented: it appears as a column with its flags and a paired-difference CI against the re-timed curated beats, and is then removed.
- [ ] 5.9 Produce the baseline table (`protocol-v1`, `ref-v1` or later) for all six rows, raw and calibrated, with the BIDMC row also reported without the five re-anchored records (design risks), and document how to regenerate it. Verify the regeneration command recreates identical numbers.

## 6. Integration

- [ ] 6.1 Run the full pipeline end to end from a clean `outputs/` (references and baselines), and verify all tests pass, curated-input hashes are unchanged, and the final table states protocol, reference and package versions.
