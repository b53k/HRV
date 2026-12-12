# sdnnbench

The benchmark for estimating ECG SDNN from PPG on six dataset rows: HRV-Lab, BIDMC,
MIMIC PERform, CapnoBase, GalaxyPPG Watch and GalaxyPPG E4. It holds:

- **records**: one record shape for every dataset;
- **references**: versioned ECG reference beats and SDNN;
- **protocol**: the frozen evaluation settings;
- **baselines**: comparison methods.

The helpers in `src/` are reused unchanged. Curated inputs are only read. Everything
derived goes under `outputs/`, which git ignores.

Run everything from the repo root with the project environment (`.venv/bin/python`).

## Tests

```
.venv/bin/pytest sdnnbench/tests -q -p no:anyio
```

The suite loads the curated data and builds the references once into a temporary
directory. It takes about 40 s. (`-p no:anyio` only silences a third-party plugin's
deprecation warning.)

## Records (`sdnnbench.records`)

`load_dataset(name)` yields `Record` objects. All times are in milliseconds.

| Row | Records (subjects) | PPG given to methods | Subject id |
|---|---|---|---|
| HRV-Lab | 401 (48); 403 in ref-v1 | Raw PPG with its timestamps (~44 Hz effective, irregular) | `HRVnnnM/T` folder, via `src.identity.subject_id` |
| BIDMC | 50 (43) | Curated filtered PPG, 125 Hz | MIMIC II subject from `*_Fix.txt` |
| MIMIC PERform | 93 (93) | Curated filtered PPG, 125 Hz | Record id |
| CapnoBase | 42 (42) | Curated filtered PPG, 300 Hz | Record id |
| GalaxyPPG Watch | 259 (23) | Curated filtered PPG, 25 Hz | `Pnn` |
| GalaxyPPG E4 | 267 (24) | Curated filtered PPG, 64 Hz | `Pnn` |

- **HRV-Lab** recordings are found through `src.exclusions.find_project_recordings`, which
  searches only the `Day_*` cohorts. Only the `.npz` files are opened.
  - The loader refuses anything under `At_Home`, as well as `at-Home-sdnn.csv` and
    `polarHRM.csv`.
  - `hrv_log.txt` is read only by the check that compares references with the log.
- **Public rows** are read through `preprocess_external_data/visualize_updated.load`.
- **Exclusions** are split by source:
  - `ppg` and `ecg` hold the curated artifact regions. For HRV-Lab, the mask regions are
    `ppg`; they are applied to the ECG too.
  - `gap` holds sampling gaps: lab timestamp steps over 250 ms, missing public PPG
    stretches, and the GalaxyPPG `gap` rows.
- **Resampling** (`records.resample.to_grid`) works from timestamps onto a 100 Hz grid:
  - lab PPG uses PCHIP followed by `src.filters.cheby2_bandpass` (0.528–8 Hz) at the
    grid rate;
  - public PPG uses a cubic spline;
  - gaps are never bridged: the grid is NaN there and the gap is an exclusion.

  A stretch shorter than 1 s between two gaps counts as part of the gap.
- **Input hashes**: `records.hashing.curated_input_files()` lists every curated file the
  loaders read (3288 files). `hash_inputs()` gives the SHA-256 of each.

## Reference labels (`sdnnbench.references`)

### Build

```
.venv/bin/python -m sdnnbench.scripts.build_references            # writes outputs/references/ref-v2 (current)
.venv/bin/python -m sdnnbench.scripts.build_references --no-plots
```

The build takes about 10 s. It hashes every curated input before and after it runs, and
fails if any input changed.

### Check that a build reproduces

```
.venv/bin/python -m sdnnbench.scripts.build_references --check outputs/references/ref-v2
```

This rebuilds into a temporary directory and compares every SDNN column exactly. It
prints `identical SDNN values` and exits 0, or it exits 1.

### Sources

| Row | Reference beats |
|---|---|
| HRV-Lab | Hand-curated ECG peaks as stored in the `.npz` (`corrected_peak_times_ecg`). Never `hrv_log.txt`. |
| BIDMC | Hand-curated ECG peaks (`*_Peaks.csv`). Five records are re-anchored (see Repairs). |
| MIMIC PERform | Hand-curated ECG peaks (`*_Peaks.csv`). |
| CapnoBase | The dataset's expert R-peaks (`ecg_peak_x_expert`). This is the one row not on the curated ECG peaks. |
| GalaxyPPG | Hand-curated ECG peaks (`*_peaks.csv`), plus beats added at detection-chunk boundaries. |

**Why CapnoBase uses the expert peaks.** `capnobase_report.md` lists the hand-curated
and expert SDNN for all 42 records. Outside artifact regions, with the NN rule, the two
agree within 0.5 ms in 39 records. In 0142, 0147 and 0329 they differ, and the ECG at
every disagreeing beat favours the expert marks.

**Artifact regions.** Beats inside ECG or PPG artifact regions play no part:

- any interval touching a region is dropped (`src.metrics.compute_rr_intervals`);
- repairs and flags look only outside regions;
- the BIDMC template, the BIDMC move limit and the lab QRS statistics use only beats
  outside regions.

A test inserts extra beats into regions and checks that nothing changes.

### Repairs

Every repair is logged in `changes.csv` with the dataset, recording, original time, new
time and reason. No curated beat is removed. Only the BIDMC re-anchoring moves curated
beats.

- **GalaxyPPG `chunk-boundary`.** The curation script found R-peaks in 300 s pieces of
  each subject's ECG, and a beat can be lost at a piece's edge.
  1. Boundaries are placed from the unit's `_info.json`: the subject's ECG start and the
     measured `ecg_fs`.
  2. Where the reference interval spanning a boundary is at least 1.6× the local median,
     touches no exclusion, the same NeuroKit2 detector is re-run on 20 s around the
     boundary.
  3. Each R found inside that interval, at least 300 ms from its neighbours, is added.

  `review/galaxy_<unit>_<time>.png` shows each added beat. A beat shared by the Watch
  and E4 records of a unit gets one figure.
- **BIDMC `re-anchor`.** Applies to bidmc_15, 27, 31, 32 and 44 only.
  1. A QRS template is built on the ECG derivative.
  2. Each beat moves to its best template match within min(250 ms, 40% of the median
     R-R).

  Beat counts do not change. `review/bidmc_reanchor_<record>.png` shows each record.
- **BIDMC `saturation`.** Applies to bidmc_27 only. Stretches where the ECG sits at its
  own rail for 200 ms or more are added to the ECG exclusions, with origin
  `ref-build: ECG saturation`. bidmc_31 never reaches a rail: its one missed beat
  (8.44–9.86 s) is left as stored, the NN rule drops that interval, and the record is
  flagged.

### Flags

`flags.csv` lists every recording whose reference has an interval outside the
exclusions that fails the NN rule. The evaluation can use the flags as an inclusion
filter.

For HRV-Lab, `lab_review.csv` and `lab_review.md` give each suspect interval:

- its times;
- its pattern;
- a suspected cause: **label error** (missed beat, displaced label, extra beat,
  long-then-short) or **ectopy/pause**.

Recordings with a suspected label error are marked **REVIEW** for the correction GUI.
The build never changes a lab label. ref-v1 flags 38 lab recordings, 11 with a
suspected label error. After the GUI review, ref-v2 flags 29, 3 with a suspected label
error.

The NN rule's local median uses `median_filter(mode="nearest")` over the concatenated
interval series, which pads the window with copies of the end interval. An outlier in
the first or last interval of the series therefore sets its own median and is neither
removed nor flagged (for example `Day_1_Mom/HRV117M/anticipatory`, 292 ms at 0.1 s).
This is the pinned rule; an earlier audit that took the median inside each stretch
found 44 and 13.

### Outputs (`outputs/references/<version>/`)

| File | Content |
|---|---|
| `beats.csv` | Reference beat times. Origin is `curated`, `expert`, `re-anchored` or `added:chunk-boundary`. |
| `exclusions.csv` | The fixed exclusion list per record, with source and origin. |
| `sdnn.csv` | Per-record SDNN and counts (columns below). |
| `sdnn_windows.csv` | Non-overlapping 120 s windows from recording start: SDNN, coverage, and `kept` (coverage ≥ 80%). |
| `changes.csv` | The change log. |
| `flags.csv`, `lab_review.*`, `capnobase_report.*` | See above. |
| `manifest.json` | See Versioning. |
| `review/` | Repair figures. |

`sdnn.csv` columns:

- `sdnn_ms`: the protocol value (all exclusions, then the NN rule);
- `sdnn_no_nn_ms`: all exclusions, no NN rule;
- `sdnn_artifact_regions_no_nn_ms`: artifact regions only, no NN rule. This is the
  project's original label recipe; for HRV-Lab it equals the last value in `hrv_log.txt`;
- `sdnn_before_repair_*`: the values before any repair, for repaired records only;
- interval counts and the fraction removed by the NN rule.

### Versioning

- A build is named `ref-vN`.
- `manifest.json` records:
  - the reference and protocol versions, and the protocol hash;
  - the NN rule used;
  - software versions;
  - the SHA-256 of every curated input;
  - the change and flag summaries;
  - the HRV-Lab review decision.
- If a curated file is edited (for example a lab `.npz` corrected in the GUI after
  review), its hash changes. The next build must then get a new version (`--version
  ref-v2`). Results always state the reference version they were scored against, and
  results from different versions are never mixed.
- The build enforces this. It refuses to write into an existing version whose manifest
  lists different input hashes, and `--check <dir>` first reports any recording whose
  inputs changed since that build (exit 1) before comparing SDNN values.
- `ref-v1` is the build from the curated inputs before the HRV-Lab GUI review (task
  3.6): 403 lab recordings.
- `ref-v2` (current) is the build after that review. 20 flagged recordings were edited in
  the GUI; its manifest lists them under `changed_since_previous` and records the review
  decision. Two of them, Day_1_Teen/HRV127T/physical_stress and
  Day_2_Teen/HRV130T/physical_stress, are now masked end to end, so the loader drops
  them (empty PPG) and ref-v2 has 401 lab recordings from the same 48 subjects.
- To build the next version after further edits:
  `build_references --version ref-v3 --previous outputs/references/ref-v2 --decision "..."`,
  and update `REF_VERSION` and `LAB_REVIEW_DECISION` in `references/build.py`.

## Protocol (`sdnnbench/protocol/protocol-v1.json`)

The file holds every evaluation setting:

- grid: 100 Hz, gaps over 250 ms;
- windows: 120 s, 80% coverage;
- NN rule: 250–2000 ms, within 30% of the median of 5, `median_filter` with
  `mode="nearest"`;
- upslope search: 350 ms;
- folds: 5, seed 53;
- bootstrap: 2000 resamples, seed 0;
- calibration: affine.

`load_protocol()` rejects a file with any setting missing. `protocol.intervals` is the
one interval path: exclusions, then the NN rule, then SDNN. It is used for references
and predictions alike.

## Evaluation harness (`sdnnbench.protocol`)

```
.venv/bin/python -m sdnnbench.scripts.evaluate --method pkg.module:MethodClass [--method ...] \
    [--reference outputs/references/ref-v2] [--units 120s 60s whole] [--pair A B] [--out DIR]
```

It writes `outputs/results/<protocol>_<reference>/` by default.

| Module | Role |
|---|---|
| `intervals.clean` | The one interval path: exclusions (`src.metrics.compute_rr_intervals`), then the NN rule over the whole series. The harness calls it for the reference and for every prediction, with the same exclusion list and rule. |
| `windows` | Units: 120 s windows (primary), 60 s windows and whole recordings (sensitivity). |
| `splits` | Subject-grouped lab folds (`src.splits.grouped_kfold`, protocol seed). Public rows are test-only. |
| `scoring` | Cell statistics, subject-cluster bootstrap, abstention fallback, affine calibration, paired differences. |
| `harness.Harness` | Loads a reference version and the records, forms units, runs methods, scores them. |
| `tables` | `write_results`: the CSV and Markdown output, not-held-out flags, versions and the freeze check. |

**Inputs fixed before any method runs.** The harness reads one reference version: its
`beats.csv` and `exclusions.csv`. It refuses to start if any curated input changed since
that build, so the curated PPG beats and the reference always come from the same files.

**Units.**

- Windows are non-overlapping and start at the recording start (0 ms). An interval
  belongs to a window if both of its beats fall inside it.
- A window is kept if the retained reference intervals (after exclusions and the NN
  rule) cover at least 80% of it. A recording with no kept window is counted in
  `unit_counts.csv`.
- Whole recordings are a sensitivity unit with no coverage threshold: every recording
  with a defined reference SDNN is kept, as in the measurements behind the golden
  numbers. Their coverage is reported against the recording length.
- The kept set of each unit type depends only on the reference, so it is the same for
  every method. The harness's reference values equal the reference build's
  `sdnn_windows.csv` and `sdnn.csv`, and a test checks this.

On ref-v2:

| Row | 120 s kept / formed | Recordings without a kept 120 s window | 60 s kept | Whole |
|---|---|---|---|---|
| HRV-Lab | 340 / 756 (47 subjects) | 61 of 401 | 685 | 401 |
| BIDMC | 186 / 200 | 2 of 50 | 356 | 50 |
| MIMIC PERform | 317 / 465 | 2 of 93 | 636 | 93 |
| CapnoBase | 162 / 168 | 0 of 42 | 322 | 42 |
| GalaxyPPG Watch | 276 / 536 | 41 of 259 | 692 | 259 |
| GalaxyPPG E4 | 295 / 566 | 46 of 267 | 733 | 267 |

**What a method sees.** `predict(window)` gets a `Window`, which holds:

- dataset, recording, subject, unit and its bounds;
- `ppg`: the uniform-grid PPG inside the window, built with the protocol's grid rate and
  interpolation, and band-passed for the lab;
- `ppg_beats_ms`: the curated PPG beats at their stored times;
- `regions`: the recording's fixed exclusion list.

It never holds the reference. Training windows passed to `fit` also carry
`target_sdnn_ms`.

A method returns `BeatTimes`, `Sdnn` or `None` (abstain).

- **`BeatTimes`:** the harness asks for every unit of the recording, kept or not, and
  concatenates the beats. They then go through `intervals.clean` and into units exactly
  as the reference beats do. The NN rule's local median therefore sees the same series
  shape on both sides.
- **`Sdnn`:** scored on the same units.
- **`None`, or too few intervals for an SDNN:** an abstention, scored with the
  training-fold mean. Coverage reports the share of units the method answered.

**Folds and fitting.**

- Each lab subject gets a fold from every lab subject, so the fold does not change
  between unit types.
- A method is fitted 6 times: on each set of 4 lab folds (testing on the fifth), then on
  all lab units (testing on the five public rows).
- Each fit's training set is checked: lab units only, and no subject in both training
  and test.
- The fallback mean and the affine calibration (`ref = a + b·pred`) are fitted on the
  same training units.
- A method with `trainable = False` is predicted once and reused.

**Cells.**

- Each cell gives:
  - MAE with a 95% subject-cluster bootstrap CI (2000 resamples, seed 0);
  - bias, and limits of agreement (bias ± 1.96 SD);
  - Pearson r;
  - the 2.5th and 97.5th percentiles of the differences;
  - unit and subject counts;
  - coverage;
  - the NN-rule removed fraction on each side.
- Variants:
  - `raw` (primary);
  - `calibrated`;
  - `no NN rule`: SDNN without the rule on both sides, on the same units.
- `Harness.paired(a, b)` gives MAE(A) − MAE(B) on shared units, with the same bootstrap.

**Flags.** Flags come only from each method's `trained_on`, for example
`{"designed": ["BIDMC", "CapnoBase", "MIMIC PERform"]}`. The kinds are `designed` †,
`pretrained` ‡ and `trained` §, and dataset names must match the six row names exactly.

**Outputs.**

| File | Content |
|---|---|
| `table.md` | All tables, stating the protocol version and hash, the reference version and the package versions |
| `cells.csv` | Every statistic, with the flags |
| `predictions.csv` | Every scored unit |
| `unit_counts.csv` | Units formed and kept |
| `paired.csv` | Paired differences |
| `run.json` | Versions and each method's declarations |

**Known edge case of the pinned NN rule.** On a series of exactly one interval,
`scipy.ndimage.median_filter` returns 0, so the rule removes that interval. Nothing
depends on it: one interval has no SDNN and cannot cover 80% of a window.

## Protocol freeze

`protocol-v1` was frozen on 2026-12-10, after the HRV-Lab GUI review (task 3.6).
`sdnnbench/protocol/frozen.json` records the SHA-256 of its settings, the same hash as
in the ref-v2 manifest. The git tag `protocol-v1` marks commit e80dfd6, which holds that
file. A test checks that the file at the tag still has the frozen hash
(`git show protocol-v1:sdnnbench/protocol/protocol-v1.json`).

**Rule.** A frozen protocol file is never edited. Any change to a setting (unit,
coverage, NN rule, grid, folds, bootstrap, calibration) requires:

1. a new file `protocol-vN.json` with a new `protocol_version`;
2. its own entry in `frozen.json`, added when it is frozen.

`write_results` refuses to write results when:

- the loaded settings' hash differs from the frozen hash of their version;
- the version was never frozen;
- the results directory already holds results of another protocol or reference version.

Results from different protocol or reference versions are therefore never mixed in one
table.
