# Proposal

## Why

The paper needs a results table (six datasets × baselines × our method) that a reviewer will accept. Before any model is designed, the baseline columns and the bar the model must beat have to exist, but the measurements summarised in `PROMPT_BASELINE.md` (Results) show three problems. The hand-curated ECG peaks are the reference, but a small, known set of recordings needs a documented decision:
- CapnoBase, where the dataset's expert R-peaks and the curated peaks give the same SDNN in 39 of 42 records, and the ECG trace supports the expert peaks in the other three;
- GalaxyPPG beats dropped by the detector at 300 s chunk boundaries;
- five BIDMC records whose R-peak marks land at different points of the QRS from beat to beat;
- HRV-Lab recordings worth a second look.

There is no frozen, shared evaluation protocol. And the strongest simple baseline is not on the list: our curated beats re-timed on the pulse upslope reach 4.0 ms MAE on HRV-Lab (4.2 before the lab label review) and 5.4–5.6 ms on GalaxyPPG. This change establishes those baseline results, using the months of hand curation rather than redoing it, so that the bespoke model (designed separately) has a fixed, fair bar to beat.

## What Changes

- Build a versioned ECG reference for every recording from the hand-curated ECG peaks, without modifying any curated peak or artifact file. Peaks inside ECG or PPG artifact regions play no part. The only departures, each logged:
  - CapnoBase uses the dataset's expert R-peaks (the one dataset not using the curated ECG peaks);
  - GalaxyPPG: a beat is added where the detector dropped one at a 300 s chunk boundary;
  - BIDMC (5 records): each curated beat is kept and moved to the same point on its own QRS;
  - HRV-Lab: a review list only; nothing changes unless the user edits it.
- Add one evaluation harness, frozen before method work. It runs on:
  - timestamp-based resampling to a uniform grid;
  - fixed 120 s windows;
  - shared artifact exclusions;
  - the NN rule applied identically to reference and prediction;
  - subject-grouped splits.

  It reports MAE, bias, limits of agreement and r, with subject-level bootstrap CIs, raw and calibrated.
- Add the baseline set behind one interface and produce the results table with not-held-out cells flagged:
  - anchors: training mean, heart-rate-only;
  - classical detectors: Elgendi, MSPTDfast v2, HeartPy;
  - reference columns: curated beats as-is, and curated beats re-timed on the upslope;
  - learned: PaPaGei-S probe, pulse-interval feature regression.
- Leave a plug-in point for later methods: any new method, including the bespoke model, runs through the same interface and harness, and gets the same windows, exclusions, statistics, paired comparisons and flags, with no change to the protocol.
- Out of scope: the bespoke model itself (a separate change, to be judged against the results produced here); ECG waveform reconstruction from PPG (PPG→ECG synthesis, Neural ODE/PINN waveform models), syncing PPG and ECG clocks, the At-Home data, and changes to the existing `src/` code (left as is).

## Capabilities

### New Capabilities

- `reference-labels`: ECG reference beats and SDNN per recording and window, taken from the hand-curated ECG peaks (CapnoBase: expert R-peaks), with every departure logged and the curated inputs never altered.
- `evaluation-protocol`: how any method's predictions are windowed, excluded, cleaned, split and scored, and how the results table and its flags are produced.
- `baseline-methods`: the baseline set, the common method interface, and which datasets each baseline is not held out on.

### Modified Capabilities

(none: the project has no existing specs)

## Impact

- **New code:** a new package for loaders, reference labels, harness and baselines, with tests and scripts. It reuses `src/metrics.py`, the subject-grouped splitter `src/splits.py`, the recording discovery and At-Home guard in `src/exclusions.py`, `src/identity.py`, and the readers in `preprocess_external_data/visualize_updated.py`.
- **Inputs, read-only:**
  - the lab `.npz` files under `data/raw_data/Day_*`;
  - the curated public copies in `preprocess_external_data/updated/`.
- **New outputs:** derived reference-label files, per-window predictions, and results tables, all in a new output directory.
- **Dependencies:** existing environment (numpy, scipy, pandas, neurokit2, heartpy, torch, scikit-learn). PaPaGei uses the vendored copy in `external/papagei`. Nothing needs CUDA; everything must run on Apple-silicon CPU/MPS.
- **Unchanged:** everything in `src/` (including the helpers moved there from the deleted `hrvbench/`), the curated data and peak files, and `src/dataset.py` labels.
- **Manual work required:** one review pass of the flagged HRV-Lab recordings in the existing correction GUI. No re-curation of public datasets.
