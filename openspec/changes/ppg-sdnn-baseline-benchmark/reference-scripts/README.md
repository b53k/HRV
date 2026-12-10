# Reference scripts

Exploration scripts that produced the measurements this change relies on. Use them to check that the new `sdnnbench/` code reproduces the same numbers. They are not part of the package: don't import them from it, and don't extend them.

Run them from the repo root with the project environment, for example `.venv/bin/python openspec/changes/ppg-sdnn-baseline-benchmark/reference-scripts/plot_capno.py`. They only read curated data, and they write to `out/` next to themselves.

| File | What it does | Used by |
|---|---|---|
| `hand_anchored.py` | Re-times the curated PPG beats: as-is, re-found on a 100 Hz grid, and on the upslope (max first derivative within 350 ms before the peak, parabolic refinement). Scores them against the ECG reference with the NN rule, on whole recordings, for all six rows. Runs in about 15 s. | Task 5.1 golden test (lab 4.0, Watch 5.6, E4 5.4 ms) and task 5.3 (lab as-is 12.4 ms), on the current (`ref-v2`) inputs |
| `hand_anchored.csv` | Saved output of `hand_anchored.py` on the current curated inputs (after the HRV-Lab review, `ref-v2`): one row per recording with every variant. A re-run reproduces it exactly. | Comparing per-recording values, not just table means |
| `hand_anchored_ref-v1.csv` | The same output on the pre-review inputs (`ref-v1`, 403 lab recordings: lab upslope 4.2, as-is 12.5 ms). Those inputs no longer exist, so it cannot be re-run. | History only |
| `lab_pipelines.py` | Lab loading helpers (`segments`, `gaps`, `COHORTS`) imported by `hand_anchored.py`. Run on its own, it scores the classical detectors on the lab data, which is slow. | Tasks 5.4 and 5.5 (approximate detector numbers) |
| `plot_bidmc.py` | `woody()` is the BIDMC re-anchoring prototype: a QRS template on the ECG derivative, with each beat moved within min(250 ms, 40% of median R-R) and beat membership unchanged. It also draws one review figure per re-anchored record. | Task 3.4 (bidmc_15 98.0 → 8.1, bidmc_31 36.3 → 31.2 ms) |
| `plot_capno.py` | Compares the curated and expert CapnoBase ECG peaks for 0142, 0147 and 0329. It draws the ECG at every beat where they disagree, ignoring artifact regions and applying the NN rule. | Task 3.2 (the reason CapnoBase uses the expert peaks) |

## Notes

- The NN rule in `plot_capno.py` is `scipy.ndimage.median_filter` with size 5 and `mode="nearest"`, keeping 250–2000 ms within 30% of the local median. Pin the package's rule to the same edge handling, or expect differences of a few hundredths of a ms.
- `plot_bidmc.py` computes SDNN with no NN rule, so its values match the BIDMC figures, not the protocol's.
- `out/` holds the review figures from the last run. Delete it any time; the scripts recreate it.
