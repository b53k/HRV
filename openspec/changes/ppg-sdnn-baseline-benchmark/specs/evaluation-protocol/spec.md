# Spec Delta

## Purpose

Defines one fixed procedure for turning any method's output into scored results on the six datasets, so every table cell is computed the same way and the protocol cannot drift toward a method.

## ADDED Requirements

### Requirement: PPG is placed on a uniform grid from its timestamps
Methods SHALL receive PPG interpolated from its device timestamps onto a uniform grid at a declared rate (default 100 Hz). Interpolation SHALL happen before any filtering. Gaps longer than 250 ms SHALL NOT be interpolated across; they become exclusion regions. Sample-index timing at an assumed rate SHALL NOT be used.

#### Scenario: Irregular lab sampling handled
- **GIVEN** a lab recording with doubled sample intervals and an effective rate of about 44 Hz
- **WHEN** it is prepared for a method
- **THEN** the method receives a uniform 100 Hz series whose sample times follow the original timestamps, and every gap over 250 ms is listed as an exclusion region

#### Scenario: Curated beats carried over by time
- **WHEN** curated PPG beats are passed to a method that uses them
- **THEN** each beat is given at its original time in milliseconds, unchanged by the resampling

### Requirement: Evaluation unit is a fixed 120 s window
The primary unit SHALL be a non-overlapping 120 s window starting at the recording start. A window SHALL be kept only if the retained reference intervals cover at least 80% of it. Whole-recording and 60 s units SHALL be available as declared sensitivity analyses.

#### Scenario: Short recording excluded from primary table
- **GIVEN** a recording with 90 s of usable signal
- **WHEN** primary windows are formed
- **THEN** it contributes no 120 s window and is counted in the reported exclusions

### Requirement: Exclusions are shared and fixed
Each recording's exclusion regions SHALL be fixed before any method runs. They are the union of:
- curated PPG regions;
- curated ECG regions;
- sampling gaps.

Every interval touching an exclusion region SHALL be dropped from both reference and prediction.

#### Scenario: Same stretches dropped on both sides
- **WHEN** a method's beat times and the reference beat times are converted to intervals for a window
- **THEN** both use the identical exclusion list for that recording

### Requirement: One NN rule for reference and prediction
One NN-interval rule SHALL be applied, through the same code path, to reference and predicted intervals. The rule keeps intervals of 250–2000 ms that lie within 30% of the local median of 5. The removed fraction SHALL be reported. Results SHALL also be produced with no rule as a sensitivity analysis.

#### Scenario: Rule applied symmetrically
- **WHEN** a window is scored
- **THEN** the reference SDNN and predicted SDNN are both computed after the same NN rule, and the output records the fraction of intervals removed on each side

### Requirement: Direct SDNN predictors and failures are scored consistently
Methods that output SDNN directly SHALL be scored on the same windows as beat-based methods. A method returning no output for a kept window SHALL be scored with the training-fold mean. Its coverage SHALL be reported.

#### Scenario: Method abstains on a window
- **GIVEN** a method returns nothing for a kept window
- **WHEN** the window is scored
- **THEN** the training-fold mean is used as its prediction, and the method's coverage drops accordingly

### Requirement: Learned methods use subject-grouped splits
Learned methods SHALL be trained and tuned with 5-fold cross-validation on HRV-Lab, grouped by subject. All windows of a subject stay in one fold. Normalisation, hyper-parameters and calibration SHALL be fitted on training folds only. The five public dataset rows SHALL be test-only.

#### Scenario: No subject crosses folds
- **WHEN** the lab folds are generated
- **THEN** no subject ID appears in more than one fold, and the fold assignment is fixed by a recorded seed

#### Scenario: Public rows never used for fitting
- **WHEN** any learned method or calibration is fitted
- **THEN** no BIDMC, MIMIC PERform, CapnoBase or GalaxyPPG window is in its training data

### Requirement: Each cell reports agreement statistics with CIs
Each table cell SHALL report MAE with a 95% CI from a subject-level cluster bootstrap. It SHALL also report:
- Bland–Altman bias and limits of agreement;
- Pearson r;
- the 2.5th and 97.5th percentiles of the differences;
- window and subject counts.

Each method's results SHALL be reported raw and after an affine calibration fitted on training folds. The harness SHALL compute paired MAE differences between any two methods on the same windows, with subject-level bootstrap CIs.

#### Scenario: Cell contents complete
- **WHEN** a results table is produced
- **THEN** every cell contains MAE [CI], bias, limits of agreement and r, and the supplement lists counts, coverage and the calibrated variant

### Requirement: Not-held-out cells are flagged automatically
The results table SHALL flag each cell where the method was trained, pre-trained, designed or tuned on that dataset. Flags SHALL be generated from each method's declared training-data list.

#### Scenario: MSPTDfast flagged on its development sets
- **WHEN** the table is produced
- **THEN** the MSPTDfast v2 cells for BIDMC, CapnoBase and MIMIC PERform carry the "designed on this dataset" flag

### Requirement: Protocol is frozen before method development
The protocol configuration SHALL be recorded with a version identifier. Any later change SHALL produce a new protocol version. All results SHALL state the protocol version.

#### Scenario: Protocol change is visible
- **WHEN** any protocol setting (unit, rule, grid rate, splits) changes after freezing
- **THEN** results produced afterwards carry a new protocol version, and are not mixed with earlier results in one table
