# Spec Delta

## Purpose

Provides the set of comparison methods for the results table, run through one interface so each is evaluated under the same protocol and its training-data overlap with the six datasets is declared.

## ADDED Requirements

### Requirement: Common method interface
Every baseline SHALL accept a prepared window and return either beat times in milliseconds or an SDNN value. The window contains the uniform-grid PPG, its exclusion regions and, if used, the curated beat times. Every baseline SHALL also declare its name, version, citation, and its training- or design-data list.

#### Scenario: Beat-based and direct methods both accepted
- **WHEN** the harness runs a beat detector and a direct SDNN regressor on the same window
- **THEN** both produce a scored SDNN for that window without method-specific code in the harness

### Requirement: Required baseline set
The baseline set SHALL include:
- predict the training-fold mean;
- heart-rate-only regression;
- Elgendi detector, systolic-peak timing;
- Elgendi detector, upslope timing;
- curated beats as-is;
- curated beats re-timed on the upslope.

Both curated-beat entries SHALL be labelled human-in-the-loop.

#### Scenario: Required columns present
- **WHEN** the results table is produced
- **THEN** it contains a column for each required baseline on all six dataset rows

### Requirement: Recommended baseline set
The baseline set SHALL include:
- MSPTDfast v2 with upslope timing;
- HeartPy;
- PaPaGei-S frozen embeddings with a ridge head;
- a regression on pulse-interval features.

MSPTDfast SHALL run at 100 Hz.

#### Scenario: Recommended columns present
- **WHEN** the results table is produced
- **THEN** it contains a column for each recommended baseline, with the declared not-held-out flags

### Requirement: Upslope timing is defined once
Upslope timing SHALL place each beat at the maximum of the first derivative within the 350 ms before the beat's systolic peak, refined to sub-sample precision. All upslope-timed baselines SHALL use this definition, and it SHALL be available to later methods.

#### Scenario: Re-timed curated beats reproduce the measured result
- **WHEN** curated beats are re-timed on the upslope and scored on whole recordings under the NN rule
- **THEN** HRV-Lab MAE is within 0.5 ms of 4.0 ms (reference `ref-v2`; 4.2 ms on the pre-review `ref-v1` inputs), and GalaxyPPG Watch and E4 MAE are within 0.5 ms of 5.6 and 5.4 ms

### Requirement: Training-data overlap is declared
Each baseline SHALL declare which of the six datasets it was trained, pre-trained, designed or tuned on. These declarations drive the table flags. The declarations SHALL be:
- MSPTDfast v2: BIDMC, CapnoBase, MIMIC PERform (designed on);
- PaPaGei-S: BIDMC, MIMIC PERform (pre-training pool);
- all other baselines: none.

#### Scenario: PaPaGei flags
- **WHEN** the table is produced
- **THEN** PaPaGei-S cells for BIDMC and MIMIC PERform are flagged, and its other four rows are not

### Requirement: Baselines run without CUDA
Every baseline SHALL run on an Apple-silicon laptop using CPU or MPS, with pinned package versions recorded in the results.

#### Scenario: Full baseline run on laptop
- **WHEN** all baselines are run over the six datasets on a machine without CUDA
- **THEN** the run completes and the results record the package versions used
