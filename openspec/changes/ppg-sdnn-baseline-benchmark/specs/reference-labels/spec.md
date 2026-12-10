# Spec Delta

## Purpose

Provides the ECG reference (beat times and SDNN) that every method is scored against. It is taken from the hand-curated ECG peaks (CapnoBase: the dataset's expert R-peaks), with a short list of logged departures, versioned and traceable to the curated inputs it was derived from.

## ADDED Requirements

### Requirement: Curated inputs are never modified
Deriving reference labels SHALL only read the curated inputs: lab `.npz` files, `hrv_log.txt`, and files under `preprocess_external_data/updated/`. All derived reference data SHALL be written to a separate output location.

#### Scenario: Building references leaves curated files unchanged
- **WHEN** the reference-label build runs over all six datasets
- **THEN** the content hash of every curated input file is identical before and after the run

### Requirement: Reference beats come from the hand-curated ECG peaks
For HRV-Lab, BIDMC, MIMIC PERform and GalaxyPPG, the reference beat times SHALL be the stored hand-curated ECG peak times, converted to milliseconds on that recording's ECG clock. The annotation logs SHALL NOT be the source. CapnoBase is the one exception (next requirement).

#### Scenario: Hand-curated peaks used unchanged
- **GIVEN** a MIMIC PERform record, or a BIDMC record not on the re-anchor list
- **WHEN** its reference is built
- **THEN** its reference beats equal the stored hand-curated ECG peaks exactly, and the change log has no entry for it

#### Scenario: Lab label ignores stale log blocks
- **GIVEN** a lab recording whose `hrv_log.txt` holds two annotation blocks with different ECG SDNN values
- **WHEN** its reference is built
- **THEN** the reference SDNN equals the value recomputed from the `.npz` corrected ECG peaks and mask regions, not either log block

### Requirement: CapnoBase uses the expert R-peaks
CapnoBase is the one exception to the curated ECG peaks: its reference SHALL be the dataset's expert R-peaks (`ecg_peak_x_expert`). The build SHALL report the hand-curated SDNN next to the expert SDNN for every CapnoBase record, with the reason for the choice (see design D3).

#### Scenario: CapnoBase uses expert R-peaks
- **WHEN** the reference for CapnoBase record 0147 is built
- **THEN** its beats are `ecg_peak_x_expert`, its SDNN is about 13 ms, and the report shows the hand-curated value (about 36 ms) beside it

#### Scenario: CapnoBase choice changes little elsewhere
- **WHEN** the CapnoBase references are built
- **THEN** the report shows hand-curated and expert SDNN within 0.5 ms for every record except 0142, 0147 and 0329

### Requirement: Peaks inside artifact regions play no part
Beats inside a recording's ECG or PPG artifact regions SHALL NOT affect any reference SDNN. Differences between beat sets inside those regions SHALL NOT count as disagreements, trigger a repair, or raise a flag.

#### Scenario: Extra beats inside an artifact region ignored
- **GIVEN** a recording whose curated peaks include beats inside an artifact region that another beat set lacks
- **WHEN** its reference SDNN is computed or its beats are checked for repairs and flags
- **THEN** those beats change neither the SDNN nor the change log nor the flag list

### Requirement: Known detection defects are repaired and recorded
The build SHALL repair only a documented list of reference-beat defects, outside artifact regions, and SHALL never remove or move a hand edit except by the BIDMC re-anchoring below. It SHALL record every added or moved beat with its dataset, recording, original time, new time and reason.

#### Scenario: GalaxyPPG chunk-boundary beat restored
- **GIVEN** a GalaxyPPG unit with an R-R interval ≥1.6× the local median that spans a 300 s detection-chunk boundary outside artifact regions, with a QRS complex inside it
- **WHEN** its reference is built
- **THEN** one beat is added at that QRS, and the change log lists it with reason `chunk-boundary`

#### Scenario: BIDMC fiducial re-anchored
- **GIVEN** a BIDMC record on the re-anchor list (bidmc_15, 27, 31, 32, 44)
- **WHEN** its reference is built
- **THEN** each stored beat is moved to the same point on its own QRS complex, found by matching the record's QRS template, and every move is listed in the change log with reason `re-anchor`
- **AND** the record has exactly as many beats after re-anchoring as before, and no beat moves by more than 250 ms or 40% of the record's median R-R interval, whichever is smaller

#### Scenario: Re-anchoring keeps hand edits
- **GIVEN** bidmc_31, whose stored peaks include beats moved by hand away from the automatic labels
- **WHEN** its reference is built
- **THEN** each re-anchored beat lies within the move limit of its stored beat, not of the automatic label, and the reference SDNN stays near the hand-corrected value (about 31 ms against 36.3 ms), not the automatic 151.2 ms

### Requirement: Suspect recordings are flagged, not silently changed
The build SHALL flag every recording where the reference contains intervals outside artifact regions that fail the NN rule, or where a labelling error is suspected. It SHALL NOT alter these recordings beyond the documented repairs. Flags SHALL be available to the evaluation as an inclusion filter.

#### Scenario: HRV-Lab review list produced
- **WHEN** the lab references are built
- **THEN** a review list is written naming each flagged recording, the suspect intervals with their times, and the suspected cause (label error or ectopy/pause)

### Requirement: References are versioned
Each reference build SHALL carry a version identifier. It SHALL also carry the hashes of its inputs. Every evaluation result SHALL record the reference version it was scored against.

#### Scenario: Result traceable to reference version
- **WHEN** a results table is produced
- **THEN** it states the reference version, and rebuilding that version from the same inputs reproduces identical reference SDNN values
