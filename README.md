# sEMG Scientific Analysis Lab — KNN and PNN

A Streamlit research/teaching application for surface electromyography (sEMG) gesture analysis. It supports MATLAB MAT and CSV inputs, window-level time-domain feature extraction, optional signal filtering, KNN/PNN experiments, scientific plots, and bilingual thesis-style report export (Arabic + English).

**Research integrity:** the application does not fabricate measurements, sample counts, metrics, references, p-values, or statistical significance. Every reported score is computed from the dataset uploaded and the experiment settings shown in the app. Synthetic data is provided only for software demonstration and is clearly labelled as synthetic in generated reports.

## Current capabilities

- MATLAB MAT ingestion for common MAT files and straightforward numeric datasets in MATLAB v7.3/HDF5 files.
- User selection of signal matrix, aligned gesture-label vector, repetition/recording identifiers, and EMG channels.
- Raw EMG CSV, precomputed-feature CSV, and ZIP archives containing multiple raw-recording CSV files.
- Optional Butterworth band-pass and notch filtering when the true sampling rate is supplied.
- Per-channel MAV, RMS, WL, STD, MAD, IEMG, VAR, ZC, and SSC features.
- Contiguous event/recording-aware window extraction.
- Train / validation / held-out test partitioning, with optional group isolation.
- KNN K and PNN sigma tuning on validation only.
- Accuracy, Macro-F1, balanced accuracy, per-class metrics, confusion matrices, and one-vs-rest ROC curves when supported by the test labels.
- 300-DPI PNG plots, CSV predictions/tuning results, experiment-provenance JSON, and bilingual Word/PDF thesis-style reports.

## Run locally

Python 3.10 or later:

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
~~~

Open the local address displayed by Streamlit, typically http://localhost:8501.

## Supported input workflows

### NinaPro / MATLAB MAT

Upload one or several MAT files (for example, multiple NinaPro subjects), then select the signal matrix (often named emg), select a sample-aligned gesture-label vector (for example restimulus or stimulus if present), then select repetition/recording identifiers and the channels. The app does not assume that repetition is a gesture label. The label vector must have one value per signal sample. If a scalar Subject/Subj field exists, the app adds it to each file; otherwise a standard NinaPro S-number prefix (for example S2_E2_A1.mat) can be selected as the subject identifier. Each file boundary is kept separate. The Frequency scalar is read when it is present and consistent across files.

MATLAB v7.3/HDF5 support covers common numeric datasets. Complex reference-based MATLAB object graphs may require exporting the signal matrix, labels, and identifiers to a tidy CSV file first.

### Custom MATLAB MAT

Select the signal matrix, aligned label vector, recording/subject metadata, and channels manually. The importer infers the smaller matrix dimension as the channel axis; verify the detected samples-by-channels shape before continuing.

### Raw EMG CSV

One row per time sample, a gesture-label column, numeric EMG channel columns, and optional subject/recording/repetition/trial identifiers. Keep rows in time order within each recording.

### ZIP archive — multiple raw recordings

Select **ZIP archive — recording collection** and upload an archive containing raw EMG CSV files. Prefer one CSV per independent recording. Example filenames:

- P1_G1_Resting_R01.csv
- P1_G2_Fist_R02.csv
- P2_G1_Resting_R16.csv

The intake workflow:

1. Validates the archive, size and member-count limits, and rejects unsafe paths, symbolic links, and unusual compression ratios.
2. Reads CSV members in memory; it does not extract files into a public or shared folder.
3. Trims column-name whitespace and removes fully empty rows, recording the count in each file's manifest.
4. Compares column schemas and displays a manifest of filenames, rows, columns, and schema differences.
5. Infers subject_id, gesture_code, gesture_label, and recording_id from the documented filename pattern only when fields are absent. Existing explicit values are preserved.
6. Combines the recordings while retaining source-file and recording boundaries, then shows a data-quality report before feature extraction.

**Cleaning is reviewable:** common channel/time columns are converted to numeric values; non-numeric text becomes visible missing data. Users may opt in to removing fully duplicated rows or rows with missing labels/channel values. These options are off by default. The application does not silently impute values, interpolate signals, or denoise data.

This source currently accepts **CSV files inside ZIP archives**. For MATLAB MAT-only archives, use the existing MAT upload workflow; MAT parsing from inside ZIP is not enabled in this version.

### Precomputed feature CSV

One row per window with a class label, numeric feature columns, and optional subject/recording/trial identifiers. Choose identifiers for group-aware splitting to avoid related windows appearing in multiple partitions.

## Signal processing and features

Filtering is optional and is never enabled silently. Supply the actual sampling frequency before using band-pass or notch filtering. The high cut-off must be below the Nyquist frequency. Forward-backward filtering is performed within contiguous segments and does not cross selected label/recording boundaries. Segments that are too short are left unchanged and counted in preprocessing metadata.

Available features:
- MAV — mean absolute value
- RMS — root mean square
- WL — waveform length
- STD — sample standard deviation (N−1 normalization, matching MATLAB default)
- IEMG — integrated EMG
- VAR — sample variance (N−1 normalization, matching MATLAB default)
- ZC — zero crossings (threshold-dependent)
- SSC — slope sign changes (threshold-dependent)

ZC/SSC thresholds depend on signal units and scale. Record the threshold used. Windows are created within contiguous segments; separated events that have the same class name are not merged.

## Experimental design

- **Training:** fits KNN/PNN and the feature scaler.
- **Validation:** selects K and sigma using Macro-F1.
- **Final test:** held out for final evaluation only.

StandardScaler is fitted on training data only and then applied to validation and test. When group identifiers are selected, each group remains entirely in one partition. If a subject/participant/person identifier is among the selected columns, the first person identifier takes precedence and keeps the entire person in one partition; recording/trial fields remain segmentation metadata. Without a person identifier, the selected columns form a composite group. Use a subject identifier when the research question concerns generalisation to unseen people; use recording/trial/repetition identifiers for independent recording or repetition splits. Row-wise random splitting does not establish subject-independent generalisation.

If every class cannot be preserved across the three partitions under the selected grouping, the application stops and asks the user to revisit the grouping/data instead of silently dropping a class.

## Reports and exports

After a successful final test run, the application can export:
- Bilingual editable Word report.
- Bilingual PDF report.
- ZIP of scientific PNG figures at 300 DPI.
- Test predictions and validation tuning table as CSV.
- Experiment provenance JSON with dataset SHA-256, preprocessing, split counts, features, parameters, metrics, and random seed.

The report covers dataset scope, preprocessing/feature extraction, experiment design, results, discussion, and reproducibility. It does not generate unverified literature references, p-values, confidence intervals, or claims of statistical significance. Add a verified literature review and cite the original dataset and methods before submitting a thesis.

## Enhanced workspace: dataset overview and cross-subject evaluation

The refreshed interface provides a dataset overview with feature-window, class, participant, and recording counts; a participant-by-class distribution table; and checks for missing numeric feature values and fully duplicated rows. Rows are never removed automatically.

### Leave-One-Subject-Out (LOSO)

- Select **Cross-subject evaluation (LOSO)** after extracting features or uploading a feature table.
- Choose a participant identifier such as subject_id and at least one independent recording identifier such as recording_id.
- Each participant is held out once for testing; all remaining participants form the training pool.
- KNN K and PNN Sigma are tuned on a recording-disjoint validation subset drawn only from the training pool.
- StandardScaler is fitted on training data only. The held-out participant is excluded from scaling, fitting, and hyperparameter tuning.
- Every participant must contain the same gesture classes, and enough independent recordings per class must exist to form validation without overlap.
- The validation fold count adapts to the number of independent recordings available per class. With only two recordings per class, it uses two grouped folds, so validation is approximately 50% of the training pool. The effective fraction is displayed in the fold table. This avoids splitting overlapping windows at random but leaves a smaller fitting set.

- The app exports predictions, participant-level metrics, and validation tuning logs as CSV.
- If the training pool has only one recording per class, choose **manual parameters**. The app uses all remaining-participant recordings for fitting and does not fabricate a validation set. Hyperparameters are not tuned in this case, so K and Sigma must be pre-specified and reported as such.


**Methodological caution:** With only two participants, LOSO produces only two directional folds. Treat these scores as preliminary descriptive results, not reliable evidence of population-level generalization or a basis for statistical significance testing. Increase participant and recording counts before making broad claims.

### Interface improvements

- A clearer visual hierarchy and research-workspace header.
- Dataset overview and participant-by-class distribution.
- Separate standard and cross-subject evaluation workflows.
- Methodological warnings for missing identifiers or incomplete participant class coverage.

## Limitations

- This is not a medical diagnostic or clinical decision tool.
- Automatic artifact removal and electrode-quality detection are not implemented.
- Sampling rate is read from a MAT Frequency field when present and consistent across uploaded files; otherwise enter and verify it manually. Signal units are never inferred from an unknown file.
- Synthetic data results must not be presented as measured human sEMG evidence.
- A single descriptive holdout comparison does not establish statistical significance or broad superiority.
- Verify the meaning of stimulus, restimulus, repetition, and related variables against the exact dataset release and acquisition protocol.

## Tests

~~~bash
python -m unittest discover -s . -p 'tests_test_core.py' -v
~~~

GitHub Actions also checks Python syntax and runs the unit test suite on pushes to main and pull requests.

## Deployment

The Streamlit entry point is app.py. Deploy the main branch and set the main file path to app.py in Streamlit Community Cloud. Streamlit rebuilds the app when main is updated; verify the deployment logs and the app after each significant change.

See README_AR.md for the full Arabic workflow and methodology guide.


## Single-class resting baseline datasets

A resting-only dataset can be used for feature extraction, descriptive baseline summaries, and per-recording comparisons. KNN/PNN training and classification metrics are intentionally unavailable for a single class; add the other gesture recordings with their true labels for supervised classification. For CSV files with a regularly spaced time column explicitly expressed in milliseconds, the app infers the sampling rate from the median positive time interval and records the inference source in preprocessing metadata.
