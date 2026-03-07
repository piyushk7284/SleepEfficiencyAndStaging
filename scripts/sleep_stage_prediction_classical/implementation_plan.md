# LDA-Based 4-Stage Sleep Stage Prediction Classical Repository

Build a complete Python package at `scripts/sleep_stage_prediction_classical/` that trains a Linear Discriminant Analysis (LDA) model for 4-stage sleep staging (wake/light/deep/rem) from raw 3-axis accelerometer and PPG signals, using Hydra for configuration.

## Proposed Changes

### Package Layout

```
scripts/sleep_stage_prediction_classical/
├── __init__.py
├── run_sleep_stage_prediction_classical.py   # Hydra main entry point
├── data_loading.py                           # CSV/Parquet loading, column mapping, train/val split
├── data_cleaning.py                          # Drop initial 'other', group annotations, resample
├── features/
│   ├── __init__.py
│   ├── heart_rate_features.py                # PPG → HRV features (time/freq/nonlinear)
│   ├── respiratory_features.py               # PPG → respiratory signal → RRV features
│   └── motion_features.py                    # FMPre/FMPost → ZCM/TIM/PIM
├── feature_extraction.py                     # Multi-window feature extraction orchestrator
└── training.py                               # LDA training + validation
```

Hydra config:
```
config/sleep_stage_prediction_classical/
├── sleep_stage_prediction_classical.yaml     # Main config with defaults
├── dataset_config/
│   └── default.yaml                          # Column mappings, file list, stage mapping, val split
└── data_config/
    └── default.yaml                          # Cleaning, resampling, feature windows, feature selection
```

---

### Data Loading Module

#### [NEW] [data_loading.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_loading.py)

Mirrors the `load_raw_data` function from [run_sleep_stage_prediction_torch.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_torch/run_sleep_stage_prediction_torch.py):

- **`load_raw_data(filepath, dataset_config)`** — reads CSV/parquet, renames columns via `column_names_mappings` (date_time, acc_x/y/z, ppg, sleep_stage_annot), casts types, maps annotations through `sleep_stage_mapping.events_list`
- **`load_all_data(dataset_config)`** — reads `raw_signal_file_list`, loads all files, splits into train/val based on `dataset_config.validation_split` (fraction or list of filenames)

---

### Data Cleaning Module

#### [NEW] [data_cleaning.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_cleaning.py)

Mirrors `clean_and_resample` from the torch script:

- **`clean_and_resample(df, cleaning_config)`** — drops initial 'other' rows (configurable), groups annotations into `annotation_window`-second epochs, resamples signals via pchip or antialiasing method. Returns `(resampled_df, grouped_sleep_stages)`
- Imports resampling utils from `sleep_stage_prediction_torch.utils.resampling_utils`

---

### Feature Extraction Modules

#### [NEW] [features/heart_rate_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/heart_rate_features.py)

Based on the Heart Rate section from [sleep_staging_lda_samsung_paper.ipynb](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/notebooks/sleep_staging_lda_samsung_paper.ipynb):

- **`ppg_process(ppg_signal, sampling_rate, method)`** — clean PPG, find peaks, compute rate (from notebook)
- **`extract_hrv_features(ppg_signal, sampling_rate, feature_config)`** → dict of features
  - Uses `nk.hrv()` to compute all HRV metrics
  - `feature_config` specifies which subsets of `time_domain_features`, `frequency_domain_features`, `nonlinear_domain_features` to use
  - Default time domain: `HRV_RMSSD, HRV_pNN50, HRV_pNN20, HRV_MeanNN, HRV_Prc80NN, HRV_Prc20NN`
  - Default frequency domain: `HRV_HF, HRV_LF, HRV_VLF, HRV_TP`
  - Default nonlinear domain: `HRV_SD1, HRV_SD2, HRV_SD1SD2, HRV_CSI, HRV_CVI, HRV_CSI_Modified`
  - Applies `invert_features_to_rate_dict` (e.g. `HRV_MeanNN → HRV_Rate = 1000/value`)

#### [NEW] [features/respiratory_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/respiratory_features.py)

Based on the Respiratory Rate section from the notebook (BIDMC pipeline):

- **`extract_respiratory_signal(ppg_signal, sampling_rate, resp_config)`** → respiratory signal + resp_fs
  1. Apply butterworth high-pass at 0.067 Hz
  2. Apply butterworth low-pass at 35 Hz
  3. Find PPG peaks via `neurokit2.ppg_peaks` with elgendi method
  4. Calculate `scipy.signal.peak_widths`
  5. Remove outliers from peak widths (configurable method/threshold from notebook's `remove_outliers`)
  6. Resample peak widths to target respiratory frequency using PCHIP
  7. Apply butterworth band-pass (0.067 Hz – 1 Hz)
- **`extract_rrv_features(resp_signal, resp_fs, feature_config)`** → dict of features
  - Process respiratory signal through `nk.rsp_process`
  - Extract RRV features via `nk.rsp_rrv`, return configurable subset

#### [NEW] [features/motion_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/motion_features.py)

Based on [activity_count.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_algo/activity_count.py) and [sleep_wake_basic.ipynb](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/notebooks/sleep_wake_basic.ipynb):

- **`compute_motion_signals(acc_xyz, sampling_rate, motion_config)`** → dict with `fmpre` and `fmpost`
  - FMPre: `remove_gravity()` → magnitude (filter then magnitude)
  - FMPost: magnitude → `remove_gravity()` (magnitude then filter, equivalent to ENMO)
  - Configurable gravity filter cutoff and order
- **`extract_motion_features(motion_signals, sampling_rate, feature_config)`** → dict of features
  - For each motion signal (FMPre, FMPost), compute configurable subset of:
    - ZCM (`garmin_zcm` from activity_count)
    - TIM (`time_above_threshold` from activity_count)
    - PIM (`proportional_integration_mode` from activity_count)
  - Returns features like `fmpre_zcm`, `fmpre_tim`, `fmpre_pim`, `fmpost_zcm`, `fmpost_tim`, `fmpost_pim`

---

### Feature Extraction Orchestrator

#### [NEW] [feature_extraction.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/feature_extraction.py)

- **`extract_features_for_epoch(df, epoch_center_idx, window_sizes, sampling_rate, feature_config)`**
  - For each window size in `window_sizes` (e.g. `[30, 60, 120, 300, 600]`), extract a window centered on the epoch
  - Extract HR features, respiratory features, motion features for each window
  - Return a flat dict with keys like `hr_HRV_RMSSD_30s`, `hr_HRV_RMSSD_60s`, `resp_RRV_MeanBB_30s`, `motion_fmpre_zcm_30s`, etc.
- **`extract_features_for_night(df, grouped_sleep_stages, sampling_rate, feature_config)`** → `(feature_matrix, labels)`
  - Iterates over all 30s epochs, calls `extract_features_for_epoch` for each
  - Constructs numpy feature matrix and label vector
  - Handles edge cases (windows extending beyond signal boundaries → pad/skip)

---

### Training Module

#### [NEW] [training.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/training.py)

- **`train_lda(X_train, y_train, lda_config)`** → fitted sklearn LDA model
  - Uses `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`
  - Configurable solver, shrinkage, n_components via `lda_config`
- **`evaluate_model(model, X_val, y_val, events_list)`** → metrics dict
  - Accuracy, per-class precision/recall/F1, confusion matrix
  - Cohen's kappa
- **`save_model(model, output_path)`** — joblib serialization

---

### Main Entry Point

#### [NEW] [run_sleep_stage_prediction_classical.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/run_sleep_stage_prediction_classical.py)

Hydra-managed pipeline:
1. Load all files → split into train/val
2. For each file: clean & resample → extract features
3. Concatenate features across files
4. Train LDA on training features
5. Evaluate on validation features
6. Save model + results

---

### Hydra Configuration

#### [NEW] [sleep_stage_prediction_classical.yaml](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/config/sleep_stage_prediction_classical/sleep_stage_prediction_classical.yaml)

Main config with `defaults` for `dataset_config` and `data_config`.

#### [NEW] [default.yaml (dataset_config)](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/config/sleep_stage_prediction_classical/dataset_config/default.yaml)

Column mappings, file list path, sleep stage mapping (events_list + stage-to-event mapping), validation split ratio.

#### [NEW] [default.yaml (data_config)](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/config/sleep_stage_prediction_classical/data_config/default.yaml)

Cleaning/resampling settings, feature window sizes, feature selection lists for HR/respiratory/motion, LDA hyperparameters.

---

## Verification Plan

### Manual Verification
Since this is a training pipeline that depends on specific CSV data files (DREAMT dataset etc.), automated testing is limited by the absence of test datasets in the repository. The following manual verification steps should be performed:

1. **Syntax and import check**: Run `python -c "from scripts.sleep_stage_prediction_classical import run_sleep_stage_prediction_classical"` from the repo root to verify all modules import correctly without errors
2. **Dry-run with sample data**: If you have access to a DREAMT or similar CSV file, run the main script:
   ```bash
   python scripts/sleep_stage_prediction_classical/run_sleep_stage_prediction_classical.py \
       dataset_config.raw_signal_file_list=<path_to_file_list>
   ```
3. **Config validation**: Run `python scripts/sleep_stage_prediction_classical/run_sleep_stage_prediction_classical.py --cfg job` to verify Hydra config resolution

> [!IMPORTANT]
> Could you confirm how you want validation split handled — as a fraction of the file list (e.g., `val_ratio: 0.2`), or as an explicit list of filenames? Also, do you have a preferred dataset path for a quick end-to-end test after implementation?
