# Walkthrough: Sleep Stage Prediction Classical (LDA) Repository

## Summary

Implemented a complete Python package at `scripts/sleep_stage_prediction_classical/` for training a 4-stage LDA sleep stage classifier from raw 3-axis accelerometer + PPG signals.

## Package Structure

```
scripts/sleep_stage_prediction_classical/
├── __init__.py
├── run_sleep_stage_prediction_classical.py   # Hydra entry point
├── data_loading.py                           # CSV/Parquet I/O + train/val split
├── data_cleaning.py                          # Annotation grouping + resampling
├── feature_extraction.py                     # Multi-window orchestrator
├── features/
│   ├── __init__.py
│   ├── heart_rate_features.py                # PPG → HRV (neurokit2)
│   ├── respiratory_features.py               # PPG → respiratory → RRV
│   └── motion_features.py                    # FMPre/FMPost → ZCM/TIM/PIM
└── training.py                               # LDA fit + eval + save

config/sleep_stage_prediction_classical/
├── sleep_stage_prediction_classical.yaml
├── dataset_config/default.yaml
└── data_config/default.yaml
```

## Modules Created

| Module | Key Functions | Based On |
|--------|-------------|----------|
| [data_loading.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_loading.py) | `load_raw_data`, `load_all_data` | `run_sleep_stage_prediction_torch.py` |
| [data_cleaning.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_cleaning.py) | `clean_and_resample` | `run_sleep_stage_prediction_torch.py` |
| [heart_rate_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/heart_rate_features.py) | `ppg_process`, `extract_hrv_features` | LDA Samsung-paper notebook |
| [respiratory_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/respiratory_features.py) | `extract_respiratory_signal`, `extract_rrv_features` | BIDMC section of notebook |
| [motion_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/motion_features.py) | `compute_motion_signals`, `extract_motion_features` | `activity_count.py` + `sleep_wake_basic.ipynb` |
| [feature_extraction.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/feature_extraction.py) | `extract_features_for_epoch`, `extract_features_for_night` | New orchestrator |
| [training.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/training.py) | `train_lda`, `evaluate_model`, `save_model` | New (sklearn LDA) |

## Key Design Decisions

- **Resampling utils import**: Used `importlib.util` to load `resampling_utils.py` directly from the torch package, bypassing `utils/__init__.py` which has `h5py` dependency not available in the classical env
- **Validation split**: Random `val_ratio` fraction of the file list (default 0.2)
- **Multi-window features**: Each 30s epoch gets features from 5 configurable windows (30/60/120/300/600s) centred on it
- **Graceful NaN handling**: Failed feature extraction produces NaN values; `SimpleImputer` fills them before LDA

## Verification

All modules import successfully with the `sleep_staging_classical` conda environment:
```
✓ data_loading
✓ data_cleaning
✓ heart_rate_features
✓ respiratory_features
✓ motion_features
✓ feature_extraction
✓ training
```
