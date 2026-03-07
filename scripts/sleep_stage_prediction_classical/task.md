# Sleep Stage Prediction Classical (LDA) Repository

## Tasks
- [x] Create implementation plan
- [x] Create package structure ([__init__.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/__init__.py), submodules)
- [x] Implement [data_loading.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_loading.py) — load CSV/parquet, column mapping, annotation mapping, train/val split
- [x] Implement [data_cleaning.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/data_cleaning.py) — drop initial 'other', group annotations, resample
- [x] Implement [features/heart_rate_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/heart_rate_features.py) — PPG processing, HRV features (time, freq, nonlinear)
- [x] Implement [features/respiratory_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/respiratory_features.py) — respiratory signal from PPG, RRV features
- [x] Implement [features/motion_features.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/features/motion_features.py) — FMPre/FMPost, ZCM/TIM/PIM features
- [x] Implement [feature_extraction.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/feature_extraction.py) — multi-window feature extraction orchestrator
- [x] Implement [training.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/training.py) — LDA training and validation
- [x] Implement [run_sleep_stage_prediction_classical.py](file:///Users/pranavrao/Desktop/CodeScriptsWorkbooks.nosync/WaveHertzSleepEngine.nosync/code/scripts/sleep_stage_prediction_classical/run_sleep_stage_prediction_classical.py) — Hydra main script
- [x] Create default Hydra config YAML
- [x] Verification — all imports pass
