# Prompt #
## Task ##
Create python respository inside 

scripts
sleep_stage_prediction_classical, for training a LDA for 4 stage sleep stage for 30 second epoch from raw 3 axis accelerometer and PPG signal from wearable device. The following functionalities should be handled. The main training script will be given a hydra config for customizing the behaviour of each functionality

### Data input ###
Raw data and sleep stage annotations present in csv files. Each csv file corresponds to one night of sleep data. The functionalities and customizability offered by load_raw_data from  run_sleep_stage_prediction_torch.py should be present. The loaded data should be split into train and validation splits

### Data Cleaning and Resampling ###
The functionalities and customizability offered by clean_and_resample in run_sleep_stage_prediction_torch.py should be present

### Feature extraction for LDA ###
The input for LDA would be heart rate features, breathing rate features and motion features extracted for multiple, conigurable windows (for eg, [30, 60, 120, 300, 600] seconds) centered around the prediction window. For each window we extract the features as follows:

#### Heart Rate features ####
See the Heart Rate section in  sleep_staging_lda_samsung_paper.ipynb. The list of time domain features, frequency domain features and nonlinear domain features is configurable (will be a subset of features returned by neurokit2.hrv (Some features would need to be inverted to convert from interval to rate)

#### Respiratory rate features ####
See the Respiratory Rate section in sleep_staging_lda_samsung_paper.ipynb. Steps to extract respiratory signals from PPG (As shown in the BIDMC subsection)
* Apply butterworth high pass, frequency 0.067 Hz, followed by low pass, frequency 35 Hz
* Get PPG peaks, and then calculate peak_widths using scipy.signal.peak_widths
* Remove outliers for peak widths
* Apply butterworth band pass, (0.067 Hz, 1 Hz) for filtering in only respiratory signals
Extract a subset of features from returned by neurokit.rsp_rrv 

#### Motion features ####
See activity_count.py, sleep_wake_basic.ipynb. We extract motion signal using two ways
* FMPre: Filtering to remove gravity, and then taking magnitude
* FMPost: Magnitude, and then filtering to remove gravity basline (equivalent to ENMO)
We then calculate the features (ZCM, Time above threhold (TIM) and Proportional Integration Mode (PIM) for each of the two motion signals (6 features), and return subset of features (configurable)

### LDA training ###
The LDA model is trained using the features extracted from the previous module on training split. Validation should be done validation split. Implement the repo, by having sub modules for each task (Data loading, cleaning, feature extraction, dataloader and training)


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
