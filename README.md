# Wearable Sleep Staging & Physiological Signal Processing

Sleep–wake estimation and four-stage sleep classification from **tri-axial accelerometry and photoplethysmography (PPG)**. The project connects physiological signal processing, multi-scale feature engineering, statistical classification, spectrogram-based neural inference, and a streaming C feature-extraction engine.

The central question is how much sleep structure can be recovered from peripheral sensor measurements: movement, beat-to-beat timing, and respiratory modulation of the PPG waveform. The repository explores both interpretable physiological representations and learned time–frequency representations.

## What is implemented

| Component | Approach | Output |
| --- | --- | --- |
| Actigraphy baselines | Activity counts, Cole–Kripke and Sadeh scoring, Webster-style rescoring | Binary sleep–wake estimates |
| Feature-based staging | Multi-window HRV, respiratory variability, and motion features; missing-feature handling; Linear Discriminant Analysis (LDA) | Wake, light, deep, and REM classification on 30-second epochs |
| Neural staging | Configurable accelerometer/PPG spectral preprocessing and PyTorch ResUNet inference, with a corresponding TensorFlow/Keras implementation | Per-epoch stage scores, combined across overlapping inference windows |
| Embedded-oriented feature extraction | C11 DSP routines, stateful filters, circular-buffer caches, and a selected 45-feature representation | Streaming feature vectors for a downstream classifier |
| Representation and model experiments | PulsePPG/RelCon exploration, feature ablations, class balancing, tree-based models, and model conversion notebooks | Experiment-specific analyses and comparisons |

```mermaid
flowchart TD
    A[Accelerometer and PPG recordings] --> B[Column mapping, annotation alignment and resampling]
    B --> C[Multi-scale physiological features]
    B --> D[Time-frequency preprocessing]
    C --> E[Feature filtering and train-fitted imputation]
    E --> F[LDA training and evaluation]
    D --> G[ResUNet inference]
    G --> H[Overlap averaging and stage-score CSVs]
    A --> I[Streaming C feature engine]
    I --> J[Selected 45-feature vectors]
```

## Physiological feature pipeline

The classical pipeline combines three feature families rather than treating the sensor streams as interchangeable inputs.

| Signal family | Processing | Example features |
| --- | --- | --- |
| Cardiac | Elgendi PPG cleaning and systolic-peak detection; beat-interval analysis | RMSSD, pNN20/pNN50, interval-derived rates, HF/LF/VLF power, Poincaré SD1/SD2, CSI and CVI |
| Respiratory | PPG peak-width modulation; median-absolute-deviation outlier removal; PCHIP interpolation; respiratory-band filtering | Mean/median breath interval, SDBB, CVBB, and configurable respiratory-rate variability metrics |
| Motion | Gravity removal; filtering before or after vector-magnitude calculation (FMPre/FMPost); activity-count aggregation | Zero-crossing mode (ZCM), time-above-threshold (TIM), and proportional-integrating measure (PIM) |

Features are computed over context windows centered on each prediction epoch. For epoch duration `E` and extension `n`, the analysis window is:

```text
window_seconds = E × (1 + 2n)
```

With `E = 30`, the checked-in configuration uses **30, 60, 120, 300, and 600 seconds** for cardiac and respiratory features, and **30, 90, 210, 450, and 570 seconds** for motion features. Window sets and feature subsets are configurable per family in [the classical data configuration](config/sleep_stage_prediction_classical/data_config/default.yaml).

Whole-night caches reuse PPG peak detections, peak-width measurements, and per-epoch motion counts across overlapping windows. Extraction processes one recording at a time and supports multiprocessing over epochs. The training path excludes ambiguous labels and infinite-valued rows, drops feature columns with excessive training-set missingness, and fits imputation statistics on training data before evaluating LDA.

## Input data and labels

The main workflows accept **one CSV or Parquet file per recording/night**, listed in a text manifest with one path per line. Column names are mapped through a dataset configuration.

| Canonical field | Meaning | DREAMT configuration example |
| --- | --- | --- |
| `date_time` | Sample timestamps | `TIMESTAMP`, interpreted as Unix seconds |
| `acc_x`, `acc_y`, `acc_z` | Three acceleration axes | `ACC_X`, `ACC_Y`, `ACC_Z` |
| `ppg` | PPG waveform | `BVP` |
| `sleep_stage_annot` | Reference sleep-stage annotation | `Sleep_Stage` |

The classical DREAMT configuration maps `W → wake`, `N1/N2 → light`, `N3 → deep`, and `R → rem`. Unrecognized labels become `other`. Supervised feature extraction requires annotations; neural inference can run without them.

Example manifest:

```text
/absolute/path/to/night_001.csv
/absolute/path/to/night_002.parquet
```

Use sampling rates and signal scaling appropriate to the source recordings. The loaders rename and cast columns; they do not infer device units. Dataset access, annotation files, and recording manifests must be supplied separately.

## Getting started

Run the commands below from the repository root. Python 3.10 or newer is needed for the current Python syntax. The C component requires a C11 compiler, `make`, and the standard math library.

```bash
git clone https://github.com/piyushk7284/SleepEfficiencyAndStagingPython.git
cd SleepEfficiencyAndStagingPython
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Core dependencies for the classical workflow
python -m pip install numpy pandas scipy scikit-learn neurokit2 \
  hydra-core omegaconf pyarrow joblib tqdm
```

These are workflow dependencies, not a tested cross-platform lockfile. The root `pyproject.toml` currently configures formatting rather than an installable package. The broader [requirements snapshot](sleep_stage_prediction_requirements.txt) includes legacy TensorFlow/macOS dependencies and does not fully specify the Hydra/PyTorch workflows; use separate environments when reproducing those experiments.

The [Git submodules](.gitmodules) track related implementations. They are not required for the classical entry points below. Several submodule URLs use SSH, so initializing those dependencies requires an appropriate GitHub SSH setup or equivalent HTTPS URLs.

### Extract features, then train LDA

Select `dataset_config=dreamt` explicitly: the classical root configuration refers to a `default` dataset group that is not present in this checkout. Replace the manifest path and adjust the source sampling rate or column mappings if needed.

```bash
python scripts/sleep_stage_prediction_classical/run_feature_extraction.py \
  dataset_config=dreamt \
  dataset_config.raw_signal_file_list=/absolute/path/to/nights.txt \
  features_dir=outputs/classical/features \
  data_config.feature_extraction.num_workers=1

python scripts/sleep_stage_prediction_classical/train_sleep_staging_model.py \
  dataset_config=dreamt \
  dataset_config.raw_signal_file_list=/absolute/path/to/nights.txt \
  features_dir=outputs/classical/features \
  output_dir=outputs/classical/lda \
  dataset_config.val_ratio=0.2 \
  seed=42
```

The first command saves one feature Parquet per recording, with feature columns and a `label` column. Existing feature files are skipped; use a fresh directory when changing the feature configuration. Recording basenames must be unique because they determine output filenames.

The second command splits recordings into training and validation sets and produces:

- `lda_model.joblib`: the fitted classifier.
- `feature_names.txt`: the retained feature order.
- Console evaluation: accuracy, Cohen’s kappa, confusion matrix, and per-class precision/recall/F1.

The saved classifier does **not** bundle the fitted imputer or complete preprocessing state. Preserve those separately when building an inference pipeline. Splitting is by file, not automatically by participant; construct participant-independent manifests when multiple recordings belong to the same person.

An [end-to-end entry point](scripts/sleep_stage_prediction_classical/run_sleep_stage_prediction_classical.py) also combines extraction and LDA training without the intermediate feature-cache step.

### Run ResUNet inference

The PyTorch path adds spectral preprocessing, overlapping long-context inference, and averaging of predictions for shared epochs. Its implementation mirrors the corresponding Keras architecture and includes conversion/JIT-tracing notebooks.

```bash
python -m pip install torch h5py heartpy PyWavelets \
  python_speech_features matplotlib

python scripts/sleep_stage_prediction_torch/run_sleep_stage_prediction_torch.py \
  --config-path ../../config/sleep_stage_prediction \
  --config-name sleep_stage_prediction \
  dataset_config=boat_data \
  dataset_config.raw_signal_file_list=/absolute/path/to/nights.txt \
  model_config.pretrained_checkpoint_path=/absolute/path/to/model-best.pt \
  output_data_dir=outputs/torch
```

This example uses the checked-in `boat_data` schema (`date_time`, `x`, `y`, `z`, `ppg`). Override its mappings for another dataset. The explicit Hydra configuration flags are necessary because the inference decorator does not set a configuration path/name. The separate `dreamt_data.yaml` neural dataset configuration currently contains an unterminated quoted path and needs correction before use.

Supply a compatible PyTorch state-dict checkpoint and keep the signal dimensions, preprocessing, class order, and model parameters consistent with it. The repository contains `model-best-traced.pt`, but the entry point loads a state dict with `torch.load`; the traced artifact is not a drop-in replacement for that checkpoint.

Outputs are `<recording>_predictions.csv` files containing `epoch_index`, `wake_prob`, `light_prob`, `deep_prob`, and `rem_prob`, plus annotations when available. The model’s default output activation is sigmoid: despite the `_prob` names, these scores are not guaranteed to sum to one or be calibrated probabilities. The entry point selects CUDA when available, otherwise CPU.

### Build the streaming C feature engine

```bash
make -C c_code/sleep_staging_classical
make -C c_code/sleep_staging_classical test
```

The first command builds `libsleep_features.a`. The public [SleepEngine API](c_code/sleep_staging_classical/sleep_features.h) accepts one 30-second accelerometer/PPG epoch at a time and exposes a selected **45-feature vector: 8 motion, 30 cardiac, and 7 respiratory features**. Sampling rates, filter constants, buffer sizes, and timing are defined in [constants.h](c_code/sleep_staging_classical/constants.h).

The engine uses stateful filters and circular buffers, accumulates approximately ten minutes of context, and targets an epoch approximately five minutes in the past. This is delayed contextual feature extraction, rather than zero-latency classification. The library supplies features; an embedded classifier is a separate integration step.

The C implementation uses causal filtering, whereas the Python path uses zero-phase filtering in several places, so numerical equivalence should not be assumed. Temporary dynamic allocations also remain in the C processing path.

## Evaluation and checks

The C test harness generates 25 synthetic epochs and checks feature availability and basic numerical properties. In the documentation verification run, it passed with **38 numeric features and 7 respiratory NaNs** on its synthetic waveform. This is a DSP smoke test, not evidence of sleep-stage accuracy or Python/C parity.

The Python cache comparison can be run after installing the classical dependencies:

```bash
python scripts/sleep_stage_prediction_classical/tests/test_cache_comparison.py
```

It compares cached and uncached extraction on synthetic data. Classification metrics belong to the supplied dataset, feature configuration, and recording split; this README does not claim a single benchmark score across datasets.

## Code and experiment map

| Location | Contents |
| --- | --- |
| [`scripts/sleep_algo/`](scripts/sleep_algo/) | Activity-count sleep–wake algorithms and rescoring rules |
| [`scripts/mems_accel_preprocessing/`](scripts/mems_accel_preprocessing/) | Accelerometer filtering and gravity-removal utilities |
| [`scripts/sleep_stage_prediction_classical/`](scripts/sleep_stage_prediction_classical/) | Physiological features, whole-night caches, LDA training, and evaluation |
| [`scripts/sleep_stage_prediction_torch/`](scripts/sleep_stage_prediction_torch/) | PyTorch model, preprocessing, inference dataset, and output generation |
| [`scripts/sleep_stage_prediction/`](scripts/sleep_stage_prediction/) | TensorFlow/Keras implementation, related utilities, and traced artifact |
| [`scripts/pulseppg/`](scripts/pulseppg/) | PPG preprocessing and representation-learning components |
| [`scripts/data_utils/`](scripts/data_utils/) | Sensor-recording parsers and dataset adapters |
| [`config/`](config/) | Dataset schemas, signal transforms, features, and model settings |
| [`c_code/sleep_staging_classical/`](c_code/sleep_staging_classical/) | C DSP, streaming caches, selected feature definitions, and smoke test |

Useful notebooks:

- [Sleep–wake baselines](notebooks/sleep_wake_basic.ipynb): signal preparation, activity counts, and sleep propensity.
- [Physiological feature development](notebooks/sleep_staging_lda_samsung_paper.ipynb): cardiac and respiratory processing.
- [Classical-model ablations](notebooks/sleep_staging_classical_model_ablation.ipynb): balanced random forests, XGBoost, LDA, feature selection, SHAP, and MLP experiments.
- [TensorFlow-to-PyTorch conversion](notebooks/convert_sleep_stage_prediction_model_to_torch.ipynb) and [JIT tracing](notebooks/create_jit_trace_file.ipynb).
- [PulsePPG representation experiments](notebooks/pulseppg_tutorial.ipynb).

Notebooks retain experiment-specific paths and may need extra packages such as `imbalanced-learn`, `xgboost`, `umap-learn`, and `shap`. Datasets and most trained checkpoints are not bundled.

## Contributions and related implementations

Propose changes through a fork and pull request. Repository changes are controlled by [Piyush Kumar](https://github.com/piyushk7284); external contributors do not have direct push access.

Related implementations are recorded in [.gitmodules](.gitmodules), including NeuroKit, scikit-digital-health, pyActigraphy, asleep, PulsePPG, and SleepStagePrediction. Refer to their original documentation and licenses when using those components. This checkout does not currently include a root project license.
