"""
Sleep Stage Prediction Inference Script (PyTorch)
=================================================

Runs a pretrained PyTorch sleep-staging model on raw accelerometer + PPG data
(one CSV/parquet file per night) and dumps per-night sleep-stage probabilities.

Usage
-----
    python run_sleep_stage_prediction_torch.py [overrides...]

Hydra manages configuration composition.  The config search path defaults to
``config/sleep_stage_prediction`` (relative to the repo root).  All parameters
can be overridden from the command line, e.g.::

    python run_sleep_stage_prediction_torch.py \
        dataset_config.column_names_mappings.acc_x=accel_x \
        data_config.datamodule_config.batch_size=4
"""

import importlib
import logging
import os
import sys

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
#  Make the sibling `sleep_stage_prediction_torch` package importable so that
#  its internal modules (models, signal_processing, utils) resolve correctly.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TORCH_PKG_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "sleep_stage_prediction_torch")
if _TORCH_PKG_DIR not in sys.path:
    sys.path.insert(0, _TORCH_PKG_DIR)

from utils.apply_preprocessing import preprocess_signal  # noqa: E402
from utils.resampling_utils import resample_pchip, resample_with_antialiasing  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
#  1. Data Loading
# ============================================================================

def load_raw_data(filepath: str, dataset_config) -> pd.DataFrame:
    """Load a single CSV/parquet file and return a normalised DataFrame.

    Returned columns:
        ``date_time`` (pd.Timestamp), ``acc_x``, ``acc_y``, ``acc_z``, ``ppg``
        (float32), and optionally ``sleep_stage_annot`` (str).
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".parquet":
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath)

    col_map = dataset_config.column_names_mappings

    # -- rename columns to canonical names --
    rename_dict = {
        col_map.date_time: "date_time",
        col_map.acc_x: "acc_x",
        col_map.acc_y: "acc_y",
        col_map.acc_z: "acc_z",
        col_map.ppg: "ppg",
    }
    has_annot = "sleep_stage_annot" in col_map and col_map.sleep_stage_annot in df.columns
    if has_annot:
        rename_dict[col_map.sleep_stage_annot] = "sleep_stage_annot"

    df = df.rename(columns=rename_dict)

    # -- type casting --
    if "date_time_kwargs" in dataset_config:
        df["date_time"] = pd.to_datetime(df["date_time"], **dataset_config.date_time_kwargs)
    else:
        df["date_time"] = pd.to_datetime(df["date_time"])
    for c in ("acc_x", "acc_y", "acc_z", "ppg"):
        df[c] = df[c].astype(np.float32)

    # -- map sleep stage annotations --
    if has_annot:
        stage_mapping = dict(
            dataset_config.get("sleep_stage_mapping", {}).get(
                "stage_to_event", {}
            )
        )
        events_list = list(
            dataset_config.get("sleep_stage_mapping", {}).get(
                "events_list", ["wake", "light", "deep", "rem"]
            )
        )
        if stage_mapping:
            df["sleep_stage_annot"] = df["sleep_stage_annot"].map(
                stage_mapping
            )
        # Any label not in events_list becomes "other"
        df["sleep_stage_annot"] = df["sleep_stage_annot"].apply(
            lambda v: v if v in events_list else "other"
        )

    logger.info("Loaded %s  →  %d rows", filepath, len(df))
    return df


# ============================================================================
#  2. Cleaning & Resampling
# ============================================================================

def _impute_missing_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Fill seconds that have no samples by copying from the nearest second.

    The function works on ``acc_x``, ``acc_y``, ``acc_z``, and ``ppg`` columns.
    It determines which whole-second buckets (floor of ``date_time``) are
    missing from the contiguous expected range.

    A ``scipy.interpolate.interp1d`` (``kind='nearest'``) is fitted with
    *both* x and y equal to the numeric (Unix-second float) representations of
    the populated seconds.  Evaluating this function on the full-range array
    therefore maps every second — in one vectorised call — to its nearest
    populated second.  The gap-filling loop then reads directly from that
    precomputed mapping instead of scanning all populated seconds for each gap.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``date_time`` column (pd.Timestamp, nanosecond-
        precision is fine).

    Returns
    -------
    pd.DataFrame
        Dataset with gap seconds filled, sorted by ``date_time``.
    """
    from scipy.interpolate import interp1d  # optional dependency; import locally

    signal_cols = [c for c in ("acc_x", "acc_y", "acc_z", "ppg") if c in df.columns]

    # Floor each row to its second bucket
    df = df.copy()
    df["_sec"] = df["date_time"].dt.floor("s")

    populated = sorted(df["_sec"].unique())
    if len(populated) < 2:
        df = df.drop(columns=["_sec"])
        return df

    t_min, t_max = populated[0], populated[-1]
    full_range = pd.date_range(t_min, t_max, freq="s")
    populated_set = set(populated)
    missing = [s for s in full_range if s not in populated_set]

    if not missing:
        df = df.drop(columns=["_sec"])
        return df

    logger.info(
        "Imputing %d missing second(s) out of %d total seconds",
        len(missing),
        len(full_range),
    )

    # -- vectorised nearest-second lookup via interp1d --
    # Convert populated timestamps and the full range to float (Unix seconds)
    populated_numeric = np.array([s.timestamp() for s in populated], dtype=np.float64)
    full_range_numeric = np.array([s.timestamp() for s in full_range], dtype=np.float64)

    # interp1d(x=populated, y=populated, kind='nearest') maps any query second
    # to the nearest populated second (returned as a float Unix timestamp).
    fill_func = interp1d(
        populated_numeric,
        populated_numeric,
        kind="nearest",
        bounds_error=False,
        fill_value="extrapolate",
    )

    # One vectorised call → nearest populated second (as float) for every
    # second in the full range.
    nearest_sec_for_full_range = fill_func(full_range_numeric)

    # Build reverse mapping float → original pd.Timestamp for clean lookups
    float_to_populated = {
        float(num): ts for num, ts in zip(populated_numeric, populated)
    }
    # Build index: full_range Timestamp → nearest populated Timestamp
    full_range_to_nearest = {
        ts: float_to_populated[float(nearest_sec_for_full_range[i])]
        for i, ts in enumerate(full_range)
    }

    # Build a lookup: second → rows DataFrame
    groups = {sec: grp for sec, grp in df.groupby("_sec")}

    extra_blocks = []
    for gap_sec in missing:
        nearest_sec = full_range_to_nearest[gap_sec]
        donor = groups[nearest_sec].copy()

        # Shift timestamps so sub-second offsets are preserved but the second
        # bucket becomes gap_sec
        offset = gap_sec - nearest_sec
        donor["date_time"] = donor["date_time"] + offset
        donor["_sec"] = gap_sec
        extra_blocks.append(donor)

    df = pd.concat([df] + extra_blocks, ignore_index=True)
    df = df.sort_values("date_time").reset_index(drop=True)
    df = df.drop(columns=["_sec"])
    return df


def clean_and_resample(df: pd.DataFrame, cleaning_config):
    """Drop initial 'other' rows, group annotations, and resample the raw signals.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data with columns ``date_time``, ``acc_x``, ``acc_y``, ``acc_z``,
        ``ppg``, and optionally ``sleep_stage_annot``.
    cleaning_config : DictConfig / dict
        Must contain resampling settings.  Optional keys:
        - ``drop_initial_other`` (bool)
        - ``annotation_window`` (int, seconds, default 30)
        - ``impute_missing_seconds`` (bool, default False) – when True,
          whole seconds that contain no samples are filled by copying the
          rows from the temporally-nearest populated second (nearest-second
          imputation), applied to acc_x, acc_y, acc_z and ppg before
          resampling.

    Returns
    -------
    (pd.DataFrame, pd.Series | None)
        The resampled signals DataFrame and, if annotations are present,
        a ``grouped_sleep_stages`` Series indexed by annotation-window
        start time, with each value being the ``set`` of annotations in
        that window.  ``None`` when no annotation column exists.
    """
    has_annot = "sleep_stage_annot" in df.columns
    annotation_window = int(cleaning_config.get("annotation_window", 30))

    # --- drop leading rows with sleep_stage_annot == 'other' ---
    if cleaning_config.get("drop_initial_other", False) and has_annot:
        first_valid = df.index[df["sleep_stage_annot"] != "other"]
        if len(first_valid) > 0:
            n_dropped = first_valid[0]
            df = df.iloc[first_valid[0]:].reset_index(drop=True)
            logger.info("Dropped %d initial 'other' rows", n_dropped)

    # --- impute missing seconds (nearest-neighbour, pre-resample) ---
    if cleaning_config.get("impute_missing_seconds", False):
        df = _impute_missing_seconds(df)

    # --- group sleep-stage annotations into fixed-length windows ---
    grouped_sleep_stages = None
    if has_annot:
        annot_freq = f"{annotation_window}s"
        grouped_sleep_stages = df.groupby(
            pd.Grouper(key="date_time", freq=annot_freq, origin="start")
        )["sleep_stage_annot"].apply(lambda x: set(x))
        logger.info(
            "Grouped annotations into %d-s windows  →  %d epochs",
            annotation_window,
            len(grouped_sleep_stages),
        )

    # --- resampling ---
    target_freq = cleaning_config.get("resampling_frequency", None)
    method = cleaning_config.get("resampling_method", "pchip")

    if target_freq is not None:
        signal_cols = ["date_time", "acc_x", "acc_y", "acc_z", "ppg"]
        if method == "pchip":
            timedelta = pd.to_timedelta(1 / target_freq, unit="s")
            df = resample_pchip(df[signal_cols], "date_time", timedelta)
        elif method == "antialiasing":
            raw_freq = cleaning_config.get("raw_signal_frequency")
            df = resample_with_antialiasing(
                df[signal_cols], "date_time", raw_freq, target_freq
            )
        else:
            raise ValueError(f"Unknown resampling method: {method}")
        logger.info("Resampled to %.1f Hz  →  %d rows", target_freq, len(df))

    return df, grouped_sleep_stages


# ============================================================================
#  3. Build signals_with_metadata dict
# ============================================================================

def build_signals_with_metadata(
    df: pd.DataFrame, data_processing_config: dict, resampling_freq: float
) -> dict:
    """Construct the ``signals_with_metadata`` dict expected by
    ``preprocess_signal``.

    The keys must match the signal names used in ``data_processing_config``
    (e.g. ``ACC_merge_fft_spec`` and ``PPG_fft_spec``).
    """
    signals_with_metadata = {}
    for signal_name, signal_cfg in data_processing_config.items():
        if "ACC" in signal_name.upper():
            raw_channels = [
                df["acc_x"].values.astype(np.float32),
                df["acc_y"].values.astype(np.float32),
                df["acc_z"].values.astype(np.float32),
            ]
        elif "PPG" in signal_name.upper():
            raw_channels = [df["ppg"].values.astype(np.float32)]
        else:
            raise ValueError(
                f"Cannot infer raw channels for signal '{signal_name}'. "
                "Signal name must contain 'ACC' or 'PPG'."
            )

        signals_with_metadata[signal_name] = {
            "raw_channels": raw_channels,
            "fs": resampling_freq,
        }
    return signals_with_metadata


# ============================================================================
#  4. Windowed Inference Dataset
# ============================================================================

class SleepStageInferenceDataset(Dataset):
    """Yields overlapping windows from processed signals for inference.

    Each item is a ``torch.FloatTensor`` of shape ``(C, L, F)`` where
    *C* = number of signal groups (channels), *L* = time samples in window,
    *F* = frequency features per sample.

    Parameters
    ----------
    processed_signals : dict
        Output of ``preprocess_signal``.  Keys are signal names, values are
        numpy arrays of shape ``(T_i, F_i)``.
    data_processing_config : dict
        The ``data_processing_config`` section — needed for ``fs_post``.
    datamodule_config : DictConfig / dict
        Must contain ``window``, ``prediction_resolution``, ``overlap``.
    """

    def __init__(self, processed_signals, data_processing_config, datamodule_config):
        self.processed_signals = processed_signals
        self.data_processing_config = data_processing_config

        self.window = int(datamodule_config["window"])  # seconds
        self.prediction_resolution = int(datamodule_config["prediction_resolution"]) # seconds
        self.overlap = float(datamodule_config.get("overlap", 0.25))

        # Derive per-signal post-processing sampling rate
        self.fs_posts = {
            name: cfg["fs_post"]
            for name, cfg in data_processing_config.items()
        }

        # Record duration in seconds (use shortest signal)
        signal_durations = [
            int(sig.shape[0] / self.fs_posts[name])
            for name, sig in processed_signals.items()
        ]
        self.record_duration = min(signal_durations) # seconds
        # Clip to multiple of prediction_resolution
        self.record_duration = self.record_duration - (
            self.record_duration % self.prediction_resolution
        )

        # Compute start indices (in seconds)
        stride = int(self.window * (1 - self.overlap))
        self.start_indices = list(range(0, self.record_duration, stride)) # seconds
        # If the last window doesn't reach the end, add one more
        if len(self.start_indices) > 0 and (
            self.start_indices[-1] + self.window < self.record_duration
        ):
            self.start_indices.append(self.record_duration - self.window)
        # If the record is shorter than a single window, one window starting at 0
        if len(self.start_indices) == 0:
            self.start_indices = [0]
        # De-duplicate
        self.start_indices = sorted(set(self.start_indices))

        # Pre-compute window shape
        first_fs = list(self.fs_posts.values())[0]
        self.window_samples = int(self.window * first_fs)
        self.n_space = list(data_processing_config.values())[0]["dimensions"][0]
        self.n_channels = sum(
            cfg["dimensions"][-1] for cfg in data_processing_config.values()
        )

    def __len__(self):
        return len(self.start_indices)

    def __getitem__(self, idx):
        start_sec = self.start_indices[idx]
        # shape: (L, nSpace, nChannels) → we'll transpose to (C, L, nSpace)
        signal_batch = np.zeros(
            (self.window_samples, self.n_space, self.n_channels), dtype=np.float32
        )

        signals = []
        for signal_name, signal_cfg in self.data_processing_config.items():
            fs = signal_cfg["fs_post"]
            sig = self.processed_signals[signal_name]
            s_start = int(start_sec * fs)
            s_end = int((start_sec + self.window) * fs)
            chunk = sig[s_start:s_end, :]
            signals.append(chunk)

        stacked = np.stack(signals, axis=2)  # (L', nSpace, nChannels)
        actual_len = stacked.shape[0]
        signal_batch[:actual_len, :, :] = stacked

        # Transpose to (C, L, nSpace)  — model expects (N, C, H, W)
        signal_batch = np.transpose(signal_batch, (2, 0, 1))
        return torch.from_numpy(signal_batch).float(), start_sec


# ============================================================================
#  5. Model Loading
# ============================================================================

def load_model(model_config) -> torch.nn.Module:
    """Dynamically import and instantiate the model, load pretrained weights."""
    # --- import model class ---
    model_path = model_config.model_name  # e.g. "models.CNN.ResUNetTorch"
    parts = model_path.rsplit(".", 1)
    if len(parts) == 2:
        module_path, class_name = parts
    else:
        raise ValueError(f"model_name must be 'module.ClassName', got: {model_path}")

    module = importlib.import_module(module_path)
    ModelClass = getattr(module, class_name)

    # --- instantiate ---
    model_params = OmegaConf.to_container(model_config.model_params, resolve=True)
    model = ModelClass(**model_params)

    # --- load checkpoint ---
    ckpt_path = model_config.pretrained_checkpoint_path
    logger.info("Loading checkpoint from %s", ckpt_path)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    logger.info("Model loaded and set to eval mode")
    return model


# ============================================================================
#  6. Overlap Combination
# ============================================================================

def combine_overlapping_predictions(
    all_preds: list[np.ndarray],
    all_start_indices: list[int],
    prediction_resolution: int,
    record_duration: int,
    num_classes: int = 4,
) -> np.ndarray:
    """Average overlapping window predictions into a single prediction array.

    Parameters
    ----------
    all_preds : list of np.ndarray
        Each element has shape ``(predictions_per_window, num_classes)``.
    all_start_indices : list of int
        Start time (seconds) of each prediction window.
    prediction_resolution : int
        Duration of each prediction epoch in seconds.
    record_duration : int
        Total record duration in seconds (clipped to prediction_resolution).
    num_classes : int
        Number of sleep stage classes.

    Returns
    -------
    np.ndarray of shape ``(total_epochs, num_classes)``
    """
    total_epochs = record_duration // prediction_resolution
    sum_preds = np.zeros((total_epochs, num_classes), dtype=np.float64)
    count = np.zeros(total_epochs, dtype=np.float64)

    for preds, start_sec in zip(all_preds, all_start_indices):
        epoch_start = start_sec // prediction_resolution
        n_preds = preds.shape[0]
        for i in range(n_preds):
            epoch_idx = epoch_start + i
            if 0 <= epoch_idx < total_epochs:
                sum_preds[epoch_idx] += preds[i]
                count[epoch_idx] += 1

    # Avoid division by zero for epochs with no coverage
    count[count == 0] = 1
    averaged = sum_preds / count[:, None]
    return averaged


# ============================================================================
#  7. Output
# ============================================================================

def save_predictions(
    predictions: np.ndarray,
    output_dir: str,
    input_filepath: str,
    events_list: list[str],
    grouped_sleep_stages: pd.Series | None = None,
):
    """Save predictions CSV to ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)

    basename = os.path.splitext(os.path.basename(input_filepath))[0]
    out_path = os.path.join(output_dir, f"{basename}_predictions.csv")

    n_epochs = predictions.shape[0]
    result_df = pd.DataFrame({"epoch_index": range(n_epochs)})
    for i, event in enumerate(events_list):
        result_df[f"{event}_prob"] = predictions[:, i]

    # Attach ground-truth annotations if available
    if grouped_sleep_stages is not None and len(grouped_sleep_stages) > 0:
        try:
            # Convert sets to representative label strings
            annot_labels = [
                ",".join(sorted(s)) for s in grouped_sleep_stages.values
            ]
            if len(annot_labels) >= n_epochs:
                result_df["sleep_stage_annot"] = annot_labels[:n_epochs]
            else:
                padded = [""] * n_epochs
                padded[: len(annot_labels)] = annot_labels
                result_df["sleep_stage_annot"] = padded
        except Exception:
            pass  # silently skip if annotations cannot be aligned

    result_df.to_csv(out_path, index=False)
    logger.info("Saved predictions → %s", out_path)


# ============================================================================
#  Main
# ============================================================================

@hydra.main(
    version_base=None,
    # config_path="../../config/sleep_stage_prediction",
    # config_name="sleep_stage_prediction",
)
def main(cfg: DictConfig) -> None:
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    dataset_config = cfg.dataset_config
    data_config = cfg.data_config
    model_config = cfg.model_config
    output_dir = cfg.output_data_dir

    events_list = list(
        dataset_config.get("sleep_stage_mapping", {}).get(
            "events_list", ["wake", "light", "deep", "rem"]
        )
    )

    # Convert data_processing_config to plain dict (nested OmegaConf → dict)
    data_processing_config = OmegaConf.to_container(
        data_config.data_processing_config, resolve=True
    )
    datamodule_config = data_config.datamodule_config
    cleaning_config = data_config.data_cleaning_and_resampling

    # ---- Load model once ----
    model = load_model(model_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # ---- Read file list ----
    file_list_path = dataset_config.raw_signal_file_list
    with open(file_list_path, "r") as f:
        file_paths = [line.strip() for line in f if line.strip()]
    logger.info("Processing %d file(s)", len(file_paths))

    # ---- Process each file ----
    for file_idx, filepath in enumerate(file_paths):
        logger.info(
            "===== File %d/%d: %s =====", file_idx + 1, len(file_paths), filepath
        )

        # 1. Load raw data
        df = load_raw_data(filepath, dataset_config)

        # 2. Clean & resample
        df, grouped_sleep_stages = clean_and_resample(df, cleaning_config)

        # 3. Build signals_with_metadata
        resampling_freq = float(
            cleaning_config.get("resampling_frequency", cleaning_config.get("raw_signal_frequency", 32))
        )
        signals_with_metadata = build_signals_with_metadata(
            df, data_processing_config, resampling_freq
        )

        # 4. Preprocess signals
        processed_signals = preprocess_signal(
            signals_with_metadata, data_processing_config
        )
        for name, sig in processed_signals.items():
            logger.info("  %s  →  shape %s", name, sig.shape)

        # 5. Create dataset & dataloader
        dataset = SleepStageInferenceDataset(
            processed_signals, data_processing_config, datamodule_config
        )
        batch_size = int(datamodule_config.get("batch_size", 1))
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        logger.info(
            "Dataset: %d windows, record_duration=%d s, window=%d s, overlap=%.2f",
            len(dataset),
            dataset.record_duration,
            dataset.window,
            dataset.overlap,
        )

        # 6. Run inference
        all_preds = []
        all_start_indices = []

        with torch.no_grad():
            for batch_signals, batch_starts in dataloader:
                batch_signals = batch_signals.to(device)
                preds = model(batch_signals)  # (B, num_predictions_in_window, num_classes)

                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()

                for i in range(preds.shape[0]):
                    all_preds.append(preds[i])
                    all_start_indices.append(int(batch_starts[i].item()))

        # 7. Combine overlapping predictions
        combined = combine_overlapping_predictions(
            all_preds,
            all_start_indices,
            prediction_resolution=int(datamodule_config.prediction_resolution),
            record_duration=dataset.record_duration,
            num_classes=len(events_list),
        )
        logger.info("Combined predictions shape: %s", combined.shape)

        # 8. Save output
        save_predictions(
            combined,
            output_dir,
            filepath,
            events_list,
            grouped_sleep_stages=grouped_sleep_stages,
        )

    logger.info("All files processed.")


if __name__ == "__main__":
    main()  # Hydra handles CLI parsing; no args needed
