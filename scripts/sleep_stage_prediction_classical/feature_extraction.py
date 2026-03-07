"""
Feature Extraction Orchestrator
================================

Coordinates multi-window feature extraction across heart rate, respiratory,
and motion feature modules.  For each 30-second prediction epoch, features
are extracted from multiple analysis windows (e.g. 30 s, 60 s, 120 s, 300 s,
600 s) centred on the epoch.
"""

import logging

import numpy as np
import pandas as pd

from .features.heart_rate_features import extract_hrv_features
from .features.respiratory_features import extract_rrv_features
from .features.motion_features import extract_motion_features

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────

DEFAULT_WINDOW_SIZES = [30, 60, 120, 300, 600]  # seconds


# ============================================================================
#  Per-epoch feature extraction
# ============================================================================

def extract_features_for_epoch(
    df: pd.DataFrame,
    epoch_centre_sec: float,
    signal_start_sec: float,
    signal_end_sec: float,
    sampling_rate: float,
    window_sizes: list[int],
    feature_config: dict,
) -> dict[str, float]:
    """Extract features for a single epoch across multiple windows.

    Parameters
    ----------
    df : pd.DataFrame
        Resampled signal DataFrame (columns: date_time, acc_x/y/z, ppg).
    epoch_centre_sec : float
        Centre of the prediction epoch in seconds from signal start.
    signal_start_sec : float
        Absolute start time of the signal in epoch-seconds.
    signal_end_sec : float
        Absolute end time of the signal in epoch-seconds.
    sampling_rate : float
        Signal sampling rate in Hz.
    window_sizes : list[int]
        Analysis window sizes in seconds.
    feature_config : dict
        Configuration dicts for each feature domain:
        - ``hr_features`` : passed to :func:`extract_hrv_features`
        - ``resp_features`` : passed to :func:`extract_rrv_features`
        - ``motion_features`` : passed to :func:`extract_motion_features`

    Returns
    -------
    dict[str, float]
        Flat dictionary of features with keys like
        ``hr_HRV_RMSSD_30s``, ``resp_RRV_MeanBB_60s``,
        ``motion_fmpre_zcm_120s``, etc.
    """
    hr_config = dict(feature_config.get("hr_features", {}))
    resp_config = dict(feature_config.get("resp_features", {}))
    motion_config = dict(feature_config.get("motion_features", {}))

    # Pre-compute numeric seconds column for fast slicing
    date_time_col = df["date_time"]
    t0 = date_time_col.iloc[0]
    seconds_from_start = (date_time_col - t0).dt.total_seconds().values

    all_features: dict[str, float] = {}

    for win_sec in window_sizes:
        half_win = win_sec / 2.0
        win_start = epoch_centre_sec - half_win
        win_end = epoch_centre_sec + half_win

        # Clip to signal boundaries
        win_start_clipped = max(0, win_start)
        win_end_clipped = min(seconds_from_start[-1], win_end)

        # Slice samples
        mask = (seconds_from_start >= win_start_clipped) & (
            seconds_from_start < win_end_clipped
        )
        if mask.sum() < sampling_rate:
            # Too few samples – fill with NaN
            logger.debug(
                "Window %ds @ %.1fs: only %d samples, skipping",
                win_sec, epoch_centre_sec, mask.sum(),
            )
            # We still need to produce keys – extract with empty to get keys
            # Just skip this window entirely; features will be NaN
            continue

        window_df = df.loc[mask]
        suffix = f"_{win_sec}s"

        # --- Heart rate features ---
        ppg_window = window_df["ppg"].values
        hr_feats = extract_hrv_features(
            ppg_window, int(sampling_rate), hr_config
        )
        for k, v in hr_feats.items():
            all_features[f"hr_{k}{suffix}"] = v

        # --- Respiratory features ---
        resp_feats = extract_rrv_features(
            ppg_window, int(sampling_rate), resp_config
        )
        for k, v in resp_feats.items():
            all_features[f"resp_{k}{suffix}"] = v

        # --- Motion features ---
        acc_window = window_df[["acc_x", "acc_y", "acc_z"]].values
        motion_feats = extract_motion_features(
            acc_window, sampling_rate, motion_config
        )
        for k, v in motion_feats.items():
            all_features[f"motion_{k}{suffix}"] = v

    return all_features


# ============================================================================
#  Full-night feature extraction
# ============================================================================

def extract_features_for_night(
    df: pd.DataFrame,
    grouped_sleep_stages: pd.Series,
    sampling_rate: float,
    feature_config: dict,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract features for all valid epochs of a single night.

    Parameters
    ----------
    df : pd.DataFrame
        Resampled signal DataFrame.
    grouped_sleep_stages : pd.Series
        Sleep-stage sets per epoch (from ``clean_and_resample``).
    sampling_rate : float
        Signal sampling rate in Hz.
    feature_config : dict
        Must contain:
        - ``window_sizes`` : list[int] (default ``[30, 60, 120, 300, 600]``)
        - ``annotation_window`` : int (default 30)
        - ``hr_features``, ``resp_features``, ``motion_features`` : dicts.

    Returns
    -------
    (X, y, feature_names) :
        ``X`` has shape ``(n_epochs, n_features)``, ``y`` is an array of
        label strings (e.g. ``"wake"``, ``"light"``, ``"deep"``, ``"rem"``),
        ``feature_names`` is the ordered list of feature column names.
    """
    window_sizes = list(
        feature_config.get("window_sizes", DEFAULT_WINDOW_SIZES)
    )
    annotation_window = int(feature_config.get("annotation_window", 30))

    date_time_col = df["date_time"]
    t0 = date_time_col.iloc[0]
    signal_duration_sec = (date_time_col.iloc[-1] - t0).total_seconds()

    all_epoch_features: list[dict[str, float]] = []
    labels: list[str] = []

    for epoch_idx, (epoch_time, stage_set) in enumerate(
        grouped_sleep_stages.items()
    ):
        # Skip ambiguous or missing epochs
        if not isinstance(stage_set, set):
            stage_set = {stage_set}

        # Remove 'other' from the set
        stage_set_clean = stage_set - {"other"}

        if len(stage_set_clean) != 1:
            # Ambiguous epoch – skip
            continue

        label = next(iter(stage_set_clean))

        # Centre of the epoch (in seconds from signal start)
        epoch_offset_sec = (epoch_time - t0).total_seconds()
        epoch_centre_sec = epoch_offset_sec + annotation_window / 2.0

        feats = extract_features_for_epoch(
            df,
            epoch_centre_sec,
            signal_start_sec=0,
            signal_end_sec=signal_duration_sec,
            sampling_rate=sampling_rate,
            window_sizes=window_sizes,
            feature_config=feature_config,
        )

        if feats:
            all_epoch_features.append(feats)
            labels.append(label)

    if not all_epoch_features:
        return np.empty((0, 0)), np.empty(0, dtype=str), []

    # Build aligned matrix (union of all feature keys)
    all_keys = sorted(
        {k for feats in all_epoch_features for k in feats}
    )
    X = np.full((len(all_epoch_features), len(all_keys)), np.nan)
    for i, feats in enumerate(all_epoch_features):
        for j, key in enumerate(all_keys):
            X[i, j] = feats.get(key, np.nan)

    y = np.array(labels, dtype=str)

    return X, y, all_keys
