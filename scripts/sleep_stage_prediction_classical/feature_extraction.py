"""
Feature Extraction Orchestrator
================================

Coordinates multi-window feature extraction across heart rate, respiratory,
and motion feature modules.  For each prediction epoch (one annotation window
long), features are extracted from multiple analysis windows defined by the
number of annotation windows extending *left and right* of the epoch centre.
For example, with annotation_window=30 s and extension n=3, the analysis
window spans 30*(1+2*3)=210 s centred on the epoch.
"""

import logging
from typing import Optional

from tqdm import tqdm

import numpy as np
import pandas as pd

from features.heart_rate_features import extract_hrv_features, compute_whole_night_cache_heart_rate
from features.respiratory_features import extract_rrv_features, compute_whole_night_cache_resp_rate
from features.motion_features import extract_motion_features, compute_whole_night_cache_motion
from features.cache_types import (
    HeartRateNightCache,
    MotionNightCache,
    RespiratoryNightCache,
)

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────

# Each value n means the feature window extends n annotation-windows to the
# left AND right of the prediction window:
#   total window = (1 + 2*n) * annotation_window  seconds
DEFAULT_ANNOTATION_WINDOW_EXTENSIONS = [0, 1, 3, 9]


# ============================================================================
#  Per-epoch feature extraction
# ============================================================================

def _resolve_window_sizes(
    feature_config: dict,
    feature_key: str,
    default_extensions: list[int],
    annotation_window: int,
) -> list[int]:
    """Return the window sizes (seconds) for *feature_key*.

    Looks for ``annotation_window_extensions`` inside the feature-specific
    sub-config first; falls back to *default_extensions* when absent.
    """
    feature_sub = feature_config.get(feature_key, {})
    extensions = list(
        feature_sub.get("annotation_window_extensions", default_extensions)
    )
    return [int((1 + 2 * n) * annotation_window) for n in extensions]


def extract_features_for_epoch(
    df: pd.DataFrame,
    epoch_centre_sec: float,
    sampling_rate: float,
    hr_window_sizes: list[int],
    resp_window_sizes: list[int],
    motion_window_sizes: list[int],
    feature_config: dict,
    seconds_from_start: np.ndarray | None = None,
    annotation_window: int = 30,
    hr_cache: HeartRateNightCache | None = None,
    resp_cache: RespiratoryNightCache | None = None,
    motion_cache: MotionNightCache | None = None,
) -> dict[str, float]:
    """Extract features for a single epoch across multiple windows.

    Each feature type (heart rate, respiratory, motion) is extracted over its
    own set of analysis windows, as specified by ``hr_window_sizes``,
    ``resp_window_sizes``, and ``motion_window_sizes`` respectively.

    Parameters
    ----------
    df : pd.DataFrame
        Resampled signal DataFrame (columns: date_time, acc_x/y/z, ppg).
    epoch_centre_sec : float
        Centre of the prediction epoch in seconds from signal start.
    sampling_rate : float
        Signal sampling rate in Hz.
    hr_window_sizes : list[int]
        Pre-computed analysis window sizes in seconds for heart-rate features.
    resp_window_sizes : list[int]
        Pre-computed analysis window sizes in seconds for respiratory features.
    motion_window_sizes : list[int]
        Pre-computed analysis window sizes in seconds for motion features.
    feature_config : dict
        Configuration dicts for each feature domain:
        - ``hr_features`` : passed to :func:`extract_hrv_features`
        - ``resp_features`` : passed to :func:`extract_rrv_features`
        - ``motion_features`` : passed to :func:`extract_motion_features`
    seconds_from_start : np.ndarray, optional
        Pre-computed seconds-from-start array for the full night.  When
        ``None``, it is computed on the fly (backward compatible).
    annotation_window : int
        Annotation window size in seconds (used for motion cache indexing).
    hr_cache : HeartRateNightCache, optional
        Pre-computed whole-night heart-rate cache.
    resp_cache : RespiratoryNightCache, optional
        Pre-computed whole-night respiratory cache.
    motion_cache : MotionNightCache, optional
        Pre-computed whole-night motion cache.

    Returns
    -------
    dict[str, float]
        Flat dictionary of features with keys like
        ``hr_HRV_RMSSD_30s``, ``resp_RRV_MeanBB_90s``,
        ``motion_fmpre_zcm_210s``, etc.
    """
    hr_config = dict(feature_config.get("hr_features", {}))
    resp_config = dict(feature_config.get("resp_features", {}))
    motion_config = dict(feature_config.get("motion_features", {}))

    # Pre-compute numeric seconds column for fast slicing (if not provided)
    if seconds_from_start is None:
        date_time_col = df["date_time"]
        t0 = date_time_col.iloc[0]
        seconds_from_start = (date_time_col - t0).dt.total_seconds().values

    all_features: dict[str, float] = {}

    def _slice_window(
        win_sec: int,
    ) -> tuple[np.ndarray, int, int] | None:
        """Return (mask, start_sample, end_sample) or None if too few samples."""
        half_win = win_sec / 2.0
        win_start_clipped = max(0.0, epoch_centre_sec - half_win)
        win_end_clipped = min(
            float(seconds_from_start[-1]), epoch_centre_sec + half_win
        )
        mask = (seconds_from_start >= win_start_clipped) & (
            seconds_from_start < win_end_clipped
        )
        if mask.sum() < sampling_rate:
            logger.debug(
                "Window %ds @ %.1fs: only %d samples, skipping",
                win_sec, epoch_centre_sec, mask.sum(),
            )
            return None
        sample_indices = np.where(mask)[0]
        return mask, int(sample_indices[0]), int(sample_indices[-1]) + 1

    # --- Heart rate features ---
    for win_sec in hr_window_sizes:
        result = _slice_window(win_sec)
        if result is None:
            continue
        mask, start_sample, end_sample = result
        suffix = f"_{win_sec}s"
        if hr_cache is not None:
            hr_feats = extract_hrv_features(
                ppg_signal=np.empty(0),
                sampling_rate=int(sampling_rate),
                feature_config=hr_config,
                night_cache=hr_cache,
                window_slice=slice(start_sample, end_sample),
            )
        else:
            ppg_window = df.loc[mask, "ppg"].values
            hr_feats = extract_hrv_features(
                ppg_window, int(sampling_rate), hr_config
            )
        for k, v in hr_feats.items():
            all_features[f"hr_{k}{suffix}"] = v

    # --- Respiratory features ---
    for win_sec in resp_window_sizes:
        result = _slice_window(win_sec)
        if result is None:
            continue
        mask, start_sample, end_sample = result
        suffix = f"_{win_sec}s"
        if resp_cache is not None:
            resp_feats = extract_rrv_features(
                ppg_signal=np.empty(0),
                sampling_rate=int(sampling_rate),
                feature_config=resp_config,
                night_cache=resp_cache,
                window_sample_range=(start_sample, end_sample),
            )
        else:
            ppg_window = df.loc[mask, "ppg"].values
            resp_feats = extract_rrv_features(
                ppg_window, int(sampling_rate), resp_config
            )
        for k, v in resp_feats.items():
            all_features[f"resp_{k}{suffix}"] = v

    # --- Motion features ---
    for win_sec in motion_window_sizes:
        result = _slice_window(win_sec)
        if result is None:
            continue
        mask, start_sample, end_sample = result
        suffix = f"_{win_sec}s"
        half_win = win_sec / 2.0
        if motion_cache is not None:
            win_start_clipped = max(0.0, epoch_centre_sec - half_win)
            win_end_clipped = min(
                float(seconds_from_start[-1]), epoch_centre_sec + half_win
            )
            aw_start_idx = int(win_start_clipped // annotation_window)
            aw_end_idx = int(
                (win_end_clipped + annotation_window - 1) // annotation_window
            )
            motion_feats = extract_motion_features(
                acc_xyz=np.empty((0, 3)),
                sampling_rate=sampling_rate,
                feature_config=motion_config,
                night_cache=motion_cache,
                annotation_window_indices=(aw_start_idx, aw_end_idx),
            )
        else:
            acc_window = df.loc[mask, ["acc_x", "acc_y", "acc_z"]].values
            motion_feats = extract_motion_features(
                acc_window, sampling_rate, motion_config
            )
        for k, v in motion_feats.items():
            all_features[f"motion_{k}{suffix}"] = v

    return all_features


# ============================================================================
#  Parallel worker (must be top-level to be picklable by multiprocessing)
# ============================================================================

def _extract_epoch_worker_packed(args: tuple) -> Optional[tuple]:
    """Single-argument wrapper around _extract_epoch_worker for pool.imap."""
    return _extract_epoch_worker(*args)


def _extract_epoch_worker(
    df: pd.DataFrame,
    epoch_centre_sec: float,
    sampling_rate: float,
    hr_window_sizes: list,
    resp_window_sizes: list,
    motion_window_sizes: list,
    feature_config: dict,
    seconds_from_start: np.ndarray,
    annotation_window: int,
    hr_cache,
    resp_cache,
    motion_cache,
    label: str,
) -> Optional[tuple]:
    """Worker called by Pool for a single epoch.  Returns (feats, label) or None."""
    feats = extract_features_for_epoch(
        df=df,
        epoch_centre_sec=epoch_centre_sec,
        sampling_rate=sampling_rate,
        hr_window_sizes=hr_window_sizes,
        resp_window_sizes=resp_window_sizes,
        motion_window_sizes=motion_window_sizes,
        feature_config=feature_config,
        seconds_from_start=seconds_from_start,
        annotation_window=annotation_window,
        hr_cache=hr_cache,
        resp_cache=resp_cache,
        motion_cache=motion_cache,
    )
    if feats:
        return feats, label
    return None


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
        - ``annotation_window_extensions`` : list[int]
            Number of annotation-window lengths to extend LEFT and RIGHT of the
            prediction window for each analysis window.
            Total window = ``(1 + 2*n) * annotation_window`` seconds.
            Defaults to ``[0, 1, 3, 9]``.
        - ``annotation_window`` : int (default 30)
        - ``hr_features``, ``resp_features``, ``motion_features`` : dicts.

    Returns
    -------
    (X, y, feature_names) :
        ``X`` has shape ``(n_epochs, n_features)``, ``y`` is an array of
        label strings (e.g. ``"wake"``, ``"light"``, ``"deep"``, ``"rem"``),
        ``feature_names`` is the ordered list of feature column names.
    """
    annotation_window = int(feature_config.get("annotation_window", 30))
    default_extensions = list(
        feature_config.get(
            "annotation_window_extensions", DEFAULT_ANNOTATION_WINDOW_EXTENSIONS
        )
    )

    # Resolve per-feature window sizes (fall back to default_extensions when
    # a feature block does not carry its own annotation_window_extensions).
    hr_window_sizes = _resolve_window_sizes(
        feature_config, "hr_features", default_extensions, annotation_window
    )
    resp_window_sizes = _resolve_window_sizes(
        feature_config, "resp_features", default_extensions, annotation_window
    )
    motion_window_sizes = _resolve_window_sizes(
        feature_config, "motion_features", default_extensions, annotation_window
    )

    logger.info(
        "Window sizes – HR: %s s | Resp: %s s | Motion: %s s",
        hr_window_sizes, resp_window_sizes, motion_window_sizes,
    )

    date_time_col = df["date_time"]
    t0 = date_time_col.iloc[0]

    # Pre-compute seconds-from-start for the entire night (avoids per-epoch
    # datetime arithmetic)
    seconds_from_start = (date_time_col - t0).dt.total_seconds().values

    # ── Compute whole-night caches ────────────────────────────────────────
    hr_config = dict(feature_config.get("hr_features", {}))
    resp_config = dict(feature_config.get("resp_features", {}))
    motion_config = dict(feature_config.get("motion_features", {}))

    ppg_signal = df["ppg"].values
    acc_xyz = df[["acc_x", "acc_y", "acc_z"]].values

    logger.info("Computing whole-night heart-rate cache …")
    try:
        hr_cache = compute_whole_night_cache_heart_rate(
            ppg_signal, int(sampling_rate), hr_config
        )
    except Exception as exc:
        logger.warning("Heart-rate cache computation failed: %s – falling back to per-epoch", exc)
        hr_cache = None

    logger.info("Computing whole-night respiratory cache …")
    try:
        resp_cache = compute_whole_night_cache_resp_rate(
            ppg_signal, int(sampling_rate), resp_config
        )
    except Exception as exc:
        logger.warning("Respiratory cache computation failed: %s – falling back to per-epoch", exc)
        resp_cache = None

    logger.info("Computing whole-night motion cache …")
    try:
        motion_cache = compute_whole_night_cache_motion(
            acc_xyz, sampling_rate, annotation_window, motion_config
        )
    except Exception as exc:
        logger.warning("Motion cache computation failed: %s – falling back to per-epoch", exc)
        motion_cache = None

    # ── Build task list (skip ambiguous / missing epochs) ─────────────────
    tasks: list[tuple] = []

    for epoch_time, stage_set in grouped_sleep_stages.items():
        if not isinstance(stage_set, set):
            stage_set = {stage_set}

        stage_set_clean = stage_set - {"other"}

        if len(stage_set_clean) != 1:
            continue

        label = next(iter(stage_set_clean))

        # Centre of the epoch (in seconds from signal start)
        epoch_offset_sec = (epoch_time - t0).total_seconds()
        epoch_centre_sec = epoch_offset_sec + annotation_window / 2.0

        tasks.append((
            df,
            epoch_centre_sec,
            sampling_rate,
            hr_window_sizes,
            resp_window_sizes,
            motion_window_sizes,
            feature_config,
            seconds_from_start,
            annotation_window,
            hr_cache,
            resp_cache,
            motion_cache,
            label,
        ))

    if not tasks:
        return np.empty((0, 0)), np.empty(0, dtype=str), []

    # ── Parallel epoch processing ─────────────────────────────────────────
    # n_workers = multiprocessing.cpu_count()
    n_workers = int(feature_config.get("num_workers", 1))
    logger.info("Processing %d epochs in parallel (workers=%d) …", len(tasks), n_workers)

    if n_workers == 1:
        # Serial path – no Pool overhead, full tracebacks, easy to debug
        results = [
            _extract_epoch_worker_packed(task)
            for task in tqdm(tasks, desc="Extracting epoch features", unit="epoch")
        ]
    else:
        import multiprocessing

        with multiprocessing.Pool(processes=n_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(_extract_epoch_worker_packed, tasks),
                    total=len(tasks),
                    desc="Extracting epoch features",
                    unit="epoch",
                )
            )

    # Filter out None results (epochs where feats was empty)
    all_epoch_features: list[dict[str, float]] = []
    labels: list[str] = []
    for result in results:
        if result is not None:
            feats, lbl = result
            all_epoch_features.append(feats)
            labels.append(lbl)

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
