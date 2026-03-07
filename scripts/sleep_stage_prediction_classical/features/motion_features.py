"""
Motion Feature Extraction
=========================

Computes motion-based features from 3-axis accelerometer data for a given
analysis window.

Two motion signals are derived (following ``sleep_wake_basic.ipynb``):
    * **FMPre** – *Filtered, then Magnitude*: remove gravity from each axis
      first, then compute the vector magnitude.
    * **FMPost** – *Magnitude, then Filtered* (≈ ENMO): compute the vector
      magnitude first, then subtract the gravity baseline.

For each motion signal the following activity-count features are computed
(from ``activity_count.py``):
    * **ZCM** – Zero-crossing mode (Garmin variant).
    * **TIM** – Time above threshold.
    * **PIM** – Proportional Integration Mode (area under curve).
"""

import logging

import numpy as np
import pandas as pd

from utils.signal_preprocessing import remove_gravity
from utils.activity_count import garmin_zcm, time_above_threshold, proportional_integration_mode
from features.cache_types import MotionNightCache

# # ---------------------------------------------------------------------------
# #  Import existing modules from sibling packages
# # ---------------------------------------------------------------------------
# _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# _SCRIPTS_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
# if _SCRIPTS_ROOT not in sys.path:
#     sys.path.insert(0, _SCRIPTS_ROOT)

# from mems_accel_preprocessing.signal_preprocessing import remove_gravity  # noqa: E402
# from sleep_algo.activity_count import (  # noqa: E402
#     garmin_zcm,
#     time_above_threshold,
#     proportional_integration_mode,
# )

logger = logging.getLogger(__name__)

# ── Default feature selection ─────────────────────────────────────────────

DEFAULT_MOTION_FEATURES = [
    "fmpre_zcm",
    "fmpre_tim",
    "fmpre_pim",
    "fmpost_zcm",
    "fmpost_tim",
    "fmpost_pim",
]


# ============================================================================
#  Motion signal computation
# ============================================================================

def compute_motion_signals(
    acc_xyz: np.ndarray,
    sampling_rate: float,
    motion_config: dict | None = None,
) -> dict[str, np.ndarray]:
    """Compute FMPre and FMPost motion signals from 3-axis accelerometer.

    Parameters
    ----------
    acc_xyz : np.ndarray, shape (N, 3)
        Accelerometer data (x, y, z columns).
    sampling_rate : float
        Accelerometer sampling rate in Hz.
    motion_config : dict, optional
        Keys (all optional):
        - ``gravity_cutoff`` : float (default 0.05 Hz)
        - ``gravity_order``  : int  (default 2)

    Returns
    -------
    dict with keys ``"fmpre"`` and ``"fmpost"``, each a 1-D np.ndarray.
    """
    if motion_config is None:
        motion_config = {}

    gravity_cutoff = float(motion_config.get("gravity_cutoff", 0.05))
    gravity_order = int(motion_config.get("gravity_order", 2))

    # FMPre: filter each axis to remove gravity, then magnitude
    acc_filtered = remove_gravity(
        acc_xyz, fs=sampling_rate, cutoff=gravity_cutoff, order=gravity_order
    )
    fmpre = np.linalg.norm(acc_filtered, axis=1)

    # FMPost: magnitude first, then remove gravity baseline
    magnitude = np.linalg.norm(acc_xyz, axis=1)
    fmpost = remove_gravity(
        magnitude.reshape(-1, 1),
        fs=sampling_rate,
        cutoff=gravity_cutoff,
        order=gravity_order,
    ).ravel()

    return {"fmpre": fmpre, "fmpost": fmpost}


# ============================================================================
#  Activity-count feature extraction
# ============================================================================

def _compute_single_signal_features(
    signal_1d: np.ndarray,
    sampling_rate: float,
    threshold: float,
) -> dict[str, float]:
    """Compute ZCM, TIM, PIM for a single 1-D motion signal."""
    sig_series = pd.Series(signal_1d)

    _, zcm_count = garmin_zcm(sig_series, threshold=threshold)
    tim_value = time_above_threshold(
        sig_series, threshold=threshold, sampling_rate=sampling_rate
    )
    pim_value = proportional_integration_mode(
        sig_series, sampling_rate=sampling_rate
    )

    return {
        "zcm": float(zcm_count),
        "tim": float(tim_value),
        "pim": float(pim_value),
    }


def compute_whole_night_cache_motion(
    acc_xyz: np.ndarray,
    sampling_rate: float,
    annotation_window: int,
    feature_config: dict | None = None,
) -> MotionNightCache:
    """Pre-compute motion signals and per-annotation-window activity counts.

    Parameters
    ----------
    acc_xyz : np.ndarray, shape (N, 3)
        Full-night accelerometer data.
    sampling_rate : float
        Accelerometer sampling rate in Hz.
    annotation_window : int
        Annotation window size in seconds.
    feature_config : dict, optional
        Passed to :func:`compute_motion_signals` (uses ``motion_config`` key).

    Returns
    -------
    MotionNightCache
    """
    if feature_config is None:
        feature_config = {}

    motion_cfg = dict(feature_config.get("motion_config", {}))
    threshold = float(feature_config.get("threshold", 0.1))

    # Compute whole-night motion signals
    motion_signals = compute_motion_signals(acc_xyz, sampling_rate, motion_cfg)
    fmpre = motion_signals["fmpre"]
    fmpost = motion_signals["fmpost"]

    window_samples = int(annotation_window * sampling_rate)

    def _per_window_counts(signal_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_windows = len(signal_1d) // window_samples
        zcm_arr = np.zeros(n_windows)
        tim_arr = np.zeros(n_windows)
        pim_arr = np.zeros(n_windows)
        for i in range(n_windows):
            chunk = signal_1d[i * window_samples : (i + 1) * window_samples]
            chunk_series = pd.Series(chunk)
            _, zcm_count = garmin_zcm(chunk_series, threshold=threshold)
            zcm_arr[i] = float(zcm_count)
            tim_arr[i] = float(
                time_above_threshold(chunk_series, threshold=threshold, sampling_rate=sampling_rate)
            )
            pim_arr[i] = float(
                proportional_integration_mode(chunk_series, sampling_rate=sampling_rate)
            )
        return zcm_arr, tim_arr, pim_arr

    zcm_fmpre, tim_fmpre, pim_fmpre = _per_window_counts(fmpre)
    zcm_fmpost, tim_fmpost, pim_fmpost = _per_window_counts(fmpost)

    return MotionNightCache(
        fmpre=fmpre,
        fmpost=fmpost,
        annotation_window_samples=window_samples,
        annotation_window_zcm_fmpre=zcm_fmpre,
        annotation_window_tim_fmpre=tim_fmpre,
        annotation_window_pim_fmpre=pim_fmpre,
        annotation_window_zcm_fmpost=zcm_fmpost,
        annotation_window_tim_fmpost=tim_fmpost,
        annotation_window_pim_fmpost=pim_fmpost,
    )


def extract_motion_features(
    acc_xyz: np.ndarray,
    sampling_rate: float,
    feature_config: dict | None = None,
    night_cache: MotionNightCache | None = None,
    annotation_window_indices: tuple[int, int] | None = None,
) -> dict[str, float]:
    """Extract configurable motion features from raw accelerometer data.

    Parameters
    ----------
    acc_xyz : np.ndarray, shape (N, 3)
        Accelerometer data for the analysis window.  Ignored when
        *night_cache* is provided.
    sampling_rate : float
        Accelerometer sampling rate in Hz.
    feature_config : dict, optional
        Keys (all optional):
        - ``motion_features`` : list[str] – subset of features to return.
          Valid names: ``fmpre_zcm``, ``fmpre_tim``, ``fmpre_pim``,
          ``fmpost_zcm``, ``fmpost_tim``, ``fmpost_pim``.
        - ``threshold`` : float (default 0.1)
        - ``motion_config`` : dict – passed to :func:`compute_motion_signals`.
    night_cache : MotionNightCache, optional
        Pre-computed whole-night cache.  When provided, activity counts are
        summed from the cached per-annotation-window values instead of
        being recomputed from raw data.
    annotation_window_indices : (start, end), optional
        Half-open range ``[start, end)`` of annotation-window indices
        covered by the feature window.  Required when *night_cache* is
        provided.

    Returns
    -------
    dict[str, float]
        Feature-name → value mapping.
    """
    if feature_config is None:
        feature_config = {}

    requested = list(
        feature_config.get("motion_features", DEFAULT_MOTION_FEATURES)
    )

    if night_cache is not None and annotation_window_indices is not None:
        # ── Fast path: sum pre-computed annotation-window counts ──────
        start_idx, end_idx = annotation_window_indices
        result: dict[str, float] = {}

        _cache_arrays = {
            "fmpre_zcm": night_cache.annotation_window_zcm_fmpre,
            "fmpre_tim": night_cache.annotation_window_tim_fmpre,
            "fmpre_pim": night_cache.annotation_window_pim_fmpre,
            "fmpost_zcm": night_cache.annotation_window_zcm_fmpost,
            "fmpost_tim": night_cache.annotation_window_tim_fmpost,
            "fmpost_pim": night_cache.annotation_window_pim_fmpost,
        }
        for feat_name in requested:
            arr = _cache_arrays.get(feat_name)
            if arr is not None:
                # Clamp indices to valid range
                s = max(0, start_idx)
                e = min(len(arr), end_idx)
                result[feat_name] = float(arr[s:e].sum())
            else:
                result[feat_name] = np.nan
        return result

    # ── Original (uncached) path ──────────────────────────────────────
    threshold = float(feature_config.get("threshold", 0.1))
    motion_cfg = dict(feature_config.get("motion_config", {}))

    # Compute FMPre / FMPost
    motion_signals = compute_motion_signals(
        acc_xyz, sampling_rate, motion_cfg
    )

    # Compute per-signal features
    result: dict[str, float] = {}

    for signal_name in ("fmpre", "fmpost"):
        feats = _compute_single_signal_features(
            motion_signals[signal_name], sampling_rate, threshold
        )
        for feat_suffix, value in feats.items():
            full_name = f"{signal_name}_{feat_suffix}"
            if full_name in requested:
                result[full_name] = value

    return result
