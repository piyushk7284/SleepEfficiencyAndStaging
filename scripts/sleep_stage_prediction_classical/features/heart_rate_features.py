"""
Heart Rate Feature Extraction
==============================

Extracts heart-rate variability (HRV) features from a raw PPG signal
for a given analysis window.

Pipeline (following the Samsung-paper LDA notebook):
    1. Clean PPG with neurokit2 ``ppg_clean`` (Elgendi method).
    2. Detect systolic peaks via ``ppg_peaks``.
    3. Compute HRV metrics using ``nk.hrv`` (time-, frequency-, and
       nonlinear-domain).
    4. Optionally invert NN-interval features to rate (1000 / value).
    5. Return the requested subset of features.
"""

import logging
import warnings

import numpy as np
import pandas as pd

import neurokit2 as nk
from neurokit2 import ppg_methods, ppg_clean, ppg_peaks
from neurokit2.signal import signal_rate

from features.cache_types import HeartRateNightCache

logger = logging.getLogger(__name__)

# ── Default feature sets (matching the Samsung-paper LDA notebook) ─────────

DEFAULT_TIME_DOMAIN_FEATURES = [
    "HRV_RMSSD",
    "HRV_pNN50",
    "HRV_pNN20",
    "HRV_MeanNN",
    "HRV_Prc80NN",
    "HRV_Prc20NN",
]

DEFAULT_FREQUENCY_DOMAIN_FEATURES = [
    "HRV_HF",
    "HRV_LF",
    "HRV_VLF",
    "HRV_TP",
]

DEFAULT_NONLINEAR_DOMAIN_FEATURES = [
    "HRV_SD1",
    "HRV_SD2",
    "HRV_SD1SD2",
    "HRV_CSI",
    "HRV_CVI",
    "HRV_CSI_Modified",
]

# Features whose NN-interval values should be inverted to rate (bpm-like).
DEFAULT_INVERT_TO_RATE = {
    "HRV_MeanNN": "HRV_Rate",
    "HRV_Prc80NN": "HRV_Rate_80",
    "HRV_Prc20NN": "HRV_Rate_20",
}


# ============================================================================
#  PPG processing (simplified from notebook)
# ============================================================================

def ppg_process(
    ppg_signal: np.ndarray,
    sampling_rate: int = 64,
    method: str = "elgendi",
) -> tuple[pd.DataFrame, dict]:
    """Clean PPG, find peaks, compute instantaneous heart rate.

    Returns
    -------
    signals : pd.DataFrame
        Columns: ``PPG_Raw``, ``PPG_Clean``, ``PPG_Rate``, ``PPG_Peaks``.
    info : dict
        Peak indices under ``PPG_Peaks``, plus ``sampling_rate``.
    """
    methods = ppg_methods(
        sampling_rate=sampling_rate,
        method=method,
        method_quality="templatematch",
    )

    ppg_cleaned = ppg_clean(
        ppg_signal,
        sampling_rate=sampling_rate,
        method=methods["method_cleaning"],
        **methods["kwargs_cleaning"],
    )

    peaks_signal, info = ppg_peaks(
        ppg_cleaned,
        sampling_rate=sampling_rate,
        method=methods["method_peaks"],
        **methods["kwargs_peaks"],
    )

    info["sampling_rate"] = sampling_rate

    rate = signal_rate(
        info["PPG_Peaks"],
        sampling_rate=sampling_rate,
        desired_length=len(ppg_cleaned),
    )

    signals = pd.DataFrame(
        {
            "PPG_Raw": ppg_signal,
            "PPG_Clean": ppg_cleaned,
            "PPG_Rate": rate,
            "PPG_Peaks": peaks_signal["PPG_Peaks"].values,
        }
    )
    return signals, info


# ============================================================================
#  Whole-night cache
# ============================================================================

def compute_whole_night_cache_heart_rate(
    ppg_signal: np.ndarray,
    sampling_rate: int,
    feature_config: dict | None = None,
) -> HeartRateNightCache:
    """Pre-compute PPG peaks for the entire night.

    Parameters
    ----------
    ppg_signal : np.ndarray
        Full-night raw PPG signal.
    sampling_rate : int
        PPG sampling rate in Hz.
    feature_config : dict, optional
        Uses ``ppg_clean_method`` key (default ``"elgendi"``).

    Returns
    -------
    HeartRateNightCache
    """
    if feature_config is None:
        feature_config = {}
    ppg_method = feature_config.get("ppg_clean_method", "elgendi")

    signals_df, _ = ppg_process(
        ppg_signal, sampling_rate=sampling_rate, method=ppg_method
    )
    return HeartRateNightCache(
        ppg_peaks=signals_df["PPG_Peaks"],
        sampling_rate=sampling_rate,
    )


# ============================================================================
#  HRV feature extraction
# ============================================================================

def extract_hrv_features(
    ppg_signal: np.ndarray,
    sampling_rate: int,
    feature_config: dict | None = None,
    night_cache: HeartRateNightCache | None = None,
    window_slice: slice | None = None,
) -> dict[str, float]:
    """Extract HRV features from a raw PPG window.

    Parameters
    ----------
    ppg_signal : np.ndarray
        Raw PPG signal for the analysis window.  Ignored when
        *night_cache* is provided.
    sampling_rate : int
        PPG sampling rate in Hz.
    feature_config : dict, optional
        Keys (all optional):
        - ``time_domain_features``  : list[str]
        - ``frequency_domain_features`` : list[str]
        - ``nonlinear_domain_features`` : list[str]
        - ``invert_features_to_rate`` : dict[str, str]
        - ``ppg_clean_method`` : str (default ``"elgendi"``)
    night_cache : HeartRateNightCache, optional
        Pre-computed whole-night PPG peaks.  When provided, the peak
        series is sliced using *window_slice* instead of re-running
        `ppg_process`.
    window_slice : slice, optional
        Sample-level slice into the night-long peak series.  Required
        when *night_cache* is provided.

    Returns
    -------
    dict[str, float]
        Feature-name → value mapping.  Features that could not be
        computed (e.g. too few peaks) are set to ``np.nan``.
    """
    if feature_config is None:
        feature_config = {}

    time_feats = list(
        feature_config.get("time_domain_features", DEFAULT_TIME_DOMAIN_FEATURES)
    )
    freq_feats = list(
        feature_config.get(
            "frequency_domain_features", DEFAULT_FREQUENCY_DOMAIN_FEATURES
        )
    )
    nonlinear_feats = list(
        feature_config.get(
            "nonlinear_domain_features", DEFAULT_NONLINEAR_DOMAIN_FEATURES
        )
    )
    invert_map = dict(
        feature_config.get("invert_features_to_rate", DEFAULT_INVERT_TO_RATE)
    )
    ppg_method = feature_config.get("ppg_clean_method", "elgendi")

    all_requested = time_feats + freq_feats + nonlinear_feats

    # --- process PPG and compute HRV ---
    try:
        if night_cache is not None and window_slice is not None:
            # Fast path: reuse whole-night peaks
            peaks_series = night_cache.ppg_peaks.iloc[window_slice].reset_index(drop=True)
        else:
            signals_df, _ = ppg_process(
                ppg_signal, sampling_rate=sampling_rate, method=ppg_method
            )
            peaks_series = signals_df["PPG_Peaks"]

        # nk.hrv needs at least 2 peaks
        if peaks_series.sum() < 2:
            raise ValueError("Too few peaks for HRV computation")

        ## Ignore warnings from nk.hrv, as Non linear features raise random warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hrv_df = nk.hrv(
                peaks_series, sampling_rate=sampling_rate, show=False
            )
    except Exception as exc:
        logger.debug("HRV extraction failed: %s", exc)
        return {_output_key(f, invert_map): np.nan for f in all_requested}

    # --- collect requested features ---
    result: dict[str, float] = {}
    for feat in all_requested:
        if feat in hrv_df.columns:
            value = float(hrv_df[feat].iloc[0])
        else:
            value = np.nan

        if feat in invert_map:
            key = invert_map[feat]
            # NN interval in ms → rate (beats per minute equivalent)
            value = 1000.0 / value if value != 0 and np.isfinite(value) else np.nan
        else:
            key = feat

        result[key] = value

    return result


def _output_key(feat: str, invert_map: dict) -> str:
    """Return the output key for a feature, applying the inversion rename."""
    return invert_map.get(feat, feat)
