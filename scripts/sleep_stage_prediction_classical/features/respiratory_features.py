"""
Respiratory Feature Extraction
===============================

Extracts respiratory-rate variability (RRV) features from a raw PPG signal.

Pipeline (following the BIDMC sub-section in ``sleep_staging_lda_samsung_paper.ipynb``):
    1. Apply butterworth high-pass at 0.067 Hz (≈ 4 bpm).
    2. Apply butterworth low-pass at 35 Hz.
    3. Detect PPG peaks (Elgendi method via neurokit2).
    4. Calculate peak widths via ``scipy.signal.peak_widths``.
    5. Remove outliers from peak widths (MAD method, configurable).
    6. Resample peak widths to a target respiratory frequency using PCHIP.
    7. Apply butterworth band-pass (0.067 – 1 Hz) to isolate respiratory
       component.
    8. Run ``nk.rsp_process`` on the respiratory signal and extract RRV
       features via ``nk.rsp_rrv``.
"""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, peak_widths

import neurokit2 as nk
from neurokit2 import ppg_methods, ppg_peaks
from scipy.interpolate import PchipInterpolator

from features.cache_types import RespiratoryNightCache

logger = logging.getLogger(__name__)

# ── Default RRV feature list ──────────────────────────────────────────────

DEFAULT_RRV_FEATURES = [
    "RRV_MeanBB",
    "RRV_SDBB",
    "RRV_RMSSD",
    "RRV_SDSD",
    "RRV_VLF",
    "RRV_LF",
    "RRV_HF",
    "RRV_LFHF",
    "RRV_LFn",
    "RRV_HFn",
    "RRV_SD1",
    "RRV_SD2",
    "RRV_SD1SD2",
    "RRV_ApEn",
]

# Features that can be computed by rsp_rrv_time (time-domain only, no nk.rsp_rrv needed)
RRV_TIME_FEATURES: frozenset[str] = frozenset([
    "RRV_MeanBB",
    "RRV_SDBB",
    "RRV_RMSSD",
    "RRV_SDSD",
    "RRV_CVBB",
    "RRV_CVSD",
    "RRV_MedianBB",
    # "RRV_MCVBB",
])


# ============================================================================
#  Butterworth filter helpers
# ============================================================================

def _butter_highpass(signal_data: np.ndarray, highcut: float, fs: float, order: int = 4):
    ny = 0.5 * fs
    if highcut / ny < 1.0:
        b, a = butter(order, highcut / ny, btype="high")
        return filtfilt(b, a, signal_data, axis=0)
    return signal_data


def _butter_lowpass(signal_data: np.ndarray, lowcut: float, fs: float, order: int = 4):
    ny = 0.5 * fs
    if lowcut / ny < 1.0:
        b, a = butter(order, lowcut / ny, btype="low")
        return filtfilt(b, a, signal_data, axis=0)
    return signal_data


def _butter_bandpass(signal_data: np.ndarray, lowcut: float, highcut: float, fs: float, order: int = 4):
    ny = 0.5 * fs
    if highcut / ny < 1.0:
        b, a = butter(order, [lowcut / ny, highcut / ny], btype="band")
        return filtfilt(b, a, signal_data, axis=0)
    return signal_data


# ============================================================================
#  Outlier detection helpers (from notebook)
# ============================================================================

def _mad_mask(signal_data: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    """Median Absolute Deviation outlier mask."""
    median = np.median(signal_data)
    mad = np.median(np.abs(signal_data - median))
    if mad == 0:
        mad = np.mean(np.abs(signal_data - median)) or 1.0
    modified_z = 0.6745 * np.abs(signal_data - median) / mad
    return modified_z > threshold


def _remove_outliers_nonuniform(
    time: np.ndarray,
    signal_data: np.ndarray,
    threshold: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove outliers from a non-uniformly sampled signal and return
    the clean (time, signal) arrays with outliers dropped (not interpolated).
    """
    mask = _mad_mask(signal_data, threshold)
    return time[~mask], signal_data[~mask]


# ============================================================================
#  Calculation of RRV time metrics
# ============================================================================

def _rsp_rrv_time(bbi):
    diff_bbi = np.diff(bbi)
    out = {}  # Initialize empty dict

    # Mean based
    out["RMSSD"] = np.sqrt(np.mean(diff_bbi**2))

    out["MeanBB"] = np.nanmean(bbi)
    out["SDBB"] = np.nanstd(bbi, ddof=1)
    out["SDSD"] = np.nanstd(diff_bbi, ddof=1)

    out["CVBB"] = out["SDBB"] / out["MeanBB"]
    out["CVSD"] = out["RMSSD"] / out["MeanBB"]

    # Robust
    out["MedianBB"] = np.nanmedian(bbi)

    #    # Not useful
    #    out["MadBB"] = mad(bbi)
    #    out["MCVBB"] = out["MadBB"] / out["MedianBB"]

    #    # Extreme-based
    #    nn50 = np.sum(np.abs(diff_rri) > 50)
    #    nn20 = np.sum(np.abs(diff_rri) > 20)
    #    out["pNN50"] = nn50 / len(rri) * 100
    #    out["pNN20"] = nn20 / len(rri) * 100
    #
    #    # Geometrical domain
    #    bar_y, bar_x = np.histogram(rri, bins=range(300, 2000, 8))
    #    bar_y, bar_x = np.histogram(rri, bins="auto")
    #    out["TINN"] = np.max(bar_x) - np.min(bar_x)  # Triangular Interpolation of the NN Interval Histogram
    #    out["HTI"] = len(rri) / np.max(bar_y)  # HRV Triangular Index

    return out

def rsp_rrv_time(troughs=None, sampling_rate=1000):
    """**Respiratory Rate Variability (RRV) for time only**

    Computes time domain for Respiratory Rate Variability (RRV) analysis.

    Parameters
    ----------
    troughs : dict
        The samples at which the inhalation onsets occur.
        Dict returned by :func:`rsp_peaks` (Accessible with the key, ``"RSP_Troughs"``).
        Defaults to ``None``.
    sampling_rate : int
        The sampling frequency of the signal (in Hz, i.e., samples/second).

    Returns
    -------
    DataFrame
        DataFrame consisting of the computed RRV metrics

    Examples
    --------
    .. ipython:: python

      import neurokit2 as nk

      rsp = nk.rsp_simulate(duration=90, respiratory_rate=15)
      rsp, info = nk.rsp_process(rsp)
      rsp_rrv_time(rsp, show=True)


    References
    ----------
    * Soni, R., & Muniyandi, M. (2019). Breath rate variability: a novel measure to study the
      meditation effects. International Journal of Yoga, 12(1), 45.

    """
    # Sanitize input
    # rsp_rate, troughs = _rsp_rrv_formatinput(rsp_rate, troughs, sampling_rate)

    # Get raw and interpolated R-R intervals
    bbi = np.diff(troughs) / sampling_rate * 1000

    # Get indices
    rrv = {}  # Initialize empty dict
    rrv.update(_rsp_rrv_time(bbi))

    rrv = pd.DataFrame.from_dict(rrv, orient="index").T.add_prefix("RRV_")

    return rrv


# ============================================================================
#  Respiratory signal extraction from PPG
# ============================================================================

def extract_respiratory_signal(
    ppg_signal: np.ndarray,
    sampling_rate: int,
    resp_config: dict | None = None,
) -> tuple[np.ndarray, float]:
    """Derive a respiratory signal from raw PPG using peak-width modulation.

    Parameters
    ----------
    ppg_signal : np.ndarray
        Raw PPG signal for the analysis window.
    sampling_rate : int
        PPG sampling rate in Hz.
    resp_config : dict, optional
        Keys (all optional):
        - ``highpass_freq`` : float (default 0.067)
        - ``lowpass_freq`` : float (default 35)
        - ``bandpass_low`` : float (default 0.067)
        - ``bandpass_high`` : float (default 1.0)
        - ``target_resp_freq`` : float (default 12 Hz)
        - ``outlier_threshold`` : float (default 3.5)
        - ``ppg_peak_method`` : str (default ``"elgendi"``)

    Returns
    -------
    (resp_signal, resp_fs) :
        The respiratory signal (band-pass filtered) and its sampling rate
        in Hz.
    """
    if resp_config is None:
        resp_config = {}

    hp_freq = float(resp_config.get("highpass_freq", 0.067))
    lp_freq = float(resp_config.get("lowpass_freq", 35.0))
    bp_low = float(resp_config.get("bandpass_low", 0.067))
    bp_high = float(resp_config.get("bandpass_high", 1.0))
    target_resp_freq = float(resp_config.get("target_resp_freq", 12.0))
    outlier_threshold = float(resp_config.get("outlier_threshold", 3.5))
    ppg_method = resp_config.get("ppg_peak_method", "elgendi")

    # 1. Band-limit the PPG signal
    ppg_hp = _butter_highpass(ppg_signal, hp_freq, sampling_rate)
    ppg_lp = _butter_lowpass(ppg_hp, lp_freq, sampling_rate)

    # 2. Find PPG peaks
    methods = ppg_methods(
        sampling_rate=sampling_rate,
        method=ppg_method,
        method_quality="templatematch",
    )
    _, info = ppg_peaks(
        ppg_lp,
        sampling_rate=sampling_rate,
        method=methods["method_peaks"],
        **methods["kwargs_peaks"],
    )
    peak_indices = info["PPG_Peaks"]

    if len(peak_indices) < 3:
        raise ValueError(
            f"Too few PPG peaks ({len(peak_indices)}) for respiratory extraction"
        )

    # 3. Peak widths (scipy)
    widths, _, _, _ = peak_widths(ppg_lp, peak_indices, rel_height=0.5)

    # 4. Remove outliers
    peak_times = np.array(peak_indices, dtype=np.float64) / sampling_rate
    clean_times, clean_widths = _remove_outliers_nonuniform(
        peak_times, widths, threshold=outlier_threshold
    )

    if len(clean_times) < 3:
        raise ValueError("Too few clean peaks after outlier removal")

    # 5. Resample to uniform grid at target_resp_freq using PCHIP
    target_timedelta = pd.to_timedelta(1.0 / target_resp_freq, unit="s")
    total_duration = clean_times[-1] - clean_times[0]
    n_samples = int(total_duration * target_resp_freq) + 1
    uniform_times = np.linspace(clean_times[0], clean_times[-1], n_samples)

    pchip_func = PchipInterpolator(clean_times, clean_widths)
    resp_signal_raw = pchip_func(uniform_times)

    # 6. Band-pass filter (respiratory band)
    resp_signal = _butter_bandpass(
        resp_signal_raw, bp_low, bp_high, target_resp_freq
    )

    return resp_signal, target_resp_freq


# ============================================================================
#  Whole-night cache
# ============================================================================

def compute_whole_night_cache_resp_rate(
    ppg_signal: np.ndarray,
    sampling_rate: int,
    feature_config: dict | None = None,
) -> RespiratoryNightCache:
    """Pre-compute filtered PPG, peaks, and peak widths for the whole night.

    Parameters
    ----------
    ppg_signal : np.ndarray
        Full-night raw PPG signal.
    sampling_rate : int
        PPG sampling rate in Hz.
    feature_config : dict, optional
        Uses ``resp_config`` key for filter parameters.

    Returns
    -------
    RespiratoryNightCache
    """
    if feature_config is None:
        feature_config = {}
    resp_cfg = dict(feature_config.get("resp_config", {}))

    hp_freq = float(resp_cfg.get("highpass_freq", 0.067))
    lp_freq = float(resp_cfg.get("lowpass_freq", 35.0))
    ppg_method = resp_cfg.get("ppg_peak_method", "elgendi")

    # Band-limit the PPG signal (whole night)
    ppg_hp = _butter_highpass(ppg_signal, hp_freq, sampling_rate)
    ppg_lp = _butter_lowpass(ppg_hp, lp_freq, sampling_rate)

    # Find PPG peaks (whole night)
    methods = ppg_methods(
        sampling_rate=sampling_rate,
        method=ppg_method,
        method_quality="templatematch",
    )
    _, info = ppg_peaks(
        ppg_lp,
        sampling_rate=sampling_rate,
        method=methods["method_peaks"],
        **methods["kwargs_peaks"],
    )
    peak_indices = np.array(info["PPG_Peaks"])

    # Peak widths (whole night)
    widths_values, _, _, _ = peak_widths(ppg_lp, peak_indices, rel_height=0.5)

    # Peak times in seconds
    peak_times = peak_indices.astype(np.float64) / sampling_rate

    return RespiratoryNightCache(
        ppg_lp=ppg_lp,
        peak_indices=peak_indices,
        peak_widths_values=widths_values,
        peak_times=peak_times,
        sampling_rate=sampling_rate,
    )


# ============================================================================
#  RRV feature extraction
# ============================================================================

def extract_rrv_features(
    ppg_signal: np.ndarray,
    sampling_rate: int,
    feature_config: dict | None = None,
    night_cache: RespiratoryNightCache | None = None,
    window_sample_range: tuple[int, int] | None = None,
) -> dict[str, float]:
    """Extract respiratory-rate variability features from raw PPG.

    Parameters
    ----------
    ppg_signal : np.ndarray
        Raw PPG signal for the analysis window.  Ignored when
        *night_cache* is provided.
    sampling_rate : int
        PPG sampling rate in Hz.
    feature_config : dict, optional
        Keys (all optional):
        - ``rrv_features`` : list[str] – subset of RRV features to return.
        - ``resp_config``  : dict – passed to
          :func:`extract_respiratory_signal`.
    night_cache : RespiratoryNightCache, optional
        Pre-computed whole-night filtered PPG and peaks.  When provided,
        peaks within the window are extracted from the cache.
    window_sample_range : (start_sample, end_sample), optional
        Half-open sample range ``[start, end)`` into the night-long
        signal.  Required when *night_cache* is provided.

    Returns
    -------
    dict[str, float]
        Feature-name → value mapping.  Features that could not be
        computed are set to ``np.nan``.
    """
    if feature_config is None:
        feature_config = {}

    requested = list(
        feature_config.get("rrv_features", DEFAULT_RRV_FEATURES)
    )
    resp_cfg = dict(feature_config.get("resp_config", {}))

    try:
        if night_cache is not None and window_sample_range is not None:
            # ── Fast path: reuse pre-computed peaks & widths ──────────
            start_sample, end_sample = window_sample_range
            bp_low = float(resp_cfg.get("bandpass_low", 0.067))
            bp_high = float(resp_cfg.get("bandpass_high", 1.0))
            target_resp_freq = float(resp_cfg.get("target_resp_freq", 12.0))
            outlier_threshold = float(resp_cfg.get("outlier_threshold", 3.5))

            # Select peaks within the sample range
            mask = (
                (night_cache.peak_indices >= start_sample)
                & (night_cache.peak_indices < end_sample)
            )
            win_peak_indices = night_cache.peak_indices[mask]
            win_widths = night_cache.peak_widths_values[mask]

            if len(win_peak_indices) < 3:
                raise ValueError(
                    f"Too few PPG peaks ({len(win_peak_indices)}) in window"
                )

            # Peak times in seconds (relative to window start, for PCHIP)
            win_peak_times = win_peak_indices.astype(np.float64) / night_cache.sampling_rate

            # Remove outliers
            clean_times, clean_widths = _remove_outliers_nonuniform(
                win_peak_times, win_widths, threshold=outlier_threshold
            )
            if len(clean_times) < 3:
                raise ValueError("Too few clean peaks after outlier removal")

            # Resample to uniform grid at target_resp_freq using PCHIP
            n_samples = int((clean_times[-1] - clean_times[0]) * target_resp_freq) + 1
            uniform_times = np.linspace(clean_times[0], clean_times[-1], n_samples)

            pchip_func = PchipInterpolator(clean_times, clean_widths)
            resp_signal_raw = pchip_func(uniform_times)

            # Band-pass filter (respiratory band)
            resp_signal = _butter_bandpass(
                resp_signal_raw, bp_low, bp_high, target_resp_freq
            )
            resp_fs = target_resp_freq
        else:
            # ── Original (uncached) path ──────────────────────────────
            resp_signal, resp_fs = extract_respiratory_signal(
                ppg_signal, sampling_rate, resp_cfg
            )

        # Process with neurokit2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rsp_signals, rsp_info = nk.rsp_process(
                resp_signal, sampling_rate=int(resp_fs)
            )

        # If rsp_signals["RSP_Rate"] is all Nans or rsp_info["RSP_Troughs"] empty/None/shape (0) (the case when there are too few peaks for signal_peaks function inside rsp_process), raise Exception
        if rsp_signals["RSP_Rate"].isnull().all():
            raise Exception("Too few peaks for respiratory rate extraction")
        if rsp_info["RSP_Troughs"] is None:
            raise Exception("Too few peaks for respiratory rate extraction")
        if len(rsp_info["RSP_Troughs"]) == 0:
            raise Exception("Too few peaks for respiratory rate extraction")

        # Extract RRV features – use the lightweight rsp_rrv_time when all
        # requested features are time-domain only; fall back to nk.rsp_rrv
        # for frequency/non-linear features.
        if set(requested).issubset(RRV_TIME_FEATURES):
            rrv_df = rsp_rrv_time(
                troughs=rsp_info["RSP_Troughs"],
                sampling_rate=int(resp_fs),
            )
        else:
            rrv_df = nk.rsp_rrv(
                rsp_signals["RSP_Rate"],
                rsp_info["RSP_Troughs"],
                sampling_rate=int(resp_fs),
            )
    except Exception as exc:
        logger.debug("RRV extraction failed: %s", exc)
        return {f: np.nan for f in requested}

    # Collect requested features
    result: dict[str, float] = {}
    for feat in requested:
        if feat in rrv_df.columns:
            result[feat] = float(rrv_df[feat].iloc[0])
        else:
            result[feat] = np.nan

    return result
