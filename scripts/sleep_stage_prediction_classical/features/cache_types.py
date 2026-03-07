"""
Night-Level Cache Data Classes
===============================

Dataclasses that hold pre-computed, whole-night values to avoid redundant
computation when extracting features for each prediction epoch.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MotionNightCache:
    """Cached whole-night motion signals and per-annotation-window activity counts.

    Attributes
    ----------
    fmpre : np.ndarray
        Whole-night FMPre motion signal (1-D).
    fmpost : np.ndarray
        Whole-night FMPost motion signal (1-D).
    annotation_window_samples : int
        Number of samples per annotation window.
    annotation_window_zcm_fmpre : np.ndarray
        ZCM count for each annotation window (FMPre).
    annotation_window_tim_fmpre : np.ndarray
        TIM value for each annotation window (FMPre).
    annotation_window_pim_fmpre : np.ndarray
        PIM value for each annotation window (FMPre).
    annotation_window_zcm_fmpost : np.ndarray
        ZCM count for each annotation window (FMPost).
    annotation_window_tim_fmpost : np.ndarray
        TIM value for each annotation window (FMPost).
    annotation_window_pim_fmpost : np.ndarray
        PIM value for each annotation window (FMPost).
    """

    fmpre: np.ndarray
    fmpost: np.ndarray
    annotation_window_samples: int
    annotation_window_zcm_fmpre: np.ndarray
    annotation_window_tim_fmpre: np.ndarray
    annotation_window_pim_fmpre: np.ndarray
    annotation_window_zcm_fmpost: np.ndarray
    annotation_window_tim_fmpost: np.ndarray
    annotation_window_pim_fmpost: np.ndarray


@dataclass
class HeartRateNightCache:
    """Cached whole-night PPG peak detection results.

    Attributes
    ----------
    ppg_peaks : pd.Series
        Binary indicator (0/1) of PPG peaks for the whole night, aligned
        sample-by-sample with the resampled signal DataFrame.
    sampling_rate : int
        PPG sampling rate in Hz.
    """

    ppg_peaks: pd.Series
    sampling_rate: int


@dataclass
class RespiratoryNightCache:
    """Cached whole-night PPG filtering and peak analysis for respiratory
    feature extraction.

    Attributes
    ----------
    ppg_lp : np.ndarray
        Low-pass filtered PPG signal (after high-pass + low-pass).
    peak_indices : np.ndarray
        PPG peak indices (sample positions) in the filtered signal.
    peak_widths_values : np.ndarray
        Peak widths at half-height for each detected peak.
    peak_times : np.ndarray
        Peak positions in seconds from signal start.
    sampling_rate : int
        PPG sampling rate in Hz.
    """

    ppg_lp: np.ndarray
    peak_indices: np.ndarray
    peak_widths_values: np.ndarray
    peak_times: np.ndarray
    sampling_rate: int
