"""
Activity Count Metrics for Sleep Analysis

This module provides functions to calculate various activity metrics commonly used
in sleep analysis from accelerometer or other sensor data.

Functions:
    zero_crossing: Calculate number of times signal crosses a threshold.
    garmin_zcm: Compute Garmin's implementation of zero crossing mode.
    time_above_threshold: Calculate total time the signal is above a threshold.
    proportional_integration_mode: Calculate the area under the signal time curve.
"""

import numpy as np
import pandas as pd


def zero_crossing(signal_series: pd.Series, threshold: float = 0) -> int:
    """
    Calculate the number of times the signal crosses above a threshold.
    
    A crossing is defined as the signal transitioning from below the threshold to 
    above the threshold.
    
    Args:
        signal_series: Series containing signal values
        threshold: The threshold value to count crossings (default: 0)
    
    Returns:
        (np.array, int): Array of crossing indicators and the count of crossings
    """
    # Create a binary array where 1 indicates signal > threshold
    above_threshold = (signal_series > threshold).astype(int)
    
    # Calculate the difference between consecutive elements
    # When diff = 1, it indicates a crossing from below to above threshold
    crossings = np.diff(above_threshold)
    
    # Count the number of crossings (values of 1 in the diff array)
    num_crossings = np.sum(crossings == 1)
    
    return crossings, num_crossings

def garmin_zcm(signal_series: pd.Series, threshold: float = 0) -> np.ndarray:
    """
    Compute Garmin's implementation of Zero Crossing Mode (ZCM).
    
    This algorithm detects sign changes in the signal that exceed a magnitude threshold.
    ZCM is calculated as follows:
    zc(t) = 0, if sgn(at) == sgn(at-1) or |at| < threshold
    zc(t) = 1, if sgn(at) != sgn(at-1) and |at| >= threshold
    
    Args:
        signal_series: Series containing signal values
        threshold: Minimum amplitude threshold to consider a crossing
    
    Returns:
        (np.ndarray, int): Array of zeros and ones indicating zero crossings and the count of crossings
    """    
    if len(signal_series) <= 1:
        return np.array([])
    
    # Convert signal to numpy array for faster processing
    signal = signal_series.values
    
    # Initialize array for zero crossing indicators (start with all zeros)
    zc = np.zeros(len(signal))
    
    # The first point cannot be a crossing since we need a previous point to compare
    # Start from the second point (index 1)
    for i in range(1, len(signal)):
        # Check if magnitude exceeds threshold
        if abs(signal[i]) >= threshold:
            # Check if sign changed (sign function returns -1, 0 or 1)
            # Note: np.sign(0) returns 0, but in this context we treat 0 as positive
            # to avoid detecting crossings at zero values
            current_sign = 1 if signal[i] >= 0 else -1
            previous_sign = 1 if signal[i-1] >= 0 else -1
            
            # If sign changed and magnitude is above threshold, mark as crossing
            if current_sign != previous_sign:
                zc[i] = 1

    return zc, np.sum(zc)

def time_above_threshold(signal_series: pd.Series, time_series: pd.Series = None, threshold: float = 0, sampling_rate: float = None) -> float:
    """
    Calculate the total time the signal spends above a threshold.
    
    Args:
        signal_series: Series containing signal values
        time_series: Series containing timestamps
        threshold: The threshold value (default: 0)
        sampling_rate: The sampling rate of the signal (default: 1.0)

    Returns:
        float: Total time (in seconds) that the signal is above the threshold
    """
    if time_series is not None:
        if len(time_series) != len(signal_series):
            raise ValueError("Time series and signal series must have the same length")
    else:
        if sampling_rate is None:
            raise ValueError("Either time_series or sampling_rate must be provided")

    if time_series is not None:
        if len(time_series) <= 1:
            return 0.0
        
        # Create mask for values above threshold
        above_mask = signal_series > threshold
        
        # If no values are above threshold, return 0
        if not above_mask.any():
            return 0.0
        
        # Extract times where signal is above threshold
        times_above = time_series[above_mask]
        
        # If only one value is above threshold, can't calculate duration
        if len(times_above) <= 1:
            # Estimate using sampling rate
            sampling_period = (time_series.iloc[-1] - time_series.iloc[0]) / (len(time_series) - 1)
            return len(times_above) * sampling_period
        
        # For consecutive points above threshold, calculate time differences
        total_time = 0.0
        
        # Find indices where signal is above threshold
        above_indices = above_mask.index[above_mask].tolist()
        
        # Group consecutive indices
        groups = []
        current_group = [above_indices[0]]
        
        for i in range(1, len(above_indices)):
            if above_indices[i] == above_indices[i-1] + 1:
                current_group.append(above_indices[i])
            else:
                groups.append(current_group)
                current_group = [above_indices[i]]
        
        if current_group:
            groups.append(current_group)
        
        # Calculate time for each consecutive group
        for group in groups:
            start_idx = group[0]
            end_idx = group[-1]
            total_time += time_series.iloc[end_idx] - time_series.iloc[start_idx]
            
            # Add one more sampling period for the last point
            if end_idx < len(time_series) - 1:
                sampling_period = time_series.iloc[end_idx+1] - time_series.iloc[end_idx]
            else:
                sampling_period = time_series.iloc[end_idx] - time_series.iloc[end_idx-1]
            
            total_time += sampling_period
        
        return total_time
    else:
        # Uniform sampling: each sample represents 1/sampling_rate seconds
        above_mask = signal_series > threshold
        tat = above_mask.astype(float) / sampling_rate
        total_time = tat.sum()
        return total_time


def proportional_integration_mode(signal_series: pd.Series, time_series: pd.Series = None, sampling_rate: float = None) -> float:
    """
    Calculate the area under the signal time curve (Proportional Integration Mode).
    
    This function integrates the absolute signal values over time to estimate
    the total activity or energy of the signal.
    
    Args:
        signal_series: Series containing signal values
        time_series: Series containing timestamps
        sampling_rate: Sampling rate of the signal (in Hz)

    Returns:
        float: Area under the curve (in signal_units * time_units)
    """
    if time_series is not None:
        if len(time_series) != len(signal_series):
            raise ValueError("Time series and signal series must have the same length")
    else:
        if sampling_rate is None:
            raise ValueError("Sampling rate must be provided if time series is not")
        # If no time series is provided, assume uniform sampling
        time_series = pd.Series(np.arange(len(signal_series))) / sampling_rate

    if len(time_series) <= 1:
        return 0.0

    # Take absolute values of signal to account for both positive and negative activity
    abs_signal = np.abs(signal_series.values)

    # Calculate the time differences between adjacent points
    time_diffs = np.diff(time_series.values)

    # Calculate area using the trapezoidal rule
    # For each segment, average the signal values at the endpoints and multiply by time difference
    areas = [(abs_signal[i] + abs_signal[i+1]) * 0.5 * time_diffs[i] for i in range(len(time_diffs))]

    # Sum up all areas
    total_area = sum(areas)

    return total_area

def calculate_activity_counts(data_df: pd.DataFrame, sampling_rate: float, threshold: float = 0) -> pd.DataFrame:
    """
    Calculates zcm_garmin_counts, time_above_threshold, and pim for the given DataFrame.
    Assumed the signal is in accel column, and has to be grouped by time_window column
    Returns a DataFrame with the calculated activity counts.

    Parameters
    ----------
    data_df : pd.DataFrame
        DataFrame containing the activity data.
    sampling_rate : float
        The sampling rate of the data.
    threshold : float, optional
        The threshold value for activity detection.

    Returns
    -------
    pd.DataFrame
        DataFrame with the calculated activity counts.
    """
    data_df = data_df.copy()
    zcm_garmin_counts_df = pd.DataFrame({'zcm_garmin_counts': data_df.groupby('time_window').apply(
        lambda x: garmin_zcm(x['accel'], threshold=threshold)[1])}).reset_index()
    tat_df = pd.DataFrame({'time_above_threshold': data_df.groupby('time_window').apply(
        lambda x: time_above_threshold(x['accel'], threshold=threshold, sampling_rate=sampling_rate))}).reset_index()
    pim_df = pd.DataFrame({'pim': data_df.groupby('time_window').apply(
        lambda x: proportional_integration_mode(x['accel'], sampling_rate=sampling_rate))}).reset_index()
    data_df = data_df.merge(
        zcm_garmin_counts_df,
        on='time_window',
        how='left'
    ).merge(
        tat_df,
        on='time_window',
        how='left'
    ).merge(
        pim_df,
        on='time_window',
        how='left'
    )
    return data_df