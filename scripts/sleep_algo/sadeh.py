"""
Sadeh Algorithm for Sleep Propensity Calculation

This module implements the Sadeh algorithm for determining sleep propensity
based on activity counts from accelerometer data.

References:
    Sadeh, A., Sharkey, K. M., & Carskadon, M. A. (1994).
    Activity-based sleep-wake identification: an empirical test of methodological issues.
    Sleep, 17(3), 201-207.
"""

import numpy as np
import pandas as pd


def calculate_sleep_propensity(zcm: pd.Series) -> pd.Series:
    """
    Calculate sleep propensity using the Sadeh algorithm.
    
    The algorithm calculates a sleep score S at time t as:
    
    S(t) = 7.601 - 0.065 * Mean(ZCM[-5:5]) - 0.56 * SD(ZCM[-5:0]) - 1.08 * NAT - 0.703 * ln(ZCM[t])
    
    Where:
    - Mean(ZCM[-5:5]) is the average of ZCM values from 5 minutes before to 5 minutes after
    - SD(ZCM[-5:0]) is the standard deviation of ZCM values from 5 minutes before to current time
    - NAT is the number of epochs where 50 ≤ ZCM[-5:5] < 100
    - ln(ZCM[t]) is the natural logarithm of the current ZCM value
    
    Args:
        zcm: Pandas Series containing zero-crossing mode counts for time windows
    
    Returns:
        pd.Series: Series of sleep propensity scores
    """
    # Initialize empty series for scores with the same index as zcm
    scores = pd.Series(np.nan, index=zcm.index)
    
    # Get array of values and index for easier processing
    values = zcm.values
    indices = zcm.index.tolist()
    
    # Calculate scores for each time point
    for i, t in enumerate(indices):
        # Skip points that don't have enough data points before or after
        if i < 5 or i >= (len(indices) - 5):
            continue
        
        # Extract window of ZCM values centered at current time
        window_full = values[i - 5:i + 6]  # 11 values: from t-5 to t+5
        window_before = values[i - 5:i + 1]  # 6 values: from t-5 to t
        
        # Calculate mean of the full window
        mean_zcm = np.mean(window_full)
        
        # Calculate standard deviation of the prior window
        sd_zcm = np.std(window_before)
        
        # Calculate NAT: number of epochs where 50 ≤ ZCM < 100
        nat = np.sum((window_full >= 50) & (window_full < 100))
        
        # Calculate natural logarithm of current ZCM value
        # Add a small value to avoid log(0)
        current_zcm = values[i]
        ln_zcm = np.log(current_zcm + 0.1)  # Adding 0.1 to avoid log(0)
        
        # Calculate the sleep score according to Sadeh's formula
        score = 7.601 - 0.065 * mean_zcm - 0.56 * sd_zcm - 1.08 * nat - 0.703 * ln_zcm
        
        # Store the calculated score
        scores.loc[t] = score
    
    return scores


def predict_sleep_wake(sleep_propensity: pd.Series, threshold: float = 0) -> pd.Series:
    """
    Predict sleep/wake states based on sleep propensity scores.
    
    In the Sadeh algorithm, sleep is predicted when the 
    propensity score is above a specific threshold.
    
    Args:
        sleep_propensity: Series of sleep propensity scores
        threshold: Threshold above which the state is classified as sleep (default: 0)

    Returns:
        pd.Series: Series with 1 for sleep and 0 for wake
    """
    # Classify as sleep when propensity is above threshold
    sleep_wake = (sleep_propensity > threshold).astype(int)
    
    return sleep_wake


def apply_sadeh_algorithm(zcm: pd.Series, threshold: float = 0) -> tuple:
    """
    Apply the complete Sadeh algorithm to identify sleep and wake states.
    
    This function calculates sleep propensity scores and then determines sleep/wake
    states based on a threshold.
    
    Args:
        zcm: Series of zero-crossing mode counts
        threshold: Threshold for sleep/wake classification (default: 0)

    Returns:
        tuple: (sleep_propensity, sleep_wake_prediction)
    """
    # Calculate sleep propensity scores
    sleep_propensity = calculate_sleep_propensity(zcm)
    
    # Predict sleep/wake states
    sleep_wake = predict_sleep_wake(sleep_propensity, threshold)
    
    return sleep_propensity, sleep_wake
