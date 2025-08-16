"""
Cole-Kripke Algorithm for Sleep Propensity Calculation

This module implements the Cole-Kripke algorithm for determining sleep propensity
based on activity counts from accelerometer data.

References:
    Cole, R. J., Kripke, D. F., Gruen, W., Mullaney, D. J., & Gillin, J. C. (1992).
    Automatic sleep/wake identification from wrist activity.
    Sleep, 15(5), 461-469.
"""

import numpy as np
import pandas as pd


def calculate_sleep_propensity(zcm: pd.Series) -> pd.Series:
    """
    Calculate sleep propensity using the Cole-Kripke algorithm.
    
    The algorithm calculates a sleep score S at time t as:
    
    S(t) = 0.0033 * (1.06 * ZCM(t-4) + 0.54 * ZCM(t-3) + 0.58 * ZCM(t-2) 
                     + 0.76 * ZCM(t-1) + 2.30 * ZCM(t) + 0.74 * ZCM(t+1)
                     + 0.67 * ZCM(t+2))
    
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
    
    # Define weights for each ZCM component according to the formula
    weights = {
        -4: 1.06,
        -3: 0.54,
        -2: 0.58,
        -1: 0.76,
        0: 2.30,
        1: 0.74,
        2: 0.67
    }
    
    # Calculate scores for each time point
    for i, t in enumerate(indices):
        # Skip points that don't have enough data points before or after
        if i < 4 or i >= (len(indices) - 2):
            continue
        
        # Calculate weighted sum
        weighted_sum = 0
        for offset, weight in weights.items():
            weighted_sum += weight * values[i + offset]
        
        # Apply the multiplication factor
        scores.loc[t] = 0.0033 * weighted_sum
    
    return scores


def predict_sleep_wake(sleep_propensity: pd.Series, threshold: float = 1) -> pd.Series:
    """
    Predict sleep/wake states based on sleep propensity scores.
    
    In the original Cole-Kripke algorithm, sleep is predicted when the 
    propensity score is below a specific threshold.
    
    Args:
        sleep_propensity: Series of sleep propensity scores
        threshold: Threshold below which the state is classified as sleep (default: 1)

    Returns:
        pd.Series: Series with 1 for sleep and 0 for wake
    """
    # Classify as sleep when propensity is below threshold
    sleep_wake = (sleep_propensity < threshold).astype(int)
    
    return sleep_wake


def apply_cole_kripke_algorithm(zcm: pd.Series, threshold: float = 1) -> tuple:
    """
    Apply the complete Cole-Kripke algorithm to identify sleep and wake states.
    
    This function calculates sleep propensity scores and then determines sleep/wake
    states based on a threshold.
    
    Args:
        zcm: Series of zero-crossing mode counts
        threshold: Threshold for sleep/wake classification (default: 1)

    Returns:
        tuple: (sleep_propensity, sleep_wake_prediction)
    """
    # Calculate sleep propensity scores
    sleep_propensity = calculate_sleep_propensity(zcm)
    
    # Predict sleep/wake states
    sleep_wake = predict_sleep_wake(sleep_propensity, threshold)
    
    return sleep_propensity, sleep_wake
