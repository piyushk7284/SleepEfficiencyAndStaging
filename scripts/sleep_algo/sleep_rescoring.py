"""
Sleep rescoring functions based on Webster JB et al. (1982), Sleep 5: 398-399.

This module implements rules for rescoring sleep stages to address:
1. Pre-sleep period rescoring (sleep onset)
2. Extended night time awakening rescoring
"""

import numpy as np


def rescore_pre_sleep_period(sleep_stages, epoch_length_min=1):
    """
    Applies Webster's rules for rescoring the pre-sleep period:
    a. If preceding ≥ 4 mins = wake, rescore 1 min of sleep => wake
    b. If preceding 10 min = wake, rescore 3 min of sleep => wake
    c. If preceding 15 min = wake, rescore 4 min of sleep => wake

    Parameters
    ----------
    sleep_stages : numpy.ndarray
        Array of sleep stages where 0=wake, >0=sleep (any sleep stage)
    epoch_length_min : int, optional
        Length of each epoch in minutes, default=1

    Returns
    -------
    numpy.ndarray
        Rescored sleep stages
    """
    if not isinstance(sleep_stages, np.ndarray):
        sleep_stages = np.array(sleep_stages)
        
    # Create a copy to avoid modifying the original array
    rescored_stages = sleep_stages.copy()
    
    # Convert to binary sleep/wake (0=wake, 1=sleep)
    binary_stages = (sleep_stages > 0).astype(int)
    
    # Find the first occurrence of sleep
    try:
        first_sleep_idx = np.where(binary_stages == 1)[0][0]
    except IndexError:
        # No sleep found
        return rescored_stages
    
    # Calculate preceding wake minutes
    preceding_wake_epochs = first_sleep_idx
    preceding_wake_mins = preceding_wake_epochs * epoch_length_min
    
    # Apply Webster's rules
    if preceding_wake_mins >= 15:
        # Rule c: If preceding 15+ min = wake, rescore 4 min of sleep => wake
        rescore_epochs = int(4 / epoch_length_min)
        end_idx = min(first_sleep_idx + rescore_epochs, len(rescored_stages))
        rescored_stages[first_sleep_idx:end_idx] = 0
    elif preceding_wake_mins >= 10:
        # Rule b: If preceding 10+ min = wake, rescore 3 min of sleep => wake
        rescore_epochs = int(3 / epoch_length_min)
        end_idx = min(first_sleep_idx + rescore_epochs, len(rescored_stages))
        rescored_stages[first_sleep_idx:end_idx] = 0
    elif preceding_wake_mins >= 4:
        # Rule a: If preceding 4+ min = wake, rescore 1 min of sleep => wake
        rescore_epochs = int(1 / epoch_length_min)
        end_idx = min(first_sleep_idx + rescore_epochs, len(rescored_stages))
        rescored_stages[first_sleep_idx:end_idx] = 0
    
    return rescored_stages


def rescore_extended_awakenings(sleep_stages, epoch_length_min=1):
    """
    Applies Webster's rule for rescoring extended night time awakenings:
    If ≤6 min sleep surrounded by ≥15 min wake, then rescore sleep => wake

    Parameters
    ----------
    sleep_stages : numpy.ndarray
        Array of sleep stages where 0=wake, >0=sleep (any sleep stage)
    epoch_length_min : int, optional
        Length of each epoch in minutes, default=1

    Returns
    -------
    numpy.ndarray
        Rescored sleep stages
    """
    if not isinstance(sleep_stages, np.ndarray):
        sleep_stages = np.array(sleep_stages)
        
    # Create a copy to avoid modifying the original array
    rescored_stages = sleep_stages.copy()
    
    # Convert to binary sleep/wake (0=wake, 1=sleep)
    binary_stages = (sleep_stages > 0).astype(int)
    
    # Define parameters in terms of epochs
    sleep_threshold_epochs = int(6 / epoch_length_min)  # ≤6 min sleep
    wake_threshold_epochs = int(15 / epoch_length_min)  # ≥15 min wake
    
    # Find transitions from wake to sleep and sleep to wake
    transitions = np.diff(binary_stages)
    wake_to_sleep = np.where(transitions == 1)[0] + 1
    sleep_to_wake = np.where(transitions == -1)[0] + 1
    
    # Ensure we have at least one sleep period
    if len(wake_to_sleep) == 0 or len(sleep_to_wake) == 0:
        return rescored_stages
    
    # If the recording starts with sleep, prepend a dummy transition
    if binary_stages[0] == 1:
        wake_to_sleep = np.insert(wake_to_sleep, 0, 0)
    
    # If the recording ends with sleep, append a dummy transition
    if binary_stages[-1] == 1:
        sleep_to_wake = np.append(sleep_to_wake, len(binary_stages))
    
    # Make sure both arrays have the same length
    min_len = min(len(wake_to_sleep), len(sleep_to_wake))
    wake_to_sleep = wake_to_sleep[:min_len]
    sleep_to_wake = sleep_to_wake[:min_len]
    
    # Check each sleep period
    for i in range(min_len):
        sleep_start = wake_to_sleep[i]
        sleep_end = sleep_to_wake[i]
        sleep_duration_epochs = sleep_end - sleep_start
        
        # Only consider short sleep periods (≤6 min)
        if sleep_duration_epochs <= sleep_threshold_epochs:
            # Check if surrounded by sufficient wake (≥15 min) on both sides
            
            # Check preceding wake
            preceding_wake_epochs = 0
            if i > 0:  # Not the first sleep period
                preceding_wake_epochs = sleep_start - sleep_to_wake[i-1]
                
            # Check following wake
            following_wake_epochs = 0
            if i < min_len - 1:  # Not the last sleep period
                following_wake_epochs = wake_to_sleep[i+1] - sleep_end
            
            # If at the start, check from beginning to first sleep
            if i == 0 and sleep_start > 0:
                preceding_wake_epochs = sleep_start
                
            # If at the end, check from last wake to end
            if i == min_len - 1 and sleep_end < len(binary_stages):
                following_wake_epochs = len(binary_stages) - sleep_end
            
            # Apply the rule: If surrounded by ≥15 min wake on BOTH sides, rescore
            if preceding_wake_epochs >= wake_threshold_epochs and following_wake_epochs >= wake_threshold_epochs:
                rescored_stages[sleep_start:sleep_end] = 0
    
    return rescored_stages


def apply_webster_rules(sleep_stages, epoch_length_min=1):
    """
    Apply all Webster rescoring rules to a sleep stage array.
    
    Parameters
    ----------
    sleep_stages : numpy.ndarray
        Array of sleep stages where 0=wake, >0=sleep (any sleep stage)
    epoch_length_min : int, optional
        Length of each epoch in minutes, default=1
        
    Returns
    -------
    numpy.ndarray
        Rescored sleep stages according to Webster's rules
    """
    # Apply pre-sleep rescoring
    rescored = rescore_pre_sleep_period(sleep_stages, epoch_length_min)
    
    # Apply extended awakening rescoring
    rescored = rescore_extended_awakenings(rescored, epoch_length_min)
    
    return rescored