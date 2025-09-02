import pandas as pd
import matplotlib.pyplot as plt

def prepare_time_array(time_arr):
    """
    Prepare the time array for plotting.

    Parameters:
        time_arr (np.ndarray): Array of time values.

    Returns:
        np.ndarray: Prepared time array.
    """
    ## Is type of time_arr values is not pd.Datetime, convert the array
    if not pd.api.types.is_datetime64_any_dtype(time_arr):
        time_arr = pd.to_datetime(time_arr, unit='s')
    return time_arr


def plot_sleep_staging_vs_time(time_arr, sleep_stage_arr, fig=None, ax=None, sleep_stage_map=None):
    """
    Plot sleep staging vs time using the provided DataFrame.

    Parameters:
        time_arr (np.ndarray): Array of time values.
        sleep_stage_arr (np.ndarray): Array of sleep stage values.
        ax (matplotlib.axes.Axes, optional): Axes to plot on. If None, creates a new figure and axes.

    Returns:
        tuple: Figure and axes objects for the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    time_arr = prepare_time_array(time_arr)
    ax.plot(time_arr, sleep_stage_arr, drawstyle='steps-post')
    ax.set_xlabel('Time')
    ax.set_ylabel('Sleep Stage')
    if sleep_stage_map is not None:
        ax.set_yticks(list(sleep_stage_map.values()))
        ax.set_yticklabels(list(sleep_stage_map.keys()))
    ax.set_title('Sleep Staging vs Time')
    return fig, ax

def plot_acceleration_data_skdh(skdh_data, fig=None, ax=None):
    """
    Plot acceleration data read using SKDH library

    Parameters:
        skdh_data (dict): Dictionary containing SKDH acceleration data.

    Returns:
        tuple: Figure and axes objects for the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    time_arr = skdh_data['time']
    accel_arr = skdh_data['accel']
    time_arr = prepare_time_array(time_arr)

    ax.plot(time_arr, accel_arr)
    ax.set_xlabel('Time')
    ax.set_ylabel('Acceleration [g]')
    fig.tight_layout()
    return fig, ax

def plot_time_series_float_data(float_data, datetimes, fig=None, ax=None):
    """
    Plot time series float data.

    Parameters:
        float_data (pd.Series): Series containing float data to plot.
        datetimes (pd.DatetimeIndex): Datetime index for the x-axis.
        fig (matplotlib.figure.Figure, optional): Figure to plot on. If None, creates a new figure.
        ax (matplotlib.axes.Axes, optional): Axes to plot on. If None, creates new axes.

    Returns:
        tuple: Figure and axes objects for the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(datetimes, float_data, drawstyle='steps-post')
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.set_title('Time Series Float Data')
    return fig, ax