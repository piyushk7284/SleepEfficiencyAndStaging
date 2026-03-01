import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d, PchipInterpolator

def resample_pchip(df, time_col, target_freq):
    """
    Resamples a dataframe using PCHIP interpolation.

    Parameters:
    - df: pandas.DataFrame with a timestamp column and signal columns.
    - time_col: string, name of the timestamp column (datetime objects).
    - target_freq: string (e.g., '100ms', '1s') or pandas Offset object.

    Returns:
    - Resampled pandas.DataFrame.
    """
    # 1. Ensure the dataframe is sorted by time
    df = df.sort_values(by=time_col).reset_index(drop=True)

    # 2. Convert datetime to numeric (Unix timestamps in seconds) for interpolation
    x_orig = df[time_col].astype(np.int64) / 1e9

    # 3. Create the new time grid
    start_time = df[time_col].iloc[0]
    end_time = df[time_col].iloc[-1]
    new_time_index = pd.date_range(start=start_time, end=end_time, freq=target_freq)
    x_new = new_time_index.astype(np.int64) / 1e9

    # 4. Prepare the result dictionary
    resampled_data = {time_col: new_time_index}

    # 5. Interpolate each signal column
    signal_cols = [c for c in df.columns if c != time_col]

    for col in signal_cols:
        # PchipInterpolator expects numeric x and y
        pchip_func = PchipInterpolator(x_orig, df[col].values)
        resampled_data[col] = pchip_func(x_new)

    return pd.DataFrame(resampled_data)

def resample_with_antialiasing(df, time_col, fs_orig, target_freq_hz):
    """
    Resamples a dataframe using a Chebyshev Type I low-pass filter
    to prevent aliasing.

    Parameters:
    - df: pandas.DataFrame with a timestamp column.
    - time_col: string, name of the timestamp column.
    - target_freq_hz: float, the desired sampling frequency in Hz.
    """
    # 1. Calculate the original sampling frequency (Fs)
    # We use the median difference to handle potential jitter in timestamps
    # dt_series = df[time_col].diff().dt.total_seconds().dropna()
    # fs_orig = 1.0 / dt_series.median()

    # 2. Design the Chebyshev Type I Filter
    # Parameters: 4th order, 0.05 dB ripple, 12 Hz cutoff
    cutoff_hz = 12.0
    nyquist_orig = 0.5 * fs_orig

    # Normalize the frequency (0 to 1, where 1 is Nyquist)
    Wn = cutoff_hz / nyquist_orig

    # Ensure cutoff is valid for the current signal
    if Wn >= 1:
        print(
            f"Warning: Cutoff {cutoff_hz}Hz is above Nyquist {nyquist_orig}Hz. Skipping filter."
        )
        b, a = [1.0], [1.0]  # Identity filter
    else:
        b, a = signal.cheby1(N=4, rp=0.05, Wn=Wn, btype="low", analog=False)

    # 3. Prepare the new time grid
    start_time = df[time_col].iloc[0]
    end_time = df[time_col].iloc[-1]
    duration_sec = (end_time - start_time).total_seconds()
    num_samples = int(duration_sec * target_freq_hz) + 1

    new_times = pd.date_range(start=start_time, end=end_time, periods=num_samples)

    # Convert timestamps to numeric for interpolation
    x_orig = df[time_col].astype(np.int64).values
    x_new = new_times.astype(np.int64)

    # 4. Filter and Interpolate each signal
    resampled_data = {time_col: new_times}
    signal_cols = [c for c in df.columns if c != time_col]

    for col in signal_cols:
        # Apply zero-phase filtering (filtfilt) to avoid time-shifts
        filtered_signal = signal.filtfilt(b, a, df[col].values)

        # Interpolate the filtered signal onto the new time grid
        f_interp = interp1d(
            x_orig, filtered_signal, kind="linear", fill_value="extrapolate"
        )
        resampled_data[col] = f_interp(x_new)

    return pd.DataFrame(resampled_data)