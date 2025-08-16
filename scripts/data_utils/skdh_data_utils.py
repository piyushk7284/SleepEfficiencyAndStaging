import pandas as pd

def dump_skdh_data_for_asleep(timestamp_arr, accel_arr, filepath):
    """
    Dumps the data extracted from skdh to format required by the asleep tool

    Parameters:
        - timestamp_arr: Array of timestamps (of size n)
        - accel_arr: Array of acceleration values (of size n * 3)
        - filepath: Path to the output CSV file
    """
    timestamp_arr = [e.strftime(format='%Y - %m - %d %H:%M:%S.%f') for e in pd.to_datetime(timestamp_arr, unit='s', origin='unix')]
    data_df = pd.DataFrame({
        'time': timestamp_arr,
        'x': accel_arr[:, 0],
        'y': accel_arr[:, 1],
        'z': accel_arr[:, 2]
    })
    data_df.to_csv(filepath, index=False)
