import numpy as np
import pandas as pd

def read_df_data(filename):
    """
    Read data from a DataFrame file (csv/parquet/feather).

    Parameters
    ----------
    filename : str
        Path to the data file. Supported formats: .csv, .parquet, .feather.
    
    Returns
    -------
    pandas.DataFrame
        DataFrame containing the data.
    """
    if filename.endswith('.parquet'):
        df = pd.read_parquet(filename)
    elif filename.endswith('.feather'):
        df = pd.read_feather(filename)
    else:
        df = pd.read_csv(filename)
    return df

def get_df_data(filename, read_data_config_dict):
    """
    Read signal data from a DataFrame file (csv/parquet/feather).

    Parameters
    ----------
    filename : str
        Path to the data file. Supported formats: .csv, .parquet, .feather.
    read_data_config_dict : dict
        Dictionary mapping signal names to channel configurations and sampling frequency.

    Returns
    -------
    dict
        Dictionary of signals with raw channel arrays and sampling frequency.
    """
    df = read_df_data(filename)

    signals_with_metadata = {}
    for signal_name, read_signal_config_dict in read_data_config_dict.items():
        fs = read_signal_config_dict['frequency']
        raw_channels = []
        for channel_name in read_signal_config_dict['channel_names']:
            raw_channels.append(df[channel_name].values)

        raw_channels_with_metadata = {'raw_channels': raw_channels, 'fs': fs}
        signals_with_metadata[signal_name] = raw_channels_with_metadata

    return signals_with_metadata

def get_df_event(filename, event_config, prep_event_value=None):
    """
    Read event data from a DataFrame file (csv/parquet/feather).

    Parameters
    ----------
    filename : str
        Path to the data file. Supported formats: .csv, .parquet, .feather.
    event_config : dict
        Dictionary containing values for keys ('start_column', 'duration_column'), or ('timestamp_column', 'event_column', 'event_value')
    Returns
    -------
    numpy.ndarray
        A 2 x N array where the first row contains start indices and the second
        row contains durations, both as integers.
    """
    df = read_df_data(filename)
    if 'start_column' in event_config and 'duration_column' in event_config:
        starts = df[event_config['start_column']].values
        durations = df[event_config['duration_column']].values
        assert len(starts) == len(durations), 'Inconsistents event durations and starts'
        data = np.zeros((2, len(starts)))
        data[0, :] = (starts).astype(int)
        data[1, :] = (durations).astype(int)
    elif 'timestamp_column' in event_config and 'event_column' in event_config and 'event_value' in event_config:
        data_list = []
        df[event_config['timestamp_column']] = pd.to_datetime(df[event_config['timestamp_column']])
        if prep_event_value is None:
            annot_start_time = df[event_config['timestamp_column']].iloc[0]
        else:
            annot_start_time = df[df[event_config['event_column']] != prep_event_value].iloc[0][event_config['timestamp_column']]
        df = df[df[event_config['timestamp_column']] >= annot_start_time].copy()
        grouped_sleep_stages = df.groupby(
            pd.Grouper(key=event_config['timestamp_column'], freq="30s", origin="start")
        )[event_config['event_column']].apply(lambda x: set(x))
        for idx in range(len(grouped_sleep_stages)):
            sleep_stage = grouped_sleep_stages.iloc[idx]
            if len(sleep_stage) > 1:
                print(
                    f"Multiple sleep stages in window starting at {grouped_sleep_stages.index[idx]}: {sleep_stage}"
                )

            sleep_stage = list(sleep_stage)[0]
            if sleep_stage == set([event_config['event_value']]):
                start_time = (
                    grouped_sleep_stages.index[idx].timestamp() - annot_start_time.timestamp()
                )
                data_list.append([start_time, 30])
        data = np.array(data_list).T
    return data