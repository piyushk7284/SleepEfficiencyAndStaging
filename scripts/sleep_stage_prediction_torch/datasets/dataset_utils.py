from utils import get_h5_data, get_h5_events, get_df_data, get_df_event
from apply_preprocessing import preprocess_signal


def load_data(filename, read_data_config_dict, data_processing_config_dict):
    if filename.endswith('.h5'):
        signals_with_metadata = get_h5_data(filename, read_data_config_dict)
    elif filename.endswith('.csv') or filename.endswith('.parquet') or filename.endswith('.feather'):
        signals_with_metadata = get_df_data(filename, read_data_config_dict)
    else:
        raise ValueError('Filename must end with .h5, .csv, .parquet, or .feather')
    processed_signals = preprocess_signal(signals_with_metadata, data_processing_config_dict)
    return processed_signals

def load_event(filename, event_config, prep_event_value=None):
    if filename.endswith('.h5'):
        events = get_h5_events(filename, event_config)
    elif filename.endswith('.csv') or filename.endswith('.parquet') or filename.endswith('.feather'):
        events = get_df_event(filename, event_config, prep_event_value)
    else:
        raise ValueError('Filename must end with .h5, .csv, .parquet, or .feather')
    return events