import numpy as np
import h5py

def get_h5_data(filename, read_data_config_dict):
    """
    Read signals from an H5 file according to a configuration dictionary.

    Parameters
    ----------
    filename : str
        Path to the H5 file.
    read_data_config_dict : dict
        Mapping of signal names to configuration dictionaries. Each configuration
        dictionary must contain:
        - ``h5_path`` (str): Path inside the H5 file to the dataset.
        - ``channel_idx`` (list[int]): Indices of channels to extract.

    Returns
    -------
    dict
        A dictionary where each key is a signal name and each value is a
        dictionary with ``raw_channels`` (list of numpy arrays) and ``fs`` (int)
        sampling frequency.
    """
    with h5py.File(filename, 'r') as h5_file_object:
        signals_with_metadata = {}
        for signal_name, read_signal_config_dict in read_data_config_dict.items():
            x = h5_file_object[read_signal_config_dict['h5_path']][:]
            raw_channels = []
            fs = h5_file_object[read_signal_config_dict['h5_path']].attrs['fs']
            for idx in read_signal_config_dict['channel_idx']:
                x_ = x[:, idx]
                raw_channels += [x_]

            raw_channels_with_metadata = {'raw_channels' : raw_channels, 'fs' : fs}
            signals_with_metadata.update({signal_name: raw_channels_with_metadata})
    return signals_with_metadata

def get_h5_events(filename, event_config):
    """
    Load event start times and durations from an H5 file.

    Parameters
    ----------
    filename : str
        Path to the H5 file.
    event_config : dict
        Dictionary containing the key ``h5_path`` that points to the event
        group inside the H5 file.

    Returns
    -------
    numpy.ndarray
        A 2 x N array where the first row contains start indices and the second
        row contains durations, both as integers.
    """
    with h5py.File(filename, 'r') as h5:
        starts = h5[event_config['h5_path']]['start'][:]
        durations = h5[event_config['h5_path']]['duration'][:]
        assert len(starts) == len(durations), 'Inconsistents event durations and starts'
        data = np.zeros((2, len(starts)))
        data[0, :] = (starts).astype(int)
        data[1, :] = (durations).astype(int)
    return data

def get_h5_auxiliary(filename, labels):
    """
    Load auxiliary signals from an H5 file.

    Parameters
    ----------
    filename : str
        Path to the H5 file.
    labels : list[str]
        List of dataset names to load. Each dataset is expected to have an
        ``fs`` attribute indicating the sampling frequency.

    Returns
    -------
    tuple (numpy.ndarray, int)
        ``x`` is an array with shape (samples, channels, 4) containing the
        concatenated data, and ``fs`` is the sampling frequency extracted from
        the last loaded label.
    """
    with h5py.File(filename, 'r') as h5:
        x = []
        for label in labels:
            x += [h5[label][:]]
            fs = h5[label].attrs['fs']
        x = np.moveaxis(np.array(x), 0, -1)
    if (x.ndim != 2) or (x.shape[-1] != 4):
        print(x.shape)
    return x, fs