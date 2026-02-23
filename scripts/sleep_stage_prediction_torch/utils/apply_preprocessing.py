import numpy as np

from signal_processing import preprocessing

def preprocess_signal(signals_with_metadata, data_processing_config_dict):
    """
    Preprocess raw signals according to a configuration dictionary.

    Parameters
    ----------
    signals_with_metadata : dict
        Mapping of signal names to their raw channel data and metadata. Each entry should contain:
        - ``raw_channels``: list or array of raw channel data.
        - ``fs``: sampling frequency of the signal.
    data_processing_config_dict : dict
        Configuration dict specifying preprocessing steps for each signal. The structure is:
        ``{signal_name: {'preprocessing': [ { 'type': str, 'args': dict }, ... ], 'add': bool }}``
        ``'preprocessing'`` is a list of preprocessing operations to apply in order.
        ``'add'`` determines whether to sum the processed channels.

    Returns
    -------
    dict
        Dictionary mapping each signal name to its processed numpy array.
    """
    processed_signals = {}
    for signal_name, signal_processing_config_dict in data_processing_config_dict.items():
        raw_channels = signals_with_metadata[signal_name]['raw_channels']
        processed_channels = []
        for raw_channel in raw_channels:
            fs = signals_with_metadata[signal_name]['fs']
            for preproc in signal_processing_config_dict['preprocessing']:
                raw_channel = preprocessing[preproc['type']](x=raw_channel,
                                                            fs=fs,
                                                            **preproc['args'])
                if isinstance(raw_channel, tuple):
                    raw_channel, fs = raw_channel
            if len(raw_channel.shape) == 1:
                raw_channel = np.expand_dims(raw_channel, axis=-1)
            processed_channels.append(raw_channel)
        processed_channels = np.moveaxis(np.array(processed_channels), 0, -1)
        if signal_processing_config_dict['add']:
            processed_channels = np.sum(processed_channels, axis=2)
        else:
            processed_channels = processed_channels.reshape((processed_channels.shape[0], np.prod(processed_channels.shape[1:])))
        processed_signals.update({signal_name: processed_channels})
    return processed_signals