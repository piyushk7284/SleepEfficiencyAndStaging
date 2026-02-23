import tqdm
from joblib import Memory

import numpy as np

from dataset_utils import load_data as load_data_wrapper, load_event as load_event_wrapper
from signal_processing import normalizers, regularizers

np.seterr(all='raise')

class DatasetGenerator:

    """Extract data and events from h5 files and provide efficient way to retrieve windows with
    their corresponding events.

    args
    ====
    data_directory:
        Location of the generic h5 files.
    signals:
        The signals from the h5 we want to include together with their normalization
    events:
        The events from the h5 we want to train on
    window:
        Window size in seconds
    downsampling_rate:
        Down-sampling rate to apply to signals
    filenames:
        Use to select subset of filenames from data_directory, default is None and uses all available recordings
    n_jobs:
        Number of process used to extract and normalize signals from h5 files.
    cache_data:
        Cache results of extraction and normalization of signals from h5_file in data_directory + "/.cache"
        We strongly recommend to keep the default value True to avoid memory overhead.
    minimum_overlap:
        For an event on the edge to be considered included in a window
    ratio_positive:
        Sample within a training batch will have a probability of "ratio_positive" to contain at least one spindle

    """

    def __init__(self,
                 filenames,
                 data_directory,
                 read_data_config_dict,
                 data_processing_config_dict,
                 window,
                 events_config,
                 prep_event_value=None,
                 prediction_resolution=1,
                 overlap=0.5,
                 minimum_overlap=0.1,
                 batch_size=64,
                 mode='inference',
                 cache_data=True,
                 load_signal_in_RAM=True,
                 load_events_flag=True):

        # datasets
        self.filenames = filenames
        self.data_directory = data_directory

        # signal modalities
        self.read_data_config_dict = read_data_config_dict
        self.data_processing_config_dict = data_processing_config_dict
        self.window = window
        self.prediction_resolution = prediction_resolution
        self.overlap = overlap
        self.batch_size = batch_size
        self.predictions_per_window = window // prediction_resolution
        self.nChannels = sum([sf['dimensions'][-1] for sf in self.data_processing_config_dict.values()])
        self.nSpace = [sf['dimensions'][0] for sf in self.data_processing_config_dict.values()][0] # assumes same space resolution
        self.fsTime = [sf['fs_post'] for sf in self.data_processing_config_dict.values()][0] # assumes same temporal resolution

        # events
        self.events_config = events_config
        self.prep_event_value = prep_event_value
        self.minimum_overlap = minimum_overlap
        self.number_of_events = len(self.events_config)
        self.number_of_classes = len(self.events_config)
        self.event_probabilities = [event_config['probability'] for event_config in self.events_config]
        self.event_labels = [event_config['name'] for event_config in self.events_config]
        assert sum(self.event_probabilities) <= 1

        # training
        self.mode = mode
        self.load_signal_in_RAM = load_signal_in_RAM
        self.load_events_flag = load_events_flag
        self.transformations = regularizers

        # Preallocation
        self.signals = {}
        self.events = {}
        self.index_to_record = []


        self.load_data = load_data_wrapper
        self.load_events = load_event_wrapper

        if cache_data:
            memory = Memory(self.data_directory + "/.cache/", mmap_mode="r", verbose=0)
            self.load_data = memory.cache(self.load_data)
            self.load_events = memory.cache(self.load_events)

        for filename in tqdm.tqdm(self.filenames):
            data = self.load_data(
                filename="{}/{}".format(self.data_directory, filename),
                read_data_config_dict=self.read_data_config_dict,
                data_processing_config_dict=self.data_processing_config_dict
            )
            signal_durations = [ int(data[signal_name].shape[0] / signal_format['fs_post']) for signal_name, signal_format in self.data_processing_config_dict.items()]
            record_duration = min(signal_durations)
            record_duration_clipped = record_duration - (record_duration % int(self.prediction_resolution))
            number_of_windows = max(1, int((record_duration_clipped - self.window) // (self.window * (1 - self.overlap)) + 1))

            # find signal info:
            if self.load_signal_in_RAM:
                for key, item in data.items():
                    data[key] = np.array(item).astype('float32')
                self.signals[filename] = {"data": data}

            self.index_to_record.extend([
                {
                    "record": filename,
                    "index": int(x * self.window * (1 - self.overlap)),
                    "max_index": int(max(0, record_duration_clipped - self.window))
                } for x in range(number_of_windows)] + [
                {
                    "record": filename,
                    "index": int(max(0, record_duration_clipped - self.window)),
                    "max_index": int(max(0, record_duration_clipped - self.window))
                }
            ])

            self.events[filename] = {}
            if self.load_events_flag:
                for label, event_config in enumerate(self.events_config):
                    events = self.load_events(
                        filename="{}/{}".format(self.data_directory, filename),
                        event=event_config,
                        prep_event_value=self.prep_event_value
                    )

                    self.events[filename][event_config["name"]] = {
                        "data": np.array(events).astype('float32'),
                        "label": label,
                    }

    def __len__(self):
        max_len = 10000
        return min(len(self.index_to_record) // (self.batch_size), max_len)


    def __getitem__(self, idx):
        signal_batch = np.zeros((self.batch_size, int(self.window * self.fsTime), self.nSpace, self.nChannels)).astype('float32')
        event_batch = []

        for num, idx_ in enumerate(range(idx * self.batch_size, (idx + 1) * self.batch_size)):
            # signals:
            signals = []
            for signal_name, signal_format in self.data_processing_config_dict.items():
                signal = self.get_signals(filename=self.index_to_record[idx_]['record'],
                                          signal_name=signal_name,
                                          index=self.index_to_record[idx_]['index'])
                if signal_format['batch_normalization']:
                    signal = normalizers[signal_format['batch_normalization']['type']](signal, **signal_format['batch_normalization']['args'])
                if self.mode == 'train': # data augmentation:
                    for trans, item in signal_format['transformations'].items():
                        signal = self.transformations[trans](signal, **item)
                signals += [signal]

            signal_batch[num, :signal.shape[0], :, :] = np.stack(signals, axis=2)

            # events:
            if self.load_events:
                event_batch += [self.get_events(record=self.index_to_record[idx_]['record'], index=self.index_to_record[idx_]['index'])]

        if self.load_events_flag:
            return signal_batch, np.stack(event_batch, axis=0).astype('float32')
        else:
            return signal_batch

    def get_signals(self, filename, signal_name, index):
        fs = self.data_processing_config_dict[signal_name]['fs_post']
        if self.load_signal_in_RAM:
            signal_data = self.signals[filename]["data"][signal_name][int(index * fs): int((index + self.window) * fs), :]
        else:
            data = self.load_data(filename="{}/{}".format(self.data_directory, filename), read_data_config_dict=self.read_data_config_dict, data_processing_config_dict=self.data_processing_config_dict)
            signal_data = data[signal_name][int(index * fs): int((index + self.window) * fs), :]
        return signal_data

    def get_events(self, filename, index):
        events = self.get_events_sample(index=index, events=self.events[filename], minimum_overlap=self.minimum_overlap)
        return events

    def get_events_sample(self, index, events, minimum_overlap, any_overlap=True, minimum_duration=10):
        """Return a sample [data, events] from a record at a particular index"""
        events_semantic = np.zeros((self.predictions_per_window, len(events)))
        count = 0
        for event_name, event in  events.items():

            starts, durations = event["data"][0, :], event["data"][1, :]
            events_data = []
            if len(starts) > 0:
                # Relative start stop
                starts_relative = (starts - index) / self.window
                durations_relative = durations / self.window
                stops_relative = starts_relative + durations_relative

                if any_overlap:
                    starts_relative[stops_relative > 0] = np.maximum(starts_relative[stops_relative > 0], 0)
                    durations_relative = durations_relative
                    stops_relative[starts_relative<1] = np.minimum(stops_relative[starts_relative<1], 1)

                # valid if event is contained inside window # Therefore any overlap is used for masks!
                valid_starts_index = np.where((starts_relative >= 0) * (starts_relative < 1))[0]
                valid_stops_index = np.where((stops_relative > 0) * (stops_relative <= 1))[0]

                # merge them
                valid_indexes = set(list(valid_starts_index) +
                                    list(valid_stops_index))
                # TODO - the mask should not be subject to the minimum overlap requirement.

                # Annotations contains valid index with minimum overlap requirement
                for valid_index in valid_indexes:
                    if (durations[valid_index]) > minimum_duration:
                        if (valid_index in valid_starts_index) \
                                and (valid_index in valid_stops_index):
                            events_data.append((float(starts_relative[valid_index]),
                                                float(stops_relative[valid_index])))
                        elif valid_index in valid_starts_index:
                            if ((1 - starts_relative[valid_index]) / durations_relative[valid_index]) > minimum_overlap:
                                events_data.append((float(starts_relative[valid_index]), 1))
                        elif valid_index in valid_stops_index:
                            if ((stops_relative[valid_index]) / durations_relative[valid_index]) > minimum_overlap:
                                events_data.append((0, float(stops_relative[valid_index])))
            events_semantic[:, count] = semantic_formating(output_size=self.predictions_per_window,
                                                           events=events_data,
                                                           sufficient_overlap=7.5/self.prediction_resolution)
            count += 1

        return events_semantic

    def hypnogram_plot_helper(self, x, mask=None):
        """

        :param x: vector of sleep stages [T x 4]. Assumed order: ['wake', 'light', 'deep', 'rem'].
        :return: sleep stage vector with order that corresponds to traditional visualization: [T x 1].
        ['wake', 'rem', 'light', 'deep'].
        """
        x_reordered = np.stack([x[:, 2], x[:, 1], x[:, 3], x[:, 0]], axis=1)  # reorder to traditional view
        x_argmax = np.argmax(x_reordered, axis=1)  # take argmax
        x_argmax[mask] = -1
        return x_argmax