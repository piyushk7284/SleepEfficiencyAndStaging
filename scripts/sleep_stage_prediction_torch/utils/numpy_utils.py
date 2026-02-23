import numpy as np

def binary_to_array(x):
    """
    Convert a binary array to start and end indices of contiguous True segments.

    Parameters
    ----------
    x : array-like
        Binary sequence (list or numpy array) containing 0s and 1s.

    Returns
    -------
    List[List[int]]
        A list of [start, end] pairs where each pair denotes the start index (inclusive)
        and end index (exclusive) of a contiguous block of 1s in the input.

    Examples
    --------
        >>> binary_to_array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1])
        [[4, 8], [11, 13]]
    """
    tmp = np.array([0] + list(x) + [0])
    return np.where((tmp[1:] - tmp[:-1]) != 0)[0].reshape((-1, 2)).tolist()

def buffer_indexes(signal, window_length, overlap=0):
    """
    Buffer the signal into overlapping windows.

    Parameters
    ----------
    signal : array-like
        Input 1‑D signal array.
    window_length : int
        Length of each window (number of samples).
    overlap : float, optional
        Fraction of overlap between windows (0‑1). Default is 0.

    Returns
    -------
    numpy.ndarray
        2‑D array of shape (N_WINDOWS, window_length) containing the indices of each window.
    """

    signal_length = len(signal)
    W_STEP = round(window_length * (1 - overlap))
    N_WINDOWS = int(((signal_length - window_length) / (W_STEP)) + 1)

    windows = np.zeros((N_WINDOWS, window_length), dtype=int)

    for n in range(N_WINDOWS):
        windows[n, :] = range(n * W_STEP, window_length + n *W_STEP)

    return windows

def check_inf_nan(X):
    """
    Check that the input array does not contain infinite or NaN values.

    Parameters
    ----------
    X : array-like
        Input data to be validated. It can be a NumPy array or any sequence that can be converted to a NumPy array.

    Raises
    ------
    AssertionError
        If any infinite or NaN values are found in ``X``.
    """
    #X = np.array(X)
    assert(np.sum(np.isinf(X)) == 0)
    assert(np.sum(np.isnan(X)) == 0)

def non_max_suppression(localizations, scores, overlap=0.5):
    """
    1D non-maximum suppression.

    Parameters
    ----------
    localizations : np.ndarray
        Array of localizations in shape [[start1, end1], [start2, end2], ...].
    scores : np.ndarray
        Softmax scores of events, values between 0 and 1.
    overlap : float, optional
        Overlap threshold between objects. Default is 0.5.

    Returns
    -------
    list of list
        Kept localizations as list of [start, end] pairs.
    """
    x = localizations[:, 0]
    y = localizations[:, 1]

    areas = y - x
    order = np.argsort(scores, axis=0)[::-1]

    keep = []
    while order.size > 1:
        i = order[0]
        keep.append([x[i], y[i]])
        order = order[1:]

        # Original
        # xx = torch.clamp(x[order], min=x[i].item())
        # yy = torch.clamp(y[order], max=y[i].item())
        # intersection = torch.clamp(yy - xx, min=0)

        xx = np.clip(x[order], a_min=x[i].item(), a_max=None)
        yy = np.clip(y[order], a_max=y[i].item(), a_min=None)

        # xx = np.maximum(x[order], x[i].item())
        # yy = np.minimum(y[order], y[i].item())

        intersection = np.maximum(yy - xx, 0)
        intersection_over_union = intersection / (areas[i] + areas[order] - intersection)

        order = order[intersection_over_union <= overlap]

    keep.extend([[x[k], y[k]] for k in order])  # remaining element if order has size 1

    return keep

def semantic_formating(output_size, events, sufficient_overlap=.25):
    """
    Return a binary array from a list of [start, duration] events.

    Parameters
    ----------
    output_size : int
        Size of the binary array to output.
    events : list of list of float
        List of [relative_start, relative_stop] pairs, where each value is in [0, 1].
    sufficient_overlap : float, optional
        Minimum proportion of overlap required to consider an event (default is 0.25).

    Returns
    -------
    numpy.ndarray
        Binary array of length `output_size` with ones marking event intervals.

    Examples
    --------
    >>> semantic_formating(output_size=10, events=[[0.1, 0.2], [0.6, 0.8]])
    array([0, 1, 0, 0, 0, 0, 1, 1, 0, 0])
    """

    output = np.zeros((output_size,))
    for event in events:
        # assert (event[0] < 1 and event[1] <= 1)

        if ((event[1] - event[0]) * output_size > sufficient_overlap) and (event[0] < 1 and event[1] <= 1):

            if event[0] * output_size % 1 <= (1 - sufficient_overlap):
                start_idx = int(event[0] * output_size)
            else:
                start_idx = int(round(event[0] * output_size))

            if event[1] * output_size % 1 >= (sufficient_overlap):
                stop_idx = int(event[1] * output_size) + 1
            else:
                stop_idx = int(round(event[1] * output_size))
            try:
                output[start_idx: stop_idx] = 1
            except:
                k = 1

    return output