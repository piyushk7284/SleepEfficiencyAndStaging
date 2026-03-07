import numpy as np
from scipy.signal import butter, filtfilt

def butter_lowpass(cutoff, fs, order=2):
    ny = 0.5 * fs
    b, a = butter(order, cutoff/ny, btype='low')
    return b, a

def butter_bandpass(lowcut, highcut, fs, order=4):
    ny = 0.5 * fs
    b, a = butter(order, [lowcut/ny, highcut/ny], btype='band')
    return b, a

def estimate_gravity(acc, fs, cutoff=0.25, order=2):
    # acc: N x 3 array (ax, ay, az)
    b, a = butter_lowpass(cutoff, fs, order=order)
    return filtfilt(b, a, acc, axis=0)

def remove_gravity(acc, fs, cutoff=0.25, order=2):
    g = estimate_gravity(acc, fs, cutoff=cutoff, order=order)
    return acc - g  # dynamic acceleration

def bandpass_magnitude(acc, fs, lowcut=0.5, highcut=20.0, order=4):
    # acc: N x 3 array
    dyn = remove_gravity(acc, fs, cutoff=0.25)
    mag = np.linalg.norm(dyn, axis=1)
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, mag)