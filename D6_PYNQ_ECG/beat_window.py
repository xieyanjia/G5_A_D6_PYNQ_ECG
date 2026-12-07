"""NumPy-only input transform shared by the PC pipeline and board demo."""
import numpy as np

WINDOW = 187
FS = 360
PRE = 74
POST = WINDOW - PRE
ADC_PER_MV = 4096


def usable(centers, count):
    return (centers >= PRE) & (centers + POST <= count)


def window_batch(signal, centers):
    if not np.all(usable(centers, len(signal))):
        raise ValueError("At least one beat window would extend beyond the recording")
    windows = signal[centers[:, None] + np.arange(-PRE, POST)]
    windows -= np.median(windows, axis=1, keepdims=True)
    scale = np.maximum(np.max(np.abs(windows), axis=1, keepdims=True), 0.1)
    return (windows / scale).astype(np.float32)


def c_input(signal):
    return np.ascontiguousarray(np.clip(np.rint(signal * ADC_PER_MV), -32768, 32767), dtype=np.int16)


def cnn_input(windows):
    return np.rint(np.clip(windows, -1, 1) * 127).astype(np.int8)


def rr_features(centers):
    """Previous RR in seconds and as a ratio to the prior local median."""
    output = np.zeros((len(centers), 2), dtype=np.float32)
    intervals = np.diff(centers)
    if len(intervals):
        output[1:, 0] = intervals / FS - 1
        for i, interval in enumerate(intervals):
            recent = intervals[max(0, i - 8):i]
            if len(recent):
                output[i + 1, 1] = interval / max(1, np.median(recent)) - 1
    return np.clip(output, -1, 1)
