"""NumPy reference for the INT8 input/weights/activations and INT32 logits."""
import numpy as np

from beat_window import cnn_input

SHIFT = 24


def conv_pool(samples, weights, bias, multiplier, padding, stride):
    padded = np.pad(samples, ((0, 0), (0, 0), (padding, padding)))
    kernel = weights.shape[-1]
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel, axis=2)
    windows = windows[:, :, ::stride, :].transpose(0, 2, 1, 3)
    batch, times = windows.shape[:2]
    accum = windows.reshape(batch * times, -1).astype(np.int32) @ weights.reshape(len(bias), -1).T.astype(np.int32)
    accum = accum + bias
    rounded = (np.maximum(accum, 0).astype(np.int64) * int(multiplier) + (1 << (SHIFT - 1))) >> SHIFT
    relu = np.minimum(rounded, 127).astype(np.int8).reshape(batch, times, -1)
    pool = np.maximum(relu[:, 0:times - 1:2], relu[:, 1:times:2])
    return pool.transpose(0, 2, 1)


def class_logits(samples, weights):
    def forward(batch):
        first = conv_pool(batch[:, None, :187], weights["w1"], weights["b1"], weights["m1"], 4, 2)
        second = conv_pool(first, weights["w2"], weights["b2"], weights["m2"], 2, 1)
        features = np.concatenate((second.reshape(len(batch), -1), batch[:, 187:]), axis=1)
        dense = features.astype(np.int32) @ weights["w3"].T.astype(np.int32)
        return dense + weights["b3"]

    if not len(samples):
        return np.empty((0, 5), dtype=np.int32)
    return np.concatenate([forward(samples[i:i + 512]) for i in range(0, len(samples), 512)])


def pack_inputs(windows, rr, rr_scale):
    packed_rr = np.clip(np.rint(rr / rr_scale), -127, 127).astype(np.int8)
    return np.concatenate((cnn_input(windows), packed_rr), axis=1)


def infer(windows, rr, weights):
    return class_logits(pack_inputs(windows, rr, weights["rr_scale"]), weights)
