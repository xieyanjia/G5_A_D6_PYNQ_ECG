"""FP32 ECG model and fixed-grid W8A8 QAT for the custom HLS integer core."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SHIFT = 24


class BeatCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 12, 9, stride=2, padding=4)
        self.conv2 = nn.Conv1d(12, 16, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.dense = nn.Linear(370, 5)

    def features(self, x):
        first = self.pool(F.relu(self.conv1(x)))
        return first, self.pool(F.relu(self.conv2(first)))

    def forward(self, x, rr):
        _, second = self.features(x)
        return self.dense(torch.cat((second.flatten(1), rr), dim=1))


class QATBeatCNN(BeatCNN):
    """Train with fake-quantized weights, input, activations and INT32 bias/logits.

    Grids are fixed using training data and the initial float checkpoint. The
    activation forward pass includes the deployed Q24 integer multiplier and
    half-up rounding. Backpropagation uses a straight-through gradient through
    the unclipped range. No quantization engine or FPGA is invoked by this class.
    """
    def __init__(self, activation_scales, weight_scales):
        super().__init__()
        self.activation_scales = tuple(float(s) for s in activation_scales)
        self.weight_scales = tuple(float(s) for s in weight_scales)

    @staticmethod
    def fake(x, scale):
        return torch.fake_quantize_per_tensor_affine(x, scale, 0, -127, 127)

    @staticmethod
    def bias_grid(bias, unit):
        return bias + (torch.round(bias / unit) * unit - bias).detach()

    def quant_layer(self, layer, index):
        unit = self.activation_scales[index] * self.weight_scales[index]
        return self.fake(layer.weight, self.weight_scales[index]), self.bias_grid(layer.bias, unit), unit

    @staticmethod
    def activation(value, unit, output_scale):
        multiplier = round(unit / output_scale * (1 << SHIFT))
        clipped = F.relu(value).clamp(max=127 * output_scale)
        with torch.no_grad():
            accum = torch.round(value / unit).to(torch.float64).clamp_min(0)
            quantized = torch.floor((accum * multiplier + (1 << 23)) / (1 << SHIFT))
            quantized = quantized.clamp(max=127).to(value.dtype) * output_scale
        return clipped + (quantized - clipped).detach()

    def features(self, x):
        x = self.fake(x, self.activation_scales[0])
        w, b, unit = self.quant_layer(self.conv1, 0)
        first = self.pool(self.activation(F.conv1d(x, w, b, stride=2, padding=4), unit,
                                          self.activation_scales[1]))
        w, b, unit = self.quant_layer(self.conv2, 1)
        second = self.pool(self.activation(F.conv1d(first, w, b, padding=2), unit,
                                           self.activation_scales[2]))
        return first, second

    def forward(self, x, rr):
        _, second = self.features(x)
        rhythm = self.fake(rr, self.activation_scales[2])
        features = torch.cat((second.flatten(1), rhythm), dim=1)
        w, b, unit = self.quant_layer(self.dense, 2)
        logits = F.linear(features, w, b)
        return logits + (torch.round(logits / unit) * unit - logits).detach()

    @torch.no_grad()
    def constrain_weights(self):
        for layer, scale in zip((self.conv1, self.conv2, self.dense), self.weight_scales):
            layer.weight.clamp_(-127 * scale, 127 * scale)


@torch.inference_mode()
def calibrate(model, windows):
    rng = np.random.default_rng(17)
    pick = rng.choice(len(windows), min(4096, len(windows)), replace=False)
    stages = [[], []]
    for x in torch.from_numpy(windows[pick].astype(np.float32))[:, None].split(256):
        for buffers, feature in zip(stages, model.features(x)):
            buffers.append(feature.numpy().reshape(-1))
    activations = [1 / 127] + [max(float(np.quantile(np.concatenate(stage), 0.9995)), 1e-4) / 127
                               for stage in stages]
    activations[2] = max(activations[2], 1 / 127)
    weights = [max(float(layer.weight.abs().max()), 1e-9) / 127
               for layer in (model.conv1, model.conv2, model.dense)]
    return activations, weights


def integer_parameters(model, activation_scales, weight_scales):
    arrays = {"rr_scale": np.float32(activation_scales[2]),
              "activation_scales": np.asarray(activation_scales, dtype=np.float64),
              "weight_scales": np.asarray(weight_scales, dtype=np.float64)}
    for i, layer in enumerate((model.conv1, model.conv2, model.dense)):
        unit = activation_scales[i] * weight_scales[i]
        # Use the same PyTorch fake-quantized grid before extracting integers.
        with torch.no_grad():
            quantized_weight = QATBeatCNN.fake(layer.weight, weight_scales[i])
        arrays['w' + str(i + 1)] = np.rint(quantized_weight.detach().numpy() / weight_scales[i]).astype(np.int8)
        arrays['b' + str(i + 1)] = np.rint(layer.bias.detach().numpy() / unit).astype(np.int32)
        if i < 2:
            arrays['m' + str(i + 1)] = np.int32(round(unit / activation_scales[i + 1] * (1 << SHIFT)))
    return arrays
