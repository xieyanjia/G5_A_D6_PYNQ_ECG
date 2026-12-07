"""Export the integer CNN, score the held-out patients and generate a board fixture."""
import argparse
import csv
import ctypes
from itertools import product
import json
import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch

from beat_window import FS, c_input, rr_features, usable, window_batch
from ecg_data import CLASSES, build_detector, match_peaks, read_record
from integer_cnn import SHIFT, class_logits, infer, pack_inputs
from train import BeatCNN, batch_tensor, predict

ROOT = Path(__file__).resolve().parent


def cpp_array(name, dtype, numbers):
    flat = np.asarray(numbers).reshape(-1)
    rows = [", ".join(str(int(v)) for v in flat[i:i + 16]) for i in range(0, len(flat), 16)]
    return f"static constexpr {dtype} {name}[{len(flat)}] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def write_header(path, snippets):
    guard = f"D6_{path.stem.upper()}_HPP"
    path.write_text(f"#ifndef {guard}\n#define {guard}\n\n#include <cstdint>\n\n"
                    + "\n".join(snippets) + f"\n#endif\n", encoding="utf-8")


@torch.inference_mode()
def calibrate_class_bias(model, validation):
    logits_and_labels = []
    for prefix in ("", "auto_"):
        signal = batch_tensor(validation[prefix + "x"])
        rhythm = torch.from_numpy(validation[prefix + "rr"])
        logits = torch.cat([model(x, rr) for x, rr in zip(signal.split(512), rhythm.split(512))]).numpy()
        logits_and_labels.append((logits, validation[prefix + "y"]))

    def score(bias):
        scores = []
        for logits, labels in logits_and_labels:
            predicted = (logits + bias).argmax(axis=1)
            matrix = np.bincount(labels * 5 + predicted, minlength=25).reshape(5, 5)
            f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
            scores.append(0.65 * f1[:4].mean() + 0.35 * matrix.trace() / matrix.sum())
        return np.mean(scores)

    candidates = [(0, s, v, 0, 0) for s, v in product(np.arange(-2, 3.01, 0.5), repeat=2)]
    bias = np.asarray(max(candidates, key=lambda b: (score(b), -sum(map(abs, b)))), dtype=np.float32)
    model.dense.bias.add_(torch.from_numpy(bias))
    return bias.tolist()


@torch.inference_mode()
def quantize(model, training_windows):
    rng = np.random.default_rng(17)
    pick = rng.choice(len(training_windows), min(4096, len(training_windows)), replace=False)
    feature_batches = [[], []]
    for samples in batch_tensor(training_windows[pick]).split(256):
        for stage, features in zip(feature_batches, model.features(samples)):
            stage.append(features.numpy().reshape(-1))
    scales = [1 / 127, *(max(float(np.quantile(np.concatenate(stage), 0.9995)), 1e-4) / 127
                         for stage in feature_batches)]
    scales[2] = max(scales[2], 1 / 127)
    arrays = {"rr_scale": np.float32(scales[2])}
    header = []
    for i, layer in enumerate((model.conv1, model.conv2, model.dense), start=1):
        weight = layer.weight.detach().numpy()
        weight_scale = max(float(np.max(np.abs(weight))), 1e-9) / 127
        bias_unit = scales[i - 1] * weight_scale
        quantized = np.clip(np.rint(weight / weight_scale), -127, 127).astype(np.int8)
        bias = np.rint(layer.bias.detach().numpy() / bias_unit).astype(np.int32)
        arrays[f"w{i}"], arrays[f"b{i}"] = quantized, bias
        header.extend([cpp_array(f"kW{i}", "int8_t", quantized), cpp_array(f"kB{i}", "int32_t", bias)])
        if i < 3:
            multiplier = round(bias_unit / scales[i] * (1 << SHIFT))
            arrays[f"m{i}"] = np.int32(multiplier)
            header.append(f"static constexpr int32_t kM{i} = {multiplier};\n")
    write_header(ROOT / "hls" / "cnn_weights.hpp", header)
    return arrays


def verify_cpp(work, inputs, parameters):
    library = work / ("cnn_native.dll" if os.name == "nt" else "cnn_native.so")
    cmd = [os.environ.get("CXX", "g++"), "-std=c++14", "-O3", "-shared"]
    if os.name != "nt":
        cmd.append("-fPIC")
    subprocess.run(cmd + [str(ROOT / "hls" / "native_cnn.cpp"), "-o", str(library)], check=True)
    function = ctypes.CDLL(str(library.resolve())).classify_beats
    function.argtypes = [
        np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS"), ctypes.c_int,
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    ]
    function.restype = None
    logits = np.empty((len(inputs), 5), dtype=np.int32)
    function(inputs, len(inputs), logits)
    np.testing.assert_array_equal(logits, class_logits(inputs, parameters))
    return len(inputs)


def classify_stats(labels, predicted):
    return {
        "report": classification_report(labels, predicted, labels=list(range(5)),
                                         target_names=list(CLASSES), output_dict=True, zero_division=0),
        "confusion": confusion_matrix(labels, predicted, labels=list(range(5))).tolist(),
    }


def make_demo(data, work, output, params):
    record = "200"
    signal, reference, label, lead = read_record(data, record, samples=3600)
    detector = build_detector(work)
    peaks = detector(signal)
    mask = usable(peaks, len(signal))
    centers = peaks[mask]
    rhythms = rr_features(peaks)[mask]
    packets = pack_inputs(window_batch(signal, centers), rhythms, params["rr_scale"])
    scores = class_logits(packets, params)
    matches = match_peaks(reference, centers)
    demo = output / "demo"
    demo.mkdir(exist_ok=True)
    np.savez_compressed(demo / "record_200.npz", signal=signal, reference=reference, labels=label,
                        peak_stream_expected=peaks, centers_expected=centers, packets=packets,
                        logits=scores, rr_scale=params["rr_scale"])
    write_header(ROOT / "hls" / "test_vectors.hpp", [
        f"static constexpr int kTestSampleCount = {len(signal)};",
        f"static constexpr int kTestPeakCount = {len(peaks)};",
        f"static constexpr int kTestBeatCount = {len(packets)};",
        cpp_array("kTestEcg", "int16_t", c_input(signal)),
        cpp_array("kTestPeaks", "int32_t", peaks),
        cpp_array("kTestBeats", "int8_t", packets),
        cpp_array("kTestLogits", "int32_t", scores),
    ])

    fig, ax = plt.subplots(figsize=(12, 3.1), layout="constrained")
    ax.plot(np.arange(len(signal)) / FS, signal, color="#245864", linewidth=0.9, label=f"ECG ({lead})")
    ax.scatter(reference / FS, signal[reference], marker="|", s=100, color="#232323", label="Reference beat")
    ax.scatter(centers / FS, signal[centers], s=23, color="#d2531f", label="Detected beat")
    for center, index in zip(centers, scores.argmax(axis=1)):
        ax.annotate(CLASSES[index], (center / FS, signal[center]), xytext=(1, 8),
                    textcoords="offset points", color="#962f10", fontsize=8)
    ax.set(title="MIT-BIH record 200 | A11 detector + D6 integer CNN (software run)",
           xlabel="Time (s)", ylabel="ECG (mV)")
    ax.margins(y=0.24)
    ax.legend(loc="upper right", ncols=3, fontsize=8)
    fig.savefig(output / "demo_ecg.png", dpi=160)
    plt.close(fig)
    return {"record": record, "lead": lead, "samples": len(signal), "reference_beats": len(reference),
            "detected_peaks": len(peaks), "classified_windows": len(centers), "matched_windows": len(matches),
            "correct_matched": int(np.sum(label[matches[:, 0]] == scores.argmax(axis=1)[matches[:, 1]]))}


def evaluate(data, work, output, threads):
    torch.set_num_threads(threads)
    model = BeatCNN()
    model.load_state_dict(torch.load(output / "cnn_float.pt", map_location="cpu", weights_only=True))
    model.eval()
    with np.load(work / "val.npz") as validation:
        class_bias = calibrate_class_bias(model, validation)
    with np.load(work / "train.npz") as training:
        params = quantize(model, training["x"])
    np.savez(output / "cnn_int8.npz", **params)

    with np.load(work / "test.npz") as test:
        test_stats = {}
        auto_correct = 0
        for prefix, label in (("", "reference_windows"), ("auto_", "matched_automatic_windows")):
            windows, rr, y = [test[prefix + key] for key in ("x", "rr", "y")]
            float_pred = predict(model, windows, rr)
            integer_pred = infer(windows, rr, params).argmax(axis=1)
            test_stats[label] = {
                "count": len(y), "float": classify_stats(y, float_pred),
                "int8": classify_stats(y, integer_pred),
                "float_int8_agreement": float(np.mean(float_pred == integer_pred)),
            }
            if prefix:
                auto_correct = int(np.sum(integer_pred == y))
        offsets = np.abs(test["offset"])
        exact_examples = np.unique(np.linspace(0, len(windows) - 1, 1024, dtype=int))
        verified = verify_cpp(work, pack_inputs(windows[exact_examples], rr[exact_examples],
                                               params["rr_scale"]), params)

    with (work / "detector_by_record.csv").open(encoding="utf-8", newline="") as handle:
        counts = [line for line in csv.DictReader(handle) if line["split"] == "test"]
    detection = {name: sum(int(row[name]) for row in counts)
                 for name in ("ref", "predicted", "matched", "missed", "extra")}
    assert detection["matched"] == test_stats["matched_automatic_windows"]["count"]
    detection.update(sensitivity=detection["matched"] / detection["ref"],
                     ppv=detection["matched"] / detection["predicted"],
                     median_abs_ms=float(np.median(offsets) / FS * 1000))
    summary = {
        "classes": list(CLASSES), "record_count": len(counts), "match_window_ms": 150,
        "validation_class_logit_bias": class_bias,
        "detector": detection, **test_stats,
        "end_to_end": {"correct_labeled": auto_correct,
                       "fraction_of_all_reference": auto_correct / detection["ref"],
                       "fraction_of_all_predictions": auto_correct / detection["predicted"]},
        "native_cpp_exact_logit_examples": verified,
        "demo": make_demo(data, work, output, params),
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "detector_by_record.csv").write_bytes((work / "detector_by_record.csv").read_bytes())
    matrix = np.asarray(test_stats["matched_automatic_windows"]["int8"]["confusion"])
    with (output / "confusion_int8_auto.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true / predicted", *CLASSES])
        writer.writerows(zip(CLASSES, *matrix.T))
    print(json.dumps({"detector": detection, "end_to_end": summary["end_to_end"],
                      "native_cpp_exact_examples": verified, "demo": summary["demo"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.data, args.work, args.output, args.threads)
