"""D6 week 1 CPU-only benchmark. Run on PYNQ-Z2 via its Jupyter Terminal."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from a9.beat_window import c_input, rr_features, usable, window_batch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "a9" / "data"
CLASSES = "NSVFQ"
MATCH_SAMPLES = 54


def get_library():
    machine = platform.machine().lower()
    prebuilt = ROOT / "a9" / "lib" / "d6_armv7hf.so"
    if platform.system() == "Linux" and machine.startswith("armv7") and prebuilt.is_file():
        try:
            return ctypes.CDLL(str(prebuilt)), "prebuilt ARMv7 hard-float"
        except OSError as exc:
            print(f"Prebuilt ARM library could not be loaded, trying a native build: {exc}", flush=True)
    build = ROOT / "a9" / "build"
    build.mkdir(exist_ok=True)
    source = ROOT / "a9" / "src"
    library = build / ("d6_cpu.dll" if os.name == "nt" else "d6_cpu.so")
    temporary = build / f"{library.stem}.{os.getpid()}.tmp{library.suffix}"
    command = [os.environ.get("CXX", "g++"), "-std=c++14", "-O3", "-shared"]
    if os.name != "nt":
        command.append("-fPIC")
    try:
        subprocess.run(command + [str(source / "native.cpp"), str(source / "native_cnn.cpp"),
                                  "-o", str(temporary)], check=True)
        os.replace(temporary, library)
    except FileNotFoundError as exc:
        raise SystemExit("No C++ compiler found. Use the included ARM library on PYNQ or make g++ available.") from exc
    return ctypes.CDLL(str(library)), "native g++ build"


def native_functions(library):
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")

    detect = library.detect_qrs
    detect.argtypes = [array(np.int16), ctypes.c_int, array(np.int32)]
    detect.restype = ctypes.c_int
    classify = library.classify_beats
    classify.argtypes = [array(np.int8), ctypes.c_int, array(np.int32)]
    classify.restype = None
    return detect, classify


def run_record(signal, detect, classify, rr_scale):
    start = perf_counter()
    samples = c_input(signal)
    all_peaks = np.empty(len(samples), dtype=np.int32)
    peaks = all_peaks[:detect(samples, len(samples), all_peaks)]
    mask = usable(peaks, len(signal))
    centers = peaks[mask]
    peak_time = perf_counter()
    wave = np.rint(np.clip(window_batch(signal, centers), -1, 1) * 127).astype(np.int8)
    rhythm = np.clip(np.rint(rr_features(centers) / rr_scale), -127, 127).astype(np.int8)
    packets = np.concatenate((wave, rhythm), axis=1)
    pack_time = perf_counter()
    logits = np.empty((len(centers), 5), dtype=np.int32)
    classify(packets, len(centers), logits)
    labels = logits.argmax(axis=1)
    end = perf_counter()
    return centers, labels, (peak_time - start, pack_time - peak_time, end - pack_time)


def match_peaks(reference, predicted):
    pending = []
    for i, peak in enumerate(reference):
        low = np.searchsorted(predicted, peak - MATCH_SAMPLES, side="left")
        high = np.searchsorted(predicted, peak + MATCH_SAMPLES, side="right")
        pending.extend((abs(int(peak) - int(predicted[j])), i, j) for j in range(low, high))
    matched_ref, matched_pred, result = set(), set(), []
    for _, i, j in sorted(pending):
        if i not in matched_ref and j not in matched_pred:
            result.append((i, j))
            matched_ref.add(i)
            matched_pred.add(j)
    return np.asarray(result, dtype=np.int64).reshape(-1, 2)


def read_record(record):
    with np.load(DATA / f"{record}.npz", allow_pickle=False) as data:
        ecg = ((data["ecg"].astype(np.float64) - data["baseline"]) / data["gain"]).astype(np.float32)
        masked = usable(data["reference"], len(ecg))
        return ecg, data["reference"][masked], data["labels"][masked]


def board_model():
    path = Path("/proc/device-tree/model")
    if path.is_file():
        return path.read_bytes().rstrip(b"\0").decode(errors="replace")
    return ""


def run(mode, cycles):
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    records = [metadata["quick_record"]] if mode == "quick" else metadata["records"]
    rr_scale = np.load(DATA / "rr_scale.npy", allow_pickle=False)
    library, lib_method = get_library()
    detect, classify = native_functions(library)
    try:
        run_record(read_record(records[0])[0][:3600], detect, classify, rr_scale)
    except (ValueError, OverflowError) as exc:
        raise SystemExit(f"Warm-up failed: {exc}") from exc
    print(f"CPU architecture: {platform.machine()} | Board: {board_model() or '(not detected)'}", flush=True)
    print(f"CPU library: {lib_method} | {len(records)} record(s) | {cycles} measured repetitions", flush=True)
    totals = np.zeros((cycles, 3), dtype=np.float64)
    counts = {name: 0 for name in ("reference", "predicted", "matched", "correct")}
    confusion = np.zeros((5, 5), dtype=np.int64)
    for record in records:
        signal, reference, truth = read_record(record)
        for cycle in range(cycles):
            centers, labels, elapsed = run_record(signal, detect, classify, rr_scale)
            totals[cycle] += elapsed
        pairs = match_peaks(reference, centers)
        i, j = pairs.T
        np.add.at(confusion, (truth[i], labels[j]), 1)
        counts["reference"] += len(reference)
        counts["predicted"] += len(centers)
        counts["matched"] += len(pairs)
        counts["correct"] += int(np.count_nonzero(truth[i] == labels[j]))
        print(f"Record {record}: reference={len(reference)}, detected={len(centers)}, matched={len(pairs)}", flush=True)
    if mode == "full":
        expected = [metadata[k] for k in ("full_reference_beats", "full_detector_matched", "full_correct_labeled")]
        actual = [counts[k] for k in ("reference", "matched", "correct")]
        if expected != actual:
            print(f"Host parity differs: expected {expected}, got {actual}; keep the JSON for comparison.", flush=True)
    samples = totals.sum(axis=1)
    median = float(np.median(samples))
    result = {
        "mode": mode,
        "description": "CPU only; file reading, warm-up and scoring are outside timing",
        "architecture": platform.machine(), "board_model": board_model(),
        "numpy": np.__version__, "library": lib_method, "records": records,
        "counts": counts,
        "metrics": {
            "detection_sensitivity": counts["matched"] / max(1, counts["reference"]),
            "detection_ppv": counts["matched"] / max(1, counts["predicted"]),
            "matched_int8_accuracy": counts["correct"] / max(1, counts["matched"]),
            "end_to_end_fraction": counts["correct"] / max(1, counts["reference"]),
        },
        "timing": {
            "total_seconds_by_repetition": samples.tolist(),
            "median_total_seconds": median,
            "median_ms_per_detected_beat": median * 1000 / max(1, counts["predicted"]),
            "detected_beats_per_second": counts["predicted"] / max(1e-12, median),
            "stage_seconds_by_repetition": totals.tolist(),
            "stage_order": ["input conversion and QRS", "window and RR", "CNN and argmax"],
        },
        "confusion_labels": list(CLASSES), "matched_confusion": confusion.tolist(),
    }
    output = ROOT / "reports" / f"baseline_{mode}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Median: {median:.3f} s total, {result['timing']['median_ms_per_detected_beat']:.3f} ms/detected beat")
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--repeat", type=int, help="measured repetitions, excluding a warm-up")
    args = parser.parse_args()
    cycles = args.repeat if args.repeat is not None else (3 if args.mode == "quick" else 1)
    if cycles < 1:
        parser.error("--repeat must be positive")
    run(args.mode, cycles)
