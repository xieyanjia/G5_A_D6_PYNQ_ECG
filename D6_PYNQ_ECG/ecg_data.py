"""Load MIT-BIH, detect peaks and construct patient-disjoint 187-sample windows."""
import argparse
import csv
import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np
import wfdb

from beat_window import FS, c_input, rr_features, usable, window_batch

ROOT = Path(__file__).resolve().parent
CLASSES = "NSVFQ"
BEAT_LABEL = {
    symbol: label
    for label, symbols in enumerate(("NLRej", "AaJS", "VE", "F", "/fQ"))
    for symbol in symbols
}
FS_MATCH_WINDOW = 54  # 150 ms; comparison is nearest, one-to-one.
# Adapted from DS1/DS2. Records 201 and 202 are one person; keep both on test.
DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 203 205 207 208 209 215 220 223 230".split()
VAL = "106 112 118 124 207".split()
TEST = "100 103 105 111 113 117 121 123 200 201 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
SPLITS = {"train": [record for record in DS1 if record not in VAL], "val": VAL, "test": TEST}


def verify_splits():
    def patient(record):
        return "201_202" if record in {"201", "202"} else record

    sets = [{patient(record) for record in records} for records in SPLITS.values()]
    assert len(set.union(*sets)) == sum(map(len, sets))


def read_record(directory, name, samples=None):
    record_path = str(directory / name)
    record = wfdb.rdrecord(record_path, sampto=samples)
    annotation = wfdb.rdann(record_path, "atr", sampto=samples)
    assert record.fs == FS, (name, record.fs)
    channel = record.sig_name.index("MLII") if "MLII" in record.sig_name else 0
    signal = np.asarray(record.p_signal[:, channel], dtype=np.float32)
    assert np.all(np.isfinite(signal)), name
    mask = np.fromiter((symbol in BEAT_LABEL for symbol in annotation.symbol), dtype=bool)
    labels = np.array([BEAT_LABEL[s] for s in annotation.symbol if s in BEAT_LABEL], dtype=np.int64)
    return signal, annotation.sample[mask].astype(np.int32), labels, record.sig_name[channel]


def build_detector(build_dir):
    if os.name == "nt":
        library = build_dir / "qrs_native.dll"
    else:
        library = build_dir / "qrs_native.so"
    build_dir.mkdir(parents=True, exist_ok=True)
    command = [os.environ.get("CXX", "g++"), "-std=c++14", "-O3", "-shared"]
    if os.name != "nt":
        command.append("-fPIC")
    subprocess.run(command + [str(ROOT / "hls" / "native.cpp"), "-o", str(library)], check=True)
    function = ctypes.CDLL(str(library.resolve())).detect_qrs
    function.argtypes = [
        np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    ]
    function.restype = ctypes.c_int

    def detect(signal):
        samples = c_input(signal)
        peaks = np.empty(len(samples), dtype=np.int32)
        count = function(samples, len(samples), peaks)
        return peaks[:count].copy()

    return detect


def match_peaks(reference, predicted):
    """Match nearby peaks one-to-one, preferring the smallest absolute offset."""
    pairs = []
    for i, peak in enumerate(reference):
        lo = np.searchsorted(predicted, peak - FS_MATCH_WINDOW, side="left")
        hi = np.searchsorted(predicted, peak + FS_MATCH_WINDOW, side="right")
        pairs.extend((abs(int(peak) - int(predicted[j])), i, j) for j in range(lo, hi))
    used_ref = set()
    used_pred = set()
    matches = []
    for _, i, j in sorted(pairs):
        if i not in used_ref and j not in used_pred:
            matches.append((i, j))
            used_ref.add(i)
            used_pred.add(j)
    return np.asarray(sorted(matches), dtype=np.int64).reshape(-1, 2)


def detect_stats(ref, pred, pairs):
    true_positive = len(pairs)
    return {
        "ref": len(ref), "predicted": len(pred), "matched": true_positive,
        "missed": len(ref) - true_positive, "extra": len(pred) - true_positive,
        "sensitivity": true_positive / max(1, len(ref)),
        "ppv": true_positive / max(1, len(pred)),
    }


def prepare(directory, output):
    verify_splits()
    output.mkdir(parents=True, exist_ok=True)
    detector = build_detector(output)
    rows = []
    for split, records in SPLITS.items():
        arrays = {key: [] for key in ("x", "y", "record", "center", "auto_x", "auto_y", "auto_record", "offset", "rr", "auto_rr")}
        for name in records:
            signal, reference, labels, lead = read_record(directory, name)
            valid = usable(reference, len(signal))
            reference, labels = reference[valid], labels[valid]
            predicted = detector(signal)
            predicted = predicted[usable(predicted, len(signal))]
            matches = match_peaks(reference, predicted)
            ref_index, predicted_index = matches.T
            rows.append({"split": split, "record": name, "lead": lead, **detect_stats(reference, predicted, matches)})
            arrays["x"].append(window_batch(signal, reference))
            arrays["y"].append(labels)
            arrays["rr"].append(rr_features(reference))
            arrays["record"].append(np.full(len(labels), name))
            arrays["center"].append(reference)
            arrays["auto_x"].append(window_batch(signal, predicted[predicted_index]))
            arrays["auto_y"].append(labels[ref_index])
            arrays["auto_rr"].append(rr_features(predicted)[predicted_index])
            arrays["auto_record"].append(np.full(len(matches), name))
            arrays["offset"].append(predicted[predicted_index] - reference[ref_index])
        values = {name: np.concatenate(parts) for name, parts in arrays.items()}
        np.savez(output / f"{split}.npz", **values)
        print(f"{split}: {len(records)} records, {len(values['y'])} reference windows, "
              f"{len(values['auto_y'])} matched automatic windows; "
              f"N/S/V/F/Q = {np.bincount(values['y'], minlength=5).tolist()}", flush=True)
    with (output / "detector_by_record.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory containing 100.hea, 100.dat and 100.atr")
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    prepare(args.data, args.work)
