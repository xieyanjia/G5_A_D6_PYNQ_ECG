"""Measure CNN-only FP32 and QAT INT8 CPU inference on a fixed 1,024-beat fixture."""
import argparse
import ctypes
import json
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_native():
    if platform.system() == 'Linux' and platform.machine().startswith('armv7'):
        library = ROOT / 'lib' / 'models_armv7hf.so'
        name = 'prebuilt ARMv7 hard-float C++ CPU kernels'
    else:
        library = ROOT / 'lib' / ('models_host.dll' if platform.system() == 'Windows' else 'models_host.so')
        name = 'native C++ CPU kernels (host; NOT a PYNQ measurement)'
    if not library.exists():
        command = ['g++', '-O3', '-std=c++14', '-shared', '-fno-fast-math', '-ffp-contract=off']
        if platform.system() != 'Windows':
            command.append('-fPIC')
        subprocess.run(command + [str(ROOT / 'src' / 'native_models.cpp'), '-o', str(library)], check=True)
    native = ctypes.CDLL(str(library))
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    native.classify_float.argtypes = [floats, floats, ctypes.c_int, floats]
    native.classify_float.restype = None
    native.classify_qat.argtypes = [np.ctypeslib.ndpointer(dtype=np.int8, flags='C_CONTIGUOUS'),
                                    ctypes.c_int,
                                    np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')]
    native.classify_qat.restype = None
    return native, name


def measure_one_at_a_time(function, count, repetitions):
    for i in range(min(16, count)):
        function(i)
    times = []
    for _ in range(repetitions):
        started = perf_counter()
        for i in range(count):
            function(i)
        times.append(perf_counter() - started)
    return {'total_seconds_by_repetition': times,
            'median_ms_per_inference': float(np.median(times) * 1000 / count),
            'batch_size': 1, 'inferences_per_repetition': count,
            'timing_scope': 'CNN forward + Python call overhead; input transforms, file I/O and verification excluded'}


def main(args):
    if args.repeat < 1:
        raise SystemExit('--repeat must be at least 1')
    native, library_name = load_native()
    with np.load(ROOT / 'data' / 'test_fixture.npz') as source:
        fixture = {k: source[k] for k in source.files}
    count = 128 if args.mode == 'quick' else len(fixture['y'])
    indices = np.unique(np.linspace(0, len(fixture['y']) - 1, count, dtype=int))
    x = np.ascontiguousarray(fixture['x'][indices], dtype=np.float32)
    rr = np.ascontiguousarray(fixture['rr'][indices], dtype=np.float32)
    y = fixture['y'][indices]
    with np.load(ROOT / 'models' / 'qat_int8.npz') as p:
        rr_scale = float(p['rr_scale'])
    packed = np.ascontiguousarray(np.concatenate((np.rint(np.clip(x, -1, 1) * 127).astype(np.int8),
                                np.clip(np.rint(rr / rr_scale), -127, 127).astype(np.int8)), axis=1))
    float_logits = np.empty((len(x), 5), dtype=np.float32)
    qat_logits = np.empty((len(x), 5), dtype=np.int32)
    # Cross-check every selected fixture before any timing is reported.
    native.classify_float(x, rr, len(x), float_logits)
    native.classify_qat(packed, len(x), qat_logits)
    np.testing.assert_allclose(float_logits, fixture['float_logits'][indices], atol=3e-5, rtol=3e-5)
    np.testing.assert_array_equal(float_logits.argmax(1), fixture['float_predictions'][indices])
    np.testing.assert_array_equal(qat_logits, fixture['qat_logits'][indices])
    float_slices = [(x[i:i + 1], rr[i:i + 1], float_logits[i:i + 1]) for i in range(len(x))]
    qat_slices = [(packed[i:i + 1], qat_logits[i:i + 1]) for i in range(len(x))]

    def float_call(i):
        a, b, out = float_slices[i]
        native.classify_float(a, b, 1, out)

    def qat_call(i):
        a, out = qat_slices[i]
        native.classify_qat(a, 1, out)

    print('CPU architecture:', platform.machine(), '|', library_name, flush=True)
    print('Numerical checks: FP32 logits match PyTorch; INT8 logits match integer reference.', flush=True)
    result = {'architecture': platform.machine(), 'python': sys.version, 'library': library_name,
              'measured_on_armv7': platform.machine().startswith('armv7'),
              'mode': args.mode, 'fixture_beats': len(y), 'repeat': args.repeat,
              'fixture_description': 'Uniform indices across 51,662 reference-centered held-out test beats; not full test accuracy',
              'numerical_verification': 'PASS',
              'fp32_native': measure_one_at_a_time(float_call, len(x), args.repeat),
              'qat_int8_native': measure_one_at_a_time(qat_call, len(x), args.repeat),
              'fixture_accuracy': {'fp32': float(np.mean(float_logits.argmax(1) == y)),
                                   'qat_int8': float(np.mean(qat_logits.argmax(1) == y))},
              'framework_requirement': 'Native C++ is an alternative A9 baseline; instructor acceptance of replacing PyTorch/Keras is pending.'}
    if args.torch:
        try:
            import torch
            from model import BeatCNN
        except ImportError:
            raise SystemExit('PyTorch is not installed. Run without --torch for native C++; no package installation is attempted.')
        torch.set_num_threads(1)
        model = BeatCNN().eval()
        with np.load(ROOT / 'models' / 'float_weights.npz') as p:
            model.load_state_dict({k: torch.from_numpy(p[k].copy()) for k in p.files})
        tx, tr = torch.from_numpy(x)[:, None], torch.from_numpy(rr)
        with torch.no_grad():
            predicted = model(tx, tr).argmax(1).numpy()
            np.testing.assert_array_equal(predicted, fixture['float_predictions'][indices])
            def torch_call(i):
                return model(tx[i:i + 1], tr[i:i + 1])
            result['fp32_pytorch'] = measure_one_at_a_time(torch_call, len(x), args.repeat)
        result['pytorch_version'] = str(torch.__version__)
        if result['measured_on_armv7']:
            result['framework_requirement'] = 'PyTorch A9 baseline measured.'
    output = args.output or ROOT / 'reports' / ('a9_model_' + args.mode + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key]['median_ms_per_inference']
                      for key in ('fp32_native', 'qat_int8_native')}, indent=2), flush=True)
    print('Saved:', output, flush=True)
    print('A9 MODEL BASELINE: PASS' if result['measured_on_armv7'] else 'HOST VALIDATION: PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick', 'full'], default='quick')
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--torch', action='store_true', help='Also measure PyTorch if already installed; does not install it')
    parser.add_argument('--output', type=Path)
    main(parser.parse_args())
