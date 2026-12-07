"""Export model headers, build CPU kernels and verify against trained references."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from model import BeatCNN

ROOT = Path(__file__).resolve().parent


def array(name, dtype, values):
    values = np.asarray(values).reshape(-1)
    def render(value):
        if dtype == 'float':
            text = format(float(value), '.9g')
            if '.' not in text and 'e' not in text:
                text += '.0'
            return text + 'f'
        return str(int(value))
    rows = [', '.join(render(v) for v in values[i:i + 12]) for i in range(0, len(values), 12)]
    return 'static constexpr ' + dtype + ' ' + name + '[' + str(len(values)) + '] = {\n    ' + ',\n    '.join(rows) + '\n};\n'


def main(args):
    torch.set_num_threads(2)
    with np.load(ROOT / 'models' / 'float_weights.npz') as source:
        weights = {key: source[key] for key in source.files}
    with np.load(ROOT / 'models' / 'qat_int8.npz') as source:
        params = {key: source[key] for key in source.files}
    float_header = '#pragma once\n'
    for i, layer in enumerate(['conv1', 'conv2', 'dense'], 1):
        float_header += array('kFW' + str(i), 'float', weights[layer + '.weight'])
        float_header += array('kFB' + str(i), 'float', weights[layer + '.bias'])
    (ROOT / 'src' / 'float_weights.hpp').write_text(float_header)
    int_header = '#pragma once\n#include <cstdint>\n'
    for i in range(1, 4):
        int_header += array('kW' + str(i), 'int8_t', params['w' + str(i)])
        int_header += array('kB' + str(i), 'int32_t', params['b' + str(i)])
        if i < 3:
            int_header += 'static constexpr int32_t kM' + str(i) + ' = ' + str(int(params['m' + str(i)])) + ';\n'
    (ROOT / 'src' / 'cnn_weights.hpp').write_text(int_header)
    # Bias and worst-case dot products must fit signed INT32 for the deployed core.
    for i, terms in [(1, 9), (2, 60), (3, 370)]:
        bound = int(np.abs(params['b' + str(i)].astype(np.int64)).max()) + terms * 127 * 127
        assert bound < 2 ** 31, (i, bound)
    model = BeatCNN().eval()
    model.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items()})
    with np.load(ROOT / 'data' / 'test_fixture.npz') as source:
        fixture = {key: source[key] for key in source.files}
    with torch.inference_mode():
        fixture['float_logits'] = model(torch.from_numpy(fixture['x'])[:, None],
                                        torch.from_numpy(fixture['rr'])).numpy()
    np.savez_compressed(ROOT / 'data' / 'test_fixture.npz', **fixture)
    flags = ['-O3', '-std=c++14', '-shared', '-fPIC', '-fno-fast-math', '-ffp-contract=off']
    source_path = str(ROOT / 'src' / 'native_models.cpp')
    host_path = ROOT / 'lib' / 'models_host.so'
    subprocess.run(['g++'] + flags + [source_path, '-o', str(host_path)], check=True)
    arm_path = ROOT / 'lib' / 'models_armv7hf.so'
    subprocess.run([str(args.zig), 'c++', '-target', 'arm-linux-gnueabihf.2.17',
                    '-mcpu=cortex_a9', '-fno-exceptions', '-fno-rtti']
                   + flags + [source_path, '-o', str(arm_path)], check=True)
    # Full fixture validation is also repeated by the board timing script.
    from a9_model_baseline import main as benchmark
    benchmark(argparse.Namespace(mode='full', repeat=3, torch=True,
                                 output=ROOT / 'reports' / 'host_model_validation.json'))
    file_info = subprocess.check_output(['file', str(arm_path)], text=True).strip()
    attributes = subprocess.check_output(['readelf', '-A', str(arm_path)], text=True)
    assert 'ARM' in file_info and 'ELF 32-bit' in file_info
    assert 'Tag_ABI_VFP_args: VFP registers' in attributes
    receipt = {'arm_binary': file_info, 'arm_attributes': attributes,
               'arm_execution_status': 'Not executed here; user must run a9_model_baseline.py on PYNQ-Z2',
               'compiler_flags': flags, 'arm_target': 'arm-linux-gnueabihf.2.17 / cortex_a9',
               'fixture_count': len(fixture['y']), 'float_logit_tolerance': {'atol': 3e-5, 'rtol': 3e-5},
               'qat_int32_logits': 'exact match to NumPy integer reference on all fixture examples',
               'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [host_path, arm_path, ROOT / 'models' / 'float.pt', ROOT / 'models' / 'qat.pt']}}
    (ROOT / 'reports' / 'native_export_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Native export and host verification: PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zig', type=Path, required=True)
    main(parser.parse_args())
