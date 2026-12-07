"""Fine-tune W8A8 QAT; select checkpoints on validation patients, then test once."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import BeatCNN, QATBeatCNN, calibrate, integer_parameters

ROOT = Path(__file__).resolve().parent
CLASSES = 'NSVFQ'


@torch.inference_mode()
def predict(model, x, rr):
    return torch.cat([model(a[:, None], b).argmax(1)
                      for a, b in zip(torch.from_numpy(x).split(512),
                                      torch.from_numpy(rr).split(512))]).numpy()


def statistics(labels, predictions):
    matrix = np.bincount(labels * 5 + predictions, minlength=25).reshape(5, 5)
    f1 = 2 * matrix.diagonal() / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return {'count': len(labels), 'accuracy': float(matrix.trace() / matrix.sum()),
            'macro_f1_nsvf': float(f1[:4].mean()), 'macro_f1_all5': float(f1.mean()),
            'recall_by_class': dict(zip(CLASSES, (matrix.diagonal() / np.maximum(matrix.sum(1), 1)).tolist())),
            'confusion_rows_true_columns_predicted': matrix.tolist()}


def validation_score(model, validation):
    stats = [statistics(validation[p + 'y'], predict(model, validation[p + 'x'], validation[p + 'rr']))
             for p in ('', 'auto_')]
    score = np.mean([0.65 * row['macro_f1_nsvf'] + 0.35 * row['accuracy'] for row in stats])
    return float(score), stats


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    with np.load(args.work / 'train.npz') as source:
        train = {k: source[k] for k in ('x', 'rr', 'y')}
    with np.load(args.work / 'val.npz') as source:
        validation = {k: source[k] for k in ('x', 'rr', 'y', 'auto_x', 'auto_rr', 'auto_y')}
    float_model = BeatCNN()
    float_model.load_state_dict(torch.load(args.float_checkpoint, map_location='cpu', weights_only=True))
    # Reuse the existing validation-only class-bias calibration, without seeing test labels.
    previous = json.loads(args.previous_metrics.read_text())
    with torch.no_grad():
        float_model.dense.bias.add_(torch.tensor(previous['validation_class_logit_bias']))
    float_model.eval()
    activation_scales, weight_scales = calibrate(float_model, train['x'])
    torch.save(float_model.state_dict(), ROOT / 'models' / 'float.pt')
    np.savez(ROOT / 'models' / 'float_weights.npz',
             **{k: v.detach().numpy() for k, v in float_model.state_dict().items()})
    model = QATBeatCNN(activation_scales, weight_scales)
    model.load_state_dict(float_model.state_dict())
    before, before_stats = validation_score(model.eval(), validation)
    print('Initial QAT validation score:', before, flush=True)
    y = torch.from_numpy(train['y'])
    counts = torch.bincount(y, minlength=5).float()
    class_weight = (counts.max() / counts.clamp_min(1)).sqrt().clamp(max=4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)
    loader = DataLoader(TensorDataset(torch.from_numpy(train['x']), torch.from_numpy(train['rr']), y),
                        batch_size=192, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00002)
    offsets = torch.arange(187)[None]
    best = -float('inf')
    history = []
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, rr, labels in loader:
            jitter = torch.randint(-8, 9, (len(x), 1))
            x = x.gather(1, (offsets + jitter).clamp(0, 186))[:, None]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, rr), labels)
            loss.backward()
            optimizer.step()
            model.constrain_weights()
            total_loss += float(loss.detach()) * len(labels)
        schedule.step()
        model.eval()
        score, stats = validation_score(model, validation)
        row = {'epoch': epoch, 'train_loss': total_loss / len(y), 'validation_score': score,
               'val_ref_accuracy': stats[0]['accuracy'], 'val_auto_accuracy': stats[1]['accuracy'],
               'val_ref_macro_f1_nsvf': stats[0]['macro_f1_nsvf'],
               'val_auto_macro_f1_nsvf': stats[1]['macro_f1_nsvf'], 'selected': score > best}
        if score > best:
            best = score
            torch.save({'state_dict': model.state_dict(), 'activation_scales': activation_scales,
                        'weight_scales': weight_scales, 'selected_epoch': epoch}, ROOT / 'models' / 'qat.pt')
        history.append(row)
        print(json.dumps(row), flush=True)
    with (ROOT / 'reports' / 'qat_training_history.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    checkpoint = torch.load(ROOT / 'models' / 'qat.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    params = integer_parameters(model, activation_scales, weight_scales)
    np.savez(ROOT / 'models' / 'qat_int8.npz', **params)
    # Reference kernels are copied into this supplement for reproducible evaluation.
    from integer_cnn import class_logits, pack_inputs
    with np.load(args.ptq_parameters) as source:
        ptq = {k: source[k] for k in source.files}
    np.savez(ROOT / 'models' / 'ptq_int8.npz', **ptq)
    results = {'classes': list(CLASSES), 'framework': str(torch.__version__),
               'parameter_count': sum(p.numel() for p in float_model.parameters()),
               'quantization': 'Fixed-grid W8A8 QAT; symmetric INT8 input/weights/activations, INT32 bias/logits, Q24 requantization',
               'train_reference_windows': len(y), 'validation_reference_windows': len(validation['y']),
               'test_records': '100 103 105 111 113 117 121 123 200 201 202 210 212 213 214 219 221 222 228 231 232 233 234'.split(),
               'seed': 17, 'epochs': args.epochs, 'selected_epoch': checkpoint['selected_epoch'],
               'initial_validation_score': before, 'best_validation_score': best,
               'selection': 'Mean of 0.65 * macro-F1(N/S/V/F) + 0.35 * accuracy on validation reference and automatic windows only',
               'qat_finetuning_seconds_on_host': perf_counter() - started,
               'evaluation_device': 'x86_64 host; accuracy evaluation only, no PYNQ timing',
               'patient_split_note': '16 training records, 5 validation records, 23 test records; records 201 and 202 kept together in test',
               'float_validation_logit_bias': previous['validation_class_logit_bias']}
    with np.load(args.work / 'test.npz') as test:
        for prefix, name in [('', 'reference_windows'), ('auto_', 'matched_automatic_windows')]:
            x, rr, labels = (test[prefix + k] for k in ('x', 'rr', 'y'))
            floating = predict(float_model, x, rr)
            old_int = class_logits(pack_inputs(x, rr, ptq['rr_scale']), ptq).argmax(1)
            qat_logits = class_logits(pack_inputs(x, rr, params['rr_scale']), params)
            trained_int = qat_logits.argmax(1)
            simulated = predict(model, x, rr)
            results[name] = {'float_fp32': statistics(labels, floating),
                             'ptq_int8': statistics(labels, old_int),
                             'qat_int8': statistics(labels, trained_int),
                             'qat_fakequant_integer_prediction_agreement': float(np.mean(simulated == trained_int))}
            print(name, json.dumps({k: results[name][k]['accuracy'] for k in ['float_fp32','ptq_int8','qat_int8']}), flush=True)
            if not prefix:
                index = np.unique(np.linspace(0, len(labels) - 1, 1024, dtype=int))
                np.savez_compressed(ROOT / 'data' / 'test_fixture.npz', x=x[index], rr=rr[index], y=labels[index],
                                    test_index=index, record=test['record'][index], center=test['center'][index],
                                    float_predictions=floating[index],
                                    qat_logits=qat_logits[index],
                                    ptq_logits=class_logits(pack_inputs(x[index], rr[index], ptq['rr_scale']), ptq))
        ref_count = len(test['y'])
        results['end_to_end_fraction'] = {
            name: results['matched_automatic_windows'][name]['accuracy'] * len(test['auto_y']) / ref_count
            for name in ['float_fp32','ptq_int8','qat_int8']}
    results['qat_minus_float_accuracy_percentage_points_reference'] = 100 * (results['reference_windows']['qat_int8']['accuracy'] - results['reference_windows']['float_fp32']['accuracy'])
    (ROOT / 'reports' / 'model_comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    print('Saved:', ROOT / 'reports' / 'model_comparison.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--float-checkpoint', type=Path, required=True)
    parser.add_argument('--previous-metrics', type=Path, required=True)
    parser.add_argument('--ptq-parameters', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    main(parser.parse_args())
