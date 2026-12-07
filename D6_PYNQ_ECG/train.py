"""Train a small 187-sample ECG CNN and select weights using validation patients."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASSES = "NSVFQ"
WINDOW = 187


class BeatCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 12, 9, stride=2, padding=4)
        self.conv2 = nn.Conv1d(12, 16, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.dense = nn.Linear(16 * 23 + 2, 5)

    def features(self, x):
        first = self.pool(torch.relu(self.conv1(x)))
        second = self.pool(torch.relu(self.conv2(first)))
        return first, second

    def forward(self, x, rr):
        _, second = self.features(x)
        return self.dense(torch.cat((second.flatten(1), rr), dim=1))


def batch_tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[:, None, :]


@torch.inference_mode()
def predict(model, x, rr):
    batches = zip(batch_tensor(x).split(512), torch.from_numpy(rr).split(512))
    return torch.cat([model(values, rhythm).argmax(1) for values, rhythm in batches]).numpy()


def f1_nsvf(y, predicted):
    return f1_score(y, predicted, labels=list(range(4)), average="macro", zero_division=0)


def train(work, output, epochs, threads):
    torch.manual_seed(7)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(work / "train.npz") as train_data, np.load(work / "val.npz") as val_data:
        x = batch_tensor(train_data["x"])
        y = torch.from_numpy(train_data["y"])
        rr = torch.from_numpy(train_data["rr"])
        auto_x = val_data["auto_x"]
        auto_y = val_data["auto_y"]
        auto_rr = val_data["auto_rr"]
        val_x = val_data["x"]
        val_y = val_data["y"]
        val_rr = val_data["rr"]
    counts = torch.bincount(y, minlength=5).float()
    weights = (counts.max() / counts.clamp_min(1)).sqrt().clamp(max=4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    batches = DataLoader(TensorDataset(x, rr, y), batch_size=192, shuffle=True)
    model = BeatCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    best = -1.0
    history = []
    offsets = torch.arange(WINDOW)[None, :]
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for samples, rhythm, labels in batches:
            jitter = torch.randint(-8, 9, (len(samples), 1))
            sample_indices = (offsets + jitter).clamp(0, WINDOW - 1)
            augmented = samples.gather(2, sample_indices[:, None, :])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(augmented, rhythm), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(samples)
        schedule.step()
        model.eval()
        ref_f1 = f1_nsvf(val_y, predict(model, val_x, val_rr))
        auto_f1 = f1_nsvf(auto_y, predict(model, auto_x, auto_rr))
        score = (ref_f1 + auto_f1) / 2
        row = {"epoch": epoch, "loss": train_loss / len(y), "val_ref_f1": ref_f1,
               "val_auto_f1": auto_f1, "selected": score > best}
        history.append(row)
        if score > best:
            best = score
            torch.save(model.state_dict(), output / "cnn_float.pt")
        print(f"epoch {epoch:02d} | loss {row['loss']:.4f} | "
              f"val macro-F1 N/S/V/F {ref_f1:.4f} (reference) {auto_f1:.4f} (automatic)"
              + (" *" if row["selected"] else ""), flush=True)
    with (output / "training_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train(args.work, args.output, args.epochs, args.threads)
