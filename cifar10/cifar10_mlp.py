"""
MLP on CIFAR-10 with PyTorch.

Pipeline per epoch : train -> val -> test
  - train : 45 000 images (CIFAR-10 train set minus validation)
  - val   :  5 000 images (held out from the train set, used to pick the best model)
  - test  : 10 000 images (official CIFAR-10 test set)

Data comes from the Hugging Face mirror of CIFAR-10 (uoft-cs/cifar10, ~145 MB of
parquet files), which downloads much faster than the original Toronto server.
Images are decoded once and cached to data/cifar10_hf/cifar10_uint8.pt, then the
whole dataset is kept on the GPU (it is only ~180 MB as uint8).

Loss and accuracy of train, val and test are logged to TensorBoard.

Run:
    python cifar10_mlp.py --epochs 30
    tensorboard --logdir runs
"""

import argparse
import io
import os
import time
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

HF_BASE = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text"
HF_FILES = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self, input_dim=3 * 32 * 32, hidden_dims=(1024, 512, 256),
                 num_classes=10, dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(nn.Flatten(), *layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """[Conv(k=2) -> ReLU -> MaxPool(2)] x 2, then the MLP above as classifier.

    Spatial size: 32 -> conv 31 -> pool 15 -> conv 14 -> pool 7
    """

    def __init__(self, channels=(32, 64), kernel_size=2, num_classes=10, dropout=0.3):
        super().__init__()
        layers, in_ch, size = [], 3, 32
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
            size = (size - kernel_size + 1) // 2
        self.features = nn.Sequential(*layers)
        self.classifier = MLP(input_dim=in_ch * size * size, num_classes=num_classes,
                              dropout=dropout)

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _read_split(parquet_path):
    """Decode a Hugging Face CIFAR-10 parquet file into uint8 tensors."""
    table = pq.read_table(parquet_path).to_pydict()
    images = np.stack([np.array(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))
                       for img in table["img"]])                    # (N, 32, 32, 3)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()  # (N, 3, 32, 32)
    y = torch.tensor(table["label"], dtype=torch.long)
    return x, y


def load_cifar10(data_dir):
    """Return (x_train, y_train, x_test, y_test) as uint8 / int64 CPU tensors."""
    root = os.path.join(data_dir, "cifar10_hf")
    cache = os.path.join(root, "cifar10_uint8.pt")
    if os.path.exists(cache):
        return torch.load(cache)

    os.makedirs(root, exist_ok=True)
    paths = {}
    for split, fname in HF_FILES.items():
        paths[split] = os.path.join(root, f"{split}.parquet")
        if not os.path.exists(paths[split]):
            print(f"Downloading {split} split from Hugging Face...")
            urllib.request.urlretrieve(f"{HF_BASE}/{fname}", paths[split])

    print("Decoding images (one time only)...")
    data = (*_read_split(paths["train"]), *_read_split(paths["test"]))
    torch.save(data, cache)
    return data


def split_train_val(x, y, val_size, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


class GPULoader:
    """Minimal DataLoader replacement: the whole split lives on the device."""

    def __init__(self, x, y, batch_size, device, shuffle=False, augment=False):
        mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
        self.x = ((x.to(device).float() / 255.0) - mean) / std
        self.y = y.to(device)
        self.batch_size, self.shuffle, self.augment = batch_size, shuffle, augment

    def __len__(self):
        return (len(self.x) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.x)
        idx = torch.randperm(n, device=self.x.device) if self.shuffle else \
            torch.arange(n, device=self.x.device)
        for i in range(0, n, self.batch_size):
            b = idx[i:i + self.batch_size]
            xb = self.x[b]
            if self.augment:  # random horizontal flip on half the batch
                flip = torch.rand(len(b), device=xb.device) < 0.5
                xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(3), xb)
            yield xb, self.y[b]


def get_dataloaders(data_dir, batch_size, val_size, seed, device):
    x_train, y_train, x_test, y_test = load_cifar10(data_dir)
    x_tr, y_tr, x_val, y_val = split_train_val(x_train, y_train, val_size, seed)
    train_loader = GPULoader(x_tr, y_tr, batch_size, device, shuffle=True, augment=True)
    val_loader = GPULoader(x_val, y_val, batch_size, device)
    test_loader = GPULoader(x_test, y_test, batch_size, device)
    print(f"train {len(x_tr)} | val {len(x_val)} | test {len(x_test)}")
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="MLP on CIFAR-10")
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--log-dir", default=None, help="default: runs/<model>_<timestamp>")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.val_size, args.seed, device)

    model = (CNN if args.model == "cnn" else MLP)(dropout=args.dropout).to(device)
    print(model)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    log_dir = args.log_dir or f"runs/{args.model}_{time.strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    split_writers = {s: SummaryWriter(f"{log_dir}/{s}") for s in ("train", "val", "test")}
    model.eval()
    writer.add_graph(model, next(iter(val_loader))[0][:2])
    print(f"TensorBoard logs: {log_dir}")

    best_val_acc, best_path = 0.0, f"best_{args.model}_cifar10.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]  # LR used during this epoch

        # 1) train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        # 2) val
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        # 3) test
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        scheduler.step()

        # TensorBoard: one writer per split -> train/val/test overlaid on the same chart
        for split, (loss, acc) in {"train": (train_loss, train_acc),
                                   "val": (val_loss, val_acc),
                                   "test": (test_loss, test_acc)}.items():
            split_writers[split].add_scalar("Loss", loss, epoch)
            split_writers[split].add_scalar("Accuracy", acc, epoch)
            split_writers[split].flush()
        writer.add_scalar("LR", lr, epoch)

        # Model selection on validation only
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f} | "
              f"{time.time() - t0:.1f}s", flush=True)

    # Final test with the best model (chosen on val)
    model.load_state_dict(torch.load(best_path, map_location=device))
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion)
    print(f"\nBest val acc: {best_val_acc:.4f}")
    print(f"Final test (best-val model): loss {final_test_loss:.4f} acc {final_test_acc:.4f}")

    writer.close()
    for w in split_writers.values():
        w.close()


if __name__ == "__main__":
    main()
