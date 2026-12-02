"""
Train / val / test on the leaf dataset (balanced subset), results in TensorBoard.

Experiments (see models.py):
    cnn          CNN trained from scratch (ReLU)
    full_freeze  ImageNet ResNet18, everything frozen (no training, baseline)
    head_only    ImageNet ResNet18, only the new final layer trained
    layer4       ImageNet ResNet18, layer4 + final layer trained
    all          the 4 above, one after the other

Logged per experiment (runs/<experiment>_<timestamp>):
    SCALARS : Loss and Accuracy of train / val / test, every epoch
    IMAGES  : confusion matrices of the test set (every --cm-every epochs, and
              "final" = best-val model) + the val confusion matrix of the best model
    TEXT    : summary of the run

Run:
    python train.py --experiment all
    tensorboard --logdir runs
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from data import get_dataloaders
from models import EXPERIMENTS, build_model, set_train_mode

DEFAULT_EPOCHS = {"cnn": 30, "full_freeze": 15, "head_only": 15, "layer4": 15}


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, criterion, optimizer, experiment):
    set_train_mode(model, experiment)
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
def evaluate(model, loader, criterion, num_classes):
    """Returns loss, accuracy and the confusion matrix (rows = true, cols = predicted)."""
    model.eval()
    total_loss, n = 0.0, 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long, device=loader.device)
    for x, y in loader:
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        pred = logits.argmax(1)
        cm += torch.bincount(y * num_classes + pred, minlength=num_classes ** 2).view(num_classes, -1)
        n += x.size(0)
    cm = cm.cpu().numpy()
    return total_loss / n, np.trace(cm) / cm.sum(), cm


# --------------------------------------------------------------------------- #
# Confusion matrix figure
# --------------------------------------------------------------------------- #
def short_name(name, max_len=38):
    """'Corn_(maize)_Cercospora_leaf_spot Gray_leaf_spot' -> 'Corn Cercospora leaf spot Gray leaf spot'"""
    for long, short in (("_(including_sour)", ""), ("_(maize)", ""), (",_bell", ""), ("___", "_"),
                        ("Tomato_Tomato_", "Tomato_"), ("__", "_")):
        name = name.replace(long, short)
    name = name.replace("_", " ")
    return name if len(name) <= max_len else name[:max_len - 3] + "..."


def confusion_matrix_figure(cm, class_names, title):
    """Colour = % of the true class (row-normalized), number = image count."""
    with np.errstate(invalid="ignore"):
        cm_norm = cm / cm.sum(1, keepdims=True)
    k = len(class_names)
    fig, ax = plt.subplots(figsize=(15, 13.5), dpi=90)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="share of the true class")
    labels = [short_name(c) for c in class_names]
    ax.set_xticks(range(k), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(k), labels, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{title}   (accuracy {np.trace(cm) / cm.sum():.1%}, {cm.sum()} images)")
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(which="minor", color="#e5e5e5", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# One experiment
# --------------------------------------------------------------------------- #
def run_experiment(experiment, loaders, classes, args, device):
    torch.manual_seed(args.seed)
    k = len(classes)
    epochs = args.epochs or DEFAULT_EPOCHS[experiment]
    model = build_model(experiment, k).to(device)
    criterion = nn.CrossEntropyLoss()

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== {experiment} | {epochs} epochs | trainable params {n_train:,} / {n_total:,} ===")

    if experiment == "cnn":
        param_groups = [{"params": model.parameters(), "lr": args.lr}]
    elif experiment == "head_only":
        param_groups = [{"params": model.fc.parameters(), "lr": args.lr}]
    elif experiment == "layer4":
        param_groups = [{"params": model.fc.parameters(), "lr": args.lr},
                        {"params": model.layer4.parameters(), "lr": args.lr * args.backbone_lr_factor}]
    else:  # full_freeze: nothing to optimize
        param_groups = None
    optimizer = scheduler = None
    if param_groups:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    log_dir = os.path.join(args.log_root, f"{experiment}_{time.strftime('%Y%m%d-%H%M%S')}")
    writer = SummaryWriter(log_dir)
    split_writers = {s: SummaryWriter(os.path.join(log_dir, s)) for s in ("train", "val", "test")}
    os.makedirs("checkpoints", exist_ok=True)
    best_path = os.path.join("checkpoints", f"best_{experiment}.pt")
    best_val_acc, best_epoch = -1.0, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # 1) train
        if optimizer:
            train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion,
                                                    optimizer, experiment)
        else:  # full_freeze: no training, just measure the model on the train set
            # (the model never changes, so every epoch logs the same value: a flat
            #  baseline line in TensorBoard, easy to compare with the other runs)
            train_loss, train_acc, _ = evaluate(model, loaders["train_eval"], criterion, k)
        # 2) val
        val_loss, val_acc, _ = evaluate(model, loaders["val"], criterion, k)
        # 3) test
        test_loss, test_acc, test_cm = evaluate(model, loaders["test"], criterion, k)
        if scheduler:
            scheduler.step()

        for split, (loss, acc) in {"train": (train_loss, train_acc), "val": (val_loss, val_acc),
                                   "test": (test_loss, test_acc)}.items():
            split_writers[split].add_scalar("Loss", loss, epoch)
            split_writers[split].add_scalar("Accuracy", acc, epoch)
            split_writers[split].flush()

        if epoch % args.cm_every == 0 or epoch == 1:
            fig = confusion_matrix_figure(test_cm, classes, f"{experiment} - test - epoch {epoch}")
            writer.add_figure("Confusion matrix/test (by epoch)", fig, epoch)

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), best_path)

        print(f"Epoch {epoch:3d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f} | {time.time() - t0:.1f}s", flush=True)

    # Final: best model on val -> test
    model.load_state_dict(torch.load(best_path, map_location=device))
    val_loss, val_acc, val_cm = evaluate(model, loaders["val"], criterion, k)
    test_loss, test_acc, test_cm = evaluate(model, loaders["test"], criterion, k)
    writer.add_figure("Confusion matrix/test (final, best-val model)",
                      confusion_matrix_figure(test_cm, classes, f"{experiment} - test - final"), best_epoch)
    writer.add_figure("Confusion matrix/val (final, best-val model)",
                      confusion_matrix_figure(val_cm, classes, f"{experiment} - val - final"), best_epoch)

    per_class = np.diag(test_cm) / test_cm.sum(1)
    worst = np.argsort(per_class)[:5]
    summary = (f"**{experiment}** - trainable params {n_train:,} / {n_total:,}  \n"
               f"best epoch (val): {best_epoch}  \n"
               f"val: loss {val_loss:.4f}, accuracy {val_acc:.2%}  \n"
               f"test: loss {test_loss:.4f}, accuracy {test_acc:.2%}  \n"
               f"hardest classes on test: "
               + ", ".join(f"{classes[i]} ({per_class[i]:.0%})" for i in worst))
    writer.add_text("Summary", summary)
    print(f"Best epoch {best_epoch} | val acc {val_acc:.4f} | test loss {test_loss:.4f} acc {test_acc:.4f}")

    writer.close()
    for w in split_writers.values():
        w.close()
    return {"experiment": experiment, "trainable": n_train, "best_epoch": best_epoch,
            "val_acc": val_acc, "test_acc": test_acc, "test_loss": test_loss}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Leaf classifier: CNN vs ImageNet ResNet18")
    parser.add_argument("--experiment", choices=EXPERIMENTS + ("all",), default="all")
    parser.add_argument("--epochs", type=int, default=None,
                        help="default: 60 for cnn, 20 for the ResNet18 experiments")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="LR of the CNN / of the new head")
    parser.add_argument("--backbone-lr-factor", type=float, default=0.1,
                        help="layer4 LR = lr x this factor (layer4 experiment)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cm-every", type=int, default=5, help="log a test confusion matrix every N epochs")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--train-files", type=int, default=3, help="how many of the 12 train files to use")
    parser.add_argument("--test-files", type=int, default=1, help="how many of the 2 test files to use")
    parser.add_argument("--max-per-class", type=int, default=300,
                        help="max images per class taken from the train files (train + val)")
    parser.add_argument("--log-root", default="runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    loaders, classes = get_dataloaders(args.batch_size, device, args.data_dir, args.seed,
                                       args.train_files, args.test_files, args.max_per_class)

    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    results = [run_experiment(e, loaders, classes, args, device) for e in experiments]

    print("\n" + f"{'experiment':12s} {'trainable':>11s} {'best ep':>8s} {'val acc':>8s} {'test acc':>9s}")
    for r in results:
        print(f"{r['experiment']:12s} {r['trainable']:>11,} {r['best_epoch']:>8d} "
              f"{r['val_acc']:>8.2%} {r['test_acc']:>9.2%}")


if __name__ == "__main__":
    main()
