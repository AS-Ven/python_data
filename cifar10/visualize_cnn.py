"""
Visualize what the CNN's convolution layers see, in TensorBoard (IMAGES tab).

For one test image of each class, logs the feature maps after each stage:
    0_input           the original image
    1_conv1_relu      Conv(k=2) + ReLU  -> 32 maps of 31x31
    2_pool1           MaxPool(2)        -> 32 maps of 15x15
    3_conv2_relu      Conv(k=2) + ReLU  -> 64 maps of 14x14
    4_pool2           MaxPool(2)        -> 64 maps of 7x7
It also logs the learned filters of both conv layers.

Run (after training with --model cnn):
    python visualize_cnn.py
    tensorboard --logdir runs
"""

import argparse
import glob
import os

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from cifar10_mlp import CIFAR10_MEAN, CIFAR10_STD, CLASSES, CNN, load_cifar10

# index in model.features -> name of the stage (ReLU output = conv + activation)
STAGES = {1: "1_conv1_relu", 2: "2_pool1", 4: "3_conv2_relu", 5: "4_pool2"}
DISPLAY_SIZE = 64  # upscale every map to this many pixels so small maps stay visible


def upscale(t, size=DISPLAY_SIZE):
    """(N, C, H, W) -> (N, C, size, size), nearest neighbour to keep pixels sharp."""
    return F.interpolate(t, size=(size, size), mode="nearest")


def feature_grid(fmap, nrow=8):
    """(C, H, W) feature maps -> one grayscale grid image, each map scaled on its own."""
    maps = upscale(fmap.unsqueeze(1))  # (C, 1, S, S)
    return make_grid(maps, nrow=nrow, normalize=True, scale_each=True, padding=2, pad_value=1)


def main():
    parser = argparse.ArgumentParser(description="Log CNN feature maps to TensorBoard")
    parser.add_argument("--weights", default="best_cnn_cifar10.pt")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--log-dir", default=None, help="default: latest runs/cnn_* folder")
    args = parser.parse_args()

    log_dir = args.log_dir or sorted(glob.glob("runs/cnn_*"))[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CNN().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    # one test image per class
    _, _, x_test, y_test = load_cifar10(args.data_dir)
    idx = [int((y_test == c).nonzero()[0]) for c in range(len(CLASSES))]
    raw = x_test[idx].float() / 255.0                                # (10, 3, 32, 32) in [0, 1]
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    x = ((raw - mean) / std).to(device)

    # capture each stage's output with forward hooks
    outputs = {}
    hooks = [model.features[i].register_forward_hook(
        lambda _m, _in, out, name=name: outputs.__setitem__(name, out.detach().cpu()))
        for i, name in STAGES.items()]
    with torch.no_grad():
        preds = model(x).argmax(1).cpu()
    for h in hooks:
        h.remove()

    writer = SummaryWriter(log_dir)

    # overview: every input image side by side
    writer.add_image("0_input/all_classes", make_grid(upscale(raw), nrow=5, padding=2, pad_value=1))

    for k, c in enumerate(range(len(CLASSES))):
        name = f"{k:02d}_{CLASSES[c]}"
        writer.add_image(f"0_input/{name}", upscale(raw[k:k + 1])[0])
        for stage, fmaps in outputs.items():
            writer.add_image(f"{stage}/{name}", feature_grid(fmaps[k]))
        print(f"{name:14s} predicted: {CLASSES[preds[k]]}")

    # the learned filters themselves (2x2 kernels, upscaled)
    w1 = model.features[0].weight.detach().cpu()                     # (32, 3, 2, 2) -> RGB
    writer.add_image("5_filters/conv1_rgb",
                     make_grid(upscale(w1, 32), nrow=8, normalize=True, scale_each=True,
                               padding=2, pad_value=1))
    w2 = model.features[3].weight.detach().cpu()                     # (64, 32, 2, 2)
    writer.add_image("5_filters/conv2_mean_over_inputs",
                     make_grid(upscale(w2.mean(1, keepdim=True), 32), nrow=8, normalize=True,
                               scale_each=True, padding=2, pad_value=1))

    writer.close()
    print(f"\nImages written to {log_dir} -> open the IMAGES tab in TensorBoard")


if __name__ == "__main__":
    main()
