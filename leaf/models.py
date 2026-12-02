"""
Models for the leaf classifier.

1. LeafCNN : a CNN trained from scratch (Conv -> BatchNorm -> ReLU -> MaxPool) x 4.
2. ResNet18 pretrained on ImageNet, with 3 freezing strategies:
     full_freeze : nothing is trained. Pretrained backbone + new random head,
                   evaluated as is -> baseline (expected ~ chance = 1/44 = 2.3%).
     head_only   : backbone frozen, only the new final layer (fc) is trained.
     layer4      : layer1..layer3 frozen, layer4 + fc are trained (fine-tuning).
"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

EXPERIMENTS = ("cnn", "full_freeze", "head_only", "layer4")


class LeafCNN(nn.Module):
    """128x128 -> 64 -> 32 -> 16 -> 8 -> global average pool -> 44 classes."""

    def __init__(self, num_classes, channels=(32, 64, 128, 256), dropout=0.4):
        super().__init__()
        layers, in_ch = [], 3
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes, mode):
    """ImageNet-pretrained ResNet18 with a new 43-class head and a freezing strategy."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head, random init

    for p in model.parameters():
        p.requires_grad = False
    if mode in ("head_only", "layer4"):
        for p in model.fc.parameters():
            p.requires_grad = True
    if mode == "layer4":
        for p in model.layer4.parameters():
            p.requires_grad = True
    return model


def set_train_mode(model, experiment):
    """model.train(), but frozen parts stay in eval mode so their BatchNorm
    statistics keep the ImageNet values (a frozen layer must not change at all)."""
    model.train()
    if experiment == "cnn":
        return
    model.eval()
    if experiment == "layer4":
        model.layer4.train()
    model.fc.train()


def build_model(experiment, num_classes):
    if experiment == "cnn":
        return LeafCNN(num_classes)
    return build_resnet18(num_classes, experiment)
