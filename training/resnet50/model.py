"""Definisi model CNN ResNet50 dengan Transfer Learning (ImageNet)."""

import torch.nn as nn
from torchvision import models


def build_resnet50(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Membuat ResNet50 dengan classification head kustom (Dropout + Linear)."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Membekukan atau membuka kembali seluruh layer backbone selain head fc."""
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        else:
            param.requires_grad = trainable
