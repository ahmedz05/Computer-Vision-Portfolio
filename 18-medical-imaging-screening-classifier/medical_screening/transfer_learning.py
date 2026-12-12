from __future__ import annotations

import torch
from torch import nn
from torchvision import models


SUPPORTED_BACKBONES = {
    "resnet18": models.resnet18,
    "resnet50": models.resnet50,
}


def build_resnet(
    num_classes: int,
    backbone: str = "resnet18",
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. "
            f"Choose from {sorted(SUPPORTED_BACKBONES)}."
        )

    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")

    weights = "DEFAULT" if pretrained else None
    model = SUPPORTED_BACKBONES[backbone](weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    input_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(input_features, num_classes),
    )

    # The replacement classifier must always be trainable.
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    return model


def unfreeze_last_resnet_block(model: nn.Module) -> None:
    """Unfreeze layer4 and the classifier for ResNet fine-tuning."""
    if not hasattr(model, "layer4") or not hasattr(model, "fc"):
        raise ValueError("Expected a ResNet model.")

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )