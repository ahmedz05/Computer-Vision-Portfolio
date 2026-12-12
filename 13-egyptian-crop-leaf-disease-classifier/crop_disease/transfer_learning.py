
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torchvision import models


SUPPORTED_ARCHITECTURES = ("resnet18", "resnet50")
SUPPORTED_UNFREEZE_LAYERS = ("layer1", "layer2", "layer3", "layer4")


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_architecture(architecture: str) -> str:
    if not isinstance(architecture, str):
        raise TypeError("architecture must be a string.")

    architecture = architecture.lower().strip()

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {SUPPORTED_ARCHITECTURES}."
        )

    return architecture


def _validate_unfreeze_layers(
    unfreeze_layers: Sequence[str],
) -> tuple[str, ...]:
    if isinstance(unfreeze_layers, (str, bytes)) or not isinstance(
        unfreeze_layers, Sequence
    ):
        raise ValueError("unfreeze_layers must be a sequence of layer names.")

    validated: list[str] = []

    for layer in unfreeze_layers:
        if not isinstance(layer, str):
            raise ValueError("Every unfreeze layer must be a string.")

        layer = layer.strip()

        if layer not in SUPPORTED_UNFREEZE_LAYERS:
            raise ValueError(
                f"Unsupported layer '{layer}'. Choose from "
                f"{SUPPORTED_UNFREEZE_LAYERS}."
            )

        if layer in validated:
            raise ValueError(f"Duplicate layer: {layer}.")

        validated.append(layer)

    return tuple(validated)


def configure_trainable_layers(
    model: nn.Module,
    trainable_layers: Sequence[str],
) -> nn.Module:
    """
    Freeze the complete ResNet and selectively unfreeze named layers.

    The classification head (fc) is always kept trainable.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    if not hasattr(model, "fc") or not isinstance(model.fc, nn.Module):
        raise ValueError("model must have a ResNet-style 'fc' classifier.")

    layers = _validate_unfreeze_layers(trainable_layers)

    for parameter in model.parameters():
        parameter.requires_grad = False

    for layer_name in layers:
        layer = getattr(model, layer_name, None)

        if not isinstance(layer, nn.Module):
            raise ValueError(f"Model does not contain '{layer_name}'.")

        for parameter in layer.parameters():
            parameter.requires_grad = True

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    return model


def _get_weights(architecture: str) -> Any:
    if architecture == "resnet18":
        return models.ResNet18_Weights.DEFAULT

    return models.ResNet50_Weights.DEFAULT


def build_resnet_model(
    num_classes: int,
    architecture: str = "resnet18",
    pretrained: bool = True,
    freeze_backbone: bool = False,
    unfreeze_layers: Sequence[str] = (),
) -> nn.Module:
    """
    Build a ResNet classifier for a custom number of classes.

    Args:
        num_classes: Number of output classes. Must be at least 2.
        architecture: "resnet18" or "resnet50".
        pretrained: Load ImageNet weights when True.
        freeze_backbone: Freeze the feature extractor when True.
        unfreeze_layers: ResNet layers to unfreeze when the backbone
            is frozen. The fc classification head remains trainable.

    Returns:
        A torchvision ResNet model with a replaced classification head.

    Note:
        pretrained=True may download weights the first time it is used.
    """
    _validate_positive_integer(num_classes, "num_classes")

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    architecture = _validate_architecture(architecture)

    if not isinstance(pretrained, bool):
        raise TypeError("pretrained must be a boolean.")

    if not isinstance(freeze_backbone, bool):
        raise TypeError("freeze_backbone must be a boolean.")

    layers_to_unfreeze = _validate_unfreeze_layers(unfreeze_layers)

    if layers_to_unfreeze and not freeze_backbone:
        raise ValueError(
            "unfreeze_layers can only be used when freeze_backbone=True."
        )

    weights = _get_weights(architecture) if pretrained else None

    if architecture == "resnet18":
        model = models.resnet18(weights=weights)
    else:
        model = models.resnet50(weights=weights)

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes)

    if freeze_backbone:
        configure_trainable_layers(model, layers_to_unfreeze)

    # Keep configuration available for summaries and training reports.
    model.leaf_model_config = {
        "architecture": architecture,
        "num_classes": num_classes,
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "unfreeze_layers": list(layers_to_unfreeze),
    }

    return model


def count_parameters(
    model: nn.Module,
    trainable_only: bool = False,
) -> int:
    """Count all or only trainable model parameters."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def get_transfer_model_summary(model: nn.Module) -> dict[str, Any]:
    """Return architecture, classifier, and parameter metadata."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    config = getattr(model, "leaf_model_config", None)

    if not isinstance(config, dict):
        raise ValueError(
            "Model configuration metadata is missing. "
            "Build the model with build_resnet_model()."
        )

    if not hasattr(model, "fc") or not isinstance(model.fc, nn.Linear):
        raise ValueError("Model does not have a valid ResNet classifier.")

    summary = dict(config)
    summary.update(
        {
            "classifier_input_features": model.fc.in_features,
            "classifier_output_features": model.fc.out_features,
            "total_parameters": count_parameters(model),
            "trainable_parameters": count_parameters(
                model,
                trainable_only=True,
            ),
            "frozen_parameters": (
                count_parameters(model)
                - count_parameters(model, trainable_only=True)
            ),
        }
    )

    return summary
