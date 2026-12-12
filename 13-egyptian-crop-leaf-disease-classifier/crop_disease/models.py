
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


DEFAULT_CHANNELS = (32, 64, 128)


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_channels(channels: Sequence[int]) -> tuple[int, ...]:
    if isinstance(channels, (str, bytes)) or not isinstance(
        channels, Sequence
    ):
        raise ValueError("channels must be a sequence of positive integers.")

    if len(channels) == 0:
        raise ValueError("channels cannot be empty.")

    validated = []

    for index, channel_count in enumerate(channels):
        _validate_positive_integer(
            channel_count,
            f"channels[{index}]",
        )
        validated.append(channel_count)

    return tuple(validated)


class ConvBlock(nn.Module):
    """Two convolution layers with normalization and activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        _validate_positive_integer(in_channels, "in_channels")
        _validate_positive_integer(out_channels, "out_channels")

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class LeafCNN(nn.Module):
    """
    Configurable convolutional neural network for leaf classification.

    The network returns raw class logits. Apply softmax only when
    probabilities are needed for inference.
    """

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 3,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()

        _validate_positive_integer(num_classes, "num_classes")
        _validate_positive_integer(input_channels, "input_channels")

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a number between 0 and 1.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        channel_sizes = _validate_channels(channels)

        blocks = []
        pooling_layers = []
        previous_channels = input_channels

        for output_channels in channel_sizes:
            blocks.append(
                ConvBlock(
                    in_channels=previous_channels,
                    out_channels=output_channels,
                )
            )
            pooling_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            previous_channels = output_channels

        self.features = nn.Sequential(
            *[
                layer
                for pair in zip(blocks, pooling_layers)
                for layer in pair
            ]
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(previous_channels, num_classes),
        )

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.channels = channel_sizes
        self.dropout_rate = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 4:
            raise ValueError(
                "Input must have shape (batch, channels, height, width)."
            )

        if x.shape[0] == 0:
            raise ValueError("Input batch cannot be empty.")

        if x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, "
                f"received {x.shape[1]}."
            )

        minimum_size = 2 ** len(self.channels)

        if x.shape[2] < minimum_size or x.shape[3] < minimum_size:
            raise ValueError(
                f"Input height and width must be at least {minimum_size}."
            )

        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(
    num_classes: int,
    input_channels: int = 3,
    channels: Sequence[int] = DEFAULT_CHANNELS,
    dropout: float = 0.4,
) -> LeafCNN:
    """Create a configured leaf-classification CNN."""
    return LeafCNN(
        num_classes=num_classes,
        input_channels=input_channels,
        channels=channels,
        dropout=dropout,
    )


def count_parameters(
    model: nn.Module,
    trainable_only: bool = False,
) -> int:
    """Count model parameters, optionally counting trainable ones only."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def get_model_summary(model: LeafCNN) -> dict[str, int | float | list[int]]:
    """Return useful architecture metadata."""
    if not isinstance(model, LeafCNN):
        raise TypeError("model must be a LeafCNN instance.")

    return {
        "num_classes": model.num_classes,
        "input_channels": model.input_channels,
        "channels": list(model.channels),
        "dropout": model.dropout_rate,
        "total_parameters": count_parameters(model),
        "trainable_parameters": count_parameters(
            model,
            trainable_only=True,
        ),
    }
