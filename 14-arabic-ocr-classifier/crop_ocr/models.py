
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ArabicCRNN(nn.Module):
    """CNN + BiLSTM + CTC-ready classifier."""

    def __init__(
        self,
        num_classes,
        hidden_size=128,
        dropout=0.2,
    ):
        super().__init__()

        if num_classes < 2:
            raise ValueError(
                "num_classes must include blank and at least one character."
            )

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        self.cnn = nn.Sequential(
            ConvBlock(1, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            ConvBlock(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            ConvBlock(128, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            ConvBlock(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes,
        )

    @staticmethod
    def output_length(image_width):
        if image_width < 4:
            raise ValueError("Image width must be at least 4.")

        return image_width // 4

    def forward(self, images):
        if images.ndim != 4:
            raise ValueError(
                "Expected input shape [batch, channels, height, width]."
            )

        if images.shape[1] != 1:
            raise ValueError("Model expects one grayscale channel.")

        features = self.cnn(images)

        # Average the remaining feature-map height.
        features = features.mean(dim=2)

        # Reverse the horizontal feature sequence so that the recurrent
        # network reads the image from right to left.
        features = torch.flip(features, dims=[2])

        features = features.transpose(1, 2)

        sequence, _ = self.rnn(features)

        logits = self.classifier(sequence)

        # Shape: [batch, time_steps, classes]
        return logits
