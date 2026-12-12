import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class DeepfakeCNN(nn.Module):
    """MobileNetV3-Small binary classifier (0=real, 1=fake)."""
    def __init__(self, pretrained: bool = False, num_classes: int = 2):
        super().__init__()
        if num_classes != 2:
            raise ValueError("DeepfakeCNN supports exactly two classes")
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        input_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(input_features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected input shape [batch, 3, height, width]")
        return self.backbone(images)


def build_model(pretrained: bool = False) -> DeepfakeCNN:
    return DeepfakeCNN(pretrained=pretrained)
