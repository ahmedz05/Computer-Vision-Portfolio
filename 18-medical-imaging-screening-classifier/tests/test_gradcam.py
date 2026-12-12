import numpy as np
import pytest
import torch
from torch import nn

from medical_screening.gradcam import (
    GradCAM,
    overlay_gradcam,
    save_gradcam,
)


class TinyCAMModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def test_gradcam_output_shape():
    model = TinyCAMModel()
    image = torch.randn(1, 3, 32, 32)

    with GradCAM(model, model.features[0]) as cam:
        heatmap, predicted_class = cam.generate(image)

    assert heatmap.shape == (32, 32)
    assert heatmap.dtype == np.float32
    assert 0 <= predicted_class < 2


def test_gradcam_specific_class():
    model = TinyCAMModel()
    image = torch.randn(1, 3, 32, 32)

    with GradCAM(model, model.features[0]) as cam:
        heatmap, _ = cam.generate(image, class_index=1)

    assert heatmap.shape == (32, 32)


def test_gradcam_rejects_multiple_images():
    model = TinyCAMModel()

    with GradCAM(model, model.features[0]) as cam:
        with pytest.raises(ValueError):
            cam.generate(torch.randn(2, 3, 32, 32))


def test_gradcam_rejects_invalid_channels():
    model = TinyCAMModel()

    with GradCAM(model, model.features[0]) as cam:
        with pytest.raises(ValueError):
            cam.generate(torch.randn(1, 1, 32, 32))


def test_gradcam_rejects_invalid_class():
    model = TinyCAMModel()

    with GradCAM(model, model.features[0]) as cam:
        with pytest.raises(ValueError):
            cam.generate(
                torch.randn(1, 3, 32, 32),
                class_index=5,
            )


def test_overlay_gradcam():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    heatmap = np.ones((32, 32), dtype=np.float32)

    result = overlay_gradcam(image, heatmap)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_overlay_rejects_wrong_image_shape():
    with pytest.raises(ValueError):
        overlay_gradcam(
            np.zeros((32, 32), dtype=np.uint8),
            np.zeros((32, 32), dtype=np.float32),
        )


def test_overlay_rejects_wrong_heatmap_shape():
    with pytest.raises(ValueError):
        overlay_gradcam(
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((16, 16), dtype=np.float32),
        )


def test_overlay_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        overlay_gradcam(
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((32, 32), dtype=np.float32),
            alpha=2,
        )


def test_overlay_rejects_nan():
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[0, 0] = np.nan

    with pytest.raises(ValueError):
        overlay_gradcam(
            np.zeros((32, 32, 3), dtype=np.uint8),
            heatmap,
        )


def test_save_gradcam(tmp_path):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    heatmap = np.ones((32, 32), dtype=np.float32)

    output = save_gradcam(
        image,
        heatmap,
        tmp_path / "visualizations" / "cam.png",
    )

    assert output.exists()
    assert output.stat().st_size > 0