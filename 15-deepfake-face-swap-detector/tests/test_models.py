import pytest
import torch

from deepfake_detector.models import DeepfakeCNN


def test_model_output_shape():
    model = DeepfakeCNN(pretrained=False).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 2)


def test_model_rejects_non_rgb_input():
    model = DeepfakeCNN(pretrained=False)
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 224, 224))


def test_model_rejects_other_class_count():
    with pytest.raises(ValueError):
        DeepfakeCNN(num_classes=3)
