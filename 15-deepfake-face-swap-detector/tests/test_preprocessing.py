import numpy as np
import pytest
import torch
from PIL import Image

from deepfake_detector.preprocessing import preprocess_image, preprocess_pil_image


def test_preprocess_returns_normalized_rgb_tensor():
    tensor = preprocess_pil_image(Image.new("RGB", (100, 50), "white"))
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_preprocess_grayscale_image():
    tensor = preprocess_pil_image(Image.new("L", (40, 40), 120))
    assert tensor.shape == (3, 224, 224)


def test_preprocess_preserves_aspect_ratio_with_padding():
    image = Image.new("RGB", (200, 50), "white")
    tensor = preprocess_pil_image(image)
    assert tensor.shape == (3, 224, 224)


def test_invalid_image_size_rejected():
    with pytest.raises(ValueError):
        preprocess_pil_image(Image.new("RGB", (10, 10)), 0)


def test_invalid_input_type_rejected():
    with pytest.raises(TypeError):
        preprocess_pil_image(np.zeros((10, 10)))


def test_missing_file_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.jpg")


def test_corrupt_image_rejected(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_text("not an image")
    with pytest.raises(ValueError):
        preprocess_image(path)
