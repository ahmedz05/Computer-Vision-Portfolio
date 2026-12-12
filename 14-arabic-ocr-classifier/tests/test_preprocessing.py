
import pytest
import torch
from PIL import Image

from crop_ocr.preprocessing import (
    preprocess_image,
    validate_text,
)


def test_preprocessing_returns_expected_shape(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (200, 80), "white").save(image_path)

    result = preprocess_image(image_path)

    assert result.shape == (1, 64, 512)
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()


def test_preprocessing_rejects_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.png")


def test_preprocessing_rejects_invalid_dimensions(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("L", (20, 20), "white").save(image_path)

    with pytest.raises(ValueError):
        preprocess_image(image_path, image_height=0)


def test_validate_text_accepts_arabic():
    assert validate_text("مرحبا") == "مرحبا"


@pytest.mark.parametrize("text", ["", "   ", " مرحبا", "مرحبا "])
def test_validate_text_rejects_invalid_text(text):
    with pytest.raises(ValueError):
        validate_text(text)


def test_validate_text_rejects_non_string():
    with pytest.raises(TypeError):
        validate_text(None)
