
import cv2
import numpy as np
import pytest

from shared.image_io import load_image, resize_image, save_image


def test_save_and_load_image(tmp_path):
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[20:80, 40:160] = (0, 255, 0)

    output_path = tmp_path / "nested" / "test.png"
    saved_path = save_image(output_path, image)
    loaded_image = load_image(saved_path)

    assert saved_path.exists()
    assert loaded_image.shape == image.shape
    assert np.array_equal(loaded_image, image)


def test_load_missing_image():
    with pytest.raises(FileNotFoundError):
        load_image("this_image_does_not_exist.png")


def test_resize_preserves_aspect_ratio():
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    resized = resize_image(image, width=100)

    assert resized.shape == (50, 100, 3)


def test_resize_requires_dimension():
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        resize_image(image)


def test_resize_rejects_invalid_width():
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        resize_image(image, width=0)
