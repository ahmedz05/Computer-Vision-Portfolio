
from pathlib import Path

import cv2
import numpy as np


def load_image(path):
    """Load an image from disk using OpenCV."""
    image_path = Path(path)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def save_image(path, image):
    """Save an image, creating parent directories when needed."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a valid NumPy array")

    if image.size == 0:
        raise ValueError("Cannot save an empty image")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise OSError(f"Could not save image: {output_path}")

    return output_path


def resize_image(image, width=None, height=None):
    """Resize an image while preserving its aspect ratio."""
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a valid NumPy array")

    if image.size == 0:
        raise ValueError("Cannot resize an empty image")

    if width is None and height is None:
        raise ValueError("Specify either width or height")

    if width is not None and width <= 0:
        raise ValueError("width must be greater than zero")

    if height is not None and height <= 0:
        raise ValueError("height must be greater than zero")

    original_height, original_width = image.shape[:2]

    if width is not None:
        ratio = width / original_width
        new_width = width
        new_height = int(original_height * ratio)
    else:
        ratio = height / original_height
        new_height = height
        new_width = int(original_width * ratio)

    interpolation = (
        cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    )

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation,
    )
