
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


DEFAULT_HEIGHT = 64
DEFAULT_WIDTH = 512


def preprocess_image(
    image_path,
    image_height=DEFAULT_HEIGHT,
    image_width=DEFAULT_WIDTH,
):
    """Convert an image into a normalized, fixed-size grayscale tensor."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if image_height <= 0 or image_width <= 0:
        raise ValueError("Image dimensions must be positive.")

    try:
        with Image.open(path) as source:
            image = ImageOps.grayscale(source)
            image = ImageOps.autocontrast(image)
    except Exception as exc:
        raise ValueError(f"Could not read image: {path}") from exc

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError("Image has invalid dimensions.")

    scale = min(
        image_height / original_height,
        image_width / original_width,
    )

    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new(
        "L",
        (image_width, image_height),
        color=255,
    )

    canvas.paste(image, (0, 0))

    pixels = np.asarray(canvas, dtype=np.float32).copy()

    tensor = torch.from_numpy(pixels).unsqueeze(0)

    tensor = tensor / 255.0
    tensor = (tensor - 0.5) / 0.5

    return tensor


def validate_text(text):
    if not isinstance(text, str):
        raise TypeError("OCR label must be a string.")

    if not text.strip():
        raise ValueError("OCR label cannot be empty.")

    if text != text.strip():
        raise ValueError("OCR labels cannot have surrounding whitespace.")

    return text
