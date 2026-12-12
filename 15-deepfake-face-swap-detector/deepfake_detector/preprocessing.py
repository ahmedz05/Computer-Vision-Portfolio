from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_pil_image(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert a PIL image to a normalized RGB tensor, preserving aspect ratio."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    left = (image_size - image.width) // 2
    top = (image_size - image.height) // 2
    canvas.paste(image, (left, top))

    array = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def preprocess_image(image_path: str | Path, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as image:
            return preprocess_pil_image(image, image_size=image_size)
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError, TypeError)):
            raise
        raise ValueError(f"Could not read image: {path}") from exc
