
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import transforms

from crop_disease.training_engine import select_device


def build_inference_transform(image_size: int = 224):
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or image_size < 1
    ):
        raise ValueError("image_size must be a positive integer")

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def validate_class_mapping(class_to_idx):
    if not isinstance(class_to_idx, dict) or len(class_to_idx) < 2:
        raise ValueError("At least two classes are required")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in class_to_idx
    ):
        raise ValueError("Class names must be non-empty strings")

    indices = list(class_to_idx.values())

    if any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in indices
    ):
        raise ValueError("Class indices must be integers")

    if sorted(indices) != list(range(len(class_to_idx))):
        raise ValueError("Class indices must be contiguous from zero")


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
):
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    selected_device = select_device(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict")

    if "class_to_idx" not in checkpoint:
        raise ValueError("Checkpoint is missing class_to_idx")

    class_to_idx = checkpoint["class_to_idx"]
    validate_class_mapping(class_to_idx)

    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except (RuntimeError, KeyError, TypeError) as error:
        raise ValueError(
            f"Checkpoint is incompatible with the selected model: {error}"
        ) from error

    model = model.to(selected_device)
    model.eval()

    return model, class_to_idx


def _open_image(image_path: str | Path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Invalid image: {image_path}") from error


def predict_image(
    model: nn.Module,
    image_path: str | Path,
    class_to_idx: dict[str, int],
    device: str | torch.device = "auto",
    image_size: int = 224,
    top_k: int = 3,
) -> dict:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    validate_class_mapping(class_to_idx)

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer")

    selected_device = select_device(device)
    transform = build_inference_transform(image_size)

    image = _open_image(image_path)
    tensor = transform(image).unsqueeze(0).to(selected_device)

    class_names = [
        name
        for name, _ in sorted(
            class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]

    original_mode = model.training
    model = model.to(selected_device)
    model.eval()

    try:
        with torch.inference_mode():
            logits = model(tensor)

            if (
                not isinstance(logits, torch.Tensor)
                or logits.ndim != 2
                or logits.shape[0] != 1
                or logits.shape[1] != len(class_names)
            ):
                raise ValueError(
                    "Model output shape does not match the class mapping"
                )

            if not torch.isfinite(logits).all():
                raise ValueError("Model produced non-finite predictions")

            probabilities = torch.softmax(logits, dim=1)[0]

            count = min(top_k, len(class_names))
            scores, indices = torch.topk(probabilities, count)

    finally:
        model.train(original_mode)

    predictions = [
        {
            "class": class_names[index],
            "class_index": index,
            "confidence": float(score),
        }
        for score, index in zip(
            scores.cpu().tolist(),
            indices.cpu().tolist(),
        )
    ]

    return {
        "image": str(Path(image_path)),
        "predicted_class": predictions[0]["class"],
        "confidence": predictions[0]["confidence"],
        "top_predictions": predictions,
        "device": str(selected_device),
        "note": (
            "This is an image-classification prediction, "
            "not a confirmed agricultural diagnosis."
        ),
    }


def predict_batch(
    model: nn.Module,
    image_paths: list[str | Path],
    class_to_idx: dict[str, int],
    device: str | torch.device = "auto",
    image_size: int = 224,
    top_k: int = 3,
) -> list[dict]:
    if not isinstance(image_paths, (list, tuple)) or not image_paths:
        raise ValueError("image_paths must be a non-empty list")

    results = []

    for image_path in image_paths:
        results.append(
            predict_image(
                model=model,
                image_path=image_path,
                class_to_idx=class_to_idx,
                device=device,
                image_size=image_size,
                top_k=top_k,
            )
        )

    return results


def save_predictions(
    predictions: list[dict],
    output_path: str | Path,
) -> Path:
    if not isinstance(predictions, list):
        raise TypeError("predictions must be a list")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, indent=4)

    return output_path
