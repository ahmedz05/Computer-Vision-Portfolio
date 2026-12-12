from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .models import build_cnn
from .transfer_learning import build_resnet
from .training_engine import select_device


def create_model(
    architecture: str,
    num_classes: int,
    backbone: str = "resnet18",
    pretrained: bool = False,
):
    if architecture == "cnn":
        return build_cnn(num_classes=num_classes)

    if architecture == "resnet":
        return build_resnet(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained,
        )

    raise ValueError("architecture must be 'cnn' or 'resnet'.")


def load_model(
    checkpoint_path: str | Path,
    class_names: list[str],
    architecture: str = "cnn",
    backbone: str = "resnet18",
    device: str | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not class_names or len(class_names) < 2:
        raise ValueError("At least two class names are required.")

    selected_device = select_device(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict.")

    saved_class_names = checkpoint.get("class_names")
    if saved_class_names is not None and list(saved_class_names) != list(class_names):
        raise ValueError(
            "Provided class order does not match the checkpoint class_names."
        )

    model = create_model(
        architecture=architecture,
        num_classes=len(class_names),
        backbone=backbone,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device)
    model.eval()

    return model, selected_device


def preprocess_image(
    image_path: str | Path,
    image_size: int = 224,
) -> tuple[torch.Tensor, Image.Image]:
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if image_size <= 0:
        raise ValueError("image_size must be positive.")

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    resized = ImageOps.contain(
        image,
        (image_size, image_size),
        method=Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (image_size, image_size),
        color=(0, 0, 0),
    )

    x_offset = (image_size - resized.width) // 2
    y_offset = (image_size - resized.height) // 2
    canvas.paste(resized, (x_offset, y_offset))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    return transform(canvas).unsqueeze(0), image


def predict_tensor(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    class_names: list[str],
    device: torch.device,
) -> dict:
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Expected one batched image tensor.")

    if not class_names:
        raise ValueError("class_names cannot be empty.")

    model.eval()

    with torch.no_grad():
        logits = model(image_tensor.to(device))

        if logits.ndim != 2 or logits.shape[1] != len(class_names):
            raise ValueError(
                "Model output dimensions do not match class_names."
            )

        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(probabilities.argmax().item())

    return {
        "predicted_class": class_names[predicted_index],
        "predicted_index": predicted_index,
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            class_names[index]: float(probabilities[index].item())
            for index in range(len(class_names))
        },
    }


def predict_image(
    model: torch.nn.Module,
    image_path: str | Path,
    class_names: list[str],
    device: torch.device,
    image_size: int = 224,
) -> dict:
    image_tensor, _ = preprocess_image(image_path, image_size)

    result = predict_tensor(
        model=model,
        image_tensor=image_tensor,
        class_names=class_names,
        device=device,
    )

    result["image_path"] = str(Path(image_path).resolve())
    return result


def predict_batch(
    model: torch.nn.Module,
    image_paths: list[str | Path],
    class_names: list[str],
    device: torch.device,
    image_size: int = 224,
) -> list[dict]:
    if not image_paths:
        raise ValueError("image_paths cannot be empty.")

    results = []

    for image_path in image_paths:
        results.append(
            predict_image(
                model=model,
                image_path=image_path,
                class_names=class_names,
                device=device,
                image_size=image_size,
            )
        )

    return results
