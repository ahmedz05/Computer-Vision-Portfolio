
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from crop_disease.dataset_manager import load_manifest


IMAGE_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LeafDataset(Dataset):
    """PyTorch dataset backed by a saved leaf-image manifest."""

    def __init__(
        self,
        manifest: dict[str, Any],
        split: str,
        transform: transforms.Compose | None = None,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(
                "split must be 'train', 'validation', or 'test'."
            )

        required_fields = {
            "dataset_root",
            "classes",
            "class_to_idx",
            "splits",
        }

        if not isinstance(manifest, dict) or not required_fields.issubset(
            manifest
        ):
            raise ValueError("Invalid dataset manifest.")

        self.root = Path(manifest["dataset_root"]).resolve()
        self.classes = list(manifest["classes"])
        self.class_to_idx = dict(manifest["class_to_idx"])
        self.transform = transform

        if not self.classes:
            raise ValueError("Manifest contains no classes.")

        if set(self.class_to_idx) != set(self.classes):
            raise ValueError("Class mapping does not match manifest classes.")

        expected_indices = list(range(len(self.classes)))
        actual_indices = sorted(self.class_to_idx.values())

        if actual_indices != expected_indices:
            raise ValueError("Class indices must be contiguous from zero.")

        if split not in manifest["splits"]:
            raise ValueError(f"Manifest is missing the '{split}' split.")

        self.samples: list[tuple[Path, int]] = []

        for sample in manifest["splits"][split]:
            if not isinstance(sample, dict):
                raise ValueError("Every manifest sample must be a dictionary.")

            relative_path = sample.get("path")
            label = sample.get("label")
            class_index = sample.get("class_index")

            if not isinstance(relative_path, str) or not relative_path.strip():
                raise ValueError("Every sample must have a relative image path.")

            if label not in self.class_to_idx:
                raise ValueError(f"Unknown class label: {label}")

            expected_index = self.class_to_idx[label]

            if class_index != expected_index:
                raise ValueError(
                    f"Incorrect class index for sample: {relative_path}"
                )

            image_path = (self.root / relative_path).resolve()

            try:
                image_path.relative_to(self.root)
            except ValueError as exc:
                raise ValueError(
                    f"Image path escapes dataset directory: {relative_path}"
                ) from exc

            self.samples.append((image_path, expected_index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Dataset image is missing: {image_path}"
            )

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                f"Could not read dataset image: {image_path}"
            ) from exc

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_transforms(
    image_size: int = IMAGE_SIZE,
) -> dict[str, transforms.Compose]:
    """Build separate transformations for training and evaluation."""
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size must be a positive integer.")

    training_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return {
        "train": training_transform,
        "validation": evaluation_transform,
        "test": evaluation_transform,
    }


def create_dataloaders(
    manifest_path: str | Path,
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[dict[str, DataLoader], dict[str, int]]:
    """Create train, validation, and test DataLoaders."""
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")

    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    manifest = load_manifest(manifest_path)
    transform_map = build_transforms(image_size)

    datasets = {
        split: LeafDataset(
            manifest,
            split,
            transform=transform_map[split],
        )
        for split in ("train", "validation", "test")
    }

    if any(len(dataset) == 0 for dataset in datasets.values()):
        raise ValueError("Every dataset split must contain images.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if split == "train" else None,
        )
        for split, dataset in datasets.items()
    }

    return loaders, dict(manifest["class_to_idx"])
