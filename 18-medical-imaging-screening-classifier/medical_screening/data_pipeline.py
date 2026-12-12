from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .dataset_manager import ImageRecord


class MedicalImageDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        image_size: int = 224,
        augment: bool = False,
        mean: tuple[float, float, float] = (
            0.485, 0.456, 0.406
        ),
        std: tuple[float, float, float] = (
            0.229, 0.224, 0.225
        ),
    ):
        if not records:
            raise ValueError("The dataset cannot be empty.")

        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        self.records = records
        self.image_size = image_size

        image_transforms = []

        if augment:
            image_transforms.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
            ])

        image_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        self.transform = transforms.Compose(image_transforms)

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, image_path: str) -> Image.Image:
        with Image.open(image_path) as image:
            image = image.convert("RGB")

            image = ImageOps.contain(
                image,
                (self.image_size, self.image_size),
                method=Image.Resampling.BILINEAR,
            )

            canvas = Image.new(
                "RGB",
                (self.image_size, self.image_size),
                color=(0, 0, 0),
            )

            x_offset = (self.image_size - image.width) // 2
            y_offset = (self.image_size - image.height) // 2

            canvas.paste(image, (x_offset, y_offset))

        return canvas

    def __getitem__(self, index: int):
        record = self.records[index]

        image = self._load_image(record.image_path)
        image_tensor = self.transform(image)

        label = torch.tensor(
            record.class_index,
            dtype=torch.long,
        )

        return image_tensor, label


def create_dataloaders(
    dataset: dict,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
    augment_train: bool = True,
    seed: int = 42,
) -> dict[str, DataLoader]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    required_splits = {"train", "val", "test"}
    missing = required_splits - set(dataset["splits"])

    if missing:
        raise ValueError(
            f"Missing dataset splits: {sorted(missing)}"
        )

    train_records = dataset["splits"]["train"]
    train_classes = {record.class_name for record in train_records}

    if len(train_classes) < 2:
        raise ValueError(
            "Training data must contain at least two classes."
        )

    for split_name in ("val", "test"):
        split_classes = {
            record.class_name
            for record in dataset["splits"][split_name]
        }

        if not split_classes.issubset(train_classes):
            raise ValueError(
                f"{split_name} contains classes absent from training data."
            )

    loaders = {}

    for split_name in ("train", "val", "test"):
        records = dataset["splits"][split_name]

        if not records:
            raise ValueError(f"{split_name} split cannot be empty.")

        image_dataset = MedicalImageDataset(
            records=records,
            image_size=image_size,
            augment=augment_train and split_name == "train",
        )

        generator = torch.Generator()
        generator.manual_seed(seed)

        loaders[split_name] = DataLoader(
            image_dataset,
            batch_size=batch_size,
            shuffle=split_name == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if split_name == "train" else None,
        )

    return loaders