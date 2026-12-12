import pytest
import torch
from PIL import Image

from medical_screening.dataset_manager import scan_dataset
from medical_screening.data_pipeline import (
    MedicalImageDataset,
    create_dataloaders,
)


def create_dataset(root):
    for split in ("train", "val", "test"):
        for class_name in ("healthy", "affected"):
            directory = root / split / class_name
            directory.mkdir(parents=True, exist_ok=True)

            Image.new(
                "RGB",
                (60, 40),
                color=(100, 150, 200),
            ).save(directory / "sample.png")


def test_dataset_item_shape(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    image_dataset = MedicalImageDataset(
        dataset["splits"]["train"],
        image_size=64,
    )

    image, label = image_dataset[0]

    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert label.dtype == torch.long


def test_dataset_length(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    image_dataset = MedicalImageDataset(
        dataset["splits"]["train"]
    )

    assert len(image_dataset) == 2


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        MedicalImageDataset([])


def test_invalid_image_size_rejected(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    with pytest.raises(ValueError):
        MedicalImageDataset(
            dataset["splits"]["train"],
            image_size=0,
        )


def test_augmentation_pipeline(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    image_dataset = MedicalImageDataset(
        dataset["splits"]["train"],
        augment=True,
    )

    image, _ = image_dataset[0]

    assert image.shape == (3, 224, 224)


def test_create_dataloaders(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    loaders = create_dataloaders(
        dataset,
        image_size=64,
        batch_size=2,
    )

    assert set(loaders) == {"train", "val", "test"}

    images, labels = next(iter(loaders["train"]))

    assert images.shape == (2, 3, 64, 64)
    assert labels.shape == (2,)


def test_invalid_batch_size(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    with pytest.raises(ValueError):
        create_dataloaders(dataset, batch_size=0)


def test_negative_workers_rejected(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)

    with pytest.raises(ValueError):
        create_dataloaders(dataset, num_workers=-1)


def test_missing_split_rejected(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)
    del dataset["splits"]["test"]

    with pytest.raises(ValueError):
        create_dataloaders(dataset)


def test_empty_split_rejected(tmp_path):
    create_dataset(tmp_path)
    dataset = scan_dataset(tmp_path)
    dataset["splits"]["test"] = []

    with pytest.raises(ValueError):
        create_dataloaders(dataset)