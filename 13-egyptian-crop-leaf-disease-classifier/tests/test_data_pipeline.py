
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from crop_disease.dataset_manager import create_manifest
from crop_disease.data_pipeline import (
    IMAGE_SIZE,
    LeafDataset,
    build_transforms,
    create_dataloaders,
)


def make_dataset(root: Path, images_per_class: int = 10) -> Path:
    classes = [
        "Tomato___Early_blight",
        "Tomato___healthy",
    ]

    for class_index, label in enumerate(classes):
        class_dir = root / label
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in range(images_per_class):
            image = Image.new(
                "RGB",
                (80, 60),
                color=(
                    (class_index * 100 + index * 5) % 255,
                    100,
                    50,
                ),
            )
            image.save(class_dir / f"leaf_{index}.png")

    return root


@pytest.fixture
def prepared_manifest(tmp_path):
    dataset_root = make_dataset(tmp_path / "dataset")
    manifest_path = tmp_path / "manifest.json"

    create_manifest(
        dataset_root,
        manifest_path,
        seed=42,
    )

    return manifest_path


def test_build_transforms_returns_all_splits():
    result = build_transforms()

    assert set(result) == {"train", "validation", "test"}


def test_build_transforms_rejects_invalid_size():
    with pytest.raises(ValueError):
        build_transforms(0)


def test_build_transforms_rejects_non_integer_size():
    with pytest.raises(ValueError):
        build_transforms(224.5)


def test_evaluation_transforms_are_deterministic():
    transform = build_transforms(64)["validation"]
    image = Image.new("RGB", (80, 60), color=(100, 120, 140))

    first = transform(image)
    second = transform(image)

    assert torch.equal(first, second)


def test_training_transform_returns_normalized_tensor():
    transform = build_transforms(64)["train"]
    image = Image.new("RGB", (80, 60), color=(100, 120, 140))

    result = transform(image)

    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 64, 64)
    assert result.dtype == torch.float32


def test_evaluation_transform_returns_correct_shape():
    transform = build_transforms(IMAGE_SIZE)["test"]
    image = Image.new("RGB", (80, 60), color=(100, 120, 140))

    result = transform(image)

    assert result.shape == (3, 224, 224)


def test_leaf_dataset_loads_training_samples(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    dataset = LeafDataset(
        manifest,
        "train",
        build_transforms(64)["train"],
    )

    assert len(dataset) > 0


def test_leaf_dataset_returns_tensor_and_integer_label(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    dataset = LeafDataset(
        manifest,
        "train",
        build_transforms(64)["train"],
    )

    image, label = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 64, 64)
    assert isinstance(label, int)
    assert label in manifest["class_to_idx"].values()


def test_leaf_dataset_converts_images_to_rgb(tmp_path):
    from crop_disease.dataset_manager import load_manifest

    root = tmp_path / "dataset"
    class_dir = root / "Tomato___healthy"
    class_dir.mkdir(parents=True)

    for index in range(3):
        Image.new("L", (40, 40), color=100).save(
            class_dir / f"leaf_{index}.png"
        )

    manifest_path = tmp_path / "manifest.json"
    create_manifest(root, manifest_path)
    dataset = LeafDataset(
        load_manifest(manifest_path),
        "train",
        build_transforms(32)["train"],
    )

    image, _ = dataset[0]

    assert image.shape == (3, 32, 32)


def test_leaf_dataset_rejects_invalid_split(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    with pytest.raises(ValueError):
        LeafDataset(load_manifest(prepared_manifest), "testing")


def test_leaf_dataset_rejects_inconsistent_class_mapping(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    manifest["class_to_idx"] = {"Tomato___healthy": 0}

    with pytest.raises(ValueError):
        LeafDataset(manifest, "train")


def test_leaf_dataset_rejects_incorrect_sample_index(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    manifest["splits"]["train"][0]["class_index"] = 999

    with pytest.raises(ValueError):
        LeafDataset(manifest, "train")


def test_leaf_dataset_rejects_path_traversal(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    manifest["splits"]["train"][0]["path"] = "../../outside.png"

    with pytest.raises(ValueError):
        LeafDataset(manifest, "train")


def test_leaf_dataset_reports_missing_image(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    dataset = LeafDataset(
        manifest,
        "train",
        build_transforms(32)["train"],
    )

    dataset.samples[0] = (
        dataset.root / "missing_image.png",
        dataset.samples[0][1],
    )

    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_leaf_dataset_reports_corrupt_image(prepared_manifest):
    from crop_disease.dataset_manager import load_manifest

    manifest = load_manifest(prepared_manifest)
    dataset = LeafDataset(
        manifest,
        "train",
        build_transforms(32)["train"],
    )

    corrupt_path = dataset.samples[0][0]
    corrupt_path.write_text("not a valid image")

    with pytest.raises(ValueError):
        dataset[0]


def test_create_dataloaders_returns_all_splits(prepared_manifest):
    loaders, class_mapping = create_dataloaders(
        prepared_manifest,
        batch_size=4,
        image_size=64,
    )

    assert set(loaders) == {"train", "validation", "test"}
    assert len(class_mapping) == 2


def test_create_dataloaders_returns_correct_batch_shape(prepared_manifest):
    loaders, _ = create_dataloaders(
        prepared_manifest,
        batch_size=4,
        image_size=64,
    )

    images, labels = next(iter(loaders["train"]))

    assert images.shape[1:] == (3, 64, 64)
    assert labels.ndim == 1
    assert images.shape[0] == labels.shape[0]


def test_validation_and_test_loaders_do_not_shuffle(prepared_manifest):
    loaders, _ = create_dataloaders(prepared_manifest)

    assert loaders["validation"].sampler.__class__.__name__ == (
        "SequentialSampler"
    )
    assert loaders["test"].sampler.__class__.__name__ == (
        "SequentialSampler"
    )


def test_create_dataloaders_rejects_invalid_batch_size(prepared_manifest):
    with pytest.raises(ValueError):
        create_dataloaders(prepared_manifest, batch_size=0)


def test_create_dataloaders_rejects_invalid_worker_count(prepared_manifest):
    with pytest.raises(ValueError):
        create_dataloaders(prepared_manifest, num_workers=-1)


def test_create_dataloaders_rejects_missing_manifest(tmp_path):
    with pytest.raises(Exception):
        create_dataloaders(tmp_path / "missing.json")


def test_manifest_class_mapping_is_consistent(prepared_manifest):
    loaders, class_mapping = create_dataloaders(prepared_manifest)

    for split in loaders:
        dataset = loaders[split].dataset
        assert dataset.class_to_idx == class_mapping
