import json

import pytest
from PIL import Image

from medical_screening.dataset_manager import (
    discover_classes,
    is_valid_image,
    scan_dataset,
    scan_split,
    create_dataset_summary,
    save_dataset_manifest,
)


def create_image(path, color=(120, 80, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def create_dataset(root):
    for split in ("train", "val", "test"):
        for class_name in ("healthy", "affected"):
            create_image(
                root / split / class_name / "sample.png"
            )


def test_discover_classes(tmp_path):
    create_dataset(tmp_path)

    assert discover_classes(tmp_path / "train") == [
        "affected",
        "healthy",
    ]


def test_discover_classes_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_classes(tmp_path / "missing")


def test_discover_classes_requires_two_classes(tmp_path):
    (tmp_path / "train" / "healthy").mkdir(parents=True)

    with pytest.raises(ValueError):
        discover_classes(tmp_path / "train")


def test_valid_image(tmp_path):
    image_path = tmp_path / "image.png"
    create_image(image_path)

    assert is_valid_image(image_path)


def test_invalid_image(tmp_path):
    image_path = tmp_path / "broken.png"
    image_path.write_text("not an image")

    assert not is_valid_image(image_path)


def test_unsupported_extension(tmp_path):
    image_path = tmp_path / "notes.txt"
    image_path.write_text("hello")

    assert not is_valid_image(image_path)


def test_scan_dataset(tmp_path):
    create_dataset(tmp_path)

    dataset = scan_dataset(tmp_path)

    assert dataset["classes"] == ["affected", "healthy"]
    assert len(dataset["splits"]["train"]) == 2
    assert len(dataset["splits"]["val"]) == 2
    assert len(dataset["splits"]["test"]) == 2


def test_scan_dataset_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_dataset(tmp_path / "missing")


def test_scan_split_skips_corrupt_images(tmp_path):
    split = tmp_path / "train"

    create_image(split / "healthy" / "good.png")
    (split / "healthy" / "broken.png").write_text("broken")
    create_image(split / "affected" / "good.png")

    records = scan_split(
        split,
        {"affected": 0, "healthy": 1},
        "train",
    )

    assert len(records) == 2


def test_scan_split_can_reject_corrupt_images(tmp_path):
    split = tmp_path / "train"

    create_image(split / "healthy" / "good.png")
    (split / "healthy" / "broken.png").write_text("broken")
    create_image(split / "affected" / "good.png")

    with pytest.raises(ValueError):
        scan_split(
            split,
            {"affected": 0, "healthy": 1},
            "train",
            skip_corrupt=False,
        )


def test_scan_split_missing_class(tmp_path):
    (tmp_path / "train" / "healthy").mkdir(parents=True)

    with pytest.raises(ValueError):
        scan_split(
            tmp_path / "train",
            {"healthy": 0, "affected": 1},
            "train",
        )


def test_scan_split_empty_dataset(tmp_path):
    (tmp_path / "train" / "healthy").mkdir(parents=True)
    (tmp_path / "train" / "affected").mkdir(parents=True)

    with pytest.raises(ValueError):
        scan_split(
            tmp_path / "train",
            {"healthy": 0, "affected": 1},
            "train",
        )


def test_dataset_summary(tmp_path):
    create_dataset(tmp_path)

    dataset = scan_dataset(tmp_path)
    summary = create_dataset_summary(dataset)

    assert summary["split_counts"]["train"] == 2
    assert summary["class_counts"]["train"]["healthy"] == 1
    assert summary["class_counts"]["test"]["affected"] == 1


def test_save_dataset_manifest(tmp_path):
    create_dataset(tmp_path)

    dataset = scan_dataset(tmp_path)
    output = save_dataset_manifest(
        dataset,
        tmp_path / "outputs" / "manifest.json",
    )

    assert output.exists()

    with output.open(encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["classes"] == ["affected", "healthy"]
    assert len(manifest["splits"]["train"]) == 2