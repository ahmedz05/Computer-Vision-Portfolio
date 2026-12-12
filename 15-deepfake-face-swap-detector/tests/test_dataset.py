import csv

import pytest
import torch
from PIL import Image

from deepfake_detector.dataset import DeepfakeDataset, load_manifest


def make_image(path):
    Image.new("RGB", (64, 64), "gray").save(path)
    return path


def test_manifest_loads_real_and_fake(tmp_path):
    real = make_image(tmp_path / "real.jpg")
    fake = make_image(tmp_path / "fake.jpg")
    manifest = tmp_path / "data.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label"])
        writer.writeheader()
        writer.writerow({"image_path": str(real), "label": "real"})
        writer.writerow({"image_path": str(fake), "label": "fake"})
    rows = load_manifest(manifest)
    assert [row["label"] for row in rows] == [0, 1]


def test_manifest_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("filename,class\na.jpg,real\n")
    with pytest.raises(ValueError):
        load_manifest(path)


def test_manifest_rejects_unknown_label(tmp_path):
    image = make_image(tmp_path / "sample.jpg")
    manifest = tmp_path / "data.csv"
    manifest.write_text(f"image_path,label\n{image},manipulated\n")
    with pytest.raises(ValueError):
        load_manifest(manifest)


def test_manifest_rejects_missing_image(tmp_path):
    manifest = tmp_path / "data.csv"
    manifest.write_text("image_path,label\nabsent.jpg,real\n")
    with pytest.raises(FileNotFoundError):
        load_manifest(manifest)


def test_dataset_returns_tensor_and_label(tmp_path):
    image = make_image(tmp_path / "sample.jpg")
    dataset = DeepfakeDataset([{"image_path": image, "label": 1}])
    tensor, label = dataset[0]
    assert tensor.shape == (3, 224, 224)
    assert label.item() == 1


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        DeepfakeDataset([])
