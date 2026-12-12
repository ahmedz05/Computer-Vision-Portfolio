
import json
from pathlib import Path

import pytest
from PIL import Image

from crop_disease.dataset_manager import (
    DatasetValidationError,
    create_manifest,
    create_splits,
    load_manifest,
    scan_dataset,
)


def make_dataset(root: Path, counts=(8, 8)):
    labels = ["Tomato___Early_blight", "Tomato___healthy"]

    for label, count in zip(labels, counts):
        class_dir = root / label
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in range(count):
            image = Image.new(
                "RGB",
                (24, 24),
                color=(index * 10 % 255, 100, 50),
            )
            image.save(class_dir / f"image_{index}.png")

    return root


def test_scan_dataset_finds_all_images(tmp_path):
    root = make_dataset(tmp_path / "dataset")
    samples = scan_dataset(root)

    assert len(samples) == 16
    assert {sample["label"] for sample in samples} == {
        "Tomato___Early_blight",
        "Tomato___healthy",
    }


def test_scan_dataset_returns_absolute_paths(tmp_path):
    root = make_dataset(tmp_path / "dataset")

    for sample in scan_dataset(root):
        assert Path(sample["path"]).is_absolute()


def test_scan_dataset_rejects_missing_directory(tmp_path):
    with pytest.raises(DatasetValidationError):
        scan_dataset(tmp_path / "missing")


def test_scan_dataset_rejects_empty_root(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()

    with pytest.raises(DatasetValidationError):
        scan_dataset(root)


def test_scan_dataset_rejects_empty_class(tmp_path):
    root = tmp_path / "dataset"
    (root / "Tomato___healthy").mkdir(parents=True)

    with pytest.raises(DatasetValidationError):
        scan_dataset(root)


def test_scan_dataset_rejects_corrupt_image(tmp_path):
    root = tmp_path / "dataset"
    class_dir = root / "Tomato___healthy"
    class_dir.mkdir(parents=True)
    (class_dir / "broken.png").write_text("not an image")

    with pytest.raises(DatasetValidationError):
        scan_dataset(root)


def test_scan_dataset_ignores_unsupported_files(tmp_path):
    root = tmp_path / "dataset"
    class_dir = root / "Tomato___healthy"
    class_dir.mkdir(parents=True)

    Image.new("RGB", (16, 16)).save(class_dir / "leaf.png")
    (class_dir / "notes.txt").write_text("not an image")

    samples = scan_dataset(root)

    assert len(samples) == 1
    assert samples[0]["path"].endswith("leaf.png")


def test_create_splits_preserves_all_samples(tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))
    splits = create_splits(samples)

    assert sum(len(items) for items in splits.values()) == len(samples)


def test_create_splits_is_deterministic(tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))

    first = create_splits(samples, seed=123)
    second = create_splits(samples, seed=123)

    assert first == second


def test_create_splits_changes_with_seed(tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))

    first = create_splits(samples, seed=1)
    second = create_splits(samples, seed=2)

    assert first != second


def test_create_splits_keeps_every_class_in_every_split(tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))
    splits = create_splits(samples)

    expected = {"Tomato___Early_blight", "Tomato___healthy"}

    for split_samples in splits.values():
        assert {sample["label"] for sample in split_samples} == expected


def test_create_splits_has_no_path_overlap(tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))
    splits = create_splits(samples)

    paths = [
        sample["path"]
        for split_samples in splits.values()
        for sample in split_samples
    ]

    assert len(paths) == len(set(paths))


def test_create_splits_rejects_empty_samples():
    with pytest.raises(DatasetValidationError):
        create_splits([])


def test_create_splits_rejects_class_with_too_few_images():
    samples = [
        {"path": f"/fake/image_{i}.png", "label": "healthy"}
        for i in range(2)
    ]

    with pytest.raises(DatasetValidationError):
        create_splits(samples)


def test_create_splits_rejects_duplicate_paths():
    samples = [
        {"path": "/fake/leaf.png", "label": "healthy"},
        {"path": "/fake/leaf.png", "label": "healthy"},
        {"path": "/fake/leaf2.png", "label": "healthy"},
    ]

    with pytest.raises(DatasetValidationError):
        create_splits(samples)


@pytest.mark.parametrize(
    "ratios",
    [
        (0.7, 0.2, 0.2),
        (0, 0.5, 0.5),
        (-0.1, 0.6, 0.5),
    ],
)
def test_create_splits_rejects_invalid_ratios(ratios, tmp_path):
    samples = scan_dataset(make_dataset(tmp_path / "dataset"))

    with pytest.raises(DatasetValidationError):
        create_splits(
            samples,
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2],
        )


def test_create_manifest_saves_json(tmp_path):
    root = make_dataset(tmp_path / "dataset")
    output = tmp_path / "outputs" / "manifest.json"

    manifest = create_manifest(root, output)

    assert output.exists()
    assert manifest["version"] == 1
    assert len(manifest["classes"]) == 2
    assert sum(manifest["split_counts"].values()) == 16


def test_manifest_uses_relative_image_paths(tmp_path):
    root = make_dataset(tmp_path / "dataset")
    output = tmp_path / "manifest.json"

    manifest = create_manifest(root, output)

    for split_samples in manifest["splits"].values():
        for sample in split_samples:
            assert not Path(sample["path"]).is_absolute()


def test_load_manifest_reads_saved_manifest(tmp_path):
    root = make_dataset(tmp_path / "dataset")
    output = tmp_path / "manifest.json"

    create_manifest(root, output)
    loaded = load_manifest(output)

    assert loaded["version"] == 1
    assert len(loaded["classes"]) == 2


def test_load_manifest_rejects_missing_file(tmp_path):
    with pytest.raises(DatasetValidationError):
        load_manifest(tmp_path / "missing.json")


def test_load_manifest_rejects_invalid_json(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{invalid json")

    with pytest.raises(DatasetValidationError):
        load_manifest(path)


def test_load_manifest_rejects_unsupported_version(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "version": 99,
        "dataset_root": ".",
        "classes": [],
        "class_to_idx": {},
        "splits": {},
    }))

    with pytest.raises(DatasetValidationError):
        load_manifest(path)


def test_load_manifest_rejects_missing_fields(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": 1}))

    with pytest.raises(DatasetValidationError):
        load_manifest(path)
