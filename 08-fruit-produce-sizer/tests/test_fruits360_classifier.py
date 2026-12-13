import cv2
import numpy as np
import pytest

from src.fruits360_classifier import (
    build_prototypes,
    evaluate_prototypes,
    extract_feature,
    sample_dataset,
)


def test_extract_feature_returns_normalized_descriptor():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(image, (50, 50), 25, (0, 0, 255), -1)
    feature = extract_feature(image)

    assert feature.ndim == 1
    assert feature.size > 0
    assert np.linalg.norm(feature) == pytest.approx(1.0)


def test_extract_feature_rejects_invalid_image():
    with pytest.raises(ValueError):
        extract_feature(np.array([]))


def test_sample_dataset_is_deterministic_and_limited(tmp_path):
    for label in ("Apple", "Banana"):
        class_dir = tmp_path / label
        class_dir.mkdir()
        for index in range(3):
            assert cv2.imwrite(
                str(class_dir / f"{index}.jpg"),
                np.full((32, 32, 3), index * 50, dtype=np.uint8),
            )

    first = sample_dataset(tmp_path, max_images_per_class=2, seed=7)
    second = sample_dataset(tmp_path, max_images_per_class=2, seed=7)

    assert first == second
    assert len(first) == 4


def test_sample_dataset_rejects_negative_limit(tmp_path):
    with pytest.raises(ValueError):
        sample_dataset(tmp_path, max_images_per_class=-1)


def test_build_and_evaluate_prototypes(tmp_path):
    samples = []
    for label, colour in (("Apple", (0, 0, 255)), ("Banana", (0, 255, 255))):
        class_dir = tmp_path / label
        class_dir.mkdir()
        for index in range(2):
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            cv2.circle(image, (32, 32), 18, colour, -1)
            path = class_dir / f"{index}.jpg"
            assert cv2.imwrite(str(path), image)
            samples.append((label, path))

    labels, prototypes, counts = build_prototypes(samples)
    metrics = evaluate_prototypes(labels, prototypes, samples)

    assert labels == ["Apple", "Banana"]
    assert prototypes.shape[0] == 2
    assert counts == {"Apple": 2, "Banana": 2}
    assert metrics["evaluated_images"] == 4
    assert metrics["accuracy"] == 1.0

def test_evaluate_matches_class_labels_case_insensitively(tmp_path):
    training_samples = []
    test_samples = []

    for label, test_label, colour in (
        ("BlackBerry 4", "Blackberry 4", (0, 0, 255)),
        ("Banana", "BANANA", (0, 255, 255)),
    ):
        class_dir = tmp_path / label
        class_dir.mkdir()
        for index in range(2):
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            cv2.circle(image, (32, 32), 18, colour, -1)
            path = class_dir / f"{index}.jpg"
            assert cv2.imwrite(str(path), image)
            training_samples.append((label, path))
            test_samples.append((test_label, path))

    labels, prototypes, _ = build_prototypes(training_samples)
    metrics = evaluate_prototypes(labels, prototypes, test_samples)

    assert metrics["evaluated_images"] == 4
    assert metrics["skipped_images"] == 0
    assert sum(item["support"] for item in metrics["per_class"]) == 4

