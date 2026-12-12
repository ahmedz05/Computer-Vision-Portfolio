
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from scanner import (
    order_points,
    four_point_transform,
    find_document_contour,
    scan_document,
    scan_file,
)


def create_synthetic_document():
    """Create a document against a contrasting background."""
    image = np.zeros((600, 800, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (180, 100),
        (620, 500),
        (255, 255, 255),
        -1,
    )

    cv2.putText(
        image,
        "DOCUMENT",
        (260, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 0),
        3,
    )

    cv2.putText(
        image,
        "Computer Vision Test",
        (230, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    return image


def test_order_points():
    points = np.array([
        [300, 300],
        [100, 100],
        [100, 300],
        [300, 100],
    ])

    ordered = order_points(points)

    expected = np.array([
        [100, 100],
        [300, 100],
        [300, 300],
        [100, 300],
    ])

    assert np.allclose(ordered, expected)


def test_order_points_rejects_invalid_input():
    with pytest.raises(ValueError):
        order_points(np.array([
            [10, 10],
            [20, 20],
            [30, 30],
        ]))


def test_four_point_transform():
    image = create_synthetic_document()

    points = np.array([
        [180, 100],
        [620, 100],
        [620, 500],
        [180, 500],
    ])

    transformed = four_point_transform(image, points)

    assert transformed.ndim == 3
    assert transformed.shape[0] > 0
    assert transformed.shape[1] > 0


def test_find_document_contour():
    image = create_synthetic_document()

    corners = find_document_contour(image)

    assert corners.shape == (4, 2)


def test_blank_image_raises_error():
    image = np.zeros((600, 800, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        find_document_contour(image)


def test_full_document_scanning_pipeline():
    image = create_synthetic_document()

    results = scan_document(image)

    assert "color" in results
    assert "black_and_white" in results
    assert "corners" in results

    assert results["color"].ndim == 3
    assert results["black_and_white"].ndim == 2
    assert results["black_and_white"].dtype == np.uint8

    assert results["color"].shape[:2] == (
        results["black_and_white"].shape
    )


def test_scan_file_saves_outputs(tmp_path):
    image = create_synthetic_document()

    input_path = tmp_path / "document.png"
    output_dir = tmp_path / "results"

    assert cv2.imwrite(str(input_path), image)

    results = scan_file(input_path, output_dir)

    assert results["color_path"].exists()
    assert results["black_and_white_path"].exists()


def test_scan_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_file(
            tmp_path / "missing.png",
            tmp_path / "outputs",
        )


def test_scan_rejects_invalid_image():
    with pytest.raises(ValueError):
        scan_document(None)
