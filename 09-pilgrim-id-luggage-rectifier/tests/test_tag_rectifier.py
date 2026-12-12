
import json

import cv2
import numpy as np
import pytest

from src.tag_rectifier import (
    analyze_document,
    annotate_document,
    create_ocr_images,
    enhance_document,
    find_document_contour,
    four_point_transform,
    order_points,
    process_file,
    rectify_document,
    validate_image,
)


@pytest.fixture
def document_image():
    image = np.full((400, 600, 3), 230, dtype=np.uint8)

    cv2.rectangle(
        image,
        (120, 80),
        (480, 320),
        (245, 245, 245),
        -1,
    )

    cv2.rectangle(
        image,
        (120, 80),
        (480, 320),
        (20, 20, 20),
        4,
    )

    cv2.putText(
        image,
        "PILGRIM ID",
        (170, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2,
    )

    cv2.putText(
        image,
        "BAG 12345",
        (170, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    return image


@pytest.fixture
def corners():
    return np.array(
        [
            [120, 80],
            [480, 80],
            [480, 320],
            [120, 320],
        ],
        dtype=np.float32,
    )


def test_validate_image_accepts_color(document_image):
    validate_image(document_image)


def test_validate_image_accepts_grayscale():
    validate_image(np.zeros((100, 100), dtype=np.uint8))


def test_validate_image_rejects_non_array():
    with pytest.raises(TypeError):
        validate_image("image")


def test_validate_image_rejects_empty():
    with pytest.raises(ValueError):
        validate_image(np.array([]))


def test_validate_image_rejects_invalid_channels():
    with pytest.raises(ValueError):
        validate_image(np.zeros((100, 100, 2), dtype=np.uint8))


def test_order_points_returns_consistent_order():
    points = np.array(
        [
            [100, 100],
            [0, 0],
            [0, 100],
            [100, 0],
        ],
        dtype=np.float32,
    )

    expected = np.array(
        [
            [0, 0],
            [100, 0],
            [100, 100],
            [0, 100],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(order_points(points), expected)


def test_order_points_rejects_wrong_shape():
    with pytest.raises(ValueError):
        order_points(np.array([[0, 0], [1, 1], [2, 2]]))


def test_order_points_rejects_duplicate_corners():
    points = np.array(
        [[0, 0], [10, 0], [10, 0], [0, 10]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        order_points(points)


def test_order_points_rejects_nan():
    points = np.array(
        [[0, 0], [10, 0], [10, 10], [0, np.nan]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        order_points(points)


def test_four_point_transform_preserves_expected_dimensions(
    document_image,
    corners,
):
    result = four_point_transform(
        document_image,
        corners,
    )

    assert result.shape[:2] == (240, 360)


def test_four_point_transform_supports_custom_dimensions(
    document_image,
    corners,
):
    result = four_point_transform(
        document_image,
        corners,
        output_width=720,
        output_height=480,
    )

    assert result.shape[:2] == (480, 720)


def test_four_point_transform_rejects_small_output(
    document_image,
    corners,
):
    with pytest.raises(ValueError):
        four_point_transform(
            document_image,
            corners,
            output_width=1,
            output_height=100,
        )


def test_find_document_contour_detects_rectangle(document_image):
    detected = find_document_contour(
        document_image,
        min_area_ratio=0.05,
    )

    assert detected.shape == (4, 2)


def test_find_document_contour_rejects_blank_image():
    image = np.full((200, 200, 3), 255, dtype=np.uint8)

    with pytest.raises(ValueError):
        find_document_contour(image)


def test_find_document_contour_rejects_invalid_area_ratio(document_image):
    with pytest.raises(ValueError):
        find_document_contour(
            document_image,
            min_area_ratio=1,
        )


def test_rectify_document_accepts_manual_corners(
    document_image,
    corners,
):
    rectified, used_corners = rectify_document(
        document_image,
        corners=corners,
    )

    assert rectified.shape[:2] == (240, 360)
    assert used_corners.shape == (4, 2)


def test_rectify_document_detects_corners_automatically(document_image):
    rectified, used_corners = rectify_document(
        document_image,
        min_area_ratio=0.05,
    )

    assert rectified.size > 0
    assert used_corners.shape == (4, 2)


def test_enhance_document_preserves_image_dimensions(document_image):
    enhanced = enhance_document(document_image)

    assert enhanced.shape == document_image.shape
    assert enhanced.dtype == np.uint8


def test_enhance_document_accepts_grayscale():
    image = np.full((100, 100), 150, dtype=np.uint8)

    enhanced = enhance_document(image)

    assert enhanced.shape == image.shape


def test_enhance_document_rejects_invalid_clip_limit(document_image):
    with pytest.raises(ValueError):
        enhance_document(document_image, clip_limit=0)


def test_create_ocr_images_returns_two_outputs(document_image):
    result = create_ocr_images(document_image)

    assert set(result) == {"grayscale", "binary"}
    assert result["grayscale"].shape == document_image.shape[:2]
    assert result["binary"].shape == document_image.shape[:2]


def test_create_ocr_images_binary_has_two_values(document_image):
    result = create_ocr_images(document_image)

    assert set(np.unique(result["binary"])).issubset({0, 255})


def test_create_ocr_images_rejects_even_block_size(document_image):
    with pytest.raises(ValueError):
        create_ocr_images(
            document_image,
            adaptive_block_size=10,
        )


def test_annotate_document_returns_copy(document_image, corners):
    annotated = annotate_document(document_image, corners)

    assert annotated.shape == document_image.shape
    assert not np.array_equal(annotated, document_image)


def test_analyze_document_returns_complete_pipeline(
    document_image,
    corners,
):
    result = analyze_document(
        document_image,
        corners=corners,
    )

    expected_keys = {
        "corners",
        "rectified",
        "enhanced",
        "ocr_grayscale",
        "ocr_binary",
        "annotated",
    }

    assert set(result) == expected_keys
    assert result["rectified"].shape[:2] == (240, 360)


def test_analyze_document_can_detect_automatically(document_image):
    result = analyze_document(
        document_image,
        min_area_ratio=0.05,
    )

    assert result["rectified"].size > 0
    assert result["ocr_binary"].ndim == 2


def test_process_file_saves_outputs(
    tmp_path,
    document_image,
    corners,
):
    input_path = tmp_path / "input.png"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(input_path), document_image)

    report = process_file(
        input_path,
        output_dir,
        corners=corners,
    )

    expected_files = [
        "rectified.png",
        "enhanced.png",
        "ocr_grayscale.png",
        "ocr_binary.png",
        "annotated.png",
        "report.json",
    ]

    for filename in expected_files:
        assert (output_dir / filename).exists()

    assert report["rectified_dimensions"] == {
        "width": 360,
        "height": 240,
    }

    saved_report = json.loads(
        (output_dir / "report.json").read_text(encoding="utf-8")
    )

    assert "detected_corners" in saved_report


def test_process_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.png",
            tmp_path / "outputs",
        )
