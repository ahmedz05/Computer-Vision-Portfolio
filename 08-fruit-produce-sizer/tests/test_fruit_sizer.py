
import json

import cv2
import numpy as np
import pytest

from src.fruit_sizer import (
    analyze_fruit,
    find_fruit_contour,
    measure_fruit,
    order_points,
    process_file,
    rectify_measurement_plane,
    segment_fruit,
    validate_image,
)


@pytest.fixture
def calibration_corners():
    return np.array(
        [
            [50, 50],
            [550, 50],
            [550, 350],
            [50, 350],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def fruit_image():
    image = np.full((400, 600, 3), 255, dtype=np.uint8)

    cv2.ellipse(
        image,
        (300, 200),
        (80, 40),
        25,
        0,
        360,
        (30, 30, 30),
        -1,
    )

    return image


def test_validate_image_accepts_color_image(fruit_image):
    validate_image(fruit_image)


def test_validate_image_accepts_grayscale_image():
    validate_image(np.zeros((100, 100), dtype=np.uint8))


def test_validate_image_rejects_non_array():
    with pytest.raises(TypeError):
        validate_image("not an image")


def test_validate_image_rejects_empty_image():
    with pytest.raises(ValueError):
        validate_image(np.array([]))


def test_order_points_returns_expected_order():
    points = np.array(
        [
            [100, 100],
            [0, 0],
            [0, 100],
            [100, 0],
        ],
        dtype=np.float32,
    )

    ordered = order_points(points)

    expected = np.array(
        [
            [0, 0],
            [100, 0],
            [100, 100],
            [0, 100],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(ordered, expected)


def test_order_points_rejects_wrong_number_of_points():
    with pytest.raises(ValueError):
        order_points(np.array([[0, 0], [10, 0], [10, 10]]))


def test_order_points_rejects_duplicate_points():
    points = np.array(
        [[0, 0], [10, 0], [10, 0], [0, 10]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        order_points(points)


def test_rectify_measurement_plane_returns_expected_size(
    fruit_image,
    calibration_corners,
):
    rectified, scale = rectify_measurement_plane(
        fruit_image,
        calibration_corners,
        board_width_mm=500,
        board_height_mm=300,
        pixels_per_mm=1,
    )

    assert rectified.shape[:2] == (300, 500)
    assert scale == 1


def test_rectify_measurement_plane_rejects_invalid_dimensions(
    fruit_image,
    calibration_corners,
):
    with pytest.raises(ValueError):
        rectify_measurement_plane(
            fruit_image,
            calibration_corners,
            board_width_mm=0,
            board_height_mm=300,
        )


def test_rectify_measurement_plane_rejects_invalid_scale(
    fruit_image,
    calibration_corners,
):
    with pytest.raises(ValueError):
        rectify_measurement_plane(
            fruit_image,
            calibration_corners,
            board_width_mm=500,
            board_height_mm=300,
            pixels_per_mm=0,
        )


def test_segment_fruit_detects_dark_object(fruit_image):
    mask = segment_fruit(
        fruit_image,
        threshold=200,
        min_area=100,
    )

    assert mask.shape == fruit_image.shape[:2]
    assert mask.dtype == np.uint8
    assert np.count_nonzero(mask) > 5000


def test_segment_fruit_rejects_invalid_threshold(fruit_image):
    with pytest.raises(ValueError):
        segment_fruit(fruit_image, threshold=300)


def test_segment_fruit_rejects_even_kernel_size(fruit_image):
    with pytest.raises(ValueError):
        segment_fruit(fruit_image, kernel_size=4)


def test_segment_fruit_removes_small_noise():
    image = np.full((100, 100), 255, dtype=np.uint8)
    image[10, 10] = 0
    cv2.circle(image, (50, 50), 15, 0, -1)

    mask = segment_fruit(
        image,
        threshold=200,
        min_area=100,
    )

    assert mask[10, 10] == 0
    assert mask[50, 50] == 255


def test_find_fruit_contour_returns_largest_object():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 10, 255, -1)
    cv2.circle(mask, (130, 130), 30, 255, -1)

    contour = find_fruit_contour(mask)

    assert cv2.contourArea(contour) > 2500


def test_find_fruit_contour_rejects_empty_mask():
    mask = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        find_fruit_contour(mask)


def test_find_fruit_contour_rejects_color_mask():
    mask = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        find_fruit_contour(mask)


def test_measure_fruit_returns_metric_dimensions():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (20, 60), (120, 100), 255, -1)

    contour = find_fruit_contour(mask)
    measurements = measure_fruit(contour, pixels_per_mm=2)

    assert measurements["length_mm"] == pytest.approx(50, abs=1)
    assert measurements["width_mm"] == pytest.approx(20, abs=1)
    assert measurements["area_mm2"] > 0
    assert measurements["perimeter_mm"] > 0
    assert measurements["equivalent_diameter_mm"] > 0


def test_measure_fruit_rejects_invalid_scale():
    contour = np.array(
        [[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]],
        dtype=np.int32,
    )

    with pytest.raises(ValueError):
        measure_fruit(contour, pixels_per_mm=0)


def test_measure_fruit_rejects_invalid_contour():
    with pytest.raises(ValueError):
        measure_fruit(np.array([[[0, 0]], [[1, 1]]]), 1)


def test_analyze_fruit_returns_all_outputs(
    fruit_image,
    calibration_corners,
):
    result = analyze_fruit(
        fruit_image,
        calibration_corners,
        board_width_mm=500,
        board_height_mm=300,
        threshold=200,
        min_area=100,
        pixels_per_mm=1,
    )

    assert "measurements" in result
    assert "rectified_image" in result
    assert "fruit_mask" in result
    assert "annotated_image" in result

    measurements = result["measurements"]

    assert measurements["length_mm"] > 100
    assert measurements["width_mm"] > 50
    assert result["annotated_image"].shape == (300, 500, 3)


def test_process_file_saves_image_and_report(
    tmp_path,
    fruit_image,
    calibration_corners,
):
    input_path = tmp_path / "fruit.png"
    output_path = tmp_path / "outputs" / "annotated.png"
    report_path = tmp_path / "outputs" / "report.json"

    assert cv2.imwrite(str(input_path), fruit_image)

    report = process_file(
        input_path,
        output_path,
        report_path,
        calibration_corners,
        board_width_mm=500,
        board_height_mm=300,
        threshold=200,
        min_area=100,
        pixels_per_mm=1,
    )

    assert output_path.exists()
    assert report_path.exists()
    assert "measurements" in report

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["measurements"]["length_mm"] > 100


def test_process_file_rejects_missing_input(tmp_path, calibration_corners):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.png",
            tmp_path / "output.png",
            tmp_path / "report.json",
            calibration_corners,
            board_width_mm=500,
            board_height_mm=300,
        )
