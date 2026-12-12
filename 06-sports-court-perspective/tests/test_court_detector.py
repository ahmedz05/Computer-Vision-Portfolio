
import cv2
import numpy as np
import pytest

from src.court_detector import (
    analyze_court,
    classify_lines,
    detect_court_lines,
    draw_court_lines,
    four_point_transform,
    order_points,
    process_file,
    validate_image,
)


@pytest.fixture
def synthetic_court():
    """Create a simple synthetic court with visible markings."""
    image = np.zeros((500, 700, 3), dtype=np.uint8)

    # Outer court boundary.
    cv2.rectangle(image, (80, 60), (620, 440), (255, 255, 255), 5)

    # Centre line and centre circle.
    cv2.line(image, (350, 60), (350, 440), (255, 255, 255), 4)
    cv2.circle(image, (350, 250), 65, (255, 255, 255), 4)

    # Additional court markings.
    cv2.rectangle(image, (80, 150), (200, 350), (255, 255, 255), 4)
    cv2.rectangle(image, (500, 150), (620, 350), (255, 255, 255), 4)

    return image


@pytest.fixture
def court_corners():
    return np.array(
        [
            [80, 60],
            [620, 60],
            [620, 440],
            [80, 440],
        ],
        dtype=np.float32,
    )


def test_validate_image_accepts_color_image(synthetic_court):
    assert validate_image(synthetic_court) is synthetic_court


def test_validate_image_accepts_grayscale_image():
    image = np.zeros((100, 100), dtype=np.uint8)
    assert validate_image(image) is image


@pytest.mark.parametrize(
    "image",
    [
        None,
        [],
        np.array([], dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10, 10, 3), dtype=np.uint8),
    ],
)
def test_validate_image_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        validate_image(image)


def test_order_points_returns_expected_order():
    points = np.array(
        [
            [200, 200],
            [20, 20],
            [20, 200],
            [200, 20],
        ],
        dtype=np.float32,
    )

    ordered = order_points(points)

    expected = np.array(
        [
            [20, 20],
            [200, 20],
            [200, 200],
            [20, 200],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(ordered, expected)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [10, 10], [20, 20]],
        [[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]],
        [[0, 0], [10, 0], [10, 0], [0, 10]],
    ],
)
def test_order_points_rejects_invalid_points(points):
    with pytest.raises(ValueError):
        order_points(points)


def test_four_point_transform_returns_requested_dimensions(
    synthetic_court,
    court_corners,
):
    warped = four_point_transform(
        synthetic_court,
        court_corners,
        output_size=(300, 400),
    )

    assert warped.shape == (400, 300, 3)


def test_four_point_transform_rejects_invalid_output_size(
    synthetic_court,
    court_corners,
):
    with pytest.raises(ValueError):
        four_point_transform(
            synthetic_court,
            court_corners,
            output_size=(0, 400),
        )


def test_detect_court_lines_returns_line_segments(synthetic_court):
    lines = detect_court_lines(synthetic_court)

    assert lines.ndim == 2
    assert lines.shape[1] == 4
    assert len(lines) > 0


def test_detect_court_lines_handles_blank_image():
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    lines = detect_court_lines(image)

    assert lines.shape == (0, 4)


def test_detect_court_lines_rejects_invalid_thresholds(synthetic_court):
    with pytest.raises(ValueError):
        detect_court_lines(synthetic_court, canny_low=150, canny_high=50)


def test_classify_lines_separates_orientations():
    lines = np.array(
        [
            [0, 10, 100, 10],
            [20, 0, 20, 100],
            [0, 0, 100, 100],
        ],
        dtype=np.int32,
    )

    result = classify_lines(lines)

    assert len(result["horizontal"]) == 1
    assert len(result["vertical"]) == 1
    assert len(result["diagonal"]) == 1


def test_classify_lines_handles_empty_input():
    result = classify_lines(np.empty((0, 4), dtype=np.int32))

    assert result == {
        "horizontal": [],
        "vertical": [],
        "diagonal": [],
    }


def test_classify_lines_rejects_wrong_shape():
    with pytest.raises(ValueError):
        classify_lines(np.array([[1, 2, 3]]))


def test_draw_court_lines_returns_new_image(synthetic_court):
    lines = np.array([[100, 100, 300, 100]], dtype=np.int32)

    output = draw_court_lines(synthetic_court, lines)

    assert output.shape == synthetic_court.shape
    assert output is not synthetic_court
    assert not np.array_equal(output, synthetic_court)


def test_draw_court_lines_handles_empty_lines(synthetic_court):
    output = draw_court_lines(
        synthetic_court,
        np.empty((0, 4), dtype=np.int32),
    )

    assert output.shape == synthetic_court.shape


def test_analyze_court_returns_expected_results(
    synthetic_court,
    court_corners,
):
    result = analyze_court(
        synthetic_court,
        court_corners=court_corners,
        top_down_size=(300, 400),
    )

    assert result["line_count"] > 0
    assert result["annotated_image"].shape == synthetic_court.shape
    assert result["top_down_view"].shape == (400, 300, 3)
    assert len(result["horizontal_lines"]) >= 0
    assert len(result["vertical_lines"]) >= 0
    assert len(result["diagonal_lines"]) >= 0


def test_analyze_court_without_corners_skips_top_down_view(synthetic_court):
    result = analyze_court(synthetic_court)

    assert result["annotated_image"].shape == synthetic_court.shape
    assert result["top_down_view"] is None


def test_process_file_saves_outputs(tmp_path, synthetic_court, court_corners):
    input_path = tmp_path / "court.jpg"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(input_path), synthetic_court)

    result = process_file(
        input_path,
        output_dir,
        court_corners=court_corners,
        top_down_size=(300, 400),
    )

    assert result["annotated_path"].exists()
    assert result["top_down_path"].exists()
    assert result["report_path"].exists()

    assert cv2.imread(str(result["annotated_path"])) is not None
    assert cv2.imread(str(result["top_down_path"])) is not None


def test_process_file_without_corners_skips_top_down_file(
    tmp_path,
    synthetic_court,
):
    input_path = tmp_path / "court.jpg"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(input_path), synthetic_court)

    result = process_file(input_path, output_dir)

    assert result["annotated_path"].exists()
    assert result["top_down_path"] is None
    assert result["report_path"].exists()


def test_process_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.jpg",
            tmp_path / "outputs",
        )
