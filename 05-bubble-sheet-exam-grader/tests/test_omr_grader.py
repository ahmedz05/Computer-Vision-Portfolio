
import cv2
import numpy as np
import pytest

from src.omr_grader import (
    validate_image,
    validate_grid,
    order_points,
    rectify_sheet,
    prepare_binary,
    get_bubble_centers,
    measure_bubble,
    detect_answers,
    validate_answer_key,
    grade_answers,
    grade_sheet,
    annotate_sheet,
    process_file,
)


GRID = {
    "x": 0.20,
    "y": 0.15,
    "width": 0.60,
    "height": 0.70,
    "rows": 4,
    "columns": 4,
}

ANSWER_KEY = {
    1: "A",
    2: "B",
    3: "C",
    4: "D",
}


def create_sheet(selected=None):
    """Create a synthetic four-question answer sheet."""
    image = np.full((700, 500, 3), 255, dtype=np.uint8)

    centers, radius = get_bubble_centers(image.shape, GRID)

    for row_index, row_centers in enumerate(centers, start=1):
        for column_index, center in enumerate(row_centers):
            cv2.circle(
                image,
                center,
                radius // 2 + 4,
                (0, 0, 0),
                2,
            )

            if selected and selected.get(row_index) == chr(
                ord("A") + column_index
            ):
                cv2.circle(
                    image,
                    center,
                    max(2, radius // 2),
                    (0, 0, 0),
                    -1,
                )

    return image


def test_validate_image_accepts_valid_image():
    image = create_sheet()

    assert validate_image(image) is image


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.array([]),
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
    ],
)
def test_validate_image_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        validate_image(image)


def test_validate_grid_accepts_valid_configuration():
    validate_grid(GRID)


def test_validate_grid_rejects_out_of_bounds_region():
    invalid = {**GRID, "x": 0.8}

    with pytest.raises(ValueError):
        validate_grid(invalid)


def test_validate_grid_rejects_invalid_dimensions():
    invalid = {**GRID, "rows": 0}

    with pytest.raises(ValueError):
        validate_grid(invalid)


def test_order_points_returns_consistent_order():
    points = np.array([
        [200, 200],
        [20, 20],
        [20, 200],
        [200, 20],
    ], dtype=np.float32)

    ordered = order_points(points)

    expected = np.array([
        [20, 20],
        [200, 20],
        [200, 200],
        [20, 200],
    ], dtype=np.float32)

    np.testing.assert_array_equal(ordered, expected)


def test_order_points_rejects_invalid_points():
    with pytest.raises(ValueError):
        order_points([[0, 0], [10, 10], [20, 20]])


def test_rectify_sheet_returns_requested_dimensions():
    image = create_sheet()

    corners = [
        [30, 30],
        [470, 30],
        [470, 670],
        [30, 670],
    ]

    result = rectify_sheet(image, corners, (400, 600))

    assert result.shape == (600, 400, 3)


def test_prepare_binary_returns_single_channel_image():
    image = create_sheet()

    binary = prepare_binary(image)

    assert binary.ndim == 2
    assert binary.shape == image.shape[:2]
    assert binary.dtype == np.uint8


def test_get_bubble_centers_returns_expected_grid():
    image = create_sheet()

    centers, radius = get_bubble_centers(image.shape, GRID)

    assert len(centers) == 4
    assert all(len(row) == 4 for row in centers)
    assert radius > 0


def test_measure_bubble_detects_filled_circle():
    binary = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(binary, (50, 50), 12, 255, -1)

    ratio = measure_bubble(binary, (50, 50), 20)

    assert ratio > 0.20


def test_measure_bubble_detects_empty_interior():
    binary = np.zeros((100, 100), dtype=np.uint8)

    cv2.circle(binary, (50, 50), 20, 255, 2)

    ratio = measure_bubble(binary, (50, 50), 20)

    assert ratio < 0.20


def test_detect_answers_reads_filled_bubbles():
    image = create_sheet({
        1: "A",
        2: "B",
        3: "C",
        4: "D",
    })

    result = detect_answers(image, GRID)

    assert result["answers"] == {
        1: "A",
        2: "B",
        3: "C",
        4: "D",
    }


def test_detect_answers_identifies_blank_questions():
    image = create_sheet()

    result = detect_answers(image, GRID)

    assert all(answer is None for answer in result["answers"].values())

    assert all(
        measurement["status"] == "blank"
        for measurement in result["measurements"].values()
    )


def test_detect_answers_identifies_multiple_marks():
    image = create_sheet()

    centers, radius = get_bubble_centers(image.shape, GRID)

    cv2.circle(image, centers[0][0], radius // 2, (0, 0, 0), -1)
    cv2.circle(image, centers[0][1], radius // 2, (0, 0, 0), -1)

    result = detect_answers(image, GRID)

    assert result["answers"][1] is None
    assert result["measurements"][1]["status"] == "ambiguous"


def test_validate_answer_key_rejects_invalid_choice():
    with pytest.raises(ValueError):
        validate_answer_key(
            {1: "Z"},
            GRID["rows"],
            ["A", "B", "C", "D"],
        )


def test_grade_answers_calculates_score():
    detected = {
        1: "A",
        2: "C",
        3: None,
        4: "D",
    }

    result = grade_answers(detected, ANSWER_KEY)

    assert result["correct"] == 2
    assert result["incorrect"] == 1
    assert result["blank"] == 1
    assert result["ambiguous"] == 0
    assert result["score"] == 2
    assert result["percentage"] == 50.0


def test_grade_answers_identifies_ambiguous_answer():
    detected = {
        1: ["A", "B"],
        2: "B",
        3: "C",
        4: "D",
    }

    result = grade_answers(detected, ANSWER_KEY)

    assert result["ambiguous"] == 1
    assert result["correct"] == 3


def test_grade_sheet_processes_complete_answer_sheet():
    image = create_sheet({
        1: "A",
        2: "B",
        3: "C",
        4: "D",
    })

    result = grade_sheet(image, ANSWER_KEY, GRID)

    assert result["total_questions"] == 4
    assert result["correct"] == 4
    assert result["incorrect"] == 0
    assert result["blank"] == 0
    assert result["percentage"] == 100.0


def test_grade_sheet_rejects_invalid_answer_key():
    image = create_sheet()

    with pytest.raises(ValueError):
        grade_sheet(image, {1: "Z"}, GRID)


def test_annotate_sheet_returns_modified_image():
    image = create_sheet({
        1: "A",
        2: "B",
        3: "C",
        4: "D",
    })

    result = grade_sheet(image, ANSWER_KEY, GRID)
    annotated = annotate_sheet(image, result, GRID)

    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, image)


def test_process_file_saves_annotated_sheet(tmp_path):
    image = create_sheet({
        1: "A",
        2: "B",
        3: "C",
        4: "D",
    })

    input_path = tmp_path / "answer_sheet.jpg"
    output_path = tmp_path / "outputs" / "graded_sheet.jpg"

    assert cv2.imwrite(str(input_path), image)

    result = process_file(
        input_path,
        output_path,
        ANSWER_KEY,
        GRID,
    )

    assert output_path.exists()
    assert result["score"] == 4
    assert result["percentage"] == 100.0

    saved = cv2.imread(str(output_path))

    assert saved is not None
    assert saved.shape == image.shape


def test_process_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.jpg",
            tmp_path / "output.jpg",
            ANSWER_KEY,
            GRID,
        )
