
import cv2
import numpy as np
import pytest

from src.parking_counter import (
    analyze_parking,
    annotate_parking,
    calculate_difference_score,
    classify_parking_space,
    create_space_mask,
    process_files,
    validate_image,
    validate_spaces,
)


@pytest.fixture
def empty_lot():
    return np.full((300, 500, 3), 100, dtype=np.uint8)


@pytest.fixture
def parking_spaces():
    return [
        {
            "id": "A1",
            "polygon": [[20, 40], [150, 40], [150, 250], [20, 250]],
        },
        {
            "id": "A2",
            "polygon": [[180, 40], [310, 40], [310, 250], [180, 250]],
        },
        {
            "id": "A3",
            "polygon": [[340, 40], [470, 40], [470, 250], [340, 250]],
        },
    ]


@pytest.fixture
def current_lot(empty_lot):
    image = empty_lot.copy()

    # Simulate vehicles in A1 and A3.
    cv2.rectangle(image, (45, 80), (125, 210), (220, 220, 220), -1)
    cv2.rectangle(image, (365, 80), (445, 210), (220, 220, 220), -1)

    return image


def test_validate_image_accepts_color_image(empty_lot):
    assert validate_image(empty_lot) is empty_lot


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


def test_validate_spaces_accepts_valid_spaces(empty_lot, parking_spaces):
    result = validate_spaces(parking_spaces, empty_lot.shape)

    assert len(result) == 3
    assert result[0]["id"] == "A1"
    assert result[0]["polygon"].shape == (4, 2)


def test_validate_spaces_rejects_empty_list(empty_lot):
    with pytest.raises(ValueError):
        validate_spaces([], empty_lot.shape)


def test_validate_spaces_rejects_duplicate_ids(empty_lot):
    spaces = [
        {"id": "A1", "polygon": [[10, 10], [50, 10], [50, 50]]},
        {"id": "A1", "polygon": [[60, 10], [100, 10], [100, 50]]},
    ]

    with pytest.raises(ValueError):
        validate_spaces(spaces, empty_lot.shape)


def test_validate_spaces_rejects_polygon_outside_image(empty_lot):
    spaces = [
        {"id": "A1", "polygon": [[10, 10], [600, 10], [50, 50]]},
    ]

    with pytest.raises(ValueError):
        validate_spaces(spaces, empty_lot.shape)


def test_validate_spaces_rejects_too_few_points(empty_lot):
    spaces = [
        {"id": "A1", "polygon": [[10, 10], [50, 10]]},
    ]

    with pytest.raises(ValueError):
        validate_spaces(spaces, empty_lot.shape)


def test_validate_spaces_rejects_missing_fields(empty_lot):
    with pytest.raises(ValueError):
        validate_spaces([{"id": "A1"}], empty_lot.shape)


def test_create_space_mask_has_expected_shape(parking_spaces, empty_lot):
    mask = create_space_mask(
        empty_lot.shape,
        parking_spaces[0]["polygon"],
    )

    assert mask.shape == empty_lot.shape[:2]
    assert mask.dtype == np.uint8
    assert mask[100, 100] == 255
    assert mask[10, 10] == 0


def test_create_space_mask_rejects_invalid_polygon(empty_lot):
    with pytest.raises(ValueError):
        create_space_mask(empty_lot.shape, [[10, 10], [20, 20]])


def test_difference_score_is_zero_for_unchanged_space(
    empty_lot,
    parking_spaces,
):
    score = calculate_difference_score(
        empty_lot,
        empty_lot,
        parking_spaces[0]["polygon"],
    )

    assert score == 0.0


def test_difference_score_detects_changed_region(
    empty_lot,
    current_lot,
    parking_spaces,
):
    score = calculate_difference_score(
        current_lot,
        empty_lot,
        parking_spaces[0]["polygon"],
    )

    assert score > 0.12


def test_difference_score_ignores_small_pixel_changes(
    empty_lot,
    parking_spaces,
):
    current = empty_lot.copy()
    current[100:150, 50:100] = 110

    score = calculate_difference_score(
        current,
        empty_lot,
        parking_spaces[0]["polygon"],
        pixel_threshold=25,
    )

    assert score == 0.0


def test_difference_score_rejects_mismatched_dimensions(
    empty_lot,
    parking_spaces,
):
    other = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        calculate_difference_score(
            other,
            empty_lot,
            parking_spaces[0]["polygon"],
        )


@pytest.mark.parametrize("threshold", [-1, 256, "invalid"])
def test_difference_score_rejects_invalid_pixel_threshold(
    empty_lot,
    parking_spaces,
    threshold,
):
    with pytest.raises(ValueError):
        calculate_difference_score(
            empty_lot,
            empty_lot,
            parking_spaces[0]["polygon"],
            pixel_threshold=threshold,
        )


def test_classify_parking_space_detects_occupied():
    assert classify_parking_space(0.5) == "occupied"


def test_classify_parking_space_detects_empty():
    assert classify_parking_space(0.01) == "empty"


def test_classify_parking_space_respects_threshold():
    assert classify_parking_space(
        0.2,
        occupancy_threshold=0.3,
    ) == "empty"


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, "invalid"],
)
def test_classify_parking_space_rejects_invalid_score(score):
    with pytest.raises(ValueError):
        classify_parking_space(score)


def test_analyze_parking_counts_occupied_spaces(
    empty_lot,
    current_lot,
    parking_spaces,
):
    result = analyze_parking(
        current_lot,
        empty_lot,
        parking_spaces,
    )

    assert result["total_spaces"] == 3
    assert result["occupied_spaces"] == 2
    assert result["available_spaces"] == 1
    assert result["occupancy_rate"] == pytest.approx(2 / 3)


def test_analyze_parking_returns_space_statuses(
    empty_lot,
    current_lot,
    parking_spaces,
):
    result = analyze_parking(
        current_lot,
        empty_lot,
        parking_spaces,
    )

    statuses = {
        space["id"]: space["status"]
        for space in result["spaces"]
    }

    assert statuses == {
        "A1": "occupied",
        "A2": "empty",
        "A3": "occupied",
    }


def test_analyze_parking_all_spaces_empty(empty_lot, parking_spaces):
    result = analyze_parking(
        empty_lot,
        empty_lot,
        parking_spaces,
    )

    assert result["occupied_spaces"] == 0
    assert result["available_spaces"] == 3
    assert result["occupancy_rate"] == 0.0


def test_analyze_parking_rejects_invalid_spaces(empty_lot):
    with pytest.raises(ValueError):
        analyze_parking(empty_lot, empty_lot, [])


def test_analyze_parking_rejects_mismatched_dimensions(
    empty_lot,
    parking_spaces,
):
    other = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        analyze_parking(other, empty_lot, parking_spaces)


def test_annotate_parking_returns_image(
    current_lot,
    empty_lot,
    parking_spaces,
):
    analysis = analyze_parking(
        current_lot,
        empty_lot,
        parking_spaces,
    )

    annotated = annotate_parking(current_lot, analysis)

    assert annotated.shape == current_lot.shape
    assert annotated is not current_lot
    assert not np.array_equal(annotated, current_lot)


def test_annotate_parking_rejects_invalid_thickness(current_lot):
    with pytest.raises(ValueError):
        annotate_parking(current_lot, {}, thickness=0)


def test_process_files_saves_outputs(
    tmp_path,
    current_lot,
    empty_lot,
    parking_spaces,
):
    current_path = tmp_path / "current.jpg"
    reference_path = tmp_path / "empty.jpg"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(current_path), current_lot)
    assert cv2.imwrite(str(reference_path), empty_lot)

    result = process_files(
        current_path,
        reference_path,
        output_dir,
        parking_spaces,
    )

    assert result["annotated_path"].exists()
    assert result["report_path"].exists()

    saved_image = cv2.imread(str(result["annotated_path"]))
    assert saved_image is not None

    import json

    with result["report_path"].open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["total_spaces"] == 3
    assert report["occupied_spaces"] == 2
    assert report["available_spaces"] == 1


def test_process_files_rejects_missing_current_image(
    tmp_path,
    empty_lot,
    parking_spaces,
):
    reference_path = tmp_path / "empty.jpg"
    assert cv2.imwrite(str(reference_path), empty_lot)

    with pytest.raises(FileNotFoundError):
        process_files(
            tmp_path / "missing.jpg",
            reference_path,
            tmp_path / "outputs",
            parking_spaces,
        )
