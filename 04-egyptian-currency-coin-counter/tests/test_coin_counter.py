
import cv2
import numpy as np
import pytest

from src.coin_counter import (
    validate_image,
    detect_coin_candidates,
    validate_profiles,
    classify_coin,
    analyze_coins,
    annotate_coins,
    process_file,
)


PROFILES = {
    "Small coin": {
        "diameter_mm": 10.0,
        "value_egp": 0.25,
    },
    "Medium coin": {
        "diameter_mm": 14.0,
        "value_egp": 0.50,
    },
    "Large coin": {
        "diameter_mm": 18.0,
        "value_egp": 1.00,
    },
}


def create_test_image():
    """Create three separated circular objects on a bright background."""
    image = np.full((300, 450, 3), 240, dtype=np.uint8)

    cv2.circle(image, (80, 150), 25, (60, 60, 60), -1)
    cv2.circle(image, (210, 150), 35, (90, 90, 90), -1)
    cv2.circle(image, (350, 150), 45, (120, 120, 120), -1)

    return image


def test_validate_image_accepts_valid_image():
    image = create_test_image()

    assert validate_image(image) is image


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.array([]),
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
    ],
)
def test_validate_image_rejects_invalid_input(image):
    with pytest.raises(ValueError):
        validate_image(image)


def test_detect_coin_candidates_finds_three_coins():
    image = create_test_image()

    candidates = detect_coin_candidates(image)

    assert len(candidates) == 3
    assert all(candidate["radius_px"] > 0 for candidate in candidates)
    assert all(candidate["circularity"] >= 0.75 for candidate in candidates)


def test_detect_coin_candidates_rejects_blank_image():
    image = np.full((300, 300, 3), 240, dtype=np.uint8)

    assert detect_coin_candidates(image) == []


def test_detect_coin_candidates_rejects_invalid_parameters():
    image = create_test_image()

    with pytest.raises(ValueError):
        detect_coin_candidates(image, min_area=0)

    with pytest.raises(ValueError):
        detect_coin_candidates(image, min_circularity=1.5)


def test_validate_profiles_accepts_valid_profiles():
    validate_profiles(PROFILES)


def test_validate_profiles_rejects_invalid_diameter():
    invalid = {
        "Bad coin": {
            "diameter_mm": 0,
            "value_egp": 1.0,
        }
    }

    with pytest.raises(ValueError):
        validate_profiles(invalid)


def test_classify_coin_matches_known_diameter():
    result = classify_coin(
        diameter_px=70,
        pixels_per_mm=5,
        denomination_profiles=PROFILES,
        tolerance_mm=1.0,
    )

    assert result == "Medium coin"


def test_classify_coin_returns_none_for_unknown_diameter():
    result = classify_coin(
        diameter_px=120,
        pixels_per_mm=5,
        denomination_profiles=PROFILES,
        tolerance_mm=1.0,
    )

    assert result is None


def test_classify_coin_rejects_invalid_calibration():
    with pytest.raises(ValueError):
        classify_coin(50, 0, PROFILES)


def test_analyze_coins_counts_and_totals():
    image = create_test_image()

    result = analyze_coins(
        image,
        pixels_per_mm=5,
        denomination_profiles=PROFILES,
        tolerance_mm=1.5,
    )

    assert result["total_coins"] == 3
    assert result["recognized_coins"] == 3
    assert result["unknown_coins"] == 0

    assert result["counts"]["Small coin"] == 1
    assert result["counts"]["Medium coin"] == 1
    assert result["counts"]["Large coin"] == 1

    assert result["total_egp"] == 1.75


def test_analyze_coins_tracks_unknown_coins():
    image = np.full((200, 200, 3), 240, dtype=np.uint8)
    cv2.circle(image, (100, 100), 40, (60, 60, 60), -1)

    result = analyze_coins(
        image,
        pixels_per_mm=5,
        denomination_profiles=PROFILES,
        tolerance_mm=0.5,
    )

    assert result["total_coins"] == 1
    assert result["unknown_coins"] == 1
    assert result["total_egp"] == 0.0


def test_analyze_coins_rejects_invalid_calibration():
    image = create_test_image()

    with pytest.raises(ValueError):
        analyze_coins(image, 0, PROFILES)


def test_annotate_coins_returns_image():
    image = create_test_image()

    analysis = analyze_coins(image, 5, PROFILES, tolerance_mm=1.5)
    annotated = annotate_coins(image, analysis)

    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, image)


def test_process_file_saves_annotated_output(tmp_path):
    image = create_test_image()

    input_path = tmp_path / "coins.jpg"
    output_path = tmp_path / "outputs" / "annotated.jpg"

    assert cv2.imwrite(str(input_path), image)

    result = process_file(
        input_path,
        output_path,
        pixels_per_mm=5,
        denomination_profiles=PROFILES,
        tolerance_mm=1.5,
    )

    assert output_path.exists()
    assert result["total_coins"] == 3
    assert result["total_egp"] == 1.75

    saved = cv2.imread(str(output_path))
    assert saved is not None
    assert saved.shape == image.shape


def test_process_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.jpg",
            tmp_path / "output.jpg",
            pixels_per_mm=5,
            denomination_profiles=PROFILES,
        )
