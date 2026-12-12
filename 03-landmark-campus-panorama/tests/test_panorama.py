
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.panorama import (
    validate_image,
    create_feature_detector,
    detect_and_describe,
    match_features,
    estimate_homography,
    blend_images,
    stitch_images,
    stitch_files,
)


def create_test_images():
    """Create two overlapping views of a synthetic textured scene."""
    rng = np.random.default_rng(42)

    base = np.full((400, 900, 3), 235, dtype=np.uint8)

    # Add varied shapes and texture to provide reliable features.
    for _ in range(180):
        x = int(rng.integers(20, 880))
        y = int(rng.integers(20, 380))
        radius = int(rng.integers(3, 13))
        color = tuple(int(v) for v in rng.integers(0, 220, 3))

        cv2.circle(base, (x, y), radius, color, -1)

    for index in range(12):
        x = 35 + index * 70
        cv2.rectangle(
            base,
            (x, 80),
            (x + 35, 300),
            (20 + index * 10, 60, 180),
            3,
        )
        cv2.putText(
            base,
            f"VIEW {index}",
            (x, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    image1 = base[:, :600].copy()
    image2 = base[:, 300:].copy()

    return image1, image2


def test_validate_image_accepts_valid_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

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


def test_create_feature_detector():
    detector, norm_type = create_feature_detector()

    assert detector is not None
    assert norm_type in (cv2.NORM_L2, cv2.NORM_HAMMING)


def test_detect_and_describe_finds_features():
    image1, _ = create_test_images()

    keypoints, descriptors = detect_and_describe(image1)

    assert len(keypoints) >= 4
    assert descriptors is not None
    assert len(descriptors) == len(keypoints)


def test_detect_and_describe_rejects_blank_image():
    blank = np.zeros((300, 300, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="features"):
        detect_and_describe(blank)


def test_match_features_finds_overlapping_features():
    image1, image2 = create_test_images()

    _, descriptors1 = detect_and_describe(image1)
    _, descriptors2 = detect_and_describe(image2)

    matches = match_features(descriptors1, descriptors2)

    assert len(matches) >= 4


def test_match_features_rejects_invalid_ratio():
    image1, image2 = create_test_images()

    _, descriptors1 = detect_and_describe(image1)
    _, descriptors2 = detect_and_describe(image2)

    with pytest.raises(ValueError):
        match_features(descriptors1, descriptors2, ratio=1.5)


def test_estimate_homography():
    image1, image2 = create_test_images()

    keypoints1, descriptors1 = detect_and_describe(image1)
    keypoints2, descriptors2 = detect_and_describe(image2)

    matches = match_features(descriptors1, descriptors2)

    homography, mask = estimate_homography(
        keypoints1,
        keypoints2,
        matches,
    )

    assert homography.shape == (3, 3)
    assert mask is not None
    assert int(mask.sum()) >= 4


def test_estimate_homography_rejects_too_few_matches():
    with pytest.raises(ValueError, match="four"):
        estimate_homography([], [], [])


def test_blend_images_combines_valid_regions():
    image1 = np.full((20, 20, 3), 100, dtype=np.uint8)
    image2 = np.full((20, 20, 3), 200, dtype=np.uint8)

    mask1 = np.full((20, 20), 255, dtype=np.uint8)
    mask2 = np.full((20, 20), 255, dtype=np.uint8)

    result = blend_images(image1, image2, mask1, mask2)

    assert result.shape == image1.shape
    assert np.all(result == 150)


def test_stitch_images_creates_larger_panorama():
    image1, image2 = create_test_images()

    panorama = stitch_images(image1, image2)

    assert panorama.ndim == 3
    assert panorama.shape[2] == 3
    assert panorama.shape[1] > image1.shape[1]
    assert panorama.shape[0] >= image1.shape[0]
    assert np.count_nonzero(panorama) > 0


def test_stitch_images_rejects_blank_image():
    blank = np.zeros((300, 300, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        stitch_images(blank, blank)


def test_stitch_files_saves_output(tmp_path):
    image1, image2 = create_test_images()

    first_path = tmp_path / "first.jpg"
    second_path = tmp_path / "second.jpg"
    output_path = tmp_path / "outputs" / "panorama.jpg"

    assert cv2.imwrite(str(first_path), image1)
    assert cv2.imwrite(str(second_path), image2)

    result_path = stitch_files(
        first_path,
        second_path,
        output_path,
    )

    assert result_path == output_path
    assert output_path.exists()

    saved = cv2.imread(str(output_path))

    assert saved is not None
    assert saved.shape[1] > image1.shape[1]


def test_stitch_files_rejects_missing_input(tmp_path):
    _, image2 = create_test_images()

    second_path = tmp_path / "second.jpg"
    cv2.imwrite(str(second_path), image2)

    with pytest.raises(FileNotFoundError):
        stitch_files(
            tmp_path / "missing.jpg",
            second_path,
            tmp_path / "output.jpg",
        )
