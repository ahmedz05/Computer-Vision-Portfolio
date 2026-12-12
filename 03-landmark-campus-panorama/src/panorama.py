
from pathlib import Path

import cv2
import numpy as np


def validate_image(image):
    """Validate a non-empty three-channel BGR image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")

    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")

    return image


def create_feature_detector():
    """Create SIFT when available, otherwise use ORB."""
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=5000)
        norm_type = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=5000)
        norm_type = cv2.NORM_HAMMING

    return detector, norm_type


def detect_and_describe(image):
    """Detect keypoints and compute local image descriptors."""
    validate_image(image)

    detector, _ = create_feature_detector()
    keypoints, descriptors = detector.detectAndCompute(image, None)

    if descriptors is None or len(keypoints) < 4:
        raise ValueError("Not enough visual features found")

    return keypoints, descriptors


def match_features(descriptors1, descriptors2, ratio=0.75):
    """Match descriptors using the Lowe ratio test."""
    if descriptors1 is None or descriptors2 is None:
        raise ValueError("Descriptors cannot be None")

    if len(descriptors1) < 2 or len(descriptors2) < 2:
        raise ValueError("At least two descriptors are required")

    if not 0 < ratio < 1:
        raise ValueError("Ratio must be between 0 and 1")

    _, norm_type = create_feature_detector()
    matcher = cv2.BFMatcher(norm_type)

    # Query descriptors from image 2 against image 1.
    raw_matches = matcher.knnMatch(descriptors2, descriptors1, k=2)

    good_matches = []

    for pair in raw_matches:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < ratio * second.distance:
            good_matches.append(first)

    return good_matches


def estimate_homography(
    keypoints1,
    keypoints2,
    matches,
    ransac_threshold=5.0,
):
    """Estimate a transformation mapping image 2 into image 1."""
    if len(matches) < 4:
        raise ValueError("At least four good matches are required")

    if ransac_threshold <= 0:
        raise ValueError("RANSAC threshold must be positive")

    source_points = np.float32([
        keypoints2[match.queryIdx].pt for match in matches
    ]).reshape(-1, 1, 2)

    destination_points = np.float32([
        keypoints1[match.trainIdx].pt for match in matches
    ]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        source_points,
        destination_points,
        cv2.RANSAC,
        ransac_threshold,
    )

    if homography is None or inlier_mask is None:
        raise ValueError("Could not estimate a reliable homography")

    inlier_count = int(inlier_mask.sum())

    if inlier_count < 4:
        raise ValueError("Not enough homography inliers")

    return homography, inlier_mask


def blend_images(image1, image2, mask1, mask2):
    """Blend two warped images using their valid-pixel masks."""
    image1_float = image1.astype(np.float32)
    image2_float = image2.astype(np.float32)

    mask1_float = mask1.astype(np.float32) / 255.0
    mask2_float = mask2.astype(np.float32) / 255.0

    mask1_float = mask1_float[..., np.newaxis]
    mask2_float = mask2_float[..., np.newaxis]

    combined = (
        image1_float * mask1_float
        + image2_float * mask2_float
    )

    weights = mask1_float + mask2_float
    weights[weights == 0] = 1.0

    blended = combined / weights

    return np.clip(blended, 0, 255).astype(np.uint8)


def stitch_images(image1, image2, ratio=0.75, ransac_threshold=5.0):
    """
    Stitch two overlapping BGR images.

    The homography maps image2 into image1's coordinate system.
    """
    validate_image(image1)
    validate_image(image2)

    keypoints1, descriptors1 = detect_and_describe(image1)
    keypoints2, descriptors2 = detect_and_describe(image2)

    matches = match_features(descriptors1, descriptors2, ratio)

    if len(matches) < 4:
        raise ValueError("Not enough good feature matches")

    homography, _ = estimate_homography(
        keypoints1,
        keypoints2,
        matches,
        ransac_threshold,
    )

    height1, width1 = image1.shape[:2]
    height2, width2 = image2.shape[:2]

    corners1 = np.float32([
        [0, 0],
        [width1, 0],
        [width1, height1],
        [0, height1],
    ]).reshape(-1, 1, 2)

    corners2 = np.float32([
        [0, 0],
        [width2, 0],
        [width2, height2],
        [0, height2],
    ]).reshape(-1, 1, 2)

    transformed_corners2 = cv2.perspectiveTransform(
        corners2,
        homography,
    )

    all_corners = np.concatenate(
        [corners1, transformed_corners2],
        axis=0,
    )

    minimum = np.floor(all_corners.min(axis=0).ravel()).astype(int)
    maximum = np.ceil(all_corners.max(axis=0).ravel()).astype(int)

    translation_x = -minimum[0]
    translation_y = -minimum[1]

    canvas_width = int(maximum[0] - minimum[0])
    canvas_height = int(maximum[1] - minimum[1])

    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Invalid panorama dimensions")

    if canvas_width * canvas_height > 100_000_000:
        raise ValueError("Panorama canvas is too large")

    translation = np.array([
        [1, 0, translation_x],
        [0, 1, translation_y],
        [0, 0, 1],
    ], dtype=np.float64)

    transform2 = translation @ homography

    warped1 = cv2.warpPerspective(
        image1,
        translation,
        (canvas_width, canvas_height),
    )

    warped2 = cv2.warpPerspective(
        image2,
        transform2,
        (canvas_width, canvas_height),
    )

    source_mask1 = np.full(
        (height1, width1),
        255,
        dtype=np.uint8,
    )

    source_mask2 = np.full(
        (height2, width2),
        255,
        dtype=np.uint8,
    )

    mask1 = cv2.warpPerspective(
        source_mask1,
        translation,
        (canvas_width, canvas_height),
    )

    mask2 = cv2.warpPerspective(
        source_mask2,
        transform2,
        (canvas_width, canvas_height),
    )

    panorama = blend_images(warped1, warped2, mask1, mask2)

    return panorama


def stitch_files(image1_path, image2_path, output_path):
    """Load two images, stitch them, and save the panorama."""
    image1_path = Path(image1_path)
    image2_path = Path(image2_path)
    output_path = Path(output_path)

    image1 = cv2.imread(str(image1_path))
    image2 = cv2.imread(str(image2_path))

    if image1 is None:
        raise FileNotFoundError(f"Could not read image: {image1_path}")

    if image2 is None:
        raise FileNotFoundError(f"Could not read image: {image2_path}")

    panorama = stitch_images(image1, image2)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), panorama):
        raise OSError(f"Could not save panorama: {output_path}")

    return output_path
