
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def validate_image(image: np.ndarray) -> None:
    """Validate a non-empty uint8 BGR image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.size == 0:
        raise ValueError("Image cannot be empty.")
    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 data.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be a three-channel BGR image.")


def validate_exhibit_metadata(metadata: dict[str, Any]) -> None:
    """Validate the metadata required to register an exhibit."""
    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary.")

    for field in ("id", "name", "description", "location"):
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Metadata field '{field}' must be a non-empty string.")


def create_detector(nfeatures: int = 1500) -> cv2.ORB:
    """Create an ORB feature detector."""
    if not isinstance(nfeatures, int) or isinstance(nfeatures, bool) or nfeatures < 1:
        raise ValueError("nfeatures must be a positive integer.")
    return cv2.ORB_create(nfeatures=nfeatures)


def extract_features(
    image: np.ndarray,
    detector: cv2.ORB | None = None,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Extract ORB keypoints and binary descriptors."""
    validate_image(image)
    detector = detector or create_detector()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors


def register_exhibit(
    image: np.ndarray,
    metadata: dict[str, Any],
    detector: cv2.ORB | None = None,
) -> dict[str, Any]:
    """Create a reusable exhibit reference record."""
    validate_image(image)
    validate_exhibit_metadata(metadata)

    keypoints, descriptors = extract_features(image, detector)

    if descriptors is None or len(keypoints) < 4:
        raise ValueError("Exhibit image does not contain enough visual features.")

    return {
        "metadata": metadata.copy(),
        "image_shape": tuple(image.shape),
        "keypoints": keypoints,
        "descriptors": descriptors,
        "image": image.copy(),
    }


def create_matcher() -> cv2.BFMatcher:
    """Create an ORB-compatible Hamming distance matcher."""
    return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def match_descriptors(
    query_descriptors: np.ndarray,
    reference_descriptors: np.ndarray,
    ratio_threshold: float = 0.75,
) -> list[cv2.DMatch]:
    """Apply Lowe's ratio test to ORB descriptor matches."""
    if not isinstance(query_descriptors, np.ndarray):
        raise TypeError("Query descriptors must be a NumPy array.")
    if not isinstance(reference_descriptors, np.ndarray):
        raise TypeError("Reference descriptors must be a NumPy array.")
    if query_descriptors.ndim != 2 or reference_descriptors.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional.")
    if query_descriptors.shape[1] != 32 or reference_descriptors.shape[1] != 32:
        raise ValueError("ORB descriptors must contain 32 columns.")
    if query_descriptors.dtype != np.uint8 or reference_descriptors.dtype != np.uint8:
        raise ValueError("ORB descriptors must use uint8 data.")
    if not 0.0 < ratio_threshold < 1.0:
        raise ValueError("ratio_threshold must be between 0 and 1.")
    if len(query_descriptors) == 0 or len(reference_descriptors) < 2:
        return []

    matcher = create_matcher()
    pairs = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)

    good_matches = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < ratio_threshold * pair[1].distance:
            good_matches.append(pair[0])

    return good_matches


def estimate_homography(
    query_keypoints: Sequence[cv2.KeyPoint],
    reference_keypoints: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    reprojection_threshold: float = 5.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate a query-to-reference homography using RANSAC."""
    if reprojection_threshold <= 0:
        raise ValueError("reprojection_threshold must be positive.")

    if len(matches) < 4:
        return None, None

    query_points = np.float32(
        [query_keypoints[match.queryIdx].pt for match in matches]
    ).reshape(-1, 1, 2)

    reference_points = np.float32(
        [reference_keypoints[match.trainIdx].pt for match in matches]
    ).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        query_points,
        reference_points,
        cv2.RANSAC,
        reprojection_threshold,
    )

    return homography, mask


def project_exhibit_boundary(
    query_image: np.ndarray,
    reference_shape: Sequence[int],
    homography: np.ndarray,
) -> np.ndarray:
    """Project the reference image boundary onto the query image."""
    validate_image(query_image)

    if len(reference_shape) < 2:
        raise ValueError("reference_shape must contain height and width.")

    height, width = int(reference_shape[0]), int(reference_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("Reference dimensions must be positive.")

    if not isinstance(homography, np.ndarray) or homography.shape != (3, 3):
        raise ValueError("Homography must be a 3x3 NumPy array.")

    if not np.isfinite(homography).all():
        raise ValueError("Homography must contain finite values.")

    corners = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    ).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(corners, homography)
    return projected


def draw_exhibit_overlay(
    image: np.ndarray,
    polygon: np.ndarray,
    metadata: dict[str, Any],
    color: tuple[int, int, int] = (0, 220, 0),
) -> np.ndarray:
    """Draw a recognized exhibit boundary and information label."""
    validate_image(image)
    validate_exhibit_metadata(metadata)

    if not isinstance(polygon, np.ndarray) or polygon.shape != (4, 1, 2):
        raise ValueError("polygon must have shape (4, 1, 2).")

    output = image.copy()
    points = np.round(polygon).astype(np.int32)

    cv2.polylines(output, [points], True, color, 3, cv2.LINE_AA)

    anchor_x = int(np.clip(points[0, 0, 0], 0, output.shape[1] - 1))
    anchor_y = int(np.clip(points[0, 0, 1], 25, output.shape[0] - 1))

    label = metadata["name"][:55]
    cv2.putText(
        output,
        label,
        (anchor_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )

    return output


def recognize_exhibit(
    query_image: np.ndarray,
    exhibits: Sequence[dict[str, Any]],
    min_matches: int = 12,
    min_inliers: int = 8,
    min_inlier_ratio: float = 0.35,
    ratio_threshold: float = 0.75,
    reprojection_threshold: float = 5.0,
) -> dict[str, Any]:
    """Find the strongest geometrically verified exhibit match."""
    validate_image(query_image)

    if min_matches < 4 or min_inliers < 4:
        raise ValueError("Minimum match and inlier counts must be at least 4.")
    if not 0.0 <= min_inlier_ratio <= 1.0:
        raise ValueError("min_inlier_ratio must be between 0 and 1.")

    query_keypoints, query_descriptors = extract_features(query_image)

    if query_descriptors is None:
        return {
            "recognized": False,
            "reason": "No visual features detected in query image.",
            "exhibit": None,
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
        }

    best_result = None

    for exhibit in exhibits:
        reference_descriptors = exhibit.get("descriptors")
        reference_keypoints = exhibit.get("keypoints")

        if reference_descriptors is None or reference_keypoints is None:
            continue

        matches = match_descriptors(
            query_descriptors,
            reference_descriptors,
            ratio_threshold,
        )

        if len(matches) < min_matches:
            continue

        homography, mask = estimate_homography(
            query_keypoints,
            reference_keypoints,
            matches,
            reprojection_threshold,
        )

        if homography is None or mask is None:
            continue

        inliers = int(mask.ravel().sum())
        inlier_ratio = inliers / len(matches)

        result = {
            "recognized": (
                inliers >= min_inliers
                and inlier_ratio >= min_inlier_ratio
            ),
            "exhibit": exhibit["metadata"],
            "good_matches": len(matches),
            "inliers": inliers,
            "inlier_ratio": float(inlier_ratio),
            "homography": homography,
            "reference_shape": exhibit["image_shape"],
            "query_keypoints": query_keypoints,
            "reference_keypoints": reference_keypoints,
            "matches": matches,
        }

        if best_result is None or (
            result["inliers"], result["inlier_ratio"]
        ) > (
            best_result["inliers"], best_result["inlier_ratio"]
        ):
            best_result = result

    if best_result is None:
        return {
            "recognized": False,
            "reason": "No exhibit passed feature matching.",
            "exhibit": None,
            "good_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
        }

    if not best_result["recognized"]:
        best_result["reason"] = "Geometric verification confidence was too low."
        best_result["exhibit"] = None

    return best_result



def process_query(
    query_image: np.ndarray,
    exhibits: Sequence[dict[str, Any]],
    **recognition_options: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recognize an exhibit and create an annotated query image."""
    result = recognize_exhibit(query_image, exhibits, **recognition_options)
    output = query_image.copy()

    if result["recognized"]:
        # The estimated homography maps query coordinates to reference
        # coordinates. Invert it to project the reference boundary onto
        # the query image.
        inverse_homography = np.linalg.inv(result["homography"])

        polygon = project_exhibit_boundary(
            query_image,
            result["reference_shape"],
            inverse_homography,
        )
        output = draw_exhibit_overlay(output, polygon, result["exhibit"])

    report = {
        "recognized": result["recognized"],
        "reason": result.get("reason"),
        "exhibit": result.get("exhibit"),
        "good_matches": result["good_matches"],
        "inliers": result["inliers"],
        "inlier_ratio": result["inlier_ratio"],
    }

    return output, report



def load_image(path: str | Path) -> np.ndarray:
    """Load a color image from disk."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")

    validate_image(image)
    return image


def save_report(report: dict[str, Any], path: str | Path) -> None:
    """Save a JSON-compatible recognition report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


def process_file(
    query_path: str | Path,
    exhibits: Sequence[dict[str, Any]],
    output_path: str | Path,
    report_path: str | Path,
    **recognition_options: Any,
) -> dict[str, Any]:
    """Run recognition on a file and save its output and report."""
    query_image = load_image(query_path)
    annotated, report = process_query(
        query_image,
        exhibits,
        **recognition_options,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), annotated):
        raise IOError(f"Could not save output image: {output_path}")

    save_report(report, report_path)
    return report
