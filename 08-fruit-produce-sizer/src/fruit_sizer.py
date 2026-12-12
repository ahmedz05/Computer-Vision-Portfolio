
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate an OpenCV image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color.")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Color image must have 3 or 4 channels.")


def order_points(points: np.ndarray) -> np.ndarray:
    """Return four points ordered as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four 2D calibration corners are required.")

    if not np.isfinite(points).all():
        raise ValueError("Calibration corners must contain finite coordinates.")

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered = np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ],
        dtype=np.float32,
    )

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("Calibration corners must be four distinct points.")

    return ordered


def rectify_measurement_plane(
    image: np.ndarray,
    calibration_corners: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
    pixels_per_mm: float = 3.0,
) -> tuple[np.ndarray, float]:
    """
    Perspective-correct a rectangular calibration board.

    The supplied corners must describe the four outer corners of the
    measurement plane. The returned scale is pixels per millimetre.
    """
    validate_image(image)

    if board_width_mm <= 0 or board_height_mm <= 0:
        raise ValueError("Board dimensions must be positive.")

    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")

    corners = order_points(calibration_corners)

    output_width = int(round(board_width_mm * pixels_per_mm))
    output_height = int(round(board_height_mm * pixels_per_mm))

    if output_width < 2 or output_height < 2:
        raise ValueError("Rectified output dimensions are too small.")

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(corners, destination)

    rectified = cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_LINEAR,
    )

    return rectified, pixels_per_mm


def segment_fruit(
    image: np.ndarray,
    threshold: int = 200,
    min_area: float = 500.0,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Segment darker produce against a light, relatively uniform background.

    Returns a binary mask with fruit pixels set to 255.
    """
    validate_image(image)

    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255.")

    if min_area < 0:
        raise ValueError("min_area cannot be negative.")

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number.")

    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY_INV,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cleaned = np.zeros_like(mask)

    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(cleaned, [contour], -1, 255, thickness=cv2.FILLED)

    return cleaned


def find_fruit_contour(mask: np.ndarray) -> np.ndarray:
    """Find the largest external foreground contour."""
    validate_image(mask)

    if mask.ndim != 2:
        raise ValueError("Fruit mask must be a single-channel binary image.")

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        raise ValueError("No fruit was detected in the image.")

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        raise ValueError("Detected fruit contour has no measurable area.")

    return contour


def measure_fruit(
    contour: np.ndarray,
    pixels_per_mm: float,
) -> dict[str, float]:
    """Calculate fruit dimensions and shape measurements in metric units."""
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")

    if contour is None or len(contour) < 3:
        raise ValueError("A valid contour with at least three points is required.")

    area_px = float(cv2.contourArea(contour))
    perimeter_px = float(cv2.arcLength(contour, True))

    if area_px <= 0:
        raise ValueError("Contour area must be positive.")

    rect = cv2.minAreaRect(contour)
    side_a, side_b = rect[1]

    length_px = float(max(side_a, side_b))
    width_px = float(min(side_a, side_b))

    length_mm = length_px / pixels_per_mm
    width_mm = width_px / pixels_per_mm
    area_mm2 = area_px / (pixels_per_mm ** 2)
    perimeter_mm = perimeter_px / pixels_per_mm

    equivalent_diameter_mm = float(
        2.0 * np.sqrt(area_mm2 / np.pi)
    )

    return {
        "length_mm": round(length_mm, 2),
        "width_mm": round(width_mm, 2),
        "area_mm2": round(area_mm2, 2),
        "perimeter_mm": round(perimeter_mm, 2),
        "equivalent_diameter_mm": round(equivalent_diameter_mm, 2),
        "area_pixels": round(area_px, 2),
    }


def analyze_fruit(
    image: np.ndarray,
    calibration_corners: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
    threshold: int = 200,
    min_area: float = 500.0,
    pixels_per_mm: float = 3.0,
) -> dict[str, Any]:
    """Run calibration, perspective correction, segmentation and measurement."""
    rectified, scale = rectify_measurement_plane(
        image=image,
        calibration_corners=calibration_corners,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
        pixels_per_mm=pixels_per_mm,
    )

    mask = segment_fruit(
        rectified,
        threshold=threshold,
        min_area=min_area,
    )

    contour = find_fruit_contour(mask)
    measurements = measure_fruit(contour, scale)

    annotated = rectified.copy()

    cv2.drawContours(
        annotated,
        [contour],
        -1,
        (0, 200, 0),
        2,
    )

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.polylines(annotated, [box], True, (0, 0, 255), 2)

    label = (
        f"L: {measurements['length_mm']:.1f} mm  "
        f"W: {measurements['width_mm']:.1f} mm"
    )

    cv2.putText(
        annotated,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return {
        "measurements": measurements,
        "pixels_per_mm": scale,
        "rectified_image": rectified,
        "fruit_mask": mask,
        "annotated_image": annotated,
    }


def process_file(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    calibration_corners: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
    threshold: int = 200,
    min_area: float = 500.0,
    pixels_per_mm: float = 3.0,
) -> dict[str, Any]:
    """Process an image and save the annotated result and JSON report."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    report_path = Path(report_path)

    image = cv2.imread(str(input_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    result = analyze_fruit(
        image=image,
        calibration_corners=calibration_corners,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
        threshold=threshold,
        min_area=min_area,
        pixels_per_mm=pixels_per_mm,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(
        str(output_path),
        result["annotated_image"],
    ):
        raise OSError(f"Could not save annotated image: {output_path}")

    report = {
        "input_image": str(input_path),
        "calibration": {
            "board_width_mm": board_width_mm,
            "board_height_mm": board_height_mm,
            "pixels_per_mm": result["pixels_per_mm"],
        },
        "measurements": result["measurements"],
    }

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return report
