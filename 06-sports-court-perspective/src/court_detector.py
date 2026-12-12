
from pathlib import Path
import json

import cv2
import numpy as np

from shared.image_io import load_image, save_image


def validate_image(image):
    """Validate an image before processing."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Color image must have 3 or 4 channels")

    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")

    return image


def order_points(points):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four 2D points are required")

    if not np.all(np.isfinite(points)):
        raise ValueError("Points must contain finite coordinates")

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = points[np.argmin(sums)]          # top-left
    ordered[2] = points[np.argmax(sums)]          # bottom-right
    ordered[1] = points[np.argmin(differences)]   # top-right
    ordered[3] = points[np.argmax(differences)]   # bottom-left

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("The four corner points must be distinct")

    area = abs(cv2.contourArea(ordered))

    if area < 1:
        raise ValueError("Corner points must form a valid quadrilateral")

    return ordered


def four_point_transform(image, points, output_size=None):
    """Apply a perspective transform using four supplied corner points."""
    validate_image(image)
    rect = order_points(points)

    top_left, top_right, bottom_right, bottom_left = rect

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)
    height_right = np.linalg.norm(bottom_right - top_right)
    height_left = np.linalg.norm(bottom_left - top_left)

    if output_size is None:
        output_width = max(1, int(round(max(width_top, width_bottom))))
        output_height = max(1, int(round(max(height_left, height_right))))
    else:
        if (
            not isinstance(output_size, (tuple, list))
            or len(output_size) != 2
        ):
            raise ValueError("output_size must be (width, height)")

        output_width, output_height = output_size

        if (
            not isinstance(output_width, (int, np.integer))
            or not isinstance(output_height, (int, np.integer))
            or output_width <= 0
            or output_height <= 0
        ):
            raise ValueError("Output dimensions must be positive integers")

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, destination)

    warped = cv2.warpPerspective(
        image,
        matrix,
        (int(output_width), int(output_height)),
    )

    return warped


def detect_court_lines(
    image,
    canny_low=50,
    canny_high=150,
    hough_threshold=45,
    min_line_length=35,
    max_line_gap=15,
):
    """
    Detect prominent line segments using Canny and HoughLinesP.

    Returns an array of shape (N, 4), where each row is
    (x1, y1, x2, y2). Returns an empty array if no lines are found.
    """
    validate_image(image)

    if not 0 <= canny_low < canny_high:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high")

    if hough_threshold <= 0 or min_line_length <= 0 or max_line_gap < 0:
        raise ValueError("Hough parameters must be valid positive values")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(
        blurred,
        threshold1=canny_low,
        threshold2=canny_high,
    )

    detected = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if detected is None:
        return np.empty((0, 4), dtype=np.int32)

    return detected.reshape(-1, 4).astype(np.int32)


def classify_lines(lines, horizontal_tolerance=20, vertical_tolerance=20):
    """Classify line segments by their angle in degrees."""
    lines = np.asarray(lines)

    if lines.size == 0:
        lines = np.empty((0, 4), dtype=np.int32)

    if lines.ndim != 2 or lines.shape[1] != 4:
        raise ValueError("lines must have shape (N, 4)")

    if not 0 <= horizontal_tolerance < 45:
        raise ValueError("horizontal_tolerance must be between 0 and 45")

    if not 0 <= vertical_tolerance < 45:
        raise ValueError("vertical_tolerance must be between 0 and 45")

    result = {
        "horizontal": [],
        "vertical": [],
        "diagonal": [],
    }

    for line in lines:
        x1, y1, x2, y2 = map(float, line)

        dx = x2 - x1
        dy = y2 - y1

        angle = abs(np.degrees(np.arctan2(dy, dx)))

        if angle <= horizontal_tolerance or angle >= 180 - horizontal_tolerance:
            result["horizontal"].append(line.astype(int).tolist())
        elif abs(angle - 90) <= vertical_tolerance:
            result["vertical"].append(line.astype(int).tolist())
        else:
            result["diagonal"].append(line.astype(int).tolist())

    return result


def draw_court_lines(image, lines, color=(0, 255, 0), thickness=2):
    """Draw detected line segments on a copy of the source image."""
    validate_image(image)

    if thickness <= 0:
        raise ValueError("thickness must be positive")

    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        output = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        output = image.copy()

    lines = np.asarray(lines)

    if lines.size == 0:
        return output

    if lines.ndim != 2 or lines.shape[1] != 4:
        raise ValueError("lines must have shape (N, 4)")

    for x1, y1, x2, y2 in lines.astype(int):
        cv2.line(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
            lineType=cv2.LINE_AA,
        )

    return output


def analyze_court(image, court_corners=None, top_down_size=(600, 900)):
    """
    Analyze court markings and optionally generate a top-down view.

    court_corners must be supplied in any order as four image coordinates.
    """
    validate_image(image)

    lines = detect_court_lines(image)
    classified = classify_lines(lines)
    annotated = draw_court_lines(image, lines)

    top_down = None

    if court_corners is not None:
        top_down = four_point_transform(
            image,
            court_corners,
            output_size=top_down_size,
        )

    return {
        "line_segments": lines,
        "horizontal_lines": classified["horizontal"],
        "vertical_lines": classified["vertical"],
        "diagonal_lines": classified["diagonal"],
        "line_count": int(len(lines)),
        "annotated_image": annotated,
        "top_down_view": top_down,
    }


def process_file(
    input_path,
    output_dir,
    court_corners=None,
    top_down_size=(600, 900),
):
    """Process an image file and save its visual outputs and JSON report."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    image = load_image(input_path)

    results = analyze_court(
        image,
        court_corners=court_corners,
        top_down_size=top_down_size,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    annotated_path = output_dir / f"{input_path.stem}_annotated.jpg"
    save_image(annotated_path, results["annotated_image"])

    top_down_path = None

    if results["top_down_view"] is not None:
        top_down_path = output_dir / f"{input_path.stem}_top_down.jpg"
        save_image(top_down_path, results["top_down_view"])

    report = {
        "source_image": str(input_path),
        "line_count": results["line_count"],
        "horizontal_line_count": len(results["horizontal_lines"]),
        "vertical_line_count": len(results["vertical_lines"]),
        "diagonal_line_count": len(results["diagonal_lines"]),
        "line_segments": results["line_segments"].tolist(),
        "top_down_generated": top_down_path is not None,
    }

    report_path = output_dir / f"{input_path.stem}_analysis.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return {
        "annotated_path": annotated_path,
        "top_down_path": top_down_path,
        "report_path": report_path,
        "analysis": results,
    }
