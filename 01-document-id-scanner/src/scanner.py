
from pathlib import Path

import cv2
import numpy as np

from image_processing import enhance_color, create_bw_scan


def validate_image(image):
    """Validate an OpenCV image."""
    if image is None:
        raise ValueError("Input image is None")

    if not isinstance(image, np.ndarray):
        raise ValueError("Input must be a NumPy array")

    if image.size == 0:
        raise ValueError("Input image is empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")


def order_points(points):
    """Order four points: top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four 2D points are required")

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).flatten()

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("The four points must be distinct")

    return ordered


def four_point_transform(image, points):
    """Apply perspective correction using four document corners."""
    validate_image(image)

    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)

    height_right = np.linalg.norm(bottom_right - top_right)
    height_left = np.linalg.norm(bottom_left - top_left)

    width = int(round(max(width_top, width_bottom)))
    height = int(round(max(height_right, height_left)))

    if width < 2 or height < 2:
        raise ValueError("Document dimensions are too small")

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, destination)

    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
    )


def find_document_contour(image, min_area_ratio=0.10):
    """Find the largest plausible four-corner document contour."""
    validate_image(image)

    height, width = image.shape[:2]
    image_area = height * width

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5),
    )

    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < image_area * min_area_ratio:
            continue

        perimeter = cv2.arcLength(contour, True)

        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True,
        )

        if len(approximation) != 4:
            continue

        if not cv2.isContourConvex(approximation):
            continue

        candidates.append((area, approximation.reshape(4, 2)))

    if not candidates:
        raise ValueError("No suitable document boundary detected")

    candidates.sort(key=lambda item: item[0], reverse=True)

    return candidates[0][1].astype(np.float32)


def scan_document(image, max_width=1200):
    """
    Detect, rectify and enhance a document.

    Returns:
        dict containing color scan, black-and-white scan,
        and detected corners in original image coordinates.
    """
    validate_image(image)

    if not isinstance(max_width, int) or max_width < 2:
        raise ValueError("max_width must be an integer greater than 1")

    original_height, original_width = image.shape[:2]

    scale = min(1.0, max_width / original_width)

    if scale < 1.0:
        detection_image = cv2.resize(
            image,
            (
                int(round(original_width * scale)),
                int(round(original_height * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detection_image = image.copy()

    detected_corners = find_document_contour(detection_image)

    original_corners = detected_corners / scale

    corrected = four_point_transform(
        image,
        original_corners,
    )

    color_scan = enhance_color(corrected)
    bw_scan = create_bw_scan(color_scan)

    return {
        "color": color_scan,
        "black_and_white": bw_scan,
        "corners": original_corners,
    }


def scan_file(input_path, output_dir):
    """Scan an image file and save both output versions."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    image = cv2.imread(str(input_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not read input image: {input_path}"
        )

    results = scan_document(image)

    output_dir.mkdir(parents=True, exist_ok=True)

    color_path = output_dir / f"{input_path.stem}_color.png"
    bw_path = output_dir / f"{input_path.stem}_bw.png"

    if not cv2.imwrite(str(color_path), results["color"]):
        raise OSError(f"Could not save {color_path}")

    if not cv2.imwrite(str(bw_path), results["black_and_white"]):
        raise OSError(f"Could not save {bw_path}")

    return {
        "color_path": color_path,
        "black_and_white_path": bw_path,
        "corners": results["corners"],
    }
