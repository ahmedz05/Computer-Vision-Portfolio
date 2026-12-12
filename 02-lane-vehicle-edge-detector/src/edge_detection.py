
import cv2
import numpy as np


def validate_image(image):
    """Validate a three-channel OpenCV image."""
    if image is None:
        raise ValueError("Image cannot be None")

    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")


def detect_edges(image, low_threshold=50, high_threshold=150):
    """Apply grayscale conversion, smoothing and Canny edge detection."""
    validate_image(image)

    if not (0 <= low_threshold < high_threshold):
        raise ValueError("Invalid Canny thresholds")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0,
    )

    return cv2.Canny(
        blurred,
        low_threshold,
        high_threshold,
    )


def region_of_interest(edges, vertices=None):
    """Mask an edge image to retain the road region."""
    if not isinstance(edges, np.ndarray) or edges.ndim != 2:
        raise ValueError("Expected a single-channel edge image")

    if edges.size == 0:
        raise ValueError("Edge image cannot be empty")

    height, width = edges.shape

    if vertices is None:
        vertices = np.array([[
            (int(width * 0.05), height - 1),
            (int(width * 0.42), int(height * 0.58)),
            (int(width * 0.58), int(height * 0.58)),
            (int(width * 0.95), height - 1),
        ]], dtype=np.int32)

    vertices = np.asarray(vertices, dtype=np.int32)

    if vertices.ndim == 2:
        vertices = vertices[np.newaxis, ...]

    if vertices.ndim != 3 or vertices.shape[1:] != (4, 2):
        raise ValueError("ROI must contain four 2D vertices")

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, vertices, 255)

    return cv2.bitwise_and(edges, mask)


def extract_edge_regions(
    masked_edges,
    min_area=150,
    max_area_ratio=0.35,
):
    """
    Extract connected edge regions as candidate bounding boxes.

    These are geometric candidates, not confirmed vehicle detections.
    """
    if not isinstance(masked_edges, np.ndarray):
        raise ValueError("Input must be a NumPy array")

    if masked_edges.ndim != 2 or masked_edges.size == 0:
        raise ValueError("Expected a non-empty single-channel image")

    if min_area < 1:
        raise ValueError("min_area must be positive")

    if not 0 < max_area_ratio <= 1:
        raise ValueError("max_area_ratio must be between 0 and 1")

    height, width = masked_edges.shape

    contours, _ = cv2.findContours(
        masked_edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = box_width * box_height

        if area < min_area:
            continue

        if area > height * width * max_area_ratio:
            continue

        candidates.append({
            "x": x,
            "y": y,
            "width": box_width,
            "height": box_height,
            "area": area,
        })

    return candidates
