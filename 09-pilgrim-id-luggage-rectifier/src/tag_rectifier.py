
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate a grayscale or BGR image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color.")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Image must have 3 or 4 channels.")


def order_points(points: np.ndarray) -> np.ndarray:
    """Order four corners: top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four 2D points are required.")

    if not np.isfinite(points).all():
        raise ValueError("Points must be finite.")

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
        raise ValueError("Points must be four distinct corners.")

    return ordered


def four_point_transform(
    image: np.ndarray,
    corners: np.ndarray,
    output_width: int | None = None,
    output_height: int | None = None,
) -> np.ndarray:
    """Warp a quadrilateral into a rectangular, top-down image."""
    validate_image(image)
    rect = order_points(corners)

    tl, tr, br, bl = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_right = np.linalg.norm(br - tr)
    height_left = np.linalg.norm(bl - tl)

    width = int(round(max(width_top, width_bottom)))
    height = int(round(max(height_left, height_right)))

    if output_width is not None:
        width = int(output_width)

    if output_height is not None:
        height = int(output_height)

    if width < 2 or height < 2:
        raise ValueError("Output dimensions must be at least 2 pixels.")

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
        flags=cv2.INTER_CUBIC,
    )


def find_document_contour(
    image: np.ndarray,
    min_area_ratio: float = 0.02,
    approximation_ratio: float = 0.02,
) -> np.ndarray:
    """
    Find the largest plausible four-corner document boundary.

    This method is intended for a document with a visible boundary and
    sufficient contrast against its background.
    """
    validate_image(image)

    if not 0 < min_area_ratio < 1:
        raise ValueError("min_area_ratio must be between 0 and 1.")

    if not 0 < approximation_ratio < 0.1:
        raise ValueError("approximation_ratio must be between 0 and 0.1.")

    gray = (
        image
        if image.ndim == 2
        else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5),
    )

    edges = cv2.dilate(edges, kernel, iterations=1)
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

    image_area = image.shape[0] * image.shape[1]
    minimum_area = image_area * min_area_ratio

    candidates = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True,
    )

    for contour in candidates:
        area = cv2.contourArea(contour)

        if area < minimum_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        approximation = cv2.approxPolyDP(
            contour,
            approximation_ratio * perimeter,
            True,
        )

        if len(approximation) == 4 and cv2.isContourConvex(approximation):
            return order_points(approximation.reshape(4, 2))

    raise ValueError(
        "Could not detect a four-corner document. "
        "Try a clearer image or provide corners manually."
    )


def rectify_document(
    image: np.ndarray,
    corners: np.ndarray | None = None,
    min_area_ratio: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect or accept document corners and return the rectified image."""
    validate_image(image)

    if corners is None:
        corners = find_document_contour(
            image,
            min_area_ratio=min_area_ratio,
        )
    else:
        corners = order_points(corners)

    rectified = four_point_transform(image, corners)

    return rectified, corners


def enhance_document(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Denoise and enhance local contrast while retaining color."""
    validate_image(image)

    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive.")

    if (
        len(tile_grid_size) != 2
        or tile_grid_size[0] < 1
        or tile_grid_size[1] < 1
    ):
        raise ValueError("tile_grid_size must contain two positive values.")

    if image.ndim == 2:
        denoised = cv2.bilateralFilter(image, 7, 50, 50)
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size,
        )
        return clahe.apply(denoised)

    color = image[:, :, :3]
    denoised = cv2.bilateralFilter(color, 7, 50, 50)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced = cv2.merge(
        [enhanced_lightness, channel_a, channel_b]
    )

    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def create_ocr_images(
    image: np.ndarray,
    adaptive_block_size: int = 31,
    adaptive_constant: int = 11,
) -> dict[str, np.ndarray]:
    """
    Generate grayscale and adaptive-threshold images for OCR preprocessing.

    These are preprocessing outputs, not OCR recognition results.
    """
    validate_image(image)

    if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
        raise ValueError("adaptive_block_size must be odd and at least 3.")

    gray = (
        image
        if image.ndim == 2
        else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced = clahe.apply(denoised)

    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        adaptive_block_size,
        adaptive_constant,
    )

    return {
        "grayscale": enhanced,
        "binary": binary,
    }


def annotate_document(
    image: np.ndarray,
    corners: np.ndarray,
) -> np.ndarray:
    """Draw the detected document boundary on a copy of the input image."""
    validate_image(image)
    ordered = order_points(corners)

    annotated = image.copy()

    if annotated.ndim == 2:
        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_GRAY2BGR,
        )

    polygon = ordered.astype(np.int32).reshape((-1, 1, 2))

    cv2.polylines(
        annotated,
        [polygon],
        True,
        (0, 255, 0),
        3,
    )

    for index, point in enumerate(ordered):
        x, y = point.astype(int)

        cv2.circle(
            annotated,
            (x, y),
            6,
            (0, 0, 255),
            -1,
        )

        cv2.putText(
            annotated,
            str(index + 1),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

    return annotated


def analyze_document(
    image: np.ndarray,
    corners: np.ndarray | None = None,
    min_area_ratio: float = 0.02,
) -> dict[str, Any]:
    """Run rectification, enhancement and OCR-oriented preprocessing."""
    rectified, detected_corners = rectify_document(
        image,
        corners=corners,
        min_area_ratio=min_area_ratio,
    )

    enhanced = enhance_document(rectified)
    ocr_images = create_ocr_images(enhanced)

    annotated = annotate_document(
        image,
        detected_corners,
    )

    return {
        "corners": detected_corners,
        "rectified": rectified,
        "enhanced": enhanced,
        "ocr_grayscale": ocr_images["grayscale"],
        "ocr_binary": ocr_images["binary"],
        "annotated": annotated,
    }


def process_file(
    input_path: str | Path,
    output_dir: str | Path,
    corners: np.ndarray | None = None,
    min_area_ratio: float = 0.02,
) -> dict[str, Any]:
    """Process a document photo and save all image outputs and a JSON report."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    image = cv2.imread(str(input_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    result = analyze_document(
        image,
        corners=corners,
        min_area_ratio=min_area_ratio,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_files = {
        "rectified": output_dir / "rectified.png",
        "enhanced": output_dir / "enhanced.png",
        "ocr_grayscale": output_dir / "ocr_grayscale.png",
        "ocr_binary": output_dir / "ocr_binary.png",
        "annotated": output_dir / "annotated.png",
    }

    for key, path in output_files.items():
        if not cv2.imwrite(str(path), result[key]):
            raise OSError(f"Could not save output image: {path}")

    report = {
        "input_image": str(input_path),
        "detected_corners": result["corners"].tolist(),
        "rectified_dimensions": {
            "width": int(result["rectified"].shape[1]),
            "height": int(result["rectified"].shape[0]),
        },
        "outputs": {
            key: str(path)
            for key, path in output_files.items()
        },
        "ocr_note": (
            "Images are prepared for OCR. "
            "No text recognition has been performed."
        ),
    }

    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return report
