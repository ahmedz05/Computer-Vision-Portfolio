
from pathlib import Path
import json

import cv2
import numpy as np

from shared.image_io import load_image, save_image


def validate_image(image, name="image"):
    """Validate a grayscale or BGR uint8 image."""
    if not isinstance(image, np.ndarray):
        raise ValueError(f"{name} must be a NumPy array")

    if image.size == 0:
        raise ValueError(f"{name} cannot be empty")

    if image.ndim not in (2, 3):
        raise ValueError(f"{name} must be grayscale or color")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(f"{name} must have 3 or 4 channels")

    if image.dtype != np.uint8:
        raise ValueError(f"{name} must use uint8 pixel values")

    return image


def validate_spaces(spaces, image_shape):
    """
    Validate parking-space definitions.

    Each space must be a dictionary:
        {"id": "A1", "polygon": [[x1, y1], [x2, y2], ...]}
    """
    if not isinstance(spaces, (list, tuple)) or len(spaces) == 0:
        raise ValueError("At least one parking space is required")

    height, width = image_shape[:2]
    normalized = []
    seen_ids = set()

    for space in spaces:
        if not isinstance(space, dict):
            raise ValueError("Each parking space must be a dictionary")

        if "id" not in space or "polygon" not in space:
            raise ValueError("Each space needs an id and polygon")

        space_id = str(space["id"]).strip()

        if not space_id:
            raise ValueError("Parking-space IDs cannot be empty")

        if space_id in seen_ids:
            raise ValueError(f"Duplicate parking-space ID: {space_id}")

        seen_ids.add(space_id)

        polygon = np.asarray(space["polygon"], dtype=np.float32)

        if polygon.ndim != 2 or polygon.shape[1] != 2:
            raise ValueError(
                f"Space {space_id}: polygon must have shape (N, 2)"
            )

        if len(polygon) < 3:
            raise ValueError(
                f"Space {space_id}: polygon needs at least 3 points"
            )

        if not np.all(np.isfinite(polygon)):
            raise ValueError(
                f"Space {space_id}: polygon coordinates must be finite"
            )

        if (
            np.any(polygon[:, 0] < 0)
            or np.any(polygon[:, 0] >= width)
            or np.any(polygon[:, 1] < 0)
            or np.any(polygon[:, 1] >= height)
        ):
            raise ValueError(
                f"Space {space_id}: polygon lies outside the image"
            )

        polygon_int = np.round(polygon).astype(np.int32)

        if abs(cv2.contourArea(polygon_int)) < 1:
            raise ValueError(
                f"Space {space_id}: polygon must enclose an area"
            )

        normalized.append({
            "id": space_id,
            "polygon": polygon_int,
        })

    return normalized


def create_space_mask(image_shape, polygon):
    """Create a binary mask for one parking-space polygon."""
    height, width = image_shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    polygon = np.asarray(polygon, dtype=np.int32)

    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("polygon must contain at least 3 two-dimensional points")

    cv2.fillPoly(mask, [polygon], 255)

    return mask


def calculate_difference_score(
    current_image,
    empty_reference,
    polygon,
    pixel_threshold=25,
):
    """
    Calculate the fraction of pixels that differ from an empty-space reference.

    Small pixel-level changes below pixel_threshold are ignored.
    """
    validate_image(current_image, "current_image")
    validate_image(empty_reference, "empty_reference")

    if current_image.shape[:2] != empty_reference.shape[:2]:
        raise ValueError("Current and reference images must have matching dimensions")

    if (
        not isinstance(pixel_threshold, (int, float))
        or not 0 <= pixel_threshold <= 255
    ):
        raise ValueError("pixel_threshold must be between 0 and 255")

    current_gray = (
        cv2.cvtColor(current_image, cv2.COLOR_BGR2GRAY)
        if current_image.ndim == 3 and current_image.shape[2] == 3
        else (
            cv2.cvtColor(current_image, cv2.COLOR_BGRA2GRAY)
            if current_image.ndim == 3
            else current_image
        )
    )

    reference_gray = (
        cv2.cvtColor(empty_reference, cv2.COLOR_BGR2GRAY)
        if empty_reference.ndim == 3 and empty_reference.shape[2] == 3
        else (
            cv2.cvtColor(empty_reference, cv2.COLOR_BGRA2GRAY)
            if empty_reference.ndim == 3
            else empty_reference
        )
    )

    mask = create_space_mask(current_image.shape, polygon)

    valid_pixels = mask > 0

    if not np.any(valid_pixels):
        raise ValueError("Parking-space polygon contains no pixels")

    difference = cv2.absdiff(current_gray, reference_gray)

    changed_pixels = difference[valid_pixels] > pixel_threshold

    return float(np.count_nonzero(changed_pixels) / changed_pixels.size)


def classify_parking_space(
    difference_score,
    occupancy_threshold=0.12,
):
    """Classify a parking space from its reference difference score."""
    if not isinstance(difference_score, (int, float)):
        raise ValueError("difference_score must be numeric")

    if not 0 <= difference_score <= 1:
        raise ValueError("difference_score must be between 0 and 1")

    if not isinstance(occupancy_threshold, (int, float)):
        raise ValueError("occupancy_threshold must be numeric")

    if not 0 < occupancy_threshold <= 1:
        raise ValueError("occupancy_threshold must be in the range (0, 1]")

    return "occupied" if difference_score >= occupancy_threshold else "empty"


def analyze_parking(
    current_image,
    empty_reference,
    spaces,
    pixel_threshold=25,
    occupancy_threshold=0.12,
):
    """Analyze configured parking spaces against an empty-lot reference."""
    validate_image(current_image, "current_image")
    validate_image(empty_reference, "empty_reference")

    if current_image.shape[:2] != empty_reference.shape[:2]:
        raise ValueError("Current and reference images must have matching dimensions")

    if not isinstance(pixel_threshold, (int, float)) or not 0 <= pixel_threshold <= 255:
        raise ValueError("pixel_threshold must be between 0 and 255")

    if (
        not isinstance(occupancy_threshold, (int, float))
        or not 0 < occupancy_threshold <= 1
    ):
        raise ValueError("occupancy_threshold must be in the range (0, 1]")

    validated_spaces = validate_spaces(spaces, current_image.shape)

    results = []

    for space in validated_spaces:
        score = calculate_difference_score(
            current_image,
            empty_reference,
            space["polygon"],
            pixel_threshold=pixel_threshold,
        )

        status = classify_parking_space(
            score,
            occupancy_threshold=occupancy_threshold,
        )

        results.append({
            "id": space["id"],
            "status": status,
            "difference_score": score,
            "polygon": space["polygon"].tolist(),
        })

    occupied_count = sum(
        result["status"] == "occupied" for result in results
    )

    total_spaces = len(results)
    available_count = total_spaces - occupied_count

    occupancy_rate = (
        occupied_count / total_spaces
        if total_spaces
        else 0.0
    )

    return {
        "spaces": results,
        "total_spaces": total_spaces,
        "occupied_spaces": occupied_count,
        "available_spaces": available_count,
        "occupancy_rate": occupancy_rate,
    }


def annotate_parking(image, analysis, thickness=2):
    """Draw parking-space boundaries, IDs, and occupancy labels."""
    validate_image(image)

    if thickness <= 0:
        raise ValueError("thickness must be positive")

    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        output = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        output = image.copy()

    for space in analysis["spaces"]:
        polygon = np.asarray(space["polygon"], dtype=np.int32)
        occupied = space["status"] == "occupied"

        color = (0, 0, 255) if occupied else (0, 200, 0)

        cv2.polylines(
            output,
            [polygon],
            isClosed=True,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

        center = np.mean(polygon, axis=0).astype(int)
        label = f'{space["id"]}: {space["status"]}'

        cv2.putText(
            output,
            label,
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    summary = (
        f'Occupied: {analysis["occupied_spaces"]}/'
        f'{analysis["total_spaces"]}'
    )

    cv2.putText(
        output,
        summary,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return output


def process_files(
    current_path,
    reference_path,
    output_dir,
    spaces,
    pixel_threshold=25,
    occupancy_threshold=0.12,
):
    """Analyze parking occupancy and save annotated output and JSON report."""
    current_path = Path(current_path)
    reference_path = Path(reference_path)
    output_dir = Path(output_dir)

    current_image = load_image(current_path)
    reference_image = load_image(reference_path)

    analysis = analyze_parking(
        current_image,
        reference_image,
        spaces,
        pixel_threshold=pixel_threshold,
        occupancy_threshold=occupancy_threshold,
    )

    annotated = annotate_parking(current_image, analysis)

    output_dir.mkdir(parents=True, exist_ok=True)

    annotated_path = output_dir / f"{current_path.stem}_parking.jpg"
    report_path = output_dir / f"{current_path.stem}_occupancy.json"

    save_image(annotated_path, annotated)

    report = {
        "source_image": str(current_path),
        "reference_image": str(reference_path),
        "total_spaces": analysis["total_spaces"],
        "occupied_spaces": analysis["occupied_spaces"],
        "available_spaces": analysis["available_spaces"],
        "occupancy_rate": analysis["occupancy_rate"],
        "spaces": analysis["spaces"],
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return {
        "analysis": analysis,
        "annotated_path": annotated_path,
        "report_path": report_path,
    }
