
from pathlib import Path

import cv2
import numpy as np

from edge_detection import (
    validate_image,
    detect_edges,
    region_of_interest,
    extract_edge_regions,
)



def detect_lane_lines(
    masked_edges,
    rho=1,
    theta=np.pi / 180,
    threshold=25,
    min_line_length=20,
    max_line_gap=30,
):
    """Detect road-line segments using the probabilistic Hough transform."""
    if not isinstance(masked_edges, np.ndarray):
        raise ValueError("Input must be a NumPy array")

    if masked_edges.ndim != 2 or masked_edges.size == 0:
        raise ValueError("Expected a non-empty edge image")

    if rho <= 0 or theta <= 0:
        raise ValueError("rho and theta must be positive")

    if threshold < 1 or min_line_length < 1 or max_line_gap < 0:
        raise ValueError("Invalid Hough transform parameters")

    raw_lines = cv2.HoughLinesP(
        masked_edges,
        rho,
        theta,
        threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if raw_lines is None:
        return []

    lines = []

    for line in raw_lines:
        coordinates = np.asarray(line).reshape(-1)

        if coordinates.size != 4:
            continue

        x1, y1, x2, y2 = coordinates

        lines.append((
            int(x1),
            int(y1),
            int(x2),
            int(y2),
        ))

    return lines



def draw_lane_lines(image, lines, color=(0, 255, 0), thickness=5):
    """Draw detected line segments on a copy of the original image."""
    validate_image(image)

    if thickness < 1:
        raise ValueError("thickness must be positive")

    output = image.copy()

    for x1, y1, x2, y2 in lines:
        cv2.line(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
            cv2.LINE_AA,
        )

    return output


def analyze_road_scene(image):
    """
    Run the road-scene analysis pipeline.

    Returns raw edges, masked road edges, detected line segments,
    geometric edge-region candidates and annotated output.
    """
    validate_image(image)

    edges = detect_edges(image)
    masked_edges = region_of_interest(edges)

    lines = detect_lane_lines(masked_edges)

    candidates = extract_edge_regions(masked_edges)

    annotated = draw_lane_lines(image, lines)

    return {
        "edges": edges,
        "masked_edges": masked_edges,
        "lines": lines,
        "edge_candidates": candidates,
        "annotated": annotated,
    }


def process_file(input_path, output_dir):
    """Process a road image and save its visual analysis outputs."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    image = cv2.imread(str(input_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not read road image: {input_path}"
        )

    results = analyze_road_scene(image)

    output_dir.mkdir(parents=True, exist_ok=True)

    output_paths = {
        "edges": output_dir / f"{input_path.stem}_edges.png",
        "masked_edges": output_dir / f"{input_path.stem}_road_roi.png",
        "annotated": output_dir / f"{input_path.stem}_lanes.png",
    }

    for key, path in output_paths.items():
        if not cv2.imwrite(str(path), results[key]):
            raise OSError(f"Could not save output: {path}")

    results["output_paths"] = output_paths

    return results
