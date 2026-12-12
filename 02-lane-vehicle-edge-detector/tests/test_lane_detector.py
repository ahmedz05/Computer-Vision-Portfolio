
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from edge_detection import (
    detect_edges,
    region_of_interest,
    extract_edge_regions,
)

from lane_detector import (
    detect_lane_lines,
    draw_lane_lines,
    analyze_road_scene,
    process_file,
)


def create_road_scene():
    """Create a synthetic road scene with two visible lane markings."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    image[:] = (65, 65, 65)

    cv2.line(
        image,
        (180, 470),
        (290, 280),
        (255, 255, 255),
        8,
    )

    cv2.line(
        image,
        (460, 470),
        (350, 280),
        (255, 255, 255),
        8,
    )

    return image


def test_detect_edges():
    image = create_road_scene()

    edges = detect_edges(image)

    assert edges.shape == image.shape[:2]
    assert edges.dtype == np.uint8
    assert np.count_nonzero(edges) > 0


def test_detect_edges_rejects_invalid_image():
    with pytest.raises(ValueError):
        detect_edges(None)


def test_region_of_interest_masks_outside_pixels():
    edges = np.full((100, 100), 255, dtype=np.uint8)

    vertices = np.array([[
        (10, 99),
        (40, 50),
        (60, 50),
        (90, 99),
    ]])

    masked = region_of_interest(edges, vertices)

    assert masked.shape == edges.shape
    assert masked[0, 0] == 0
    assert masked[99, 50] == 255


def test_region_of_interest_rejects_invalid_input():
    with pytest.raises(ValueError):
        region_of_interest(np.zeros((10, 10, 3), dtype=np.uint8))


def test_detect_lane_lines():
    image = create_road_scene()

    edges = detect_edges(image)
    masked = region_of_interest(edges)

    lines = detect_lane_lines(
        masked,
        threshold=15,
        min_line_length=30,
    )

    assert len(lines) >= 2

    for line in lines:
        assert len(line) == 4


def test_detect_lane_lines_on_blank_image():
    blank = np.zeros((480, 640), dtype=np.uint8)

    assert detect_lane_lines(blank) == []


def test_draw_lane_lines():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = draw_lane_lines(
        image,
        [(10, 90, 50, 10)],
    )

    assert result.shape == image.shape
    assert np.count_nonzero(result) > 0
    assert np.count_nonzero(image) == 0


def test_extract_edge_regions():
    edges = np.zeros((200, 200), dtype=np.uint8)

    cv2.rectangle(
        edges,
        (30, 30),
        (80, 80),
        255,
        2,
    )

    candidates = extract_edge_regions(
        edges,
        min_area=100,
    )

    assert isinstance(candidates, list)


def test_full_road_analysis():
    image = create_road_scene()

    results = analyze_road_scene(image)

    assert results["edges"].shape == image.shape[:2]
    assert results["masked_edges"].shape == image.shape[:2]
    assert len(results["lines"]) >= 2
    assert results["annotated"].shape == image.shape


def test_process_file(tmp_path):
    image = create_road_scene()

    input_path = tmp_path / "road.png"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(input_path), image)

    results = process_file(input_path, output_dir)

    assert results["output_paths"]["edges"].exists()
    assert results["output_paths"]["masked_edges"].exists()
    assert results["output_paths"]["annotated"].exists()


def test_process_file_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.png",
            tmp_path / "outputs",
        )
